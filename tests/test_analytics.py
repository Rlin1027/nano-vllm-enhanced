"""
Tests for nanovllm_enhanced.analytics module.

All tests use pure Python (no GPU/CUDA/torch) and can run with pytest.
"""

import pytest
import statistics
from nanovllm_enhanced.analytics import (
    InferenceProfiler,
    SchedulerAnalyzer,
    KVCacheAnalyzer,
    MemoryEstimator,
    BatchAnalyzer,
)


class TestInferenceProfiler:
    """Test InferenceProfiler class."""

    def test_initialization(self):
        profiler = InferenceProfiler()
        assert profiler.get_prefill_throughput() == 0.0
        assert profiler.get_decode_throughput() == 0.0

    def test_record_prefill_basic(self):
        profiler = InferenceProfiler()
        profiler.record_prefill(100, 50.0)  # 100 tokens in 50ms
        throughput = profiler.get_prefill_throughput()
        assert throughput == pytest.approx(2000.0, rel=1e-6)  # 100 / 0.05 = 2000 tokens/sec

    def test_record_decode_basic(self):
        profiler = InferenceProfiler()
        profiler.record_decode(10, 5.0)  # 10 tokens in 5ms
        throughput = profiler.get_decode_throughput()
        assert throughput == pytest.approx(2000.0, rel=1e-6)  # 10 / 0.005 = 2000 tokens/sec

    def test_multiple_records(self):
        profiler = InferenceProfiler()
        profiler.record_prefill(100, 50.0)
        profiler.record_prefill(200, 100.0)
        # Total: 300 tokens in 150ms = 0.15s => 2000 tokens/sec
        assert profiler.get_prefill_throughput() == pytest.approx(2000.0, rel=1e-6)

    def test_latency_percentiles_prefill(self):
        profiler = InferenceProfiler()
        for latency in [10, 20, 30, 40, 50]:
            profiler.record_prefill(10, latency)

        percentiles = profiler.get_latency_percentiles("prefill", [50, 90, 100])
        assert percentiles["p50"] == pytest.approx(30.0, rel=1e-6)
        assert percentiles["p90"] == pytest.approx(46.0, rel=1e-6)
        assert percentiles["p100"] == pytest.approx(50.0, rel=1e-6)

    def test_latency_percentiles_decode(self):
        profiler = InferenceProfiler()
        for latency in [5, 10, 15, 20]:
            profiler.record_decode(5, latency)

        percentiles = profiler.get_latency_percentiles("decode", [50, 95])
        assert percentiles["p50"] == pytest.approx(12.5, rel=1e-6)
        # For 4 values [5, 10, 15, 20], p95 index is 0.95 * 3 = 2.85
        # Interpolation: 15 * 0.15 + 20 * 0.85 = 19.25
        assert percentiles["p95"] == pytest.approx(19.25, rel=1e-6)

    def test_latency_percentiles_empty(self):
        profiler = InferenceProfiler()
        percentiles = profiler.get_latency_percentiles("prefill", [50, 90, 99])
        assert percentiles == {"p50": 0.0, "p90": 0.0, "p99": 0.0}

    def test_latency_percentiles_invalid_phase(self):
        profiler = InferenceProfiler()
        profiler.record_prefill(10, 5.0)
        with pytest.raises(ValueError, match="phase must be"):
            profiler.get_latency_percentiles("invalid", [50])

    def test_get_summary(self):
        profiler = InferenceProfiler()
        profiler.record_prefill(100, 50.0)
        profiler.record_decode(10, 5.0)

        summary = profiler.get_summary()
        assert "prefill_throughput_tokens_per_sec" in summary
        assert "decode_throughput_tokens_per_sec" in summary
        assert summary["total_prefill_steps"] == 1
        assert summary["total_decode_steps"] == 1
        assert "prefill_latency_percentiles" in summary
        assert "decode_latency_percentiles" in summary

    def test_reset(self):
        profiler = InferenceProfiler()
        profiler.record_prefill(100, 50.0)
        profiler.record_decode(10, 5.0)
        profiler.reset()

        assert profiler.get_prefill_throughput() == 0.0
        assert profiler.get_decode_throughput() == 0.0
        summary = profiler.get_summary()
        assert summary["total_prefill_steps"] == 0
        assert summary["total_decode_steps"] == 0

    def test_invalid_inputs(self):
        profiler = InferenceProfiler()
        with pytest.raises(ValueError):
            profiler.record_prefill(0, 10.0)
        with pytest.raises(ValueError):
            profiler.record_prefill(10, 0.0)
        with pytest.raises(ValueError):
            profiler.record_decode(-1, 10.0)


class TestSchedulerAnalyzer:
    """Test SchedulerAnalyzer class."""

    def test_initialization(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        assert analyzer.max_num_seqs == 32
        assert analyzer.max_num_batched_tokens == 8192

    def test_initialization_invalid(self):
        with pytest.raises(ValueError):
            SchedulerAnalyzer(max_num_seqs=0, max_num_batched_tokens=8192)
        with pytest.raises(ValueError):
            SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=-1)

    def test_record_schedule_basic(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(
            num_waiting=5,
            num_running=10,
            num_scheduled=8,
            is_prefill=True,
            preempted=0
        )
        assert analyzer.get_utilization() == pytest.approx(8 / 32, rel=1e-6)

    def test_get_utilization(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(10, 20, 16, True, 0)
        analyzer.record_schedule(5, 15, 8, False, 0)
        # Average scheduled: (16 + 8) / 2 = 12
        # Utilization: 12 / 32 = 0.375
        assert analyzer.get_utilization() == pytest.approx(0.375, rel=1e-6)

    def test_get_preemption_rate(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(10, 20, 16, True, 0)
        analyzer.record_schedule(5, 15, 8, False, 2)
        analyzer.record_schedule(3, 10, 5, False, 0)
        # 1 out of 3 steps had preemption
        assert analyzer.get_preemption_rate() == pytest.approx(1 / 3, rel=1e-6)

    def test_get_prefill_ratio(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(10, 20, 16, True, 0)
        analyzer.record_schedule(5, 15, 8, True, 0)
        analyzer.record_schedule(3, 10, 5, False, 0)
        analyzer.record_schedule(2, 8, 4, False, 0)
        # 2 prefill out of 4 total
        assert analyzer.get_prefill_ratio() == pytest.approx(0.5, rel=1e-6)

    def test_get_queue_depth_stats(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(5, 10, 8, True, 0)
        analyzer.record_schedule(10, 15, 12, False, 0)
        analyzer.record_schedule(2, 8, 4, False, 0)

        stats = analyzer.get_queue_depth_stats()
        assert stats["min"] == 2
        assert stats["max"] == 10
        assert stats["mean"] == pytest.approx((5 + 10 + 2) / 3, rel=1e-6)
        assert stats["current"] == 2

    def test_get_summary(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        analyzer.record_schedule(5, 10, 8, True, 0)
        analyzer.record_schedule(3, 8, 6, False, 2)

        summary = analyzer.get_summary()
        assert "utilization" in summary
        assert "preemption_rate" in summary
        assert "prefill_ratio" in summary
        assert "queue_depth_stats" in summary
        assert summary["total_steps"] == 2
        assert summary["total_preemptions"] == 2

    def test_invalid_inputs(self):
        analyzer = SchedulerAnalyzer(max_num_seqs=32, max_num_batched_tokens=8192)
        with pytest.raises(ValueError):
            analyzer.record_schedule(-1, 10, 8, True, 0)
        with pytest.raises(ValueError):
            analyzer.record_schedule(5, -1, 8, True, 0)
        with pytest.raises(ValueError):
            analyzer.record_schedule(5, 10, -1, True, 0)


class TestKVCacheAnalyzer:
    """Test KVCacheAnalyzer class."""

    def test_initialization(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        assert analyzer.num_blocks == 1000
        assert analyzer.block_size == 256
        assert analyzer.get_utilization() == 0.0

    def test_initialization_invalid(self):
        with pytest.raises(ValueError):
            KVCacheAnalyzer(num_blocks=0, block_size=256)
        with pytest.raises(ValueError):
            KVCacheAnalyzer(num_blocks=1000, block_size=-1)

    def test_record_allocation(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(100, num_cached_hits=20)
        assert analyzer.get_utilization() == pytest.approx(0.1, rel=1e-6)
        assert analyzer.get_cache_hit_rate() == pytest.approx(0.2, rel=1e-6)

    def test_record_deallocation(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(100)
        analyzer.record_deallocation(30)
        assert analyzer.get_utilization() == pytest.approx(0.07, rel=1e-6)

    def test_multiple_allocations_deallocations(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(100, num_cached_hits=10)
        analyzer.record_allocation(50, num_cached_hits=5)
        analyzer.record_deallocation(40)

        # Current allocated: 100 + 50 - 40 = 110
        assert analyzer.get_utilization() == pytest.approx(0.11, rel=1e-6)
        # Total allocations: 150, cached hits: 15
        assert analyzer.get_cache_hit_rate() == pytest.approx(0.1, rel=1e-6)

    def test_get_fragmentation(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(100)
        analyzer.record_deallocation(50)

        # Churn: 100 + 50 = 150
        # Fragmentation: 50 / 150 = 1/3
        assert analyzer.get_fragmentation() == pytest.approx(1 / 3, rel=1e-6)

    def test_get_summary(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(100, num_cached_hits=20)
        analyzer.record_deallocation(30)

        summary = analyzer.get_summary()
        assert summary["allocated_blocks"] == 70
        assert summary["total_blocks"] == 1000
        assert summary["total_allocations"] == 100
        assert summary["total_deallocations"] == 30
        assert summary["cached_hits"] == 20
        assert "utilization" in summary
        assert "cache_hit_rate" in summary
        assert "fragmentation" in summary

    def test_deallocation_below_zero(self):
        analyzer = KVCacheAnalyzer(num_blocks=1000, block_size=256)
        analyzer.record_allocation(50)
        analyzer.record_deallocation(100)
        # Should not go below 0
        assert analyzer.get_utilization() == 0.0


class TestMemoryEstimator:
    """Test MemoryEstimator class."""

    def test_initialization(self):
        estimator = MemoryEstimator(
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=8,
            head_dim=128,
            vocab_size=32000,
            dtype_bytes=2
        )
        assert estimator.hidden_size == 4096
        assert estimator.num_layers == 32

    def test_initialization_invalid(self):
        with pytest.raises(ValueError):
            MemoryEstimator(
                hidden_size=0,
                num_layers=32,
                num_heads=32,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=32000
            )

    def test_model_memory_bytes(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )
        mem = estimator.model_memory_bytes()
        assert mem > 0
        # Should be deterministic
        assert mem == estimator.model_memory_bytes()

    def test_kv_cache_memory_bytes(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )
        mem = estimator.kv_cache_memory_bytes(num_blocks=100, block_size=256)
        assert mem > 0

        # Double blocks should double memory
        mem2 = estimator.kv_cache_memory_bytes(num_blocks=200, block_size=256)
        assert mem2 == pytest.approx(2 * mem, rel=1e-6)

    def test_kv_cache_zero_blocks(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )
        mem = estimator.kv_cache_memory_bytes(num_blocks=0, block_size=256)
        assert mem == 0

    def test_activation_memory_bytes(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )
        mem = estimator.activation_memory_bytes(batch_size=4, seq_len=512)
        assert mem > 0

        # Double batch size should roughly double memory
        mem2 = estimator.activation_memory_bytes(batch_size=8, seq_len=512)
        assert mem2 > mem

    def test_total_memory_bytes(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )
        total = estimator.total_memory_bytes(
            num_blocks=100,
            block_size=256,
            batch_size=4,
            seq_len=512
        )

        # Should be sum of components
        model_mem = estimator.model_memory_bytes()
        kv_mem = estimator.kv_cache_memory_bytes(100, 256)
        act_mem = estimator.activation_memory_bytes(4, 512)

        assert total == model_mem + kv_mem + act_mem

    def test_max_blocks_for_memory(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )

        # 1GB GPU memory
        max_blocks = estimator.max_blocks_for_memory(
            total_gpu_bytes=1024 * 1024 * 1024,
            utilization=0.9
        )
        assert max_blocks > 0

    def test_max_blocks_insufficient_memory(self):
        estimator = MemoryEstimator(
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=8,
            head_dim=128,
            vocab_size=32000,
            dtype_bytes=2
        )

        # Very small memory
        max_blocks = estimator.max_blocks_for_memory(
            total_gpu_bytes=1024 * 1024,  # 1MB
            utilization=0.9
        )
        # Should be 0 if model doesn't fit
        assert max_blocks >= 0

    def test_max_blocks_invalid_inputs(self):
        estimator = MemoryEstimator(
            hidden_size=1024,
            num_layers=2,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            vocab_size=10000,
            dtype_bytes=2
        )

        with pytest.raises(ValueError):
            estimator.max_blocks_for_memory(total_gpu_bytes=0, utilization=0.9)

        with pytest.raises(ValueError):
            estimator.max_blocks_for_memory(total_gpu_bytes=1024, utilization=1.5)


class TestBatchAnalyzer:
    """Test BatchAnalyzer class."""

    def test_initialization(self):
        analyzer = BatchAnalyzer()
        assert analyzer.get_padding_waste() == 0.0

    def test_record_batch_single_sequence(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([100], is_prefill=True)
        assert analyzer.get_padding_waste() == 0.0

    def test_record_batch_uniform_lengths(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([100, 100, 100], is_prefill=True)
        # No padding needed
        assert analyzer.get_padding_waste() == 0.0

    def test_record_batch_variable_lengths(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([50, 100], is_prefill=True)
        # Max length: 100, total padded: 200, actual: 150
        # Waste: (200 - 150) / 200 = 0.25
        assert analyzer.get_padding_waste() == pytest.approx(0.25, rel=1e-6)

    def test_multiple_batches(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([50, 100], is_prefill=True)  # waste: 0.25
        analyzer.record_batch([80, 80, 80], is_prefill=False)  # waste: 0.0
        # Average waste: (0.25 + 0.0) / 2 = 0.125
        assert analyzer.get_padding_waste() == pytest.approx(0.125, rel=1e-6)

    def test_get_length_distribution(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([10, 20, 30, 40], is_prefill=True)

        stats = analyzer.get_length_distribution()
        assert stats["min"] == 10
        assert stats["max"] == 40
        assert stats["mean"] == pytest.approx(25.0, rel=1e-6)
        assert stats["std"] > 0

    def test_get_batch_size_stats(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([10, 20], is_prefill=True)  # batch size 2
        analyzer.record_batch([30, 40, 50], is_prefill=False)  # batch size 3
        analyzer.record_batch([60], is_prefill=True)  # batch size 1

        stats = analyzer.get_batch_size_stats()
        assert stats["min"] == 1
        assert stats["max"] == 3
        assert stats["mean"] == pytest.approx(2.0, rel=1e-6)

    def test_get_summary(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([10, 20], is_prefill=True)
        analyzer.record_batch([30, 40, 50], is_prefill=False)

        summary = analyzer.get_summary()
        assert "padding_waste" in summary
        assert "length_distribution" in summary
        assert "batch_size_stats" in summary
        assert summary["total_batches"] == 2
        assert summary["total_sequences"] == 5
        assert summary["prefill_batches"] == 1
        assert summary["decode_batches"] == 1

    def test_invalid_inputs(self):
        analyzer = BatchAnalyzer()
        with pytest.raises(ValueError, match="must not be empty"):
            analyzer.record_batch([], is_prefill=True)

        with pytest.raises(ValueError, match="must be positive"):
            analyzer.record_batch([10, 0, 20], is_prefill=True)

        with pytest.raises(ValueError, match="must be positive"):
            analyzer.record_batch([-5], is_prefill=True)

    def test_length_distribution_single_value(self):
        analyzer = BatchAnalyzer()
        analyzer.record_batch([100], is_prefill=True)

        stats = analyzer.get_length_distribution()
        assert stats["min"] == 100
        assert stats["max"] == 100
        assert stats["mean"] == 100.0
        assert stats["std"] == 0.0

    def test_extreme_padding_waste(self):
        analyzer = BatchAnalyzer()
        # One very long sequence with many short ones
        analyzer.record_batch([10, 10, 10, 1000], is_prefill=True)
        # Max: 1000, total: 4000, actual: 1030
        # Waste: (4000 - 1030) / 4000 = 0.7425
        waste = analyzer.get_padding_waste()
        assert 0.74 < waste < 0.75
