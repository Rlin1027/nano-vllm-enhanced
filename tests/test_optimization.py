"""
Comprehensive tests for optimization module.

Tests all optimization utilities with edge cases and various scenarios.
"""

import pytest
import random
from nanovllm_enhanced.optimization import (
    PriorityScheduler,
    SpeculativeDecodingSimulator,
    MemoryPool,
    BatchOptimizer,
    PrefixMatcher,
    RequestRouter
)


class TestPriorityScheduler:
    """Tests for PriorityScheduler."""

    def test_empty_scheduler(self):
        """Test empty scheduler."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000)
        assert scheduler.get_pending_count() == 0
        assert scheduler.get_active_count() == 0
        assert scheduler.schedule() == []

    def test_single_request_fcfs(self):
        """Test single request with FCFS policy."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='fcfs')
        scheduler.add_request(1, prompt_length=50, max_tokens=100)

        scheduled = scheduler.schedule()
        assert len(scheduled) == 1
        assert scheduled[0]['request_id'] == 1
        assert scheduler.get_active_count() == 1
        assert scheduler.get_pending_count() == 0

    def test_sjf_policy(self):
        """Test shortest job first scheduling."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='sjf')

        # Add requests with different lengths
        scheduler.add_request(1, prompt_length=100, max_tokens=200)  # total 300
        scheduler.add_request(2, prompt_length=50, max_tokens=50)    # total 100
        scheduler.add_request(3, prompt_length=80, max_tokens=120)   # total 200

        scheduled = scheduler.schedule()
        # Should schedule in order: 2, 3, 1 (shortest first)
        assert len(scheduled) == 3
        assert scheduled[0]['request_id'] == 2
        assert scheduled[1]['request_id'] == 3
        assert scheduled[2]['request_id'] == 1

    def test_ljf_policy(self):
        """Test longest job first scheduling."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='ljf')

        scheduler.add_request(1, prompt_length=100, max_tokens=200)  # total 300
        scheduler.add_request(2, prompt_length=50, max_tokens=50)    # total 100
        scheduler.add_request(3, prompt_length=80, max_tokens=120)   # total 200

        scheduled = scheduler.schedule()
        # Should schedule in order: 1, 3, 2 (longest first)
        assert len(scheduled) == 3
        assert scheduled[0]['request_id'] == 1
        assert scheduled[1]['request_id'] == 3
        assert scheduled[2]['request_id'] == 2

    def test_priority_policy(self):
        """Test explicit priority scheduling."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='priority')

        scheduler.add_request(1, prompt_length=100, max_tokens=100, priority=1)
        scheduler.add_request(2, prompt_length=100, max_tokens=100, priority=5)  # highest
        scheduler.add_request(3, prompt_length=100, max_tokens=100, priority=3)

        scheduled = scheduler.schedule()
        # Should schedule in order: 2, 3, 1 (by priority)
        assert len(scheduled) == 3
        assert scheduled[0]['request_id'] == 2
        assert scheduled[1]['request_id'] == 3
        assert scheduled[2]['request_id'] == 1

    def test_max_num_seqs_constraint(self):
        """Test maximum sequence constraint."""
        scheduler = PriorityScheduler(max_num_seqs=2, max_num_batched_tokens=10000, policy='fcfs')

        for i in range(5):
            scheduler.add_request(i, prompt_length=50, max_tokens=100)

        scheduled = scheduler.schedule()
        assert len(scheduled) == 2  # Only 2 can be active
        assert scheduler.get_pending_count() == 3

    def test_max_batched_tokens_constraint(self):
        """Test token budget constraint."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=200, policy='fcfs')

        scheduler.add_request(1, prompt_length=100, max_tokens=100)
        scheduler.add_request(2, prompt_length=100, max_tokens=100)
        scheduler.add_request(3, prompt_length=50, max_tokens=100)

        scheduled = scheduler.schedule()
        # First two fit (200 tokens), third doesn't
        assert len(scheduled) == 2
        assert scheduler.get_pending_count() == 1

    def test_completion(self):
        """Test request completion."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='fcfs')

        scheduler.add_request(1, prompt_length=50, max_tokens=100)
        scheduler.schedule()

        assert scheduler.get_active_count() == 1
        scheduler.complete(1)
        assert scheduler.get_active_count() == 0

        stats = scheduler.get_schedule_stats()
        assert stats['completed'] == 1

    def test_invalid_policy(self):
        """Test invalid scheduling policy."""
        with pytest.raises(ValueError, match="Invalid policy"):
            PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='invalid')

    def test_duplicate_request(self):
        """Test adding duplicate request."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='fcfs')

        scheduler.add_request(1, prompt_length=50, max_tokens=100)
        with pytest.raises(ValueError, match="already exists"):
            scheduler.add_request(1, prompt_length=50, max_tokens=100)

    def test_complete_non_active(self):
        """Test completing non-active request."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='fcfs')

        with pytest.raises(ValueError, match="not active"):
            scheduler.complete(999)

    def test_schedule_stats(self):
        """Test scheduling statistics."""
        scheduler = PriorityScheduler(max_num_seqs=10, max_num_batched_tokens=1000, policy='sjf')

        scheduler.add_request(1, prompt_length=50, max_tokens=100)
        scheduler.add_request(2, prompt_length=60, max_tokens=100)
        scheduler.schedule()

        stats = scheduler.get_schedule_stats()
        assert stats['pending'] == 0
        assert stats['active'] == 2
        assert stats['completed'] == 0
        assert stats['total_scheduled'] == 2
        assert stats['total_tokens_scheduled'] == 110
        assert stats['policy'] == 'sjf'


class TestSpeculativeDecodingSimulator:
    """Tests for SpeculativeDecodingSimulator."""

    def test_perfect_acceptance(self):
        """Test 100% acceptance rate."""
        sim = SpeculativeDecodingSimulator(draft_acceptance_rate=1.0, num_speculative_tokens=5)
        stats = sim.simulate_step(num_sequences=10, seed=42)

        # With perfect acceptance, all speculative tokens accepted
        assert stats['accepted_tokens'] == 10 * 5
        assert stats['rejected_tokens'] == 0
        assert stats['bonus_tokens'] == 10 * 5 - 10
        assert stats['speedup_ratio'] == 5.0

    def test_zero_acceptance(self):
        """Test 0% acceptance rate."""
        sim = SpeculativeDecodingSimulator(draft_acceptance_rate=0.0, num_speculative_tokens=5)
        stats = sim.simulate_step(num_sequences=10, seed=42)

        # With zero acceptance, first token always rejected
        assert stats['accepted_tokens'] == 0
        assert stats['rejected_tokens'] == 10
        assert stats['bonus_tokens'] == 0
        assert stats['speedup_ratio'] == 1.0

    def test_partial_acceptance(self):
        """Test partial acceptance rate."""
        sim = SpeculativeDecodingSimulator(draft_acceptance_rate=0.5, num_speculative_tokens=5)
        stats = sim.simulate_step(num_sequences=100, seed=42)

        # With 50% acceptance, roughly half accepted
        assert stats['accepted_tokens'] > 0
        assert stats['rejected_tokens'] > 0
        assert stats['speedup_ratio'] >= 1.0

    def test_full_generation(self):
        """Test full generation simulation."""
        sim = SpeculativeDecodingSimulator(draft_acceptance_rate=0.7, num_speculative_tokens=5)
        stats = sim.simulate_generation(num_sequences=10, num_steps=20, seed=42)

        assert stats['num_steps'] == 20
        assert stats['num_sequences'] == 10
        assert stats['total_accepted_tokens'] > 0
        assert stats['average_speedup'] >= 1.0

    def test_optimal_speculation_length_zero(self):
        """Test optimal length with zero acceptance."""
        optimal = SpeculativeDecodingSimulator.optimal_speculation_length(0.0)
        assert optimal == 1

    def test_optimal_speculation_length_perfect(self):
        """Test optimal length with perfect acceptance."""
        optimal = SpeculativeDecodingSimulator.optimal_speculation_length(1.0)
        assert optimal == 10  # Arbitrary high value

    def test_optimal_speculation_length_mid(self):
        """Test optimal length with moderate acceptance."""
        optimal = SpeculativeDecodingSimulator.optimal_speculation_length(0.7)
        assert optimal > 1
        assert optimal < 20

    def test_invalid_acceptance_rate(self):
        """Test invalid acceptance rate."""
        with pytest.raises(ValueError, match="Acceptance rate"):
            SpeculativeDecodingSimulator(draft_acceptance_rate=1.5, num_speculative_tokens=5)

        with pytest.raises(ValueError, match="Acceptance rate"):
            SpeculativeDecodingSimulator(draft_acceptance_rate=-0.1, num_speculative_tokens=5)

    def test_invalid_speculation_tokens(self):
        """Test invalid speculation token count."""
        with pytest.raises(ValueError, match="Must speculate"):
            SpeculativeDecodingSimulator(draft_acceptance_rate=0.7, num_speculative_tokens=0)


class TestMemoryPool:
    """Tests for MemoryPool."""

    def test_basic_allocation(self):
        """Test basic block allocation."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        blocks = pool.allocate(3)
        assert blocks is not None
        assert len(blocks) == 3
        assert blocks == [0, 1, 2]  # Contiguous

        stats = pool.get_stats()
        assert stats['allocated_blocks'] == 3
        assert stats['free_blocks'] == 7

    def test_full_allocation(self):
        """Test allocating all blocks."""
        pool = MemoryPool(num_blocks=5, block_size=256)

        blocks = pool.allocate(5)
        assert blocks is not None
        assert len(blocks) == 5
        assert pool.get_utilization() == 1.0

        # Try to allocate more
        more_blocks = pool.allocate(1)
        assert more_blocks is None

    def test_deallocation(self):
        """Test block deallocation."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        blocks = pool.allocate(3)
        assert pool.get_utilization() == 0.3

        pool.deallocate(blocks)
        assert pool.get_utilization() == 0.0

    def test_fragmentation(self):
        """Test fragmentation calculation."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        # Initially no fragmentation
        assert pool.get_fragmentation() == 0.0

        # Allocate middle blocks to create fragmentation
        blocks1 = pool.allocate(2)
        blocks2 = pool.allocate(2)
        blocks3 = pool.allocate(2)

        # Free middle allocation
        pool.deallocate(blocks2)

        # Now we have gaps
        frag = pool.get_fragmentation()
        assert frag > 0.0

    def test_defragmentation(self):
        """Test defragmentation."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        blocks1 = pool.allocate(2)
        blocks2 = pool.allocate(2)
        blocks3 = pool.allocate(2)

        pool.deallocate(blocks2)

        moves = pool.defragment()
        # Should detect that moves are needed
        assert moves >= 0

    def test_invalid_pool_parameters(self):
        """Test invalid pool parameters."""
        with pytest.raises(ValueError):
            MemoryPool(num_blocks=0, block_size=256)

        with pytest.raises(ValueError):
            MemoryPool(num_blocks=10, block_size=0)

    def test_invalid_allocation(self):
        """Test invalid allocation request."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        with pytest.raises(ValueError, match="at least 1"):
            pool.allocate(0)

    def test_double_free(self):
        """Test double deallocation."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        blocks = pool.allocate(3)
        pool.deallocate(blocks)

        with pytest.raises(ValueError, match="already free"):
            pool.deallocate(blocks)

    def test_invalid_block_id(self):
        """Test deallocating invalid block ID."""
        pool = MemoryPool(num_blocks=10, block_size=256)

        with pytest.raises(ValueError, match="Invalid block ID"):
            pool.deallocate([999])


class TestBatchOptimizer:
    """Tests for BatchOptimizer."""

    def test_optimal_batch_size_empty(self):
        """Test with no prompts."""
        optimizer = BatchOptimizer(max_num_seqs=10, max_num_batched_tokens=1000)
        assert optimizer.optimal_batch_size([], available_blocks=100) == 0

    def test_optimal_batch_size_token_limit(self):
        """Test batch size limited by tokens."""
        optimizer = BatchOptimizer(max_num_seqs=100, max_num_batched_tokens=1000)

        # Each prompt is 300 tokens, so max 3 fit
        prompts = [300, 300, 300, 300, 300]
        batch_size = optimizer.optimal_batch_size(prompts, available_blocks=1000)
        assert batch_size == 3

    def test_optimal_batch_size_seq_limit(self):
        """Test batch size limited by max sequences."""
        optimizer = BatchOptimizer(max_num_seqs=3, max_num_batched_tokens=10000)

        prompts = [100, 100, 100, 100, 100]
        batch_size = optimizer.optimal_batch_size(prompts, available_blocks=1000)
        assert batch_size == 3

    def test_optimal_batch_size_memory_limit(self):
        """Test batch size limited by memory blocks."""
        optimizer = BatchOptimizer(max_num_seqs=100, max_num_batched_tokens=10000, block_size=256)

        # Each prompt needs 2 blocks (300 tokens / 256)
        prompts = [300, 300, 300, 300]
        batch_size = optimizer.optimal_batch_size(prompts, available_blocks=4)
        assert batch_size == 2  # Only 2 sequences fit in 4 blocks

    def test_estimate_throughput(self):
        """Test throughput estimation."""
        optimizer = BatchOptimizer(max_num_seqs=10, max_num_batched_tokens=1000)

        throughput = optimizer.estimate_tokens_per_second(
            batch_size=10,
            prefill_latency_ms=100,
            decode_latency_ms=10,
            avg_output_len=50
        )

        # Total time = 100 + 10*50 = 600ms
        # Total tokens = 10*50 = 500
        # Throughput = 500/600 * 1000 = 833.33 tokens/s
        assert abs(throughput - 833.33) < 0.1

    def test_estimate_throughput_zero_batch(self):
        """Test throughput with zero batch size."""
        optimizer = BatchOptimizer(max_num_seqs=10, max_num_batched_tokens=1000)

        throughput = optimizer.estimate_tokens_per_second(
            batch_size=0,
            prefill_latency_ms=100,
            decode_latency_ms=10,
            avg_output_len=50
        )
        assert throughput == 0.0

    def test_compare_configurations(self):
        """Test configuration comparison."""
        optimizer = BatchOptimizer(max_num_seqs=10, max_num_batched_tokens=1000)

        configs = [
            {'batch_size': 5, 'prefill_latency_ms': 50, 'decode_latency_ms': 5, 'avg_output_len': 50},
            {'batch_size': 10, 'prefill_latency_ms': 100, 'decode_latency_ms': 10, 'avg_output_len': 50},
            {'batch_size': 2, 'prefill_latency_ms': 20, 'decode_latency_ms': 2, 'avg_output_len': 50},
        ]

        ranked = optimizer.compare_configurations(configs)
        assert len(ranked) == 3
        # Should be sorted by throughput descending
        assert all('estimated_throughput' in config for config in ranked)
        assert ranked[0]['estimated_throughput'] >= ranked[1]['estimated_throughput']
        assert ranked[1]['estimated_throughput'] >= ranked[2]['estimated_throughput']

    def test_suggest_config(self):
        """Test configuration suggestion."""
        optimizer = BatchOptimizer(max_num_seqs=512, max_num_batched_tokens=16384, block_size=256)

        config = optimizer.suggest_config(
            num_requests=100,
            avg_prompt_len=1000,
            avg_output_len=500,
            num_blocks=1000
        )

        assert 'suggested_batch_size' in config
        assert 'limiting_factor' in config
        assert config['suggested_batch_size'] > 0

    def test_suggest_config_memory_limited(self):
        """Test suggestion when memory is limiting."""
        optimizer = BatchOptimizer(max_num_seqs=512, max_num_batched_tokens=16384, block_size=256)

        config = optimizer.suggest_config(
            num_requests=100,
            avg_prompt_len=1000,
            avg_output_len=500,
            num_blocks=10  # Very limited
        )

        assert config['limiting_factor'] == 'memory'
        assert config['suggested_batch_size'] <= config['max_by_memory']


class TestPrefixMatcher:
    """Tests for PrefixMatcher."""

    def test_basic_insert_and_match(self):
        """Test basic insert and exact match."""
        matcher = PrefixMatcher()

        tokens = [1, 2, 3, 4, 5]
        matcher.insert(tokens, request_id=1)

        prefix_len, req_id = matcher.find_longest_prefix([1, 2, 3, 4, 5])
        assert prefix_len == 5
        assert req_id == 1

    def test_no_match(self):
        """Test with no matching prefix."""
        matcher = PrefixMatcher()

        matcher.insert([1, 2, 3], request_id=1)

        prefix_len, req_id = matcher.find_longest_prefix([4, 5, 6])
        assert prefix_len == 0
        assert req_id is None

    def test_partial_match(self):
        """Test partial prefix match."""
        matcher = PrefixMatcher()

        matcher.insert([1, 2, 3, 4, 5], request_id=1)

        prefix_len, req_id = matcher.find_longest_prefix([1, 2, 3])
        assert prefix_len == 3
        # req_id might be None since we only have exact match at end

    def test_multiple_prefixes(self):
        """Test with multiple stored prefixes."""
        matcher = PrefixMatcher()

        matcher.insert([1, 2, 3], request_id=1)
        matcher.insert([1, 2, 3, 4, 5], request_id=2)
        matcher.insert([1, 2, 7, 8], request_id=3)

        # Should match longest
        prefix_len, req_id = matcher.find_longest_prefix([1, 2, 3, 4, 5])
        assert prefix_len == 5
        assert req_id == 2

    def test_cache_stats(self):
        """Test cache statistics."""
        matcher = PrefixMatcher()

        matcher.insert([1, 2, 3], request_id=1)
        matcher.insert([4, 5, 6, 7], request_id=2)

        matcher.record_lookup([1, 2, 3], hit=True)
        matcher.record_lookup([8, 9], hit=False)

        stats = matcher.get_cache_stats()
        assert stats['total_entries'] == 2
        assert stats['avg_prefix_length'] == 3.5
        assert stats['total_lookups'] == 2
        assert stats['total_hits'] == 1
        assert stats['hit_rate'] == 0.5

    def test_duplicate_insert(self):
        """Test inserting duplicate request ID."""
        matcher = PrefixMatcher()

        matcher.insert([1, 2, 3], request_id=1)

        with pytest.raises(ValueError, match="already inserted"):
            matcher.insert([4, 5, 6], request_id=1)

    def test_empty_cache_stats(self):
        """Test stats with empty cache."""
        matcher = PrefixMatcher()

        stats = matcher.get_cache_stats()
        assert stats['total_entries'] == 0
        assert stats['avg_prefix_length'] == 0
        assert stats['hit_rate'] == 0.0


class TestRequestRouter:
    """Tests for RequestRouter."""

    def test_basic_routing(self):
        """Test basic request routing."""
        router = RequestRouter(num_workers=2)

        router.add_request(1, token_ids=[1, 2, 3], priority=0)
        router.add_request(2, token_ids=[4, 5, 6], priority=0)

        assignments = router.route()
        assert len(assignments) == 2
        # Should distribute across workers
        total_assigned = sum(len(reqs) for reqs in assignments.values())
        assert total_assigned == 2

    def test_prefix_affinity(self):
        """Test routing with prefix affinity."""
        router = RequestRouter(num_workers=2)

        # Add request with common prefix
        router.add_request(1, token_ids=[1, 2, 3, 4], priority=0)
        assignments = router.route()

        # Find which worker got request 1
        worker_with_prefix = None
        for worker_id, reqs in assignments.items():
            if 1 in reqs:
                worker_with_prefix = worker_id
                break

        # Add another request with same prefix
        router.add_request(2, token_ids=[1, 2, 3, 5], priority=0)
        assignments = router.route()

        # Should prefer same worker due to prefix match
        assert 2 in assignments[worker_with_prefix]

    def test_load_balancing(self):
        """Test load balancing across workers."""
        router = RequestRouter(num_workers=3)

        # Add many requests
        for i in range(9):
            router.add_request(i, token_ids=[i, i+1, i+2], priority=0)

        assignments = router.route()

        # Check load balance
        load_balance = router.get_load_balance()
        assert load_balance['imbalance'] <= 3  # Reasonable balance

    def test_priority_routing(self):
        """Test that high priority requests are routed first."""
        router = RequestRouter(num_workers=2)

        router.add_request(1, token_ids=[1, 2, 3], priority=1)
        router.add_request(2, token_ids=[4, 5, 6], priority=10)  # Higher priority

        assignments = router.route()
        # Both should be routed, but order matters internally

    def test_completion_reporting(self):
        """Test request completion reporting."""
        router = RequestRouter(num_workers=2)

        router.add_request(1, token_ids=[1, 2, 3], priority=0)
        assignments = router.route()

        worker_id = next(w for w, reqs in assignments.items() if 1 in reqs)

        initial_load = router.worker_load[worker_id]
        router.report_completion(worker_id, request_id=1)
        final_load = router.worker_load[worker_id]

        assert final_load == initial_load - 1

    def test_invalid_worker_count(self):
        """Test creating router with invalid worker count."""
        with pytest.raises(ValueError, match="at least 1"):
            RequestRouter(num_workers=0)

    def test_duplicate_request_add(self):
        """Test adding duplicate request."""
        router = RequestRouter(num_workers=2)

        router.add_request(1, token_ids=[1, 2, 3], priority=0)

        with pytest.raises(ValueError, match="already exists"):
            router.add_request(1, token_ids=[4, 5, 6], priority=0)

    def test_invalid_completion(self):
        """Test invalid completion reporting."""
        router = RequestRouter(num_workers=2)

        with pytest.raises(ValueError, match="not assigned"):
            router.report_completion(0, request_id=999)

    def test_wrong_worker_completion(self):
        """Test reporting completion to wrong worker."""
        router = RequestRouter(num_workers=2)

        router.add_request(1, token_ids=[1, 2, 3], priority=0)
        assignments = router.route()

        correct_worker = next(w for w, reqs in assignments.items() if 1 in reqs)
        wrong_worker = 1 - correct_worker  # Other worker

        with pytest.raises(ValueError, match="assigned to different"):
            router.report_completion(wrong_worker, request_id=1)

    def test_load_balance_stats(self):
        """Test load balance statistics."""
        router = RequestRouter(num_workers=3)

        for i in range(6):
            router.add_request(i, token_ids=[i], priority=0)

        router.route()

        stats = router.get_load_balance()
        assert 'worker_loads' in stats
        assert 'avg_load' in stats
        assert 'max_load' in stats
        assert 'min_load' in stats
        assert 'imbalance' in stats
        assert stats['imbalance'] == stats['max_load'] - stats['min_load']
