"""
Analytics and profiling tools for nano-vllm inference.

All classes use pure Python (no GPU/CUDA/torch dependencies) for maximum portability.
"""

import statistics
from collections import deque
from typing import Dict, List, Optional, Tuple


class InferenceProfiler:
    """Track inference metrics over time for prefill and decode phases."""

    def __init__(self):
        self._prefill_tokens = []
        self._prefill_latencies = []
        self._decode_tokens = []
        self._decode_latencies = []

    def record_prefill(self, num_tokens: int, latency_ms: float) -> None:
        """Record a prefill step with token count and latency."""
        if num_tokens <= 0 or latency_ms <= 0:
            raise ValueError("num_tokens and latency_ms must be positive")
        self._prefill_tokens.append(num_tokens)
        self._prefill_latencies.append(latency_ms)

    def record_decode(self, num_tokens: int, latency_ms: float) -> None:
        """Record a decode step with token count and latency."""
        if num_tokens <= 0 or latency_ms <= 0:
            raise ValueError("num_tokens and latency_ms must be positive")
        self._decode_tokens.append(num_tokens)
        self._decode_latencies.append(latency_ms)

    def get_prefill_throughput(self) -> float:
        """Average tokens/sec for prefill phase."""
        if not self._prefill_tokens:
            return 0.0
        total_tokens = sum(self._prefill_tokens)
        total_time_sec = sum(self._prefill_latencies) / 1000.0
        return total_tokens / total_time_sec if total_time_sec > 0 else 0.0

    def get_decode_throughput(self) -> float:
        """Average tokens/sec for decode phase."""
        if not self._decode_tokens:
            return 0.0
        total_tokens = sum(self._decode_tokens)
        total_time_sec = sum(self._decode_latencies) / 1000.0
        return total_tokens / total_time_sec if total_time_sec > 0 else 0.0

    def get_latency_percentiles(
        self,
        phase: str,
        percentiles: List[int] = None
    ) -> Dict[str, float]:
        """Get latency percentiles for 'prefill' or 'decode' phase."""
        if percentiles is None:
            percentiles = [50, 90, 95, 99]

        if phase == "prefill":
            latencies = self._prefill_latencies
        elif phase == "decode":
            latencies = self._decode_latencies
        else:
            raise ValueError(f"phase must be 'prefill' or 'decode', got '{phase}'")

        if not latencies:
            return {f"p{p}": 0.0 for p in percentiles}

        sorted_lat = sorted(latencies)
        result = {}
        for p in percentiles:
            if not 0 <= p <= 100:
                raise ValueError(f"percentile must be in [0, 100], got {p}")
            # Use quantiles for accurate percentile calculation
            idx = (p / 100.0) * (len(sorted_lat) - 1)
            lower = int(idx)
            upper = min(lower + 1, len(sorted_lat) - 1)
            frac = idx - lower
            result[f"p{p}"] = sorted_lat[lower] * (1 - frac) + sorted_lat[upper] * frac

        return result

    def get_summary(self) -> Dict:
        """Get all aggregated metrics."""
        summary = {
            "prefill_throughput_tokens_per_sec": self.get_prefill_throughput(),
            "decode_throughput_tokens_per_sec": self.get_decode_throughput(),
            "total_prefill_steps": len(self._prefill_tokens),
            "total_decode_steps": len(self._decode_tokens),
        }

        if self._prefill_latencies:
            summary["prefill_latency_percentiles"] = self.get_latency_percentiles("prefill")
            summary["prefill_avg_latency_ms"] = statistics.mean(self._prefill_latencies)

        if self._decode_latencies:
            summary["decode_latency_percentiles"] = self.get_latency_percentiles("decode")
            summary["decode_avg_latency_ms"] = statistics.mean(self._decode_latencies)

        return summary

    def reset(self) -> None:
        """Clear all recorded data."""
        self._prefill_tokens.clear()
        self._prefill_latencies.clear()
        self._decode_tokens.clear()
        self._decode_latencies.clear()


class SchedulerAnalyzer:
    """Analyze scheduling decisions and batch utilization."""

    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int):
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")

        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

        self._num_scheduled = []
        self._is_prefill = []
        self._num_waiting = []
        self._num_running = []
        self._preempted = []

    def record_schedule(
        self,
        num_waiting: int,
        num_running: int,
        num_scheduled: int,
        is_prefill: bool,
        preempted: int = 0
    ) -> None:
        """Record a scheduling event."""
        if num_waiting < 0 or num_running < 0 or num_scheduled < 0 or preempted < 0:
            raise ValueError("counts must be non-negative")

        self._num_waiting.append(num_waiting)
        self._num_running.append(num_running)
        self._num_scheduled.append(num_scheduled)
        self._is_prefill.append(is_prefill)
        self._preempted.append(preempted)

    def get_utilization(self) -> float:
        """Average batch utilization (num_scheduled / max_num_seqs)."""
        if not self._num_scheduled:
            return 0.0
        avg_scheduled = statistics.mean(self._num_scheduled)
        return avg_scheduled / self.max_num_seqs

    def get_preemption_rate(self) -> float:
        """Fraction of steps with preemptions."""
        if not self._preempted:
            return 0.0
        steps_with_preemption = sum(1 for p in self._preempted if p > 0)
        return steps_with_preemption / len(self._preempted)

    def get_prefill_ratio(self) -> float:
        """Fraction of steps that were prefill vs decode."""
        if not self._is_prefill:
            return 0.0
        prefill_count = sum(self._is_prefill)
        return prefill_count / len(self._is_prefill)

    def get_queue_depth_stats(self) -> Dict[str, float]:
        """Stats on waiting queue depth (min, max, mean, current)."""
        if not self._num_waiting:
            return {"min": 0, "max": 0, "mean": 0.0, "current": 0}

        return {
            "min": min(self._num_waiting),
            "max": max(self._num_waiting),
            "mean": statistics.mean(self._num_waiting),
            "current": self._num_waiting[-1],
        }

    def get_summary(self) -> Dict:
        """Get all scheduler metrics."""
        return {
            "utilization": self.get_utilization(),
            "preemption_rate": self.get_preemption_rate(),
            "prefill_ratio": self.get_prefill_ratio(),
            "queue_depth_stats": self.get_queue_depth_stats(),
            "total_steps": len(self._num_scheduled),
            "total_preemptions": sum(self._preempted),
        }


class KVCacheAnalyzer:
    """Track KV cache block utilization and prefix cache hits."""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size

        self._allocated = 0
        self._total_allocations = 0
        self._total_deallocations = 0
        self._cached_hits = 0
        self._allocation_events = 0

    def record_allocation(self, num_allocated: int, num_cached_hits: int = 0) -> None:
        """Record block allocation event with optional cache hits."""
        if num_allocated < 0 or num_cached_hits < 0:
            raise ValueError("counts must be non-negative")

        self._allocated += num_allocated
        self._total_allocations += num_allocated
        self._cached_hits += num_cached_hits
        self._allocation_events += 1

    def record_deallocation(self, num_deallocated: int) -> None:
        """Record block deallocation event."""
        if num_deallocated < 0:
            raise ValueError("num_deallocated must be non-negative")

        self._allocated = max(0, self._allocated - num_deallocated)
        self._total_deallocations += num_deallocated

    def get_utilization(self) -> float:
        """Current block utilization ratio."""
        return self._allocated / self.num_blocks

    def get_cache_hit_rate(self) -> float:
        """Overall prefix cache hit rate."""
        if self._total_allocations == 0:
            return 0.0
        return self._cached_hits / self._total_allocations

    def get_fragmentation(self) -> float:
        """Estimated fragmentation ratio.

        Approximates fragmentation as the ratio of (allocations - deallocations)
        to total allocations, normalized. Higher values indicate more fragmentation.
        """
        if self._total_allocations == 0:
            return 0.0

        # Simple heuristic: fragmentation increases with allocation/deallocation churn
        churn = self._total_allocations + self._total_deallocations
        if churn == 0:
            return 0.0

        # Fragmentation estimate: deallocation rate relative to total activity
        frag_score = self._total_deallocations / churn
        return min(frag_score, 1.0)

    def get_summary(self) -> Dict:
        """Get all cache metrics."""
        return {
            "utilization": self.get_utilization(),
            "cache_hit_rate": self.get_cache_hit_rate(),
            "fragmentation": self.get_fragmentation(),
            "allocated_blocks": self._allocated,
            "total_blocks": self.num_blocks,
            "total_allocations": self._total_allocations,
            "total_deallocations": self._total_deallocations,
            "cached_hits": self._cached_hits,
        }


class MemoryEstimator:
    """Estimate GPU memory for model configs (pure math, no GPU required)."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        vocab_size: int,
        dtype_bytes: int = 2
    ):
        if any(v <= 0 for v in [hidden_size, num_layers, num_heads, num_kv_heads, head_dim, vocab_size, dtype_bytes]):
            raise ValueError("all parameters must be positive")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.dtype_bytes = dtype_bytes

    def model_memory_bytes(self) -> int:
        """Estimate model parameter memory.

        Includes:
        - Embedding: vocab_size * hidden_size
        - Attention: per layer (Q, K, V projections + output projection)
        - FFN: per layer (2 * hidden_size * ffn_dim, assume ffn_dim = 4 * hidden_size)
        - LayerNorm: per layer (2 * hidden_size for attn and ffn)
        """
        # Embedding
        embedding = self.vocab_size * self.hidden_size

        # Per-layer attention weights
        # Q: hidden_size * (num_heads * head_dim)
        # K, V: hidden_size * (num_kv_heads * head_dim)
        # O: (num_heads * head_dim) * hidden_size
        attn_per_layer = (
            self.hidden_size * self.num_heads * self.head_dim +  # Q
            self.hidden_size * self.num_kv_heads * self.head_dim +  # K
            self.hidden_size * self.num_kv_heads * self.head_dim +  # V
            self.num_heads * self.head_dim * self.hidden_size  # O
        )

        # FFN: typically 2 linear layers with intermediate dimension 4 * hidden_size
        ffn_dim = 4 * self.hidden_size
        ffn_per_layer = (
            self.hidden_size * ffn_dim +  # up projection
            ffn_dim * self.hidden_size  # down projection
        )

        # LayerNorm: 2 per layer (post-attn, post-ffn)
        ln_per_layer = 2 * self.hidden_size

        total_params = (
            embedding +
            self.num_layers * (attn_per_layer + ffn_per_layer + ln_per_layer) +
            self.hidden_size  # final LayerNorm
        )

        return total_params * self.dtype_bytes

    def kv_cache_memory_bytes(self, num_blocks: int, block_size: int) -> int:
        """Estimate KV cache memory for given blocks.

        Each block stores K and V for all layers.
        K, V shape per layer: [num_kv_heads, block_size, head_dim]
        """
        if num_blocks < 0 or block_size <= 0:
            raise ValueError("num_blocks must be non-negative, block_size must be positive")

        kv_per_layer_per_block = (
            2 *  # K and V
            self.num_kv_heads *
            block_size *
            self.head_dim
        )

        total_kv = num_blocks * self.num_layers * kv_per_layer_per_block
        return total_kv * self.dtype_bytes

    def activation_memory_bytes(self, batch_size: int, seq_len: int) -> int:
        """Estimate activation memory for a forward pass.

        Rough estimate including attention scores and intermediate activations.
        """
        if batch_size <= 0 or seq_len <= 0:
            raise ValueError("batch_size and seq_len must be positive")

        # Attention scores: [batch, num_heads, seq_len, seq_len]
        attn_scores = batch_size * self.num_heads * seq_len * seq_len

        # Intermediate FFN activations: [batch, seq_len, ffn_dim]
        ffn_dim = 4 * self.hidden_size
        ffn_activations = batch_size * seq_len * ffn_dim

        # Hidden states between layers: [batch, seq_len, hidden_size]
        hidden_states = batch_size * seq_len * self.hidden_size

        total_activations = attn_scores + ffn_activations + hidden_states
        return total_activations * self.dtype_bytes

    def total_memory_bytes(
        self,
        num_blocks: int,
        block_size: int,
        batch_size: int,
        seq_len: int
    ) -> int:
        """Total estimated memory usage."""
        return (
            self.model_memory_bytes() +
            self.kv_cache_memory_bytes(num_blocks, block_size) +
            self.activation_memory_bytes(batch_size, seq_len)
        )

    def max_blocks_for_memory(
        self,
        total_gpu_bytes: int,
        utilization: float = 0.9
    ) -> int:
        """Calculate how many KV cache blocks fit in available GPU memory.

        Args:
            total_gpu_bytes: Total GPU memory in bytes
            utilization: Fraction of memory to use (default 0.9)

        Returns:
            Maximum number of blocks that fit
        """
        if total_gpu_bytes <= 0:
            raise ValueError("total_gpu_bytes must be positive")
        if not 0 < utilization <= 1:
            raise ValueError("utilization must be in (0, 1]")

        available_bytes = total_gpu_bytes * utilization

        # Reserve memory for model and minimal activations
        # Use small batch/seq for baseline activation estimate
        model_mem = self.model_memory_bytes()
        baseline_activation = self.activation_memory_bytes(batch_size=1, seq_len=256)
        reserved = model_mem + baseline_activation

        if reserved >= available_bytes:
            return 0

        kv_budget = available_bytes - reserved

        # Calculate bytes per block
        # Use block_size=256 (nano-vllm default)
        bytes_per_block = self.kv_cache_memory_bytes(num_blocks=1, block_size=256)

        if bytes_per_block == 0:
            return 0

        return int(kv_budget / bytes_per_block)


class BatchAnalyzer:
    """Analyze batching efficiency and sequence length distribution."""

    def __init__(self):
        self._batch_sizes = []
        self._prompt_lengths = []
        self._is_prefill = []
        self._padding_waste = []

    def record_batch(self, prompt_lengths: List[int], is_prefill: bool) -> None:
        """Record a batch with its sequence lengths."""
        if not prompt_lengths:
            raise ValueError("prompt_lengths must not be empty")
        if any(length <= 0 for length in prompt_lengths):
            raise ValueError("all prompt lengths must be positive")

        batch_size = len(prompt_lengths)
        self._batch_sizes.append(batch_size)
        self._prompt_lengths.extend(prompt_lengths)
        self._is_prefill.append(is_prefill)

        # Calculate padding waste for this batch
        if batch_size > 1:
            max_len = max(prompt_lengths)
            total_tokens = max_len * batch_size
            actual_tokens = sum(prompt_lengths)
            waste = (total_tokens - actual_tokens) / total_tokens
            self._padding_waste.append(waste)
        else:
            self._padding_waste.append(0.0)

    def get_padding_waste(self) -> float:
        """Average wasted computation due to padding."""
        if not self._padding_waste:
            return 0.0
        return statistics.mean(self._padding_waste)

    def get_length_distribution(self) -> Dict[str, float]:
        """Stats on sequence lengths (min, max, mean, std)."""
        if not self._prompt_lengths:
            return {"min": 0, "max": 0, "mean": 0.0, "std": 0.0}

        result = {
            "min": min(self._prompt_lengths),
            "max": max(self._prompt_lengths),
            "mean": statistics.mean(self._prompt_lengths),
        }

        if len(self._prompt_lengths) > 1:
            result["std"] = statistics.stdev(self._prompt_lengths)
        else:
            result["std"] = 0.0

        return result

    def get_batch_size_stats(self) -> Dict[str, float]:
        """Stats on batch sizes."""
        if not self._batch_sizes:
            return {"min": 0, "max": 0, "mean": 0.0, "std": 0.0}

        result = {
            "min": min(self._batch_sizes),
            "max": max(self._batch_sizes),
            "mean": statistics.mean(self._batch_sizes),
        }

        if len(self._batch_sizes) > 1:
            result["std"] = statistics.stdev(self._batch_sizes)
        else:
            result["std"] = 0.0

        return result

    def get_summary(self) -> Dict:
        """Get all batch metrics."""
        return {
            "padding_waste": self.get_padding_waste(),
            "length_distribution": self.get_length_distribution(),
            "batch_size_stats": self.get_batch_size_stats(),
            "total_batches": len(self._batch_sizes),
            "total_sequences": len(self._prompt_lengths),
            "prefill_batches": sum(self._is_prefill),
            "decode_batches": len(self._is_prefill) - sum(self._is_prefill),
        }
