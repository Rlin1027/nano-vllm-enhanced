"""
Optimization module for nano-vllm-enhanced.

Provides scheduling, memory management, and batch optimization utilities
for efficient LLM inference. All components are pure Python simulations.
"""

import heapq
import random
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class PriorityScheduler:
    """Priority-based scheduling simulation for LLM inference requests."""

    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int, policy: str = 'sjf'):
        """
        Initialize scheduler.

        Args:
            max_num_seqs: Maximum number of sequences to run concurrently
            max_num_batched_tokens: Maximum tokens in a batch
            policy: Scheduling policy - 'sjf', 'ljf', 'priority', 'fcfs'
        """
        if policy not in ['sjf', 'ljf', 'priority', 'fcfs']:
            raise ValueError(f"Invalid policy: {policy}")

        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.policy = policy

        self.pending = []  # Heap of pending requests
        self.active = {}  # request_id -> request_info
        self.completed = set()  # Completed request IDs
        self.next_order = 0  # For FCFS ordering

        self.total_scheduled = 0
        self.total_completed = 0
        self.total_tokens_scheduled = 0

    def add_request(self, request_id: int, prompt_length: int, max_tokens: int, priority: int = 0):
        """Add a request to the scheduler."""
        # Check if request already exists in pending, active, or completed
        pending_ids = {req[2]['request_id'] for req in self.pending}
        if request_id in pending_ids or request_id in self.active or request_id in self.completed:
            raise ValueError(f"Request {request_id} already exists")

        request = {
            'request_id': request_id,
            'prompt_length': prompt_length,
            'max_tokens': max_tokens,
            'priority': priority,
            'order': self.next_order,
            'total_tokens': prompt_length + max_tokens
        }
        self.next_order += 1

        # Push to heap with appropriate priority key
        if self.policy == 'sjf':
            priority_key = request['total_tokens']
        elif self.policy == 'ljf':
            priority_key = -request['total_tokens']
        elif self.policy == 'priority':
            priority_key = -priority  # Higher priority first
        else:  # fcfs
            priority_key = request['order']

        heapq.heappush(self.pending, (priority_key, request['order'], request))

    def schedule(self) -> List[Dict]:
        """
        Schedule requests for the next step.

        Returns:
            List of scheduled request dicts
        """
        scheduled = []
        total_tokens = 0

        # Move from pending to active if constraints allow
        temp_pending = []
        while self.pending and len(self.active) < self.max_num_seqs:
            _, _, request = heapq.heappop(self.pending)

            # Check token budget
            if total_tokens + request['prompt_length'] <= self.max_num_batched_tokens:
                request_id = request['request_id']
                self.active[request_id] = request
                scheduled.append(request)
                total_tokens += request['prompt_length']
                self.total_scheduled += 1
                self.total_tokens_scheduled += request['prompt_length']
            else:
                temp_pending.append(request)

        # Put back requests that didn't fit
        for request in temp_pending:
            if self.policy == 'sjf':
                priority_key = request['total_tokens']
            elif self.policy == 'ljf':
                priority_key = -request['total_tokens']
            elif self.policy == 'priority':
                priority_key = -request['priority']
            else:  # fcfs
                priority_key = request['order']
            heapq.heappush(self.pending, (priority_key, request['order'], request))

        return scheduled

    def complete(self, request_id: int):
        """Mark request as complete."""
        if request_id not in self.active:
            raise ValueError(f"Request {request_id} not active")

        del self.active[request_id]
        self.completed.add(request_id)
        self.total_completed += 1

    def get_pending_count(self) -> int:
        """Number of pending requests."""
        return len(self.pending)

    def get_active_count(self) -> int:
        """Number of active requests."""
        return len(self.active)

    def get_schedule_stats(self) -> Dict:
        """Scheduling statistics."""
        return {
            'pending': self.get_pending_count(),
            'active': self.get_active_count(),
            'completed': len(self.completed),
            'total_scheduled': self.total_scheduled,
            'total_completed': self.total_completed,
            'total_tokens_scheduled': self.total_tokens_scheduled,
            'policy': self.policy
        }


class SpeculativeDecodingSimulator:
    """Simulate speculative decoding without actual model inference."""

    def __init__(self, draft_acceptance_rate: float = 0.7, num_speculative_tokens: int = 5):
        """
        Initialize simulator.

        Args:
            draft_acceptance_rate: Probability of accepting a draft token
            num_speculative_tokens: Number of tokens to speculate
        """
        if not 0 <= draft_acceptance_rate <= 1:
            raise ValueError("Acceptance rate must be in [0, 1]")
        if num_speculative_tokens < 1:
            raise ValueError("Must speculate at least 1 token")

        self.draft_acceptance_rate = draft_acceptance_rate
        self.num_speculative_tokens = num_speculative_tokens

    def simulate_step(self, num_sequences: int, seed: Optional[int] = None) -> Dict:
        """
        Simulate one speculative decoding step.

        Args:
            num_sequences: Number of sequences in batch
            seed: Random seed for reproducibility

        Returns:
            Stats dict with accepted_tokens, rejected_tokens, bonus_tokens, speedup_ratio
        """
        if seed is not None:
            random.seed(seed)

        accepted_tokens = 0
        rejected_tokens = 0

        for _ in range(num_sequences):
            # Simulate acceptance for each speculative token
            for i in range(self.num_speculative_tokens):
                if random.random() < self.draft_acceptance_rate:
                    accepted_tokens += 1
                else:
                    rejected_tokens += 1
                    break  # Stop at first rejection
            else:
                # All tokens accepted, no rejection
                pass

        # Bonus tokens = accepted tokens beyond the 1 guaranteed token
        bonus_tokens = max(0, accepted_tokens - num_sequences)

        # Speedup = total tokens / number of verification steps
        # With rejection, we still verify but get fewer tokens
        total_tokens = num_sequences + bonus_tokens
        speedup_ratio = total_tokens / num_sequences if num_sequences > 0 else 1.0

        return {
            'accepted_tokens': accepted_tokens,
            'rejected_tokens': rejected_tokens,
            'bonus_tokens': bonus_tokens,
            'speedup_ratio': speedup_ratio
        }

    def simulate_generation(self, num_sequences: int, num_steps: int, seed: int = 42) -> Dict:
        """
        Simulate full generation with multiple steps.

        Args:
            num_sequences: Number of sequences
            num_steps: Number of decoding steps
            seed: Random seed

        Returns:
            Aggregate statistics
        """
        random.seed(seed)

        total_accepted = 0
        total_rejected = 0
        total_bonus = 0
        speedups = []

        for step in range(num_steps):
            stats = self.simulate_step(num_sequences, seed=seed + step)
            total_accepted += stats['accepted_tokens']
            total_rejected += stats['rejected_tokens']
            total_bonus += stats['bonus_tokens']
            speedups.append(stats['speedup_ratio'])

        avg_speedup = sum(speedups) / len(speedups) if speedups else 1.0

        return {
            'total_accepted_tokens': total_accepted,
            'total_rejected_tokens': total_rejected,
            'total_bonus_tokens': total_bonus,
            'average_speedup': avg_speedup,
            'num_steps': num_steps,
            'num_sequences': num_sequences
        }

    @staticmethod
    def optimal_speculation_length(acceptance_rate: float) -> int:
        """
        Calculate optimal number of speculative tokens.

        Uses expected value calculation: optimal k where
        E[tokens] = k * (acceptance_rate^k) is maximized.

        Args:
            acceptance_rate: Draft token acceptance rate

        Returns:
            Optimal speculation length
        """
        if acceptance_rate <= 0:
            return 1
        if acceptance_rate >= 1:
            return 10  # Arbitrary high value

        # Find maximum of k * (p^k) for k in [1, 20]
        best_k = 1
        best_value = acceptance_rate

        for k in range(2, 21):
            value = k * (acceptance_rate ** k)
            if value > best_value:
                best_value = value
                best_k = k
            else:
                # Concave function, stop after first decrease
                break

        return best_k


class MemoryPool:
    """Efficient block memory pool simulation."""

    def __init__(self, num_blocks: int, block_size: int):
        """
        Initialize memory pool.

        Args:
            num_blocks: Total number of blocks
            block_size: Size of each block in tokens
        """
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = set(range(num_blocks))
        self.allocated_blocks = {}  # allocation_id -> list of block IDs
        self.next_allocation_id = 0

    def allocate(self, num_blocks: int) -> Optional[List[int]]:
        """
        Allocate contiguous blocks.

        Args:
            num_blocks: Number of blocks to allocate

        Returns:
            List of allocated block IDs or None if allocation fails
        """
        if num_blocks < 1:
            raise ValueError("Must allocate at least 1 block")

        if len(self.free_blocks) < num_blocks:
            return None

        # Find contiguous range
        sorted_free = sorted(self.free_blocks)

        start = None
        count = 0
        for i, block_id in enumerate(sorted_free):
            if start is None:
                start = block_id
                count = 1
            elif block_id == sorted_free[i - 1] + 1:
                count += 1
            else:
                start = block_id
                count = 1

            if count == num_blocks:
                # Found contiguous range
                allocated = list(range(start, start + num_blocks))
                for block_id in allocated:
                    self.free_blocks.remove(block_id)

                allocation_id = self.next_allocation_id
                self.next_allocation_id += 1
                self.allocated_blocks[allocation_id] = allocated

                return allocated

        return None

    def deallocate(self, block_ids: List[int]):
        """Return blocks to pool."""
        if not block_ids:
            return

        for block_id in block_ids:
            if block_id in self.free_blocks:
                raise ValueError(f"Block {block_id} is already free")
            if block_id < 0 or block_id >= self.num_blocks:
                raise ValueError(f"Invalid block ID: {block_id}")
            self.free_blocks.add(block_id)

        # Remove from allocated tracking
        for alloc_id, blocks in list(self.allocated_blocks.items()):
            if set(blocks) & set(block_ids):
                del self.allocated_blocks[alloc_id]

    def defragment(self) -> int:
        """
        Defragment pool by consolidating free blocks.

        Returns:
            Number of block moves performed
        """
        # In a real system, this would move data
        # Here we simulate by counting how many moves would be needed
        sorted_free = sorted(self.free_blocks)
        sorted_allocated = sorted([b for blocks in self.allocated_blocks.values() for b in blocks])

        if not sorted_allocated:
            return 0

        # Count gaps in allocated blocks that could be filled by moving
        moves = 0
        allocated_set = set(sorted_allocated)

        for i in range(min(sorted_allocated), max(sorted_allocated) + 1):
            if i not in allocated_set and i not in self.free_blocks:
                continue
            if i in self.free_blocks and i < max(sorted_allocated):
                # Free block in middle of allocated range
                moves += 1

        return moves

    def get_utilization(self) -> float:
        """Current utilization ratio."""
        allocated = self.num_blocks - len(self.free_blocks)
        return allocated / self.num_blocks if self.num_blocks > 0 else 0.0

    def get_fragmentation(self) -> float:
        """
        Fragmentation ratio.

        Returns:
            1 - (largest_contiguous / total_free)
        """
        if not self.free_blocks:
            return 0.0

        sorted_free = sorted(self.free_blocks)

        max_contiguous = 1
        current_contiguous = 1

        for i in range(1, len(sorted_free)):
            if sorted_free[i] == sorted_free[i - 1] + 1:
                current_contiguous += 1
                max_contiguous = max(max_contiguous, current_contiguous)
            else:
                current_contiguous = 1

        return 1.0 - (max_contiguous / len(self.free_blocks))

    def get_stats(self) -> Dict:
        """Pool statistics."""
        return {
            'total_blocks': self.num_blocks,
            'free_blocks': len(self.free_blocks),
            'allocated_blocks': self.num_blocks - len(self.free_blocks),
            'utilization': self.get_utilization(),
            'fragmentation': self.get_fragmentation(),
            'num_allocations': len(self.allocated_blocks)
        }


class BatchOptimizer:
    """Compute optimal batch configurations for LLM inference."""

    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int, block_size: int = 256):
        """
        Initialize optimizer.

        Args:
            max_num_seqs: Maximum sequences per batch
            max_num_batched_tokens: Maximum tokens per batch
            block_size: KV cache block size
        """
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.block_size = block_size

    def optimal_batch_size(self, prompt_lengths: List[int], available_blocks: int) -> int:
        """
        Calculate maximum sequences that fit in memory/compute budget.

        Args:
            prompt_lengths: List of prompt lengths (sorted ideally)
            available_blocks: Available KV cache blocks

        Returns:
            Maximum batch size
        """
        if not prompt_lengths:
            return 0

        batch_size = 0
        total_tokens = 0
        blocks_needed = 0

        for prompt_len in prompt_lengths:
            # Check token budget
            if total_tokens + prompt_len > self.max_num_batched_tokens:
                break

            # Check sequence budget
            if batch_size >= self.max_num_seqs:
                break

            # Check memory budget (blocks needed for KV cache)
            seq_blocks = (prompt_len + self.block_size - 1) // self.block_size
            if blocks_needed + seq_blocks > available_blocks:
                break

            batch_size += 1
            total_tokens += prompt_len
            blocks_needed += seq_blocks

        return batch_size

    def estimate_tokens_per_second(
        self,
        batch_size: int,
        prefill_latency_ms: float,
        decode_latency_ms: float,
        avg_output_len: int
    ) -> float:
        """
        Estimate overall throughput.

        Args:
            batch_size: Number of sequences in batch
            prefill_latency_ms: Prefill latency per batch
            decode_latency_ms: Decode latency per token per batch
            avg_output_len: Average output length

        Returns:
            Estimated tokens per second
        """
        if batch_size == 0:
            return 0.0

        # Total time = prefill + decode * output_len
        total_time_ms = prefill_latency_ms + decode_latency_ms * avg_output_len

        # Total tokens = batch_size * avg_output_len
        total_tokens = batch_size * avg_output_len

        # Tokens per second
        if total_time_ms > 0:
            return (total_tokens / total_time_ms) * 1000
        return 0.0

    def compare_configurations(self, configs: List[Dict]) -> List[Dict]:
        """
        Compare multiple batch configurations and rank by throughput.

        Args:
            configs: List of config dicts with batch_size, prefill_latency_ms,
                    decode_latency_ms, avg_output_len

        Returns:
            Sorted list of configs with estimated throughput added
        """
        ranked = []

        for config in configs:
            throughput = self.estimate_tokens_per_second(
                config['batch_size'],
                config['prefill_latency_ms'],
                config['decode_latency_ms'],
                config['avg_output_len']
            )
            config_copy = config.copy()
            config_copy['estimated_throughput'] = throughput
            ranked.append(config_copy)

        # Sort by throughput descending
        ranked.sort(key=lambda x: x['estimated_throughput'], reverse=True)

        return ranked

    def suggest_config(
        self,
        num_requests: int,
        avg_prompt_len: int,
        avg_output_len: int,
        num_blocks: int
    ) -> Dict:
        """
        Suggest optimal configuration.

        Args:
            num_requests: Number of pending requests
            avg_prompt_len: Average prompt length
            avg_output_len: Average output length
            num_blocks: Available blocks

        Returns:
            Suggested config dict
        """
        # Calculate max batch size based on constraints
        max_by_tokens = self.max_num_batched_tokens // avg_prompt_len if avg_prompt_len > 0 else 0
        max_by_seqs = self.max_num_seqs
        blocks_per_seq = (avg_prompt_len + avg_output_len + self.block_size - 1) // self.block_size
        max_by_memory = num_blocks // blocks_per_seq if blocks_per_seq > 0 else 0

        suggested_batch_size = min(num_requests, max_by_tokens, max_by_seqs, max_by_memory)
        suggested_batch_size = max(1, suggested_batch_size)

        return {
            'suggested_batch_size': suggested_batch_size,
            'max_by_tokens': max_by_tokens,
            'max_by_seqs': max_by_seqs,
            'max_by_memory': max_by_memory,
            'limiting_factor': self._get_limiting_factor(
                suggested_batch_size, max_by_tokens, max_by_seqs, max_by_memory
            )
        }

    def _get_limiting_factor(self, actual: int, by_tokens: int, by_seqs: int, by_memory: int) -> str:
        """Determine which constraint is limiting."""
        if actual == by_tokens:
            return 'tokens'
        elif actual == by_seqs:
            return 'num_seqs'
        elif actual == by_memory:
            return 'memory'
        return 'requests'


class PrefixMatcher:
    """Efficient prefix matching for prompt caching using trie structure."""

    def __init__(self, block_size: int = 256):
        """
        Initialize prefix matcher.

        Args:
            block_size: Block size for alignment
        """
        self.block_size = block_size
        self.trie = {}  # Nested dict trie
        self.entries = {}  # request_id -> token_ids
        self.lookups = 0
        self.hits = 0

    def insert(self, token_ids: List[int], request_id: int):
        """Insert a prompt into the trie."""
        if request_id in self.entries:
            raise ValueError(f"Request {request_id} already inserted")

        self.entries[request_id] = token_ids

        # Insert into trie
        node = self.trie
        for token in token_ids:
            if token not in node:
                node[token] = {}
            node = node[token]

        # Mark end of sequence
        node['__request_id__'] = request_id

    def find_longest_prefix(self, token_ids: List[int]) -> Tuple[int, Optional[int]]:
        """
        Find longest matching prefix.

        Args:
            token_ids: Token sequence to match

        Returns:
            (prefix_length, matching_request_id or None)
        """
        node = self.trie
        prefix_length = 0
        matching_request_id = None

        for i, token in enumerate(token_ids):
            if token not in node:
                break
            node = node[token]
            prefix_length = i + 1

            # Update matching request if we find one
            if '__request_id__' in node:
                matching_request_id = node['__request_id__']

        return prefix_length, matching_request_id

    def get_cache_stats(self) -> Dict:
        """Cache statistics."""
        if not self.entries:
            avg_length = 0
        else:
            avg_length = sum(len(tokens) for tokens in self.entries.values()) / len(self.entries)

        hit_rate = self.hits / self.lookups if self.lookups > 0 else 0.0

        return {
            'total_entries': len(self.entries),
            'avg_prefix_length': avg_length,
            'hit_rate': hit_rate,
            'total_lookups': self.lookups,
            'total_hits': self.hits
        }

    def record_lookup(self, token_ids: List[int], hit: bool):
        """Record a cache lookup for statistics."""
        self.lookups += 1
        if hit:
            self.hits += 1


class RequestRouter:
    """Route requests to workers based on load and prefix affinity."""

    def __init__(self, num_workers: int):
        """
        Initialize router.

        Args:
            num_workers: Number of workers
        """
        if num_workers < 1:
            raise ValueError("Must have at least 1 worker")

        self.num_workers = num_workers
        self.worker_load = {i: 0 for i in range(num_workers)}  # worker_id -> active requests
        self.worker_prefixes = {i: PrefixMatcher() for i in range(num_workers)}
        self.pending_requests = {}  # request_id -> (token_ids, priority)
        self.request_assignments = {}  # request_id -> worker_id

    def add_request(self, request_id: int, token_ids: List[int], priority: int = 0):
        """Add request to routing queue."""
        if request_id in self.pending_requests or request_id in self.request_assignments:
            raise ValueError(f"Request {request_id} already exists")

        self.pending_requests[request_id] = (token_ids, priority)

    def route(self) -> Dict[int, List[int]]:
        """
        Route pending requests to workers.

        Returns:
            Dict mapping worker_id -> list of request_ids
        """
        assignments = {i: [] for i in range(self.num_workers)}

        # Sort by priority descending
        sorted_requests = sorted(
            self.pending_requests.items(),
            key=lambda x: x[1][1],  # priority
            reverse=True
        )

        for request_id, (token_ids, priority) in sorted_requests:
            # Find best worker based on prefix match and load
            best_worker = None
            best_score = -1

            for worker_id in range(self.num_workers):
                prefix_len, _ = self.worker_prefixes[worker_id].find_longest_prefix(token_ids)

                # Score = prefix_match_bonus - load_penalty
                # Normalize prefix length by token count
                prefix_score = prefix_len / len(token_ids) if token_ids else 0
                load_penalty = self.worker_load[worker_id] * 0.1
                score = prefix_score - load_penalty

                if score > best_score:
                    best_score = score
                    best_worker = worker_id

            # Assign to best worker
            assignments[best_worker].append(request_id)
            self.worker_load[best_worker] += 1
            self.worker_prefixes[best_worker].insert(token_ids, request_id)
            self.request_assignments[request_id] = best_worker

        # Clear pending
        self.pending_requests.clear()

        return assignments

    def report_completion(self, worker_id: int, request_id: int):
        """Report request completion."""
        if worker_id < 0 or worker_id >= self.num_workers:
            raise ValueError(f"Invalid worker_id: {worker_id}")

        if request_id not in self.request_assignments:
            raise ValueError(f"Request {request_id} not assigned")

        if self.request_assignments[request_id] != worker_id:
            raise ValueError(f"Request {request_id} assigned to different worker")

        self.worker_load[worker_id] = max(0, self.worker_load[worker_id] - 1)
        del self.request_assignments[request_id]

    def get_load_balance(self) -> Dict:
        """Per-worker load statistics."""
        loads = list(self.worker_load.values())
        avg_load = sum(loads) / len(loads) if loads else 0
        max_load = max(loads) if loads else 0
        min_load = min(loads) if loads else 0
        imbalance = max_load - min_load

        return {
            'worker_loads': self.worker_load.copy(),
            'avg_load': avg_load,
            'max_load': max_load,
            'min_load': min_load,
            'imbalance': imbalance
        }
