"""Advanced sampling strategies for LLM inference.

This module provides sophisticated sampling techniques beyond simple temperature scaling,
including top-k, top-p (nucleus), min-p, repetition penalties, stop sequence detection,
and temperature scheduling.
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Callable


class LogitsProcessor:
    """Base class for logits processors.

    Processors modify the raw logit scores before sampling to implement
    various decoding strategies.
    """

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Process logits and return modified scores.

        Args:
            token_ids: Previously generated token IDs
            scores: Raw logit scores for each token in vocabulary

        Returns:
            Modified logit scores
        """
        raise NotImplementedError


class TemperatureProcessor(LogitsProcessor):
    """Applies temperature scaling to logits.

    Lower temperature makes the distribution more peaked (more deterministic).
    Higher temperature makes it more uniform (more random).
    """

    def __init__(self, temperature: float):
        """Initialize temperature processor.

        Args:
            temperature: Scaling factor, must be > 0
        """
        if temperature <= 0:
            raise ValueError(f"Temperature must be > 0, got {temperature}")
        self.temperature = temperature

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply temperature scaling."""
        if self.temperature == 1.0:
            return scores
        return [s / self.temperature for s in scores]


class TopKProcessor(LogitsProcessor):
    """Keeps only the top-k highest probability tokens.

    Sets all other logits to -inf, effectively removing them from consideration.
    """

    def __init__(self, top_k: int):
        """Initialize top-k processor.

        Args:
            top_k: Number of top tokens to keep. If <= 0, no filtering.
        """
        self.top_k = top_k

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Keep only top-k logits."""
        if self.top_k <= 0 or self.top_k >= len(scores):
            return scores

        # Find the k-th largest score
        sorted_scores = sorted(scores, reverse=True)
        threshold = sorted_scores[self.top_k - 1]

        # Mask out scores below threshold
        result = []
        for s in scores:
            if s >= threshold:
                result.append(s)
            else:
                result.append(float('-inf'))

        return result


class TopPProcessor(LogitsProcessor):
    """Nucleus sampling: keeps smallest set of tokens with cumulative probability >= top_p.

    This is more dynamic than top-k as the number of kept tokens varies.
    """

    def __init__(self, top_p: float):
        """Initialize top-p processor.

        Args:
            top_p: Cumulative probability threshold, typically 0.9-0.95
        """
        if not 0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.top_p = top_p

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply nucleus sampling."""
        if self.top_p >= 1.0:
            return scores

        # Convert to probabilities
        probs = _softmax(scores)

        # Sort by probability descending, keeping track of original indices
        sorted_pairs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)

        # Accumulate probability mass
        cumulative = 0.0
        threshold_idx = len(sorted_pairs) - 1
        for i, (idx, prob) in enumerate(sorted_pairs):
            cumulative += prob
            if cumulative >= self.top_p:
                threshold_idx = i
                break

        # Keep only tokens in the top-p set
        kept_indices = {idx for idx, _ in sorted_pairs[:threshold_idx + 1]}

        result = []
        for i, s in enumerate(scores):
            if i in kept_indices:
                result.append(s)
            else:
                result.append(float('-inf'))

        return result


class MinPProcessor(LogitsProcessor):
    """Filters tokens with probability < min_p * max_probability.

    This is an alternative to top-p that scales with the confidence of the top token.
    """

    def __init__(self, min_p: float):
        """Initialize min-p processor.

        Args:
            min_p: Minimum probability ratio. If <= 0, no filtering.
        """
        self.min_p = min_p

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply min-p filtering."""
        if self.min_p <= 0:
            return scores

        # Convert to probabilities
        probs = _softmax(scores)

        # Find maximum probability
        max_prob = max(probs)
        threshold = self.min_p * max_prob

        # Filter tokens below threshold
        result = []
        for s, p in zip(scores, probs):
            if p >= threshold:
                result.append(s)
            else:
                result.append(float('-inf'))

        return result


class RepetitionPenaltyProcessor(LogitsProcessor):
    """Applies penalty to tokens that have already been generated.

    Reduces the likelihood of repetitive text generation.
    """

    def __init__(self, penalty: float = 1.0):
        """Initialize repetition penalty processor.

        Args:
            penalty: Penalty factor. 1.0 = no penalty, >1.0 = penalize repetition
        """
        self.penalty = penalty

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply repetition penalty."""
        if self.penalty == 1.0 or not token_ids:
            return scores

        # Track which tokens have appeared
        appeared = set(token_ids)

        result = []
        for i, s in enumerate(scores):
            if i in appeared:
                # If score is positive, divide by penalty (reduce)
                # If score is negative, multiply by penalty (make more negative)
                if s > 0:
                    result.append(s / self.penalty)
                else:
                    result.append(s * self.penalty)
            else:
                result.append(s)

        return result


class FrequencyPresencePenalty(LogitsProcessor):
    """Applies frequency and presence penalties to reduce repetition.

    Frequency penalty scales with how many times a token has appeared.
    Presence penalty is a fixed penalty for tokens that have appeared at all.
    """

    def __init__(self, frequency_penalty: float = 0.0, presence_penalty: float = 0.0):
        """Initialize frequency/presence penalty processor.

        Args:
            frequency_penalty: Penalty per occurrence
            presence_penalty: Fixed penalty if token has appeared
        """
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply frequency and presence penalties."""
        if not token_ids or (self.frequency_penalty == 0.0 and self.presence_penalty == 0.0):
            return scores

        # Count occurrences
        counts = {}
        for token_id in token_ids:
            counts[token_id] = counts.get(token_id, 0) + 1

        result = []
        for i, s in enumerate(scores):
            penalty = 0.0
            if i in counts:
                count = counts[i]
                penalty = self.frequency_penalty * count + self.presence_penalty
            result.append(s - penalty)

        return result


class StopSequenceDetector:
    """Detects and handles stop sequences in generated text.

    Stop sequences are token ID sequences that signal the end of generation.
    """

    def __init__(self, stop_sequences: List[List[int]]):
        """Initialize stop sequence detector.

        Args:
            stop_sequences: List of token ID sequences to detect
        """
        self.stop_sequences = stop_sequences or []

    def should_stop(self, generated_token_ids: List[int]) -> bool:
        """Check if any stop sequence appears at the end of generated tokens.

        Args:
            generated_token_ids: List of generated token IDs

        Returns:
            True if a stop sequence is detected at the end
        """
        if not self.stop_sequences or not generated_token_ids:
            return False

        for stop_seq in self.stop_sequences:
            if not stop_seq:
                continue

            seq_len = len(stop_seq)
            if len(generated_token_ids) >= seq_len:
                if generated_token_ids[-seq_len:] == stop_seq:
                    return True

        return False

    def trim_stop_sequence(self, generated_token_ids: List[int]) -> List[int]:
        """Remove trailing stop sequence if present.

        Args:
            generated_token_ids: List of generated token IDs

        Returns:
            Token IDs with stop sequence removed
        """
        if not self.stop_sequences or not generated_token_ids:
            return generated_token_ids

        for stop_seq in self.stop_sequences:
            if not stop_seq:
                continue

            seq_len = len(stop_seq)
            if len(generated_token_ids) >= seq_len:
                if generated_token_ids[-seq_len:] == stop_seq:
                    return generated_token_ids[:-seq_len]

        return generated_token_ids


class TemperatureScheduler:
    """Schedules temperature changes during generation.

    Useful for starting with higher temperature (exploration) and
    gradually reducing it (exploitation).
    """

    def __init__(
        self,
        initial_temp: float,
        final_temp: float,
        warmup_steps: int,
        strategy: str = 'linear'
    ):
        """Initialize temperature scheduler.

        Args:
            initial_temp: Starting temperature
            final_temp: Ending temperature
            warmup_steps: Number of steps for transition
            strategy: Scheduling strategy - 'linear', 'cosine', or 'exponential'
        """
        if initial_temp <= 0 or final_temp <= 0:
            raise ValueError("Temperatures must be > 0")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if strategy not in ('linear', 'cosine', 'exponential'):
            raise ValueError(f"Unknown strategy: {strategy}")

        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.warmup_steps = warmup_steps
        self.strategy = strategy
        self.current_step = 0

    def get_temperature(self, step: int) -> float:
        """Get temperature at given step.

        Args:
            step: Current generation step

        Returns:
            Temperature value
        """
        if self.warmup_steps == 0 or step >= self.warmup_steps:
            return self.final_temp

        # Calculate progress ratio
        progress = step / self.warmup_steps

        if self.strategy == 'linear':
            temp = self.initial_temp + (self.final_temp - self.initial_temp) * progress
        elif self.strategy == 'cosine':
            # Cosine annealing
            cosine_progress = (1 - math.cos(progress * math.pi)) / 2
            temp = self.initial_temp + (self.final_temp - self.initial_temp) * cosine_progress
        elif self.strategy == 'exponential':
            # Exponential decay
            ratio = self.final_temp / self.initial_temp
            temp = self.initial_temp * (ratio ** progress)
        else:
            temp = self.initial_temp

        return temp

    def reset(self):
        """Reset step counter."""
        self.current_step = 0


class SamplingPipeline:
    """Chains multiple logits processors and samples from the result.

    This is the main interface for applying complex sampling strategies.
    """

    def __init__(self, processors: List[LogitsProcessor]):
        """Initialize sampling pipeline.

        Args:
            processors: List of processors to apply in order
        """
        self.processors = processors or []

    def __call__(self, token_ids: List[int], scores: List[float]) -> List[float]:
        """Apply all processors in order.

        Args:
            token_ids: Previously generated token IDs
            scores: Raw logit scores

        Returns:
            Processed logit scores
        """
        result = scores
        for processor in self.processors:
            result = processor(token_ids, result)
        return result

    def sample(self, scores: List[float], random_seed: Optional[int] = None) -> int:
        """Convert processed scores to probabilities and sample a token.

        Args:
            scores: Processed logit scores
            random_seed: Optional random seed for reproducibility

        Returns:
            Sampled token ID
        """
        if random_seed is not None:
            random.seed(random_seed)

        # Convert to probabilities
        probs = _softmax(scores)

        # Sample using cumulative distribution
        rand_val = random.random()
        cumulative = 0.0
        for i, prob in enumerate(probs):
            cumulative += prob
            if rand_val < cumulative:
                return i

        # Fallback to last token (shouldn't happen with proper normalization)
        return len(probs) - 1


@dataclass
class EnhancedSamplingParams:
    """Enhanced sampling parameters with multiple strategies.

    This extends the original SamplingParams concept with advanced techniques.
    """

    temperature: float = 1.0
    max_tokens: int = 128
    top_k: int = 0  # 0 = disabled
    top_p: float = 1.0  # 1.0 = disabled
    min_p: float = 0.0  # 0.0 = disabled
    repetition_penalty: float = 1.0  # 1.0 = no penalty
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop_sequences: List[List[int]] = field(default_factory=list)
    ignore_eos: bool = False

    def build_pipeline(self) -> SamplingPipeline:
        """Create a sampling pipeline from these parameters.

        Returns:
            Configured SamplingPipeline
        """
        processors: List[LogitsProcessor] = []

        # Add repetition penalties first (they modify scores)
        if self.repetition_penalty != 1.0:
            processors.append(RepetitionPenaltyProcessor(self.repetition_penalty))

        if self.frequency_penalty != 0.0 or self.presence_penalty != 0.0:
            processors.append(
                FrequencyPresencePenalty(self.frequency_penalty, self.presence_penalty)
            )

        # Add temperature scaling
        if self.temperature != 1.0:
            processors.append(TemperatureProcessor(self.temperature))

        # Add filtering processors (order matters: top-k -> top-p -> min-p is common)
        if self.top_k > 0:
            processors.append(TopKProcessor(self.top_k))

        if self.top_p < 1.0:
            processors.append(TopPProcessor(self.top_p))

        if self.min_p > 0.0:
            processors.append(MinPProcessor(self.min_p))

        return SamplingPipeline(processors)


def _softmax(scores: List[float]) -> List[float]:
    """Compute softmax probabilities from logits.

    Uses numerically stable computation with max subtraction.

    Args:
        scores: Raw logit scores

    Returns:
        Probability distribution
    """
    if not scores:
        return []

    # Handle all -inf case
    if all(s == float('-inf') for s in scores):
        # Return uniform distribution
        n = len(scores)
        return [1.0 / n] * n

    # Numerically stable softmax
    max_score = max(s for s in scores if s != float('-inf'))
    exp_scores = [math.exp(s - max_score) if s != float('-inf') else 0.0 for s in scores]
    total = sum(exp_scores)

    if total == 0.0:
        # Fallback to uniform
        n = len(scores)
        return [1.0 / n] * n

    return [e / total for e in exp_scores]
