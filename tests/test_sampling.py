"""Tests for advanced sampling strategies."""

import math
import pytest
from nanovllm_enhanced.sampling import (
    LogitsProcessor,
    TemperatureProcessor,
    TopKProcessor,
    TopPProcessor,
    MinPProcessor,
    RepetitionPenaltyProcessor,
    FrequencyPresencePenalty,
    StopSequenceDetector,
    TemperatureScheduler,
    SamplingPipeline,
    EnhancedSamplingParams,
    _softmax,
)


class TestTemperatureProcessor:
    """Test temperature scaling."""

    def test_temperature_one_no_change(self):
        """Temperature of 1.0 should not modify scores."""
        processor = TemperatureProcessor(1.0)
        scores = [1.0, 2.0, 3.0, 4.0]
        result = processor([], scores)
        assert result == scores

    def test_temperature_scaling(self):
        """Temperature should divide scores."""
        processor = TemperatureProcessor(2.0)
        scores = [2.0, 4.0, 6.0]
        result = processor([], scores)
        assert result == [1.0, 2.0, 3.0]

    def test_low_temperature(self):
        """Low temperature makes distribution more peaked."""
        processor = TemperatureProcessor(0.5)
        scores = [1.0, 2.0]
        result = processor([], scores)
        assert result == [2.0, 4.0]

    def test_invalid_temperature(self):
        """Zero or negative temperature should raise error."""
        with pytest.raises(ValueError):
            TemperatureProcessor(0.0)
        with pytest.raises(ValueError):
            TemperatureProcessor(-1.0)


class TestTopKProcessor:
    """Test top-k filtering."""

    def test_top_k_one_greedy(self):
        """Top-k with k=1 keeps only highest score."""
        processor = TopKProcessor(1)
        scores = [1.0, 3.0, 2.0, 0.5]
        result = processor([], scores)
        assert result[1] == 3.0  # Highest kept
        assert result[0] == float('-inf')
        assert result[2] == float('-inf')
        assert result[3] == float('-inf')

    def test_top_k_filtering(self):
        """Top-k=2 keeps two highest scores."""
        processor = TopKProcessor(2)
        scores = [1.0, 5.0, 3.0, 2.0]
        result = processor([], scores)
        assert result[1] == 5.0
        assert result[2] == 3.0
        assert result[0] == float('-inf')
        assert result[3] == float('-inf')

    def test_top_k_zero_no_filtering(self):
        """Top-k=0 should not filter."""
        processor = TopKProcessor(0)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores

    def test_top_k_exceeds_vocab(self):
        """Top-k >= vocab_size should not filter."""
        processor = TopKProcessor(10)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores

    def test_top_k_with_ties(self):
        """Top-k with tied scores keeps all ties."""
        processor = TopKProcessor(2)
        scores = [1.0, 3.0, 3.0, 2.0]
        result = processor([], scores)
        # Both 3.0 values should be kept
        assert result[1] == 3.0
        assert result[2] == 3.0


class TestTopPProcessor:
    """Test nucleus (top-p) sampling."""

    def test_top_p_one_no_filtering(self):
        """Top-p=1.0 should not filter."""
        processor = TopPProcessor(1.0)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores

    def test_top_p_filtering(self):
        """Top-p should keep tokens with cumulative mass >= p."""
        processor = TopPProcessor(0.9)
        # Create scores that give clear probability distribution
        scores = [10.0, 5.0, 1.0, 0.5, 0.1]
        result = processor([], scores)
        # Highest scores should be kept
        assert result[0] == 10.0
        # Lower scores should be filtered
        assert result[-1] == float('-inf')

    def test_top_p_invalid(self):
        """Top-p must be in (0, 1]."""
        with pytest.raises(ValueError):
            TopPProcessor(0.0)
        with pytest.raises(ValueError):
            TopPProcessor(1.5)


class TestMinPProcessor:
    """Test min-p filtering."""

    def test_min_p_zero_no_filtering(self):
        """Min-p=0.0 should not filter."""
        processor = MinPProcessor(0.0)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores

    def test_min_p_filtering(self):
        """Min-p should filter based on max probability ratio."""
        processor = MinPProcessor(0.1)
        scores = [10.0, 5.0, 1.0]
        result = processor([], scores)
        # Calculate expected probabilities
        probs = _softmax(scores)
        max_prob = max(probs)
        threshold = 0.1 * max_prob
        # Check that filtering occurred
        assert any(r == float('-inf') for r in result)

    def test_min_p_negative(self):
        """Negative min-p should not filter."""
        processor = MinPProcessor(-0.1)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores


class TestRepetitionPenaltyProcessor:
    """Test repetition penalty."""

    def test_no_penalty_when_one(self):
        """Penalty of 1.0 should not modify scores."""
        processor = RepetitionPenaltyProcessor(1.0)
        scores = [1.0, 2.0, 3.0]
        result = processor([0, 1], scores)
        assert result == scores

    def test_penalty_on_empty_history(self):
        """Empty history should not apply penalty."""
        processor = RepetitionPenaltyProcessor(2.0)
        scores = [1.0, 2.0, 3.0]
        result = processor([], scores)
        assert result == scores

    def test_positive_score_penalty(self):
        """Positive scores should be divided by penalty."""
        processor = RepetitionPenaltyProcessor(2.0)
        scores = [4.0, 2.0, 6.0]
        token_ids = [0, 2]  # Tokens 0 and 2 appeared
        result = processor(token_ids, scores)
        assert result[0] == 2.0  # 4.0 / 2.0
        assert result[1] == 2.0  # Unchanged
        assert result[2] == 3.0  # 6.0 / 2.0

    def test_negative_score_penalty(self):
        """Negative scores should be multiplied by penalty."""
        processor = RepetitionPenaltyProcessor(2.0)
        scores = [-2.0, 1.0, -4.0]
        token_ids = [0, 2]
        result = processor(token_ids, scores)
        assert result[0] == -4.0  # -2.0 * 2.0
        assert result[1] == 1.0  # Unchanged
        assert result[2] == -8.0  # -4.0 * 2.0


class TestFrequencyPresencePenalty:
    """Test frequency and presence penalties."""

    def test_no_penalty_when_zero(self):
        """Zero penalties should not modify scores."""
        processor = FrequencyPresencePenalty(0.0, 0.0)
        scores = [1.0, 2.0, 3.0]
        result = processor([0, 1], scores)
        assert result == scores

    def test_presence_penalty(self):
        """Presence penalty is fixed for appeared tokens."""
        processor = FrequencyPresencePenalty(frequency_penalty=0.0, presence_penalty=1.0)
        scores = [5.0, 3.0, 4.0]
        token_ids = [0, 2]  # Tokens 0 and 2 appeared
        result = processor(token_ids, scores)
        assert result[0] == 4.0  # 5.0 - 1.0
        assert result[1] == 3.0  # Unchanged
        assert result[2] == 3.0  # 4.0 - 1.0

    def test_frequency_penalty(self):
        """Frequency penalty scales with count."""
        processor = FrequencyPresencePenalty(frequency_penalty=0.5, presence_penalty=0.0)
        scores = [5.0, 3.0, 4.0]
        token_ids = [0, 0, 2]  # Token 0 appeared twice, token 2 once
        result = processor(token_ids, scores)
        assert result[0] == 4.0  # 5.0 - (0.5 * 2)
        assert result[1] == 3.0  # Unchanged
        assert result[2] == 3.5  # 4.0 - (0.5 * 1)

    def test_combined_penalties(self):
        """Frequency and presence penalties combine."""
        processor = FrequencyPresencePenalty(frequency_penalty=0.5, presence_penalty=1.0)
        scores = [5.0, 3.0]
        token_ids = [0, 0]  # Token 0 appeared twice
        result = processor(token_ids, scores)
        assert result[0] == 3.0  # 5.0 - (0.5 * 2 + 1.0)
        assert result[1] == 3.0  # Unchanged


class TestStopSequenceDetector:
    """Test stop sequence detection."""

    def test_should_stop_at_end(self):
        """Detect stop sequence at end of generation."""
        detector = StopSequenceDetector([[1, 2, 3]])
        assert detector.should_stop([0, 0, 1, 2, 3]) is True

    def test_should_not_stop_in_middle(self):
        """Stop sequence in middle should not trigger."""
        detector = StopSequenceDetector([[1, 2, 3]])
        assert detector.should_stop([1, 2, 3, 4, 5]) is False

    def test_should_stop_empty_sequences(self):
        """Empty sequences should not match."""
        detector = StopSequenceDetector([[]])
        assert detector.should_stop([1, 2, 3]) is False

    def test_should_stop_multiple_sequences(self):
        """Multiple stop sequences should all be checked."""
        detector = StopSequenceDetector([[1, 2], [3, 4]])
        assert detector.should_stop([0, 3, 4]) is True
        assert detector.should_stop([0, 1, 2]) is True
        assert detector.should_stop([0, 5, 6]) is False

    def test_trim_stop_sequence(self):
        """Trim should remove trailing stop sequence."""
        detector = StopSequenceDetector([[1, 2, 3]])
        result = detector.trim_stop_sequence([0, 0, 1, 2, 3])
        assert result == [0, 0]

    def test_trim_no_stop_sequence(self):
        """Trim should return unchanged if no stop sequence."""
        detector = StopSequenceDetector([[1, 2, 3]])
        result = detector.trim_stop_sequence([0, 0, 4, 5])
        assert result == [0, 0, 4, 5]

    def test_empty_input(self):
        """Empty input should not crash."""
        detector = StopSequenceDetector([[1, 2]])
        assert detector.should_stop([]) is False
        assert detector.trim_stop_sequence([]) == []


class TestTemperatureScheduler:
    """Test temperature scheduling."""

    def test_linear_strategy(self):
        """Linear scheduling interpolates linearly."""
        scheduler = TemperatureScheduler(2.0, 1.0, 10, 'linear')
        assert scheduler.get_temperature(0) == 2.0
        assert scheduler.get_temperature(5) == 1.5
        assert scheduler.get_temperature(10) == 1.0
        assert scheduler.get_temperature(15) == 1.0  # Clamped

    def test_cosine_strategy(self):
        """Cosine scheduling follows cosine curve."""
        scheduler = TemperatureScheduler(2.0, 1.0, 10, 'cosine')
        temp_start = scheduler.get_temperature(0)
        temp_mid = scheduler.get_temperature(5)
        temp_end = scheduler.get_temperature(10)
        assert temp_start == 2.0
        assert 1.0 < temp_mid < 2.0
        assert temp_end == 1.0

    def test_exponential_strategy(self):
        """Exponential scheduling follows exponential decay."""
        scheduler = TemperatureScheduler(2.0, 1.0, 10, 'exponential')
        temp_start = scheduler.get_temperature(0)
        temp_end = scheduler.get_temperature(10)
        assert temp_start == 2.0
        assert temp_end == 1.0

    def test_zero_warmup_steps(self):
        """Zero warmup steps should return final temp immediately."""
        scheduler = TemperatureScheduler(2.0, 1.0, 0, 'linear')
        assert scheduler.get_temperature(0) == 1.0
        assert scheduler.get_temperature(5) == 1.0

    def test_reset(self):
        """Reset should clear step counter."""
        scheduler = TemperatureScheduler(2.0, 1.0, 10, 'linear')
        scheduler.current_step = 5
        scheduler.reset()
        assert scheduler.current_step == 0

    def test_invalid_temperatures(self):
        """Invalid temperatures should raise error."""
        with pytest.raises(ValueError):
            TemperatureScheduler(0.0, 1.0, 10)
        with pytest.raises(ValueError):
            TemperatureScheduler(1.0, -1.0, 10)

    def test_invalid_strategy(self):
        """Invalid strategy should raise error."""
        with pytest.raises(ValueError):
            TemperatureScheduler(2.0, 1.0, 10, 'invalid')


class TestSamplingPipeline:
    """Test sampling pipeline composition."""

    def test_empty_pipeline(self):
        """Empty pipeline should not modify scores."""
        pipeline = SamplingPipeline([])
        scores = [1.0, 2.0, 3.0]
        result = pipeline([], scores)
        assert result == scores

    def test_single_processor(self):
        """Single processor should be applied."""
        pipeline = SamplingPipeline([TemperatureProcessor(2.0)])
        scores = [2.0, 4.0, 6.0]
        result = pipeline([], scores)
        assert result == [1.0, 2.0, 3.0]

    def test_multiple_processors_chained(self):
        """Multiple processors should be applied in order."""
        pipeline = SamplingPipeline([
            TemperatureProcessor(2.0),
            TopKProcessor(2)
        ])
        scores = [2.0, 8.0, 6.0, 4.0]
        result = pipeline([], scores)
        # After temperature: [1.0, 4.0, 3.0, 2.0]
        # After top-k=2: keep indices 1 and 2
        assert result[1] == 4.0
        assert result[2] == 3.0
        assert result[0] == float('-inf')
        assert result[3] == float('-inf')

    def test_sample_deterministic(self):
        """Sample with seed should be deterministic."""
        pipeline = SamplingPipeline([])
        scores = [1.0, 2.0, 3.0, 4.0]
        result1 = pipeline.sample(scores, random_seed=42)
        result2 = pipeline.sample(scores, random_seed=42)
        assert result1 == result2

    def test_sample_distribution(self):
        """Sample should respect probability distribution."""
        pipeline = SamplingPipeline([])
        # Very high score for one token
        scores = [100.0, 1.0, 1.0]
        # Should almost always pick index 0
        samples = [pipeline.sample(scores, random_seed=i) for i in range(10)]
        assert samples.count(0) >= 8  # At least 80% should be token 0


class TestEnhancedSamplingParams:
    """Test enhanced sampling parameters."""

    def test_default_params(self):
        """Default parameters should create empty pipeline."""
        params = EnhancedSamplingParams()
        pipeline = params.build_pipeline()
        assert len(pipeline.processors) == 0

    def test_temperature_param(self):
        """Temperature param should add processor."""
        params = EnhancedSamplingParams(temperature=0.5)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, TemperatureProcessor) for p in pipeline.processors)

    def test_top_k_param(self):
        """Top-k param should add processor."""
        params = EnhancedSamplingParams(top_k=10)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, TopKProcessor) for p in pipeline.processors)

    def test_top_p_param(self):
        """Top-p param should add processor."""
        params = EnhancedSamplingParams(top_p=0.9)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, TopPProcessor) for p in pipeline.processors)

    def test_min_p_param(self):
        """Min-p param should add processor."""
        params = EnhancedSamplingParams(min_p=0.05)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, MinPProcessor) for p in pipeline.processors)

    def test_repetition_penalty_param(self):
        """Repetition penalty should add processor."""
        params = EnhancedSamplingParams(repetition_penalty=1.2)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, RepetitionPenaltyProcessor) for p in pipeline.processors)

    def test_frequency_presence_param(self):
        """Frequency/presence penalties should add processor."""
        params = EnhancedSamplingParams(frequency_penalty=0.5, presence_penalty=0.5)
        pipeline = params.build_pipeline()
        assert any(isinstance(p, FrequencyPresencePenalty) for p in pipeline.processors)

    def test_full_pipeline(self):
        """All parameters should create full pipeline."""
        params = EnhancedSamplingParams(
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            min_p=0.05,
            repetition_penalty=1.1,
            frequency_penalty=0.1,
            presence_penalty=0.1
        )
        pipeline = params.build_pipeline()
        assert len(pipeline.processors) == 6


class TestSoftmaxHelper:
    """Test softmax utility function."""

    def test_softmax_basic(self):
        """Softmax should return valid probability distribution."""
        scores = [1.0, 2.0, 3.0]
        probs = _softmax(scores)
        assert len(probs) == 3
        assert abs(sum(probs) - 1.0) < 1e-6
        assert all(0 <= p <= 1 for p in probs)

    def test_softmax_with_inf(self):
        """Softmax should handle -inf scores."""
        scores = [1.0, float('-inf'), 3.0]
        probs = _softmax(scores)
        assert probs[1] == 0.0
        assert abs(sum(probs) - 1.0) < 1e-6

    def test_softmax_all_inf(self):
        """All -inf should return uniform distribution."""
        scores = [float('-inf'), float('-inf'), float('-inf')]
        probs = _softmax(scores)
        assert all(abs(p - 1.0/3.0) < 1e-6 for p in probs)

    def test_softmax_empty(self):
        """Empty scores should return empty list."""
        probs = _softmax([])
        assert probs == []

    def test_softmax_numerical_stability(self):
        """Large scores should not cause overflow."""
        scores = [1000.0, 1001.0, 999.0]
        probs = _softmax(scores)
        assert abs(sum(probs) - 1.0) < 1e-6
        assert all(0 <= p <= 1 for p in probs)
