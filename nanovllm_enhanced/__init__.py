"""
nanovllm_enhanced - Enhanced analytics, sampling, and optimization for nano-vllm.

This package provides inference profiling, advanced sampling strategies,
and scheduling/memory optimization tools for nano-vllm, all testable
without GPU/CUDA dependencies.
"""

from nanovllm_enhanced.analytics import (
    InferenceProfiler,
    SchedulerAnalyzer,
    KVCacheAnalyzer,
    MemoryEstimator,
    BatchAnalyzer,
)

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
)

from nanovllm_enhanced.optimization import (
    PriorityScheduler,
    SpeculativeDecodingSimulator,
    MemoryPool,
    BatchOptimizer,
    PrefixMatcher,
    RequestRouter,
)

__all__ = [
    # Analytics
    "InferenceProfiler",
    "SchedulerAnalyzer",
    "KVCacheAnalyzer",
    "MemoryEstimator",
    "BatchAnalyzer",
    # Sampling
    "LogitsProcessor",
    "TemperatureProcessor",
    "TopKProcessor",
    "TopPProcessor",
    "MinPProcessor",
    "RepetitionPenaltyProcessor",
    "FrequencyPresencePenalty",
    "StopSequenceDetector",
    "TemperatureScheduler",
    "SamplingPipeline",
    "EnhancedSamplingParams",
    # Optimization
    "PriorityScheduler",
    "SpeculativeDecodingSimulator",
    "MemoryPool",
    "BatchOptimizer",
    "PrefixMatcher",
    "RequestRouter",
]

__version__ = "0.1.0"
