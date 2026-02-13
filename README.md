# nano-vllm-enhanced

Enhanced version of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) — a lightweight vLLM implementation built from scratch (~1400 lines) featuring PagedAttention, KV cache with prefix caching, CUDA graphs, and tensor parallelism.

This project adds **1,811 lines** of pure-Python analytics, advanced sampling, and optimization utilities on top of the original codebase, with **160 tests** — all runnable without GPU.

## What's New

### Module 1: Analytics & Profiling (`nanovllm_enhanced/analytics.py`)

Production-ready inference monitoring tools:

| Class | Purpose |
|-------|---------|
| `InferenceProfiler` | Track prefill/decode throughput, latency percentiles (p50/p90/p95/p99) |
| `SchedulerAnalyzer` | Monitor batch utilization, preemption rates, queue depth stats |
| `KVCacheAnalyzer` | Track block allocation, prefix cache hit rates, fragmentation |
| `MemoryEstimator` | Estimate GPU memory for model/KV-cache/activations (pure math) |
| `BatchAnalyzer` | Measure padding waste, sequence length distributions |

```python
from nanovllm_enhanced import InferenceProfiler, MemoryEstimator

# Track inference performance
profiler = InferenceProfiler()
profiler.record_prefill(num_tokens=512, latency_ms=15.3)
profiler.record_decode(num_tokens=8, latency_ms=2.1)
print(profiler.get_summary())
# {'prefill_throughput_tok_s': 33464.05, 'decode_throughput_tok_s': 3809.52, ...}

# Estimate memory for Llama-7B
estimator = MemoryEstimator(
    hidden_size=4096, num_layers=32, num_heads=32,
    num_kv_heads=32, head_dim=128, vocab_size=32000
)
print(f"Model: {estimator.model_memory_bytes() / 1e9:.1f} GB")
print(f"Max KV blocks: {estimator.max_blocks_for_memory(24 * 1e9)}")
```

### Module 2: Advanced Sampling (`nanovllm_enhanced/sampling.py`)

Composable sampling strategies beyond temperature-only:

| Class | Purpose |
|-------|---------|
| `TopKProcessor` | Keep only top-k highest scoring tokens |
| `TopPProcessor` | Nucleus sampling — cumulative probability threshold |
| `MinPProcessor` | Filter tokens below min_p * max_probability |
| `RepetitionPenaltyProcessor` | Penalize previously generated tokens |
| `FrequencyPresencePenalty` | Frequency-based and presence-based penalties |
| `StopSequenceDetector` | Detect and trim stop sequences |
| `TemperatureScheduler` | Dynamic temperature (linear/cosine/exponential) |
| `SamplingPipeline` | Chain multiple processors together |
| `EnhancedSamplingParams` | One-stop config that builds a full pipeline |

```python
from nanovllm_enhanced import EnhancedSamplingParams

# Build a full sampling pipeline from params
params = EnhancedSamplingParams(
    temperature=0.8, top_k=50, top_p=0.95,
    repetition_penalty=1.2, max_tokens=256,
    stop_sequences=[[198, 198]]  # double newline
)
pipeline = params.build_pipeline()
processed = pipeline(token_ids=[1, 2, 3], scores=[0.1, 0.5, 0.3, 0.9, 0.2])
token = pipeline.sample(processed, random_seed=42)
```

### Module 3: Scheduling & Memory Optimization (`nanovllm_enhanced/optimization.py`)

Scheduling algorithms and memory management utilities:

| Class | Purpose |
|-------|---------|
| `PriorityScheduler` | Multi-policy scheduling (SJF, LJF, FCFS, priority) |
| `SpeculativeDecodingSimulator` | Simulate speculative decoding speedups |
| `MemoryPool` | Block allocation with fragmentation tracking & defrag |
| `BatchOptimizer` | Compute optimal batch sizes under memory constraints |
| `PrefixMatcher` | Trie-based prefix matching for prompt caching |
| `RequestRouter` | Load-balanced request routing with prefix affinity |

```python
from nanovllm_enhanced import PriorityScheduler, SpeculativeDecodingSimulator

# SJF scheduling simulation
scheduler = PriorityScheduler(max_num_seqs=8, max_num_batched_tokens=4096, policy='sjf')
scheduler.add_request(1, prompt_length=128, max_tokens=64)
scheduler.add_request(2, prompt_length=512, max_tokens=128)
scheduled = scheduler.schedule()  # shorter job first

# Speculative decoding analysis
sim = SpeculativeDecodingSimulator(draft_acceptance_rate=0.75, num_speculative_tokens=5)
result = sim.simulate_generation(num_sequences=4, num_steps=100)
print(f"Speedup: {result['avg_speedup']:.2f}x")
```

## Project Structure

```
nano-vllm-enhanced/
├── nanovllm/                  # Original nano-vllm (untouched)
│   ├── engine/
│   │   ├── llm_engine.py      # Main inference engine
│   │   ├── scheduler.py       # Prefill-first scheduler
│   │   ├── block_manager.py   # Paged KV cache with prefix caching
│   │   ├── model_runner.py    # CUDA graph execution
│   │   └── sequence.py        # Sequence management
│   ├── layers/
│   │   ├── attention.py       # Flash attention + triton kernels
│   │   ├── linear.py          # Tensor parallel linear layers
│   │   ├── sampler.py         # Gumbel-max sampling
│   │   └── rotary_embedding.py
│   └── models/
│       └── qwen3.py           # Qwen3 model implementation
├── nanovllm_enhanced/         # New enhancement package
│   ├── __init__.py
│   ├── analytics.py           # 514 lines — profiling & metrics
│   ├── sampling.py            # 523 lines — advanced sampling
│   └── optimization.py        # 774 lines — scheduling & memory
├── tests/
│   ├── test_analytics.py      # 49 tests
│   ├── test_sampling.py       # 55 tests
│   └── test_optimization.py   # 56 tests
└── pyproject.toml
```

## Testing

All 160 tests run with pure Python — no GPU required:

```bash
pip install pytest
python -m pytest tests/ -v
```

## Original Project

- **Repository**: [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- **Stars**: 11.6k+
- **License**: MIT
- **Description**: A lightweight vLLM implementation built from scratch, featuring PagedAttention, KV cache, prefix caching, CUDA graphs, and tensor parallelism for Qwen3 models.

## License

MIT — same as the original project.
