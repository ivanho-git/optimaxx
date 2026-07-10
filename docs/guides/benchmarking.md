# Benchmarking Guide

Compare original and optimized models with statistical rigor.

## Basic Benchmark

```python
from optimax.benchmark import benchmark, BenchmarkRunner

input_fn = lambda: torch.randn(1, 3, 224, 224)
baseline = benchmark(model, input_fn, name="baseline")
optimized = benchmark(optimized_model, input_fn, name="optimized")

runner = BenchmarkRunner()
comparison = runner.compare(baseline, optimized)
print(f"Speedup: {comparison.speedup:.2f}x")
```

## Configuration

Control warmup and runs via Config:

```python
from optimax.config import Config

cfg = Config(warmup_runs=5, benchmark_runs=20)
result = benchmark(model, input_fn, config=cfg)
```
