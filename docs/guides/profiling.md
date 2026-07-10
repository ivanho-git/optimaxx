# Profiling Guide

Optimax profiles model latency and memory with statistical rigor.

## Profiling Basics

```python
from optimax.profiler import profile
import torch

model = torch.nn.Linear(10, 5)
input_fn = lambda: torch.randn(2, 10)
result = profile(model, input_fn)

print(f"Mean latency: {result.forward_latency.mean_ms:.3f} ms")
print(f"P99 latency: {result.forward_latency.p99_ms:.3f} ms")
```

## Backward Pass Profiling

```python
result = profile(model, input_fn, backward=True)
print(f"Backward: {result.backward_latency.mean_ms:.3f} ms")
```

## Memory Tracking

```python
from optimax.memory import track_memory

with track_memory() as tracker:
    output = model(input_fn())
    tracker.record()

timeline = tracker.timeline
print(f"Peak CPU: {timeline.peak_cpu_rss_mb():.2f} MB")
```
