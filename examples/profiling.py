import torch
from optimax.profiler import profile
from optimax.memory import track_memory

model = torch.nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True)
input_fn = lambda: torch.randn(2, 16, 512)

# Profile with memory tracking
with track_memory() as tracker:
    result = profile(model, input_fn, backward=True, warmup_runs=5, benchmark_runs=20)
    tracker.record()

print(f"Forward mean: {result.forward_latency.mean_ms:.3f} ms")
print(f"Forward p99: {result.forward_latency.p99_ms:.3f} ms")
print(f"Backward mean: {result.backward_latency.mean_ms:.3f} ms")
print(f"Throughput: {result.throughput:.2f} samples/sec")
print(f"Peak CPU: {tracker.timeline.peak_cpu_rss_mb():.2f} MB")
