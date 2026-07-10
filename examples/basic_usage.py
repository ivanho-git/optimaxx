import torch
import optimax

# Define a simple model
class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(784, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64),
        )
        self.decoder = torch.nn.Linear(64, 10)

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = MyModel()

# Analyze
report = optimax.analyze(model)
print(report.to_console())

# Optimize with the intelligent pipeline (pass input_fn for benchmarking)
example = torch.randn(32, 784)
input_fn = lambda: torch.randn(32, 784)
optimized = optimax.optimize(
    model,
    goal="latency",
    hardware="auto",
    example_input=example,
    input_fn=input_fn,
)

# Benchmark
from optimax.benchmark import benchmark

baseline = benchmark(model, input_fn, name="baseline")
opt_result = benchmark(optimized, input_fn, name="optimized")

from optimax.benchmark import BenchmarkRunner
runner = BenchmarkRunner()
comparison = runner.compare(baseline, opt_result)
print(f"Speedup: {comparison.speedup:.2f}x")

# Get full optimization result with detailed report
result = optimax.optimize(
    model,
    goal="latency",
    hardware="auto",
    example_input=example,
    input_fn=input_fn,
    return_full_result=True,
)
print(f"Original latency: {result.original_latency_ms:.3f} ms")
print(f"Optimized latency: {result.optimized_latency_ms:.3f} ms")
print(f"Speedup: {result.speedup:.2f}x")
print(f"Applied passes: {result.applied_passes}")
print(f"Failed passes: {result.failed_passes}")
print(f"Messages:")
for msg in result.messages:
    print(f"  - {msg}")
