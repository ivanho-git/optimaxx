import torch
import optimax

# Example: Optimizing a vision model
model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 16, 3, padding=1),
    torch.nn.BatchNorm2d(16),
    torch.nn.ReLU(),
    torch.nn.Conv2d(16, 32, 3, padding=1),
    torch.nn.BatchNorm2d(32),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(32, 10),
)

example = torch.randn(4, 3, 32, 32)
input_fn = lambda: torch.randn(4, 3, 32, 32)

# Analyze with example input to get activation shapes
profile = optimax.analyze(model, example_input=example)
print(f"Parameters: {profile.total_parameters}")
print(f"Estimated memory: {profile.estimated_memory_mb:.2f} MB")

# Optimize with explicit passes and validation using the intelligent pipeline
optimized = optimax.optimize(
    model,
    goal="throughput",
    passes=["operator_fusion", "mixed_precision"],
    example_input=example,
    input_fn=input_fn,
    validate=True,
)

# Generate full report
from optimax.report import generate_report
from optimax.hardware import detect_hardware
from optimax.analyzer.recommendation import generate_recommendations

hw = detect_hardware()
recs = generate_recommendations(model, profile, hw)
report = generate_report(
    hardware=hw,
    profile=profile,
    recommendations=recs,
)

with open("report.html", "w") as f:
    f.write(report.to_html())

# Benchmark the optimized model vs original
from optimax.benchmark import benchmark, BenchmarkRunner

baseline = benchmark(model, input_fn, name="baseline")
optimized_bench = benchmark(optimized, input_fn, name="optimized")
comparison = BenchmarkRunner().compare(baseline, optimized_bench)
print(f"Speedup: {comparison.speedup:.2f}x")
