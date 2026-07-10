"""Tests for the benchmark module."""

import pytest
import torch
import torch.nn as nn

from optimax.benchmark import benchmark, BenchmarkRunner, BenchmarkResult, ComparisonResult
from optimax.profiler import profile


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestBenchmark:
    """Test suite for benchmarking."""

    def test_benchmark_returns_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = benchmark(model, input_fn, warmup_runs=1, benchmark_runs=2)
        assert isinstance(result, BenchmarkResult)
        assert result.name == "benchmark"

    def test_benchmark_with_metadata(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = benchmark(model, input_fn, metadata={"tag": "test"}, warmup_runs=1, benchmark_runs=2)
        assert result.metadata == {"tag": "test"}

    def test_benchmark_runner(self) -> None:
        runner = BenchmarkRunner()
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = runner.run(model, input_fn, warmup_runs=1, benchmark_runs=2)
        assert isinstance(result, BenchmarkResult)

    def test_comparison(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        baseline = benchmark(model, input_fn, name="baseline", warmup_runs=1, benchmark_runs=2)
        optimized = benchmark(model, input_fn, name="optimized", warmup_runs=1, benchmark_runs=2)
        runner = BenchmarkRunner()
        comparison = runner.compare(baseline, optimized)
        assert isinstance(comparison, ComparisonResult)
        assert comparison.speedup > 0

    def test_comparison_significance(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        baseline = benchmark(model, input_fn, name="baseline", warmup_runs=1, benchmark_runs=2)
        optimized = benchmark(model, input_fn, name="optimized", warmup_runs=1, benchmark_runs=2)
        runner = BenchmarkRunner()
        comparison = runner.compare(baseline, optimized, significance_threshold=0.5)
        assert isinstance(comparison.is_significant, bool)

    def test_to_dict(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = benchmark(model, input_fn, warmup_runs=1, benchmark_runs=2)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "name" in d

    def test_benchmark_backward(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = benchmark(model, input_fn, backward=True, warmup_runs=1, benchmark_runs=2)
        assert result.profile.backward_latency is not None
