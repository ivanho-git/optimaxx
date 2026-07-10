"""Tests for the profiler."""

import pytest
import torch
import torch.nn as nn

from optimax.profiler import profile, ModelProfiler, ProfileResult, LatencyStats


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestProfiler:
    """Test suite for the profiler."""

    def test_profile_returns_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, warmup_runs=1, benchmark_runs=2)
        assert isinstance(result, ProfileResult)

    def test_forward_latency_stats(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, warmup_runs=1, benchmark_runs=3)
        assert isinstance(result.forward_latency, LatencyStats)
        assert result.forward_latency.mean_ms > 0
        assert result.forward_latency.min_ms <= result.forward_latency.max_ms
        assert result.forward_latency.p50_ms <= result.forward_latency.p95_ms <= result.forward_latency.p99_ms

    def test_memory_stats(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, warmup_runs=1, benchmark_runs=2)
        assert result.memory.peak_cpu_mb is not None
        assert result.memory.peak_cpu_mb > 0

    def test_throughput(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, warmup_runs=1, benchmark_runs=2)
        assert result.throughput is not None
        assert result.throughput > 0

    def test_backward_profiling(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, backward=True, warmup_runs=1, benchmark_runs=2)
        assert result.backward_latency is not None
        assert result.backward_latency.mean_ms > 0

    def test_device(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, device=torch.device("cpu"), warmup_runs=1, benchmark_runs=2)
        assert result.device == "cpu"

    def test_to_dict(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = profile(model, input_fn, warmup_runs=1, benchmark_runs=2)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "forward_latency" in d

    def test_model_profiler_class(self) -> None:
        model = SimpleModel()
        profiler = ModelProfiler(model, warmup_runs=1, benchmark_runs=2)
        input_fn = lambda: torch.randn(2, 10)
        result = profiler.profile(input_fn)
        assert isinstance(result, ProfileResult)
