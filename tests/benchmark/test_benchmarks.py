"""Benchmark tests for Optimax performance."""

import pytest
import torch
import torch.nn as nn

from optimax.profiler import profile
from optimax.benchmark import benchmark


class MLPModel(nn.Module):
    """MLP model for benchmark tests."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


@pytest.mark.slow
class TestPerformanceBenchmarks:
    """Performance benchmarks."""

    def test_mlp_forward_latency(self) -> None:
        model = MLPModel(512)
        input_fn = lambda: torch.randn(32, 512)
        result = profile(model, input_fn, warmup_runs=5, benchmark_runs=10)
        assert result.forward_latency.mean_ms > 0

    def test_mlp_throughput(self) -> None:
        model = MLPModel(512)
        input_fn = lambda: torch.randn(32, 512)
        result = benchmark(model, input_fn, warmup_runs=5, benchmark_runs=10)
        assert result.profile.throughput is not None

    def test_mlp_backward_latency(self) -> None:
        model = MLPModel(512)
        input_fn = lambda: torch.randn(32, 512)
        result = profile(model, input_fn, backward=True, warmup_runs=5, benchmark_runs=10)
        assert result.backward_latency is not None
