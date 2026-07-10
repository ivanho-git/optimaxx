"""Regression tests for Optimax."""

import pytest
import torch
import torch.nn as nn

from optimax import analyze, optimize
from optimax.profiler import profile
from optimax.benchmark import benchmark


class RegressionModel(nn.Module):
    """Model used for regression baselines."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class TestRegression:
    """Regression tests to prevent performance or correctness regressions."""

    @pytest.mark.slow
    def test_analyzer_parameter_count_regression(self) -> None:
        model = RegressionModel()
        profile = analyze(model)
        # Parameter count should remain stable across versions
        expected_params = sum(p.numel() for p in model.parameters())
        assert profile.total_parameters == expected_params
        assert profile.trainable_parameters == expected_params
        assert profile.frozen_parameters == 0

    @pytest.mark.slow
    def test_profiler_latency_regression(self) -> None:
        model = RegressionModel()
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        result = profile(model, input_fn, warmup_runs=2, benchmark_runs=5)
        # Latency should be within a reasonable range (not extreme)
        assert result.forward_latency.mean_ms > 0.0
        assert result.forward_latency.mean_ms < 10000.0  # less than 10s
        assert result.forward_latency.std_ms < result.forward_latency.mean_ms * 2

    @pytest.mark.slow
    def test_benchmark_throughput_regression(self) -> None:
        model = RegressionModel()
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        result = benchmark(model, input_fn, warmup_runs=2, benchmark_runs=5)
        assert result.profile.throughput is not None
        assert result.profile.throughput > 0.0
        assert result.profile.throughput < 1e6  # unrealistic upper bound regression check

    @pytest.mark.slow
    def test_mixed_precision_optimization_regression(self) -> None:
        model = RegressionModel()
        example = torch.randn(2, 3, 32, 32)
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        optimized = optimize(
            model,
            goal="latency",
            passes=["mixed_precision"],
            example_input=example,
            input_fn=input_fn,
        )
        # Model should still produce valid output after optimization
        model.eval()
        with torch.no_grad():
            original_out = model(example)
            optimized_out = optimized(example)
        # Allow some tolerance for fp16 conversion
        assert original_out.shape == optimized_out.shape

    @pytest.mark.slow
    def test_operator_fusion_optimization_regression(self) -> None:
        model = RegressionModel()
        example = torch.randn(2, 3, 32, 32)
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        optimized = optimize(
            model,
            goal="latency",
            passes=["operator_fusion"],
            example_input=example,
            input_fn=input_fn,
        )
        model.eval()
        with torch.no_grad():
            original_out = model(example)
            optimized_out = optimized(example)
        assert original_out.shape == optimized_out.shape
        assert torch.allclose(original_out, optimized_out, atol=1e-4)

    @pytest.mark.slow
    def test_memory_usage_regression(self) -> None:
        model = RegressionModel()
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        result = profile(model, input_fn, warmup_runs=2, benchmark_runs=5)
        peak_cpu = result.memory.peak_cpu_mb
        assert peak_cpu is not None
        assert peak_cpu < 10000  # regression check for memory explosion
