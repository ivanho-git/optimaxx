"""Tests for the auto benchmark module."""

import pytest
import torch
import torch.nn as nn

from optimax.benchmark.auto_benchmark import AutoBenchmark, AutoBenchmarkResult, auto_benchmark
from optimax.benchmark import benchmark
from optimax.hardware import detect_hardware


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CNNModel(nn.Module):
    """CNN model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class TestAutoBenchmark:
    """Test auto benchmark."""

    def test_run_simple_model(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        device = torch.device("cpu")
        runner = AutoBenchmark(model=model, input_fn=input_fn, device=device, warmup_runs=2, benchmark_runs=5)
        results = runner.run()
        assert isinstance(results, list)
        assert len(results) > 0
        names = [r.name for r in results]
        assert "FP32 Baseline" in names

    def test_run_cnn_model(self) -> None:
        model = CNNModel()
        input_fn = lambda: torch.randn(2, 3, 32, 32)
        device = torch.device("cpu")
        runner = AutoBenchmark(model=model, input_fn=input_fn, device=device, warmup_runs=2, benchmark_runs=5)
        results = runner.run()
        assert isinstance(results, list)
        assert len(results) > 0

    def test_ranking_table(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        device = torch.device("cpu")
        runner = AutoBenchmark(model=model, input_fn=input_fn, device=device, warmup_runs=2, benchmark_runs=5)
        results = runner.run()
        table = runner.generate_ranking_table(results)
        assert isinstance(table, str)
        assert "Auto Benchmark Ranking Table" in table
        assert "FP32 Baseline" in table

    def test_auto_benchmark_convenience(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        results = auto_benchmark(model, input_fn, warmup_runs=2, benchmark_runs=5)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_auto_benchmark_result_to_dict(self) -> None:
        from optimax.benchmark.models import BenchmarkResult
        from optimax.profiler.models import LatencyStats, MemoryStats, ProfileResult
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        b_result = BenchmarkResult(name="test", profile=profile)
        result = AutoBenchmarkResult(
            name="test",
            benchmark=b_result,
            speedup_vs_baseline=1.0,
            memory_vs_baseline=None,
            throughput_vs_baseline=None,
            config={"precision": "fp32"},
        )
        d = result.to_dict()
        assert d["name"] == "test"
        assert d["speedup_vs_baseline"] == 1.0
        assert d["config"]["precision"] == "fp32"

    def test_run_with_gpu(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("No CUDA")
        model = SimpleModel().cuda()
        input_fn = lambda: torch.randn(2, 10).cuda()
        device = torch.device("cuda")
        runner = AutoBenchmark(model=model, input_fn=input_fn, device=device, warmup_runs=2, benchmark_runs=5)
        results = runner.run()
        assert isinstance(results, list)
        assert len(results) > 0
        # Should have more configurations on GPU (AMP, compile, etc.)
        names = [r.name for r in results]
        assert "FP32 Baseline" in names

    def test_run_with_compile(self) -> None:
        if not hasattr(torch, "compile"):
            pytest.skip("torch.compile not available")
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        device = torch.device("cpu")
        runner = AutoBenchmark(model=model, input_fn=input_fn, device=device, warmup_runs=2, benchmark_runs=5)
        results = runner.run()
        names = [r.name for r in results]
        if hasattr(torch, "compile"):
            assert any("compile" in n.lower() for n in names)
