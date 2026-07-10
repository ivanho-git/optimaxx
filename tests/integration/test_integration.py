"""Integration tests for Optimax end-to-end workflows."""

import pytest
import torch
import torch.nn as nn

from optimax import analyze, optimize, OptimizationResult
from optimax.analyzer import ModelAnalyzer
from optimax.benchmark import benchmark, BenchmarkRunner
from optimax.config import Config
from optimax.hardware import detect_hardware
from optimax.optimizer import Optimizer
from optimax.report import generate_report


class ToyModel(nn.Module):
    """Toy model for integration testing."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
        )
        self.decoder = nn.Linear(32, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return self.decoder(x)


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_analyze_and_report(self) -> None:
        model = ToyModel()
        profile = analyze(model)
        assert profile.total_parameters > 0
        hw = detect_hardware()
        report = generate_report(hardware=hw, profile=profile)
        assert report.to_json() is not None

    def test_optimize_with_benchmark(self) -> None:
        model = ToyModel()
        example = torch.randn(4, 64)
        input_fn = lambda: torch.randn(4, 64)
        baseline = benchmark(model, input_fn, name="baseline", warmup_runs=1, benchmark_runs=2)
        optimized = optimize(
            model,
            goal="latency",
            passes=["operator_fusion"],
            example_input=example,
            input_fn=input_fn,
        )
        optimized_bench = benchmark(optimized, input_fn, name="optimized", warmup_runs=1, benchmark_runs=2)
        runner = BenchmarkRunner()
        comparison = runner.compare(baseline, optimized_bench)
        assert comparison.speedup > 0

    def test_full_pipeline(self) -> None:
        model = ToyModel()
        example = torch.randn(4, 64)
        input_fn = lambda: torch.randn(4, 64)
        profile = analyze(model)
        hw = detect_hardware()
        optimizer = Optimizer(hardware=hw)
        result = optimizer.optimize(
            model,
            example_input=example,
            input_fn=input_fn,
            validate=True,
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert isinstance(result.optimized_model, nn.Module)
        assert len(result.pass_results) > 0 or len(result.skipped_passes) > 0
        report = generate_report(
            hardware=hw,
            profile=profile,
            optimization_result=result,
        )
        assert report.to_console() is not None
        assert report.to_markdown() is not None
        assert report.to_html() is not None

    def test_gradient_checkpointing_training(self) -> None:
        model = ToyModel()
        optimizer = Optimizer()
        example = torch.randn(4, 64, requires_grad=True)
        input_fn = lambda: torch.randn(4, 64, requires_grad=True)
        # Use legacy mode (no input_fn) so gradient checkpointing is applied without benchmarking
        optimized, results = optimizer.optimize(
            model,
            passes=["gradient_checkpointing"],
            example_input=example,
        )
        assert any(
            r.pass_name == "gradient_checkpointing" and r.success
            for r in results
        )
        # Ensure a backward pass works after checkpointing
        out = optimized(example)
        loss = out.sum()
        loss.backward()
        assert optimized.encoder[0].weight.grad is not None

    def test_memory_tracking_during_benchmark(self) -> None:
        model = ToyModel()
        from optimax.memory import track_memory
        input_fn = lambda: torch.randn(4, 64)
        with track_memory() as tracker:
            bench = benchmark(model, input_fn, warmup_runs=1, benchmark_runs=2)
            tracker.record()
        timeline = tracker.timeline
        assert timeline is not None
        assert timeline.peak_cpu_rss_mb() > 0

    def test_graph_building(self) -> None:
        model = ToyModel()
        example = torch.randn(4, 64)
        from optimax.graph import build_graph
        graph = build_graph(model, example)
        assert len(graph.nodes) > 0

    def test_report_with_all_sections(self) -> None:
        model = ToyModel()
        profile = analyze(model)
        hw = detect_hardware()
        from optimax.analyzer.recommendation import generate_recommendations
        recs = generate_recommendations(model, profile, hw)
        report = generate_report(
            hardware=hw,
            profile=profile,
            recommendations=recs,
        )
        assert report.to_html()
        assert report.to_markdown()
        assert report.to_console()

    def test_pipeline_with_goal_balanced(self) -> None:
        model = ToyModel()
        example = torch.randn(4, 64)
        input_fn = lambda: torch.randn(4, 64)
        result = optimize(
            model,
            goal="balanced",
            example_input=example,
            input_fn=input_fn,
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.speedup > 0

    def test_pipeline_rollback_on_no_improvement(self) -> None:
        model = ToyModel()
        example = torch.randn(4, 64)
        input_fn = lambda: torch.randn(4, 64)
        # Use a pass that is unlikely to improve a tiny model, with tight tolerance
        result = optimize(
            model,
            goal="latency",
            passes=["mixed_precision"],
            example_input=example,
            input_fn=input_fn,
            return_full_result=True,
            tolerance={"rtol": 1e-8, "atol": 1e-8},
        )
        assert isinstance(result, OptimizationResult)
        # Mixed precision with very tight tolerance should fail validation and be rolled back
        assert "mixed_precision" in result.failed_passes

    def test_public_api_imports(self) -> None:
        import optimax
        assert hasattr(optimax, "analyze")
        assert hasattr(optimax, "optimize")
        assert hasattr(optimax, "benchmark")
        assert hasattr(optimax, "detect_hardware")
        assert hasattr(optimax, "generate_report")
        assert hasattr(optimax, "OptimizationResult")
