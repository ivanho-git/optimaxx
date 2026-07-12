"""Extended tests for report formatters with new sections."""

import pytest
import torch
import torch.nn as nn

from optimax.report import Report, generate_report
from optimax.report.formatters import JSONFormatter, HTMLFormatter, MarkdownFormatter, ConsoleFormatter
from optimax.analyzer import analyze
from optimax.hardware import detect_hardware
from optimax.benchmark import benchmark
from optimax.bottleneck import detect_bottlenecks
from optimax.scoring import score_optimization
from optimax.future import detect_future_features
from optimax.advisor import generate_recommendations


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestReportFormattersExtended:
    """Test report formatters with new sections."""

    def test_html_with_optimization_score(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        score = score_optimization(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        report = generate_report(hardware=hardware, profile=profile, optimization_score=score)
        html = report.to_html()
        assert "Optimization Score" in html
        assert f"{score.overall}/100" in html

    def test_html_with_bottlenecks(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        bottlenecks = detect_bottlenecks(b_result.profile, hardware)
        report = generate_report(hardware=hardware, bottlenecks=bottlenecks)
        html = report.to_html()
        if bottlenecks:
            assert "Bottlenecks" in html

    def test_html_with_future_features(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        features = detect_future_features(model, profile, hardware)
        report = generate_report(hardware=hardware, profile=profile, future_features=features)
        html = report.to_html()
        if features:
            assert "Future Features" in html

    def test_markdown_with_optimization_score(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        score = score_optimization(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        report = generate_report(hardware=hardware, profile=profile, optimization_score=score)
        md = report.to_markdown()
        assert "Optimization Score" in md
        assert f"{score.overall}/100" in md

    def test_markdown_with_bottlenecks(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        bottlenecks = detect_bottlenecks(b_result.profile, hardware)
        report = generate_report(hardware=hardware, bottlenecks=bottlenecks)
        md = report.to_markdown()
        if bottlenecks:
            assert "Bottlenecks" in md

    def test_markdown_with_future_features(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        features = detect_future_features(model, profile, hardware)
        report = generate_report(hardware=hardware, profile=profile, future_features=features)
        md = report.to_markdown()
        if features:
            assert "Future Features" in md

    def test_console_with_optimization_score(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        score = score_optimization(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        report = generate_report(hardware=hardware, profile=profile, optimization_score=score)
        console = report.to_console()
        assert "Optimization Score" in console

    def test_console_with_bottlenecks(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        bottlenecks = detect_bottlenecks(b_result.profile, hardware)
        report = generate_report(hardware=hardware, bottlenecks=bottlenecks)
        console = report.to_console()
        if bottlenecks:
            assert "Bottlenecks" in console

    def test_console_with_future_features(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        features = detect_future_features(model, profile, hardware)
        report = generate_report(hardware=hardware, profile=profile, future_features=features)
        console = report.to_console()
        if features:
            assert "Future Features" in console

    def test_json_with_all_sections(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        b_result = benchmark(model, lambda: torch.randn(2, 10), warmup_runs=2, benchmark_runs=5)
        score = score_optimization(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        bottlenecks = detect_bottlenecks(b_result.profile, hardware)
        features = detect_future_features(model, profile, hardware)
        recs = generate_recommendations(model, profile, hardware)
        report = generate_report(
            hardware=hardware,
            profile=profile,
            optimization_score=score,
            bottlenecks=bottlenecks,
            future_features=features,
            recommendations=recs,
        )
        json_str = report.to_json()
        assert "optimization_score" in json_str
        assert "bottlenecks" in json_str
        assert "future_features" in json_str
        assert "recommendations" in json_str

    def test_report_with_recommendations(self) -> None:
        model = SimpleModel()
        hardware = detect_hardware()
        profile = analyze(model)
        recs = generate_recommendations(model, profile, hardware)
        report = generate_report(hardware=hardware, profile=profile, recommendations=recs)
        md = report.to_markdown()
        assert "Recommendations" in md
        for rec in recs:
            assert rec.name in md

    def test_report_with_pass_results(self) -> None:
        from optimax.optimizer.base import PassResult
        results = [PassResult(success=True, pass_name="test", message="ok")]
        report = generate_report(pass_results=results)
        html = report.to_html()
        assert "Optimization Passes" in html
        md = report.to_markdown()
        assert "Optimization Passes" in md
        console = report.to_console()
        assert "Optimization Passes" in console

    def test_report_with_comparison(self) -> None:
        from optimax.benchmark.models import BenchmarkResult, ComparisonResult
        from optimax.profiler.models import LatencyStats, MemoryStats, ProfileResult
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        baseline = BenchmarkResult(name="baseline", profile=profile)
        optimized = BenchmarkResult(name="optimized", profile=profile)
        comparison = ComparisonResult(baseline=baseline, optimized=optimized, speedup=1.5)
        report = generate_report(comparison=comparison)
        html = report.to_html()
        assert "Benchmark Comparison" in html
        md = report.to_markdown()
        assert "Benchmark Comparison" in md
        console = report.to_console()
        assert "Benchmark Speedup" in console

    def test_report_empty(self) -> None:
        report = generate_report()
        html = report.to_html()
        assert "Optimaxx Optimization Report" in html
        md = report.to_markdown()
        assert "Optimaxx Report" in md
        console = report.to_console()
        assert "Optimaxx Report" in console
        json_str = report.to_json()
        assert "metadata" in json_str
