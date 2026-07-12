"""Tests to cover v0.2.0 enhancement gaps."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer.pipeline import OptimizationPipeline
from optimax.optimizer.optimizer import Optimizer, optimize
from optimax.optimizer.result import OptimizationResult
from optimax.report import Report, generate_report
from optimax.report.formatters import ConsoleFormatter, HTMLFormatter, MarkdownFormatter, JSONFormatter
from optimax.graph.graph import ExecutionGraph, Node, build_graph
from optimax.analyzer.recommendation import Recommendation, RiskLevel, Compatibility


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestLazyImports:
    """Test that lazy imports in optimax/__init__.py work correctly."""

    def test_import_analyze(self) -> None:
        import optimax
        assert optimax.analyze is not None

    def test_import_optimize(self) -> None:
        import optimax
        assert optimax.optimize is not None

    def test_import_benchmark(self) -> None:
        import optimax
        assert optimax.benchmark is not None

    def test_import_detect_hardware(self) -> None:
        import optimax
        assert optimax.detect_hardware is not None

    def test_import_generate_report(self) -> None:
        import optimax
        assert optimax.generate_report is not None

    def test_import_load_config(self) -> None:
        import optimax
        assert optimax.load_config is not None

    def test_import_generate_recommendations(self) -> None:
        import optimax
        assert optimax.generate_recommendations is not None

    def test_import_detect_bottlenecks(self) -> None:
        import optimax
        assert optimax.detect_bottlenecks is not None

    def test_import_score_optimization(self) -> None:
        import optimax
        assert optimax.score_optimization is not None

    def test_import_get_profile(self) -> None:
        import optimax
        assert optimax.get_profile is not None

    def test_import_list_profiles(self) -> None:
        import optimax
        assert optimax.list_profiles is not None

    def test_import_register_pass(self) -> None:
        import optimax
        assert optimax.register_pass is not None

    def test_import_get_pass(self) -> None:
        import optimax
        assert optimax.get_pass is not None

    def test_import_list_passes(self) -> None:
        import optimax
        assert optimax.list_passes is not None

    def test_import_create_pass(self) -> None:
        import optimax
        assert optimax.create_pass is not None

    def test_import_detect_future_features(self) -> None:
        import optimax
        assert optimax.detect_future_features is not None

    def test_import_optimization_result(self) -> None:
        import optimax
        assert optimax.OptimizationResult is not None

    def test_import_report(self) -> None:
        import optimax
        assert optimax.Report is not None

    def test_import_version(self) -> None:
        import optimax
        assert optimax.__version__ is not None

    def test_import_cache(self) -> None:
        import optimax
        # Access twice to hit cache
        _ = optimax.analyze
        _ = optimax.analyze
        assert "analyze" in optimax._import_cache

    def test_import_error(self) -> None:
        import optimax
        with pytest.raises(AttributeError):
            _ = optimax.nonexistent_attribute


class TestDryRunPipeline:
    """Test dry run mode in OptimizationPipeline."""

    def test_pipeline_dry_run_returns_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            dry_run=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.dry_run is True
        assert result.speedup == 1.0
        assert result.original_latency_ms == result.optimized_latency_ms

    def test_pipeline_dry_run_with_auto_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=None,
            dry_run=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.dry_run is True
        assert len(result.messages) > 0

    def test_pipeline_dry_run_no_compatible_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["nonexistent_pass"],
            dry_run=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.dry_run is True


class TestDryRunOptimizer:
    """Test dry run mode in Optimizer."""

    def test_optimizer_dry_run_with_input_fn(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        optimizer = Optimizer()
        result = optimizer.optimize(
            model=model,
            input_fn=input_fn,
            passes=["operator_fusion"],
            dry_run=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.dry_run is True

    def test_optimizer_dry_run_legacy_mode(self) -> None:
        model = SimpleModel()
        optimizer = Optimizer()
        example = torch.randn(2, 10)
        optimized, results = optimizer.optimize(
            model=model,
            passes=["operator_fusion"],
            example_input=example,
            dry_run=True,
            input_fn=None,
        )
        assert isinstance(optimized, nn.Module)
        assert isinstance(results, list)
        for r in results:
            assert "dry run" in r.message.lower() or "compatible" in r.message.lower() or "incompatible" in r.message.lower() or "not registered" in r.message.lower()

    def test_optimize_convenience_dry_run(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(
            model,
            goal="latency",
            passes=["operator_fusion"],
            input_fn=input_fn,
            dry_run=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.dry_run is True


class TestGraphVisualization:
    """Test graph visualization in report formatters."""

    def _make_graph(self) -> ExecutionGraph:
        graph = ExecutionGraph()
        graph.add_node(Node(id="x", op="placeholder", inputs=[], outputs=["fc"]))
        graph.add_node(Node(id="fc", op="call_module", inputs=["x"], outputs=["output"]))
        graph.add_node(Node(id="output", op="output", inputs=["fc"], outputs=[]))
        graph.add_edge("x", "fc")
        graph.add_edge("fc", "output")
        return graph

    def test_console_formatter_with_graph(self) -> None:
        graph = self._make_graph()
        report = generate_report(graph=graph)
        formatter = ConsoleFormatter()
        text = formatter.format(report)
        assert "Execution Graph" in text
        assert "[x] placeholder" in text
        assert "[fc] call_module" in text
        assert "x -> fc" in text

    def test_markdown_formatter_with_graph(self) -> None:
        graph = self._make_graph()
        report = generate_report(graph=graph)
        formatter = MarkdownFormatter()
        text = formatter.format(report)
        assert "Execution Graph" in text
        assert "| x | placeholder" in text
        assert "x → fc" in text
        assert "fc → output" in text

    def test_html_formatter_with_graph(self) -> None:
        graph = self._make_graph()
        report = generate_report(graph=graph)
        formatter = HTMLFormatter()
        text = formatter.format(report)
        assert "Execution Graph" in text
        assert "x" in text
        assert "placeholder" in text

    def test_json_formatter_with_graph(self) -> None:
        graph = self._make_graph()
        report = generate_report(graph=graph)
        formatter = JSONFormatter()
        text = formatter.format(report)
        assert "graph" in text
        assert "nodes" in text
        assert "edges" in text

    def test_report_to_dict_with_graph(self) -> None:
        graph = self._make_graph()
        report = generate_report(graph=graph)
        d = report.to_dict()
        assert d["graph"] is not None
        assert "nodes" in d["graph"]
        assert "edges" in d["graph"]

    def test_report_with_none_graph(self) -> None:
        report = generate_report()
        d = report.to_dict()
        assert d["graph"] is None


class TestRecommendationExplainability:
    """Test that explainability fields are populated in recommendations."""

    def test_recommendation_has_explainability_fields(self) -> None:
        rec = Recommendation(
            name="Test",
            description="A test recommendation.",
            reason="Because testing.",
            why_it_helps="It helps because...",
            why_it_is_safe="It is safe because...",
            why_it_may_not_help="It may not help because...",
            expected_speedup=1.5,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
        )
        d = rec.to_dict()
        assert d["why_it_helps"] == "It helps because..."
        assert d["why_it_is_safe"] == "It is safe because..."
        assert d["why_it_may_not_help"] == "It may not help because..."

    def test_recommendation_defaults_empty(self) -> None:
        rec = Recommendation(
            name="Test",
            description="A test recommendation.",
            reason="Because testing.",
        )
        d = rec.to_dict()
        assert d["why_it_helps"] == ""
        assert d["why_it_is_safe"] == ""
        assert d["why_it_may_not_help"] == ""

    def test_engine_generates_explainability(self) -> None:
        from optimax.analyzer import analyze
        from optimax.analyzer.recommendation import RecommendationEngine, generate_recommendations
        from optimax.hardware import HardwareProfile
        from optimax.hardware.models import CPUInfo, MemoryInfo, SoftwareInfo

        model = SimpleModel()
        profile = analyze(model)
        hardware = HardwareProfile(
            cpu=CPUInfo(brand="Test", cores=4, threads=8, frequency_mhz=2400.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=16384, available_mb=8192, used_mb=8192, percent_used=50.0),
            software=SoftwareInfo(os="Linux", os_version="5.0", python_version="3.10", pytorch_version="2.1.0"),
            has_cuda=False,
        )
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        for rec in recs:
            assert rec.why_it_helps != ""
            assert rec.why_it_is_safe != ""
            assert rec.why_it_may_not_help != ""


class TestOptimizationResultDryRun:
    """Test OptimizationResult dry_run field."""

    def test_result_to_dict_includes_dry_run(self) -> None:
        model = SimpleModel()
        result = OptimizationResult(
            optimized_model=model,
            original_latency_ms=1.0,
            optimized_latency_ms=1.0,
            speedup=1.0,
            dry_run=True,
        )
        d = result.to_dict()
        assert d["dry_run"] is True

    def test_result_to_dict_dry_run_false(self) -> None:
        model = SimpleModel()
        result = OptimizationResult(
            optimized_model=model,
            original_latency_ms=1.0,
            optimized_latency_ms=0.8,
            speedup=1.25,
            dry_run=False,
        )
        d = result.to_dict()
        assert d["dry_run"] is False
