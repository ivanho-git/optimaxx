"""Tests for the Optimization Search Engine."""

import pytest
import torch
import torch.nn as nn

from optimax.search.engine import SearchConfig, SearchEngine, SearchResult, search_optimizations
from optimax.hardware.intelligence import HardwareIntelligence


class SimpleConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TestSearchConfig:
    def test_default_config(self) -> None:
        cfg = SearchConfig()
        assert "amp" in cfg.techniques
        assert "compile" in cfg.techniques
        assert "channels_last" in cfg.techniques
        assert cfg.combinations is True
        assert cfg.warmup_runs == 5
        assert cfg.benchmark_runs == 20

    def test_custom_config(self) -> None:
        cfg = SearchConfig(
            techniques=["amp", "compile"],
            combinations=False,
            warmup_runs=2,
            benchmark_runs=5,
        )
        assert len(cfg.techniques) == 2
        assert cfg.combinations is False

    def test_to_dict(self) -> None:
        cfg = SearchConfig(techniques=["amp"])
        d = cfg.to_dict()
        assert d["techniques"] == ["amp"]
        assert "combinations" in d
        assert "warmup_runs" in d
        assert "benchmark_runs" in d
        assert "input_shape" in d


class TestSearchResult:
    def test_result_creation(self) -> None:
        result = SearchResult(
            name="test",
            speedup=1.5,
            memory_mb=256.0,
            latency_ms=10.0,
            throughput=100.0,
            applied=["amp"],
            failed=[],
            score=75.0,
        )
        assert result.name == "test"
        assert result.speedup == 1.5
        assert result.score == 75.0

    def test_result_to_dict(self) -> None:
        result = SearchResult(
            name="amp+compile",
            speedup=2.0,
            memory_mb=None,
            latency_ms=5.0,
            throughput=200.0,
            applied=["amp", "compile"],
            failed=["xformers"],
            score=90.0,
        )
        d = result.to_dict()
        assert d["name"] == "amp+compile"
        assert d["applied"] == ["amp", "compile"]
        assert d["failed"] == ["xformers"]


class TestSearchEngine:
    def test_init_default(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        assert engine.model is simple_model

    def test_init_with_config(self, simple_model: nn.Module) -> None:
        cfg = SearchConfig(techniques=["amp"], benchmark_runs=5)
        engine = SearchEngine(model=simple_model, config=cfg, device=torch.device("cpu"))
        assert engine.config.techniques == ["amp"]

    def test_init_device_from_params(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model)
        assert engine.device is not None

    def test_clone_model(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        clone = engine._clone_model()
        assert clone is not simple_model
        assert isinstance(clone, nn.Module)

    def test_make_input(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        tensor = engine._make_input()
        assert isinstance(tensor, torch.Tensor)

    def test_make_input_custom_fn(self, simple_model: nn.Module) -> None:
        def custom_input() -> torch.Tensor:
            return torch.randn(1, 10)

        engine = SearchEngine(model=simple_model, input_fn=custom_input, device=torch.device("cpu"))
        tensor = engine._make_input()
        assert tensor.shape == (1, 10)

    def test_benchmark_model(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(
            model=simple_model,
            config=SearchConfig(warmup_runs=2, benchmark_runs=3),
            device=torch.device("cpu"),
        )
        clone = engine._clone_model()
        metrics = engine._benchmark_model(clone)
        assert "latency_ms" in metrics
        assert "throughput" in metrics
        assert "memory_mb" in metrics
        assert metrics["latency_ms"] >= 0

    def test_apply_technique_amp(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "amp")
        assert "amp" in applied
        assert len(failed) == 0

    def test_apply_technique_compile(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "compile")
        assert "compile" in applied or any("compile" in f for f in failed)

    def test_apply_technique_channels_last(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "channels_last")
        assert "channels_last" in applied

    def test_apply_technique_quantize(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "quantize")
        assert "quantize" in applied or any("quantize" in f for f in failed)

    def test_apply_technique_flash_attention(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "flash_attention")
        # Our simple model doesn't have flash attention
        assert any("flash_attention" in f for f in failed) or "flash_attention" in applied

    def test_apply_technique_xformers(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "xformers")
        # xformers not installed
        assert any("xformers" in f for f in failed) or "xformers" in applied

    def test_apply_technique_tf32(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "tf32")
        # TF32 requires CUDA
        if not torch.cuda.is_available():
            assert any("tf32" in f for f in failed)

    def test_apply_technique_cuda_graphs(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "cuda_graphs")
        if not torch.cuda.is_available():
            assert any("cuda_graphs" in f for f in failed)

    def test_apply_technique_unknown(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique(simple_model, "unknown_tech")
        assert len(applied) == 0
        assert len(failed) == 1

    def test_apply_technique_with_amp(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        model, applied, failed = engine._apply_technique_with_amp(simple_model, "amp+compile")
        assert "amp" in applied

    def test_benchmark_with_amp(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(
            model=simple_model,
            config=SearchConfig(warmup_runs=1, benchmark_runs=2),
            device=torch.device("cpu"),
        )
        clone = engine._clone_model()
        metrics = engine._benchmark_with_amp(clone, "amp")
        assert metrics["latency_ms"] >= 0
        assert metrics["throughput"] >= 0

    def test_benchmark_with_no_amp(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(
            model=simple_model,
            config=SearchConfig(warmup_runs=1, benchmark_runs=2),
            device=torch.device("cpu"),
        )
        clone = engine._clone_model()
        metrics = engine._benchmark_with_amp(clone, "compile")
        assert metrics["latency_ms"] >= 0

    def test_compute_score(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        baseline = {"latency_ms": 10.0, "throughput": 100.0, "memory_mb": 512.0}
        current = {"latency_ms": 5.0, "throughput": 200.0, "memory_mb": 256.0}
        score = engine._compute_score(current, baseline)
        assert 0 <= score <= 100

    def test_compute_score_equal(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        metrics = {"latency_ms": 10.0, "throughput": 100.0, "memory_mb": 512.0}
        score = engine._compute_score(metrics, metrics)
        assert score > 0

    def test_compute_score_worse(self, simple_model: nn.Module) -> None:
        engine = SearchEngine(model=simple_model, device=torch.device("cpu"))
        baseline = {"latency_ms": 10.0, "throughput": 100.0, "memory_mb": 512.0}
        worse = {"latency_ms": 20.0, "throughput": 50.0, "memory_mb": 1024.0}
        score = engine._compute_score(worse, baseline)
        assert score < 50

    def test_run(self, simple_model: nn.Module) -> None:
        cfg = SearchConfig(
            techniques=["amp", "compile"],
            warmup_runs=1,
            benchmark_runs=2,
        )
        engine = SearchEngine(model=simple_model, config=cfg, device=torch.device("cpu"))
        results = engine.run()
        assert len(results) >= 2  # baseline + techniques
        assert results[0].name == "Baseline (FP32)"
        # Results should be sorted by score descending
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_generate_report(self, simple_model: nn.Module) -> None:
        cfg = SearchConfig(
            techniques=["amp"],
            warmup_runs=1,
            benchmark_runs=2,
        )
        engine = SearchEngine(model=simple_model, config=cfg, device=torch.device("cpu"))
        results = engine.run()
        report = engine.generate_report(results)
        assert "Optimization Search Results" in report
        assert "Baseline" in report

    def test_convenience_function(self, simple_model: nn.Module) -> None:
        cfg = SearchConfig(techniques=["amp"], warmup_runs=1, benchmark_runs=2)
        results = search_optimizations(
            model=simple_model,
            config=cfg,
            device=torch.device("cpu"),
        )
        assert isinstance(results, list)
        assert len(results) >= 2

    def test_convenience_function_with_input_fn(self, simple_model: nn.Module) -> None:
        def make_input() -> torch.Tensor:
            return torch.randn(2, 10)

        cfg = SearchConfig(techniques=["amp"], warmup_runs=1, benchmark_runs=2)
        results = search_optimizations(
            model=simple_model,
            input_fn=make_input,
            config=cfg,
            device=torch.device("cpu"),
        )
        assert isinstance(results, list)
