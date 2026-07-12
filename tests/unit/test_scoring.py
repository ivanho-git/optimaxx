"""Tests for optimization scoring."""

import pytest
import torch
import torch.nn as nn

from optimax.scoring import OptimizationScore, ScoringEngine, score_optimization
from optimax.benchmark import benchmark
from optimax.hardware import detect_hardware
from optimax.profiler import profile


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestOptimizationScore:
    """Test optimization scoring."""

    def test_score_with_benchmark(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        hardware = detect_hardware()
        b_result = benchmark(model, input_fn, warmup_runs=2, benchmark_runs=5)
        score = score_optimization(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        assert isinstance(score, OptimizationScore)
        assert 0 <= score.overall <= 100
        assert 0 <= score.performance <= 100
        assert 0 <= score.memory <= 100
        assert 0 <= score.scalability <= 100
        assert 0 <= score.latency <= 100
        assert 0 <= score.inference_efficiency <= 100

    def test_score_with_profile_only(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        p_result = profile(model, input_fn, warmup_runs=2, benchmark_runs=5)
        hardware = detect_hardware()
        score = score_optimization(profile=p_result, hardware=hardware)
        assert isinstance(score, OptimizationScore)
        assert 0 <= score.overall <= 100

    def test_score_with_no_data(self) -> None:
        score = score_optimization()
        assert isinstance(score, OptimizationScore)
        assert score.overall == 50  # Default neutral score

    def test_score_to_dict(self) -> None:
        score = OptimizationScore(
            overall=85,
            performance=90,
            memory=80,
            scalability=85,
            latency=90,
            inference_efficiency=85,
            suggestions=["Enable AMP"],
        )
        d = score.to_dict()
        assert d["overall"] == 85
        assert d["suggestions"] == ["Enable AMP"]

    def test_score_str(self) -> None:
        score = OptimizationScore(
            overall=85,
            performance=90,
            memory=80,
            scalability=85,
            latency=90,
            inference_efficiency=85,
            suggestions=["Enable AMP"],
        )
        s = str(score)
        assert "85/100" in s
        assert "Enable AMP" in s

    def test_score_performance_ranges(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        hardware = detect_hardware()
        b_result = benchmark(model, input_fn, warmup_runs=2, benchmark_runs=5)
        engine = ScoringEngine(profile=b_result.profile, hardware=hardware, benchmark=b_result)
        perf = engine._score_performance()
        assert 0 <= perf <= 100

    def test_score_memory_ranges(self) -> None:
        hardware = detect_hardware()
        engine = ScoringEngine(hardware=hardware)
        mem = engine._score_memory()
        assert 0 <= mem <= 100

    def test_score_scalability_ranges(self) -> None:
        hardware = detect_hardware()
        engine = ScoringEngine(hardware=hardware)
        scal = engine._score_scalability()
        assert 0 <= scal <= 100

    def test_score_latency_ranges(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        p_result = profile(model, input_fn, warmup_runs=2, benchmark_runs=5)
        engine = ScoringEngine(profile=p_result)
        lat = engine._score_latency()
        assert 0 <= lat <= 100

    def test_score_inference_efficiency_ranges(self) -> None:
        hardware = detect_hardware()
        engine = ScoringEngine(hardware=hardware)
        eff = engine._score_inference_efficiency()
        assert 0 <= eff <= 100

    def test_score_suggestions_generation(self) -> None:
        hardware = detect_hardware()
        engine = ScoringEngine(hardware=hardware)
        suggestions = engine._generate_suggestions(40, 40, 40, 40, 40)
        assert isinstance(suggestions, list)
        assert len(suggestions) > 0

    def test_score_suggestions_high_scores(self) -> None:
        hardware = detect_hardware()
        engine = ScoringEngine(hardware=hardware)
        suggestions = engine._generate_suggestions(95, 95, 95, 95, 95)
        assert isinstance(suggestions, list)
        assert len(suggestions) > 0
