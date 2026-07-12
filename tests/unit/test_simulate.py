"""Tests for the Simulation Engine."""

import pytest
import torch
import torch.nn as nn

from optimax.simulate.engine import SimulationEngine, SimulationResult, simulate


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


class SimpleLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _linear_input() -> torch.Tensor:
    return torch.randn(2, 10)


class TestSimulationResult:
    def test_result_creation(self) -> None:
        result = SimulationResult(
            name="AMP", estimated_speedup=1.8, estimated_memory_mb=256.0,
            estimated_latency_ms=5.0, accuracy_risk="low", confidence=0.85,
            reasoning="Tensor cores available",
        )
        assert result.name == "AMP"
        assert result.estimated_speedup == 1.8

    def test_result_to_dict(self) -> None:
        result = SimulationResult(
            name="Compile", estimated_speedup=1.3, estimated_memory_mb=None,
            estimated_latency_ms=None, accuracy_risk="none", confidence=0.8,
            reasoning="torch.compile fusion",
        )
        d = result.to_dict()
        assert d["name"] == "Compile"
        assert d["estimated_speedup"] == 1.3


class TestSimulationEngine:
    def test_init_default(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        assert engine.model is model

    def test_init_with_input_fn(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        assert engine.input_fn is _linear_input

    def test_init_device_from_params(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input)
        assert engine.device is not None

    def test_get_input_default(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, device=torch.device("cpu"))
        tensor = engine._get_input()
        assert isinstance(tensor, torch.Tensor)

    def test_get_input_custom_fn(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        tensor = engine._get_input()
        assert tensor.shape == (2, 10)

    def test_profile_baseline(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        latency, memory = engine._profile_baseline()
        assert latency > 0
        assert memory is None

    def test_profile_baseline_cached(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        lat1, _ = engine._profile_baseline()
        lat2, _ = engine._profile_baseline()
        assert lat1 == lat2

    def test_estimate_amp_cpu(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_amp()
        assert result.name == "AMP"
        assert result.estimated_speedup >= 1.0
        # AMP estimation depends on detected hardware, not current device
        assert result.accuracy_risk in ("none", "low")
        assert isinstance(result.confidence, float)

    def test_estimate_compile(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_compile()
        assert result.name == "Compile"
        assert result.estimated_speedup >= 1.0
        assert result.accuracy_risk == "none"

    def test_estimate_compile_cuda_graphs_cpu(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_compile_cuda_graphs()
        assert result.name == "Compile+CUDA Graphs"
        if not torch.cuda.is_available():
            assert result.estimated_speedup == 1.0
            assert result.confidence == 0.0

    def test_estimate_amp_compile(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_amp_compile()
        assert result.name == "AMP+Compile"
        assert result.estimated_speedup >= 1.0
        assert result.accuracy_risk == "low"

    def test_estimate_amp_tf32(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_amp_tf32()
        assert result.name == "AMP+TF32"
        assert result.estimated_speedup >= 1.0

    def test_estimate_amp_compile_tf32(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_amp_compile_tf32()
        assert result.name == "AMP+Compile+TF32"
        assert result.estimated_speedup >= 1.0

    def test_estimate_channels_last_linear(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_channels_last()
        assert result.name == "Channels Last"
        assert result.estimated_speedup == 1.0
        assert "No Conv2d" in result.reasoning

    def test_estimate_channels_last_conv(self) -> None:
        conv_input = lambda: torch.randn(1, 3, 32, 32)
        model = SimpleConvModel()
        engine = SimulationEngine(model=model, input_fn=conv_input, device=torch.device("cpu"))
        result = engine._estimate_channels_last()
        assert result.name == "Channels Last"
        assert result.estimated_speedup >= 1.0

    def test_estimate_quantize(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        result = engine._estimate_quantize()
        assert result.name == "INT8 Quantize"
        assert result.estimated_speedup >= 1.0
        assert result.accuracy_risk == "medium"

    def test_simulate(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        results = engine.simulate()
        assert len(results) >= 5
        for i in range(len(results) - 1):
            assert results[i].estimated_speedup >= results[i + 1].estimated_speedup

    def test_generate_report(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        results = engine.simulate()
        report = engine.generate_report(results)
        assert "Optimization Simulation Report" in report
        assert "Baseline" in report
        assert "Recommended optimizations" in report

    def test_convenience_function(self) -> None:
        model = SimpleLinearModel()
        results = simulate(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        assert isinstance(results, list)
        assert len(results) >= 5

    def test_convenience_function_with_input_fn(self) -> None:
        model = SimpleLinearModel()
        results = simulate(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        assert isinstance(results, list)

    def test_all_results_have_reasoning(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        results = engine.simulate()
        for r in results:
            assert r.reasoning
            assert len(r.reasoning) > 0

    def test_all_results_have_confidence(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        results = engine.simulate()
        for r in results:
            assert 0 <= r.confidence <= 1

    def test_latency_non_negative(self) -> None:
        model = SimpleLinearModel()
        engine = SimulationEngine(model=model, input_fn=_linear_input, device=torch.device("cpu"))
        results = engine.simulate()
        for r in results:
            if r.estimated_latency_ms is not None:
                assert r.estimated_latency_ms >= 0
