"""Tests to cover the intelligent pipeline path."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer import optimize
from optimax.optimizer.pipeline import OptimizationPipeline
from optimax.config import Config
from optimax.hardware import detect_hardware


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestPipelineIntelligentPath:
    """Cover intelligent pipeline branches."""

    def test_optimize_with_input_fn_latency(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_memory(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="memory", input_fn=input_fn, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_throughput(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="throughput", input_fn=input_fn, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_balanced(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="balanced", input_fn=input_fn, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_all_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes="all")
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_auto_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes=None)
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_return_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes=["mixed_precision"], return_full_result=True)
        from optimax.optimizer.result import OptimizationResult
        assert isinstance(result, OptimizationResult)

    def test_optimize_with_input_fn_device(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        device = torch.device("cpu")
        result = optimize(model, goal="latency", input_fn=input_fn, device=device, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_tolerance(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, tolerance={"rtol": 1e-2, "atol": 1e-3}, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_input_fn_no_validate(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, validate=False, passes=["mixed_precision"])
        assert isinstance(result, nn.Module)

    def test_pipeline_with_input_fn(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        hw = detect_hardware()
        pipeline = OptimizationPipeline(config=Config(), hardware=hw)
        result = pipeline.run(model=model, input_fn=input_fn, goal="latency")
        assert isinstance(result, nn.Module)

    def test_pipeline_with_input_fn_return_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        hw = detect_hardware()
        pipeline = OptimizationPipeline(config=Config(), hardware=hw)
        result = pipeline.run(model=model, input_fn=input_fn, goal="latency", return_full_result=True)
        from optimax.optimizer.result import OptimizationResult
        assert isinstance(result, OptimizationResult)

    def test_optimize_with_failing_pass(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes=["nonexistent"])
        assert isinstance(result, nn.Module)

    def test_optimize_with_failing_pass(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(model, goal="latency", input_fn=input_fn, passes=["nonexistent"])
        assert isinstance(result, nn.Module)
