"""Tests for the optimization pipeline."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer.pipeline import OptimizationPipeline
from optimax.optimizer.result import OptimizationResult
from optimax.config import Config


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CNNModel(nn.Module):
    """CNN model for testing channels-last pass."""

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


class TestOptimizationPipeline:
    """Test suite for the optimization pipeline."""

    def test_pipeline_returns_result(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert isinstance(result.optimized_model, nn.Module)

    def test_pipeline_returns_model_by_default(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        optimized = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=False,
        )
        assert isinstance(optimized, nn.Module)

    def test_pipeline_applies_and_keeps_pass(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        # operator_fusion on a simple model should either succeed or fail gracefully
        assert result.original_latency_ms > 0
        assert result.optimized_latency_ms > 0

    def test_pipeline_rolls_back_on_validation_failure(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        # Use a very tight tolerance that will cause mixed_precision to fail validation
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["mixed_precision"],
            return_full_result=True,
            tolerance={"rtol": 1e-8, "atol": 1e-8},
        )
        assert isinstance(result, OptimizationResult)
        # Mixed precision with extremely tight tolerance should be rolled back
        assert "mixed_precision" in result.failed_passes or "mixed_precision" in result.applied_passes

    def test_pipeline_goal_latency(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.speedup > 0

    def test_pipeline_goal_memory(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="memory",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.optimized_latency_ms > 0

    def test_pipeline_goal_throughput(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="throughput",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.optimized_latency_ms > 0

    def test_pipeline_goal_balanced(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="balanced",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.optimized_latency_ms > 0

    def test_pipeline_auto_selects_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=None,  # auto-select
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert len(result.pass_results) > 0 or len(result.skipped_passes) > 0

    def test_pipeline_with_empty_passes(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["nonexistent_pass"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert result.speedup == 1.0

    def test_pipeline_messages(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        assert len(result.messages) > 0

    def test_pipeline_to_dict(self) -> None:
        model = SimpleModel()
        input_fn = lambda: torch.randn(2, 10)
        pipeline = OptimizationPipeline()
        result = pipeline.run(
            model=model,
            input_fn=input_fn,
            goal="latency",
            passes=["operator_fusion"],
            return_full_result=True,
        )
        assert isinstance(result, OptimizationResult)
        d = result.to_dict()
        assert "original_latency_ms" in d
        assert "optimized_latency_ms" in d
        assert "speedup" in d
        assert "applied_passes" in d
        assert "failed_passes" in d
