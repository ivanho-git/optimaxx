"""Tests for the optimization engine."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer import PassRegistry, OptimizationPass, PassResult, Optimizer, optimize
from optimax.optimizer.passes import (
    TorchCompilePass,
    MixedPrecisionPass,
    FlashAttentionPass,
    QuantizationPass,
    OperatorFusionPass,
    GradientCheckpointPass,
    ONNXExportPass,
    TensorRTPass,
)


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestPassRegistry:
    """Test suite for pass registry."""

    def test_list_passes(self) -> None:
        passes = PassRegistry.list_passes()
        assert "torch_compile" in passes
        assert "mixed_precision" in passes

    def test_get_pass(self) -> None:
        cls = PassRegistry.get("torch_compile")
        assert cls is not None
        assert cls.name == "torch_compile"

    def test_create_pass(self) -> None:
        instance = PassRegistry.create("torch_compile")
        assert isinstance(instance, TorchCompilePass)

    def test_unknown_pass(self) -> None:
        assert PassRegistry.get("unknown") is None
        assert PassRegistry.create("unknown") is None


class TestTorchCompilePass:
    """Test suite for TorchCompilePass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = TorchCompilePass()
        result = pass_instance.apply(model)
        assert isinstance(result, PassResult)
        assert result.success or "failed" in result.message.lower()

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = TorchCompilePass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestMixedPrecisionPass:
    """Test suite for MixedPrecisionPass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = MixedPrecisionPass()
        result = pass_instance.apply(model, dtype="fp16")
        assert result.success
        assert result.model is not None
        assert result.metrics["dtype"] == "fp16"

    def test_validate(self) -> None:
        model = SimpleModel().half()
        pass_instance = MixedPrecisionPass()
        example = torch.randn(2, 10).half()
        assert pass_instance.validate(model, example) is True

    def test_rollback(self) -> None:
        model = SimpleModel()
        pass_instance = MixedPrecisionPass()
        pass_instance._save_state(model)
        result = pass_instance.apply(model, dtype="fp16")
        restored = pass_instance.rollback(result.model)
        assert isinstance(restored, nn.Module)


class TestFlashAttentionPass:
    """Test suite for FlashAttentionPass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = FlashAttentionPass()
        result = pass_instance.apply(model)
        assert isinstance(result, PassResult)

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = FlashAttentionPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestQuantizationPass:
    """Test suite for QuantizationPass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = QuantizationPass()
        result = pass_instance.apply(model, dtype="int8")
        assert isinstance(result, PassResult)
        assert result.success or "failed" in result.message.lower()

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = QuantizationPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestOperatorFusionPass:
    """Test suite for OperatorFusionPass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = OperatorFusionPass()
        result = pass_instance.apply(model)
        assert isinstance(result, PassResult)

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = OperatorFusionPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestGradientCheckpointPass:
    """Test suite for GradientCheckpointPass."""

    def test_apply(self) -> None:
        model = SimpleModel()
        pass_instance = GradientCheckpointPass()
        result = pass_instance.apply(model)
        assert isinstance(result, PassResult)
        assert result.success

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = GradientCheckpointPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestONNXExportPass:
    """Test suite for ONNXExportPass."""

    def test_apply_without_example_input(self) -> None:
        model = SimpleModel()
        pass_instance = ONNXExportPass()
        result = pass_instance.apply(model)
        assert not result.success
        assert "requires example_input" in result.message

    def test_apply_with_example_input(self, tmp_path) -> None:
        try:
            import onnx  # noqa: F401
        except ImportError:
            pytest.skip("onnx not installed")
        model = SimpleModel()
        pass_instance = ONNXExportPass()
        example = torch.randn(2, 10)
        path = str(tmp_path / "model.onnx")
        result = pass_instance.apply(model, example_input=example, path=path)
        assert result.success
        assert path in result.message

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = ONNXExportPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True


class TestOptimizer:
    """Test suite for Optimizer."""

    def test_optimize_with_explicit_passes(self) -> None:
        model = SimpleModel()
        optimizer = Optimizer()
        example = torch.randn(2, 10)
        optimized, results = optimizer.optimize(model, passes=["mixed_precision"], example_input=example)
        assert isinstance(optimized, nn.Module)
        assert len(results) == 1
        assert results[0].pass_name == "mixed_precision"

    def test_optimize_with_unknown_pass(self) -> None:
        model = SimpleModel()
        optimizer = Optimizer()
        example = torch.randn(2, 10)
        optimized, results = optimizer.optimize(model, passes=["unknown_pass"], example_input=example)
        assert not results[0].success

    def test_optimize_with_auto_passes(self) -> None:
        model = SimpleModel()
        optimizer = Optimizer()
        example = torch.randn(2, 10)
        optimized, results = optimizer.optimize(model, example_input=example)
        assert isinstance(optimized, nn.Module)
        assert len(results) > 0

    def test_optimize_convenience(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        input_fn = lambda: torch.randn(2, 10)
        optimized = optimize(
            model,
            goal="latency",
            passes=["mixed_precision"],
            example_input=example,
            input_fn=input_fn,
        )
        assert isinstance(optimized, torch.nn.Module)

    def test_optimize_convenience_with_full_result(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        input_fn = lambda: torch.randn(2, 10)
        result = optimize(
            model,
            goal="latency",
            passes=["mixed_precision"],
            example_input=example,
            input_fn=input_fn,
            return_full_result=True,
        )
        from optimax.optimizer.result import OptimizationResult
        assert isinstance(result, OptimizationResult)
        assert isinstance(result.optimized_model, torch.nn.Module)
        assert result.original_latency_ms > 0
        assert result.optimized_latency_ms > 0
        assert result.speedup > 0

    def test_optimize_legacy_mode_without_input_fn(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        optimized = optimize(model, goal="latency", passes=["mixed_precision"], example_input=example)
        # Legacy mode returns a tuple (model, results)
        assert isinstance(optimized, tuple)
        assert isinstance(optimized[0], torch.nn.Module)
        assert len(optimized[1]) > 0

    def test_pass_result_to_dict(self) -> None:
        result = PassResult(success=True, pass_name="test", message="ok", metrics={"x": 1})
        d = result.to_dict()
        assert d["success"] is True
        assert d["metrics"]["x"] == 1


class TestTensorRTPass:
    """Test suite for TensorRTPass."""

    def test_apply_without_example_input(self) -> None:
        model = SimpleModel()
        pass_instance = TensorRTPass()
        result = pass_instance.apply(model)
        assert not result.success
        assert "requires example_input" in result.message

    def test_apply_with_example_input(self) -> None:
        model = SimpleModel()
        pass_instance = TensorRTPass()
        example = torch.randn(2, 10)
        result = pass_instance.apply(model, example_input=example)
        # Will likely fail due to missing torch_tensorrt, but should handle gracefully
        assert isinstance(result, PassResult)

    def test_validate(self) -> None:
        model = SimpleModel()
        pass_instance = TensorRTPass()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True
