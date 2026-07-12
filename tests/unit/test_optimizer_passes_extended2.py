"""Additional tests to cover error handling and validation paths in optimizer passes."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer.passes.channels_last import ChannelsLastPass
from optimax.optimizer.passes.flash_attention import FlashAttentionPass
from optimax.optimizer.passes.gradient_checkpoint import GradientCheckpointPass
from optimax.optimizer.passes.mixed_precision import MixedPrecisionPass
from optimax.optimizer.passes.onnx_export import ONNXExportPass
from optimax.optimizer.passes.operator_fusion import OperatorFusionPass
from optimax.optimizer.passes.quantization import QuantizationPass
from optimax.optimizer.passes.tensorrt import TensorRTPass
from optimax.optimizer.passes.torch_compile import TorchCompilePass


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class BadModel(nn.Module):
    """Model that produces NaN."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([float("nan")])


class ExplodingModel(nn.Module):
    """Model that raises an exception."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("boom")


class TestChannelsLastExtended:
    def test_validate_with_reference(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_channels_last_input(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        x = torch.randn(1, 3, 32, 32).to(memory_format=torch.channels_last)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_non_4d_input(self) -> None:
        p = ChannelsLastPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU())
        # apply channels_last to non-4D model (should still work)
        result = p.apply(model)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(result.model, x, ref)

    def test_validate_with_mismatch(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        x = torch.randn(1, 3, 32, 32)
        ref = torch.zeros(1, 2)  # Wrong shape
        assert not p.validate(model, x, ref)

    def test_validate_nan_output(self) -> None:
        p = ChannelsLastPass()
        model = BadModel()
        x = torch.randn(1, 3, 32, 32)
        assert not p.validate(model, x)

    def test_validate_exception(self) -> None:
        p = ChannelsLastPass()
        model = ExplodingModel()
        x = torch.randn(1, 3, 32, 32)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_apply_exception(self) -> None:
        # Not easily triggerable since to(memory_format=) rarely fails
        p = ChannelsLastPass()
        model = TinyCNN()
        result = p.apply(model)
        assert result.success


class TestFlashAttentionExtended:
    def test_validate_with_reference(self) -> None:
        p = FlashAttentionPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_nan_output(self) -> None:
        p = FlashAttentionPass()
        model = BadModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_exception(self) -> None:
        p = FlashAttentionPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_with_tolerance(self) -> None:
        p = FlashAttentionPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x) + 1.0
        assert not p.validate(model, x, ref)

    def test_rollback(self) -> None:
        p = FlashAttentionPass()
        model = nn.Linear(10, 5)
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_replace_attention_modules(self) -> None:
        p = FlashAttentionPass()
        model = nn.Linear(10, 5)
        # Should not crash even if no attention modules
        p._replace_attention_modules(model)


class TestGradientCheckpointExtended:
    def test_validate_with_reference(self) -> None:
        p = GradientCheckpointPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_exception(self) -> None:
        p = GradientCheckpointPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = GradientCheckpointPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_estimate_improvement_memory_goal(self) -> None:
        p = GradientCheckpointPass()
        est = p.estimate_improvement(nn.Sequential(nn.Linear(10, 5), nn.Linear(5, 2)), goal="memory")
        assert est["memory_reduction"] == 0.5


class TestMixedPrecisionExtended:
    def test_validate_with_reference(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_nan_output(self) -> None:
        p = MixedPrecisionPass()
        model = BadModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_exception(self) -> None:
        p = MixedPrecisionPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_with_tolerance(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x) + 1.0
        assert not p.validate(model, x, ref)

    def test_rollback(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_apply_exception(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert result.success

    def test_estimate_improvement_memory_goal(self) -> None:
        p = MixedPrecisionPass()
        est = p.estimate_improvement(nn.Linear(10, 5), goal="memory")
        assert "speedup" in est


class TestONNXExportExtended:
    def test_validate_with_reference(self) -> None:
        p = ONNXExportPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_exception(self) -> None:
        p = ONNXExportPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = ONNXExportPass()
        model = nn.Linear(10, 5)
        # rollback is no-op for ONNXExportPass
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)


class TestOperatorFusionExtended:
    def test_validate_with_reference(self) -> None:
        p = OperatorFusionPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_nan_output(self) -> None:
        p = OperatorFusionPass()
        model = BadModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_exception(self) -> None:
        p = OperatorFusionPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = OperatorFusionPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_estimate_improvement_large_model(self) -> None:
        p = OperatorFusionPass()
        model = nn.Sequential(*[nn.Linear(10, 10) for _ in range(60)])
        est = p.estimate_improvement(model)
        assert est["speedup"] == 1.15


class TestQuantizationExtended:
    def test_validate_with_reference(self) -> None:
        p = QuantizationPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_exception(self) -> None:
        p = QuantizationPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = QuantizationPass()
        model = nn.Linear(10, 5)
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_apply_unsupported_dtype(self) -> None:
        p = QuantizationPass()
        model = nn.Linear(10, 5)
        result = p.apply(model, dtype="fp16")
        assert not result.success

    def test_estimate_improvement_gpu(self) -> None:
        p = QuantizationPass()
        from optimax.hardware.models import HardwareProfile, CPUInfo, GPUInfo, MemoryInfo, SoftwareInfo
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024)],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        est = p.estimate_improvement(nn.Linear(10, 5), hardware=hw)
        assert est["speedup"] == 1.1


class TestTensorRTExtended:
    def test_validate_with_reference(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_exception(self) -> None:
        p = TensorRTPass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_apply_with_example_input(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        result = p.apply(model, example_input=torch.randn(2, 10))
        # will fail because torch_tensorrt not installed
        assert not result.success

    def test_estimate_improvement_memory_goal(self) -> None:
        p = TensorRTPass()
        est = p.estimate_improvement(nn.Linear(10, 5), goal="memory")
        assert "speedup" in est


class TestTorchCompileExtended:
    def test_validate_with_reference(self) -> None:
        p = TorchCompilePass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)

    def test_validate_nan_output(self) -> None:
        p = TorchCompilePass()
        model = BadModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_validate_exception(self) -> None:
        p = TorchCompilePass()
        model = ExplodingModel()
        x = torch.randn(2, 10)
        assert not p.validate(model, x)

    def test_rollback(self) -> None:
        p = TorchCompilePass()
        model = nn.Linear(10, 5)
        p._save_state(model)
        restored = p.rollback(model)
        assert isinstance(restored, nn.Module)

    def test_estimate_improvement_memory_goal(self) -> None:
        p = TorchCompilePass()
        est = p.estimate_improvement(nn.Linear(10, 5), goal="memory")
        assert "speedup" in est
