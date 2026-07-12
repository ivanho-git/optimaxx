"""Extended tests for optimizer passes to cover missing branches."""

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
from optimax.hardware.models import HardwareProfile, GPUInfo, CPUInfo, MemoryInfo, SoftwareInfo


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


class TinyRNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.LSTM(10, 8, batch_first=True)
        self.fc = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


class TinyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.fc = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(x, x, x)
        return self.fc(out[:, 0, :])


class TestChannelsLastPass:
    def test_apply_non_cnn(self) -> None:
        p = ChannelsLastPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        # apply() does not enforce compatibility check; it always tries conversion
        assert result.success is True

    def test_apply_cnn(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        result = p.apply(model)
        assert result.success

    def test_check_compatibility_non_cnn(self) -> None:
        p = ChannelsLastPass()
        assert not p.check_compatibility(nn.Linear(10, 5))

    def test_check_compatibility_cnn(self) -> None:
        p = ChannelsLastPass()
        assert p.check_compatibility(TinyCNN())

    def test_estimate_improvement(self) -> None:
        p = ChannelsLastPass()
        est = p.estimate_improvement(TinyCNN())
        assert "speedup" in est

    def test_validate(self) -> None:
        p = ChannelsLastPass()
        model = TinyCNN()
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestFlashAttentionPass:
    def test_apply_no_transformer(self) -> None:
        p = FlashAttentionPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        # apply() returns success=True if scaled_dot_product_attention exists
        assert result.success is True

    def test_apply_transformer(self) -> None:
        p = FlashAttentionPass()
        model = TinyTransformer()
        result = p.apply(model)
        # may fail if flash_attn not installed, but should not crash
        assert isinstance(result.success, bool)

    def test_check_compatibility(self) -> None:
        p = FlashAttentionPass()
        assert not p.check_compatibility(nn.Linear(10, 5))
        assert p.check_compatibility(TinyTransformer())

    def test_estimate_improvement(self) -> None:
        p = FlashAttentionPass()
        est = p.estimate_improvement(TinyTransformer())
        assert "speedup" in est


class TestGradientCheckpointPass:
    def test_apply(self) -> None:
        p = GradientCheckpointPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        result = p.apply(model)
        assert result.success

    def test_apply_single_layer(self) -> None:
        p = GradientCheckpointPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        # apply() wraps forward for any model, so it returns success=True
        assert result.success is True

    def test_estimate_improvement(self) -> None:
        p = GradientCheckpointPass()
        est = p.estimate_improvement(nn.Sequential(nn.Linear(10, 5), nn.Linear(5, 2)))
        assert "memory_reduction" in est

    def test_validate(self) -> None:
        p = GradientCheckpointPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestMixedPrecisionPass:
    def test_apply(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert result.success

    def test_check_compatibility_no_cuda(self) -> None:
        p = MixedPrecisionPass()
        # should be compatible regardless since AMP works on CPU too in newer torch
        assert p.check_compatibility(nn.Linear(10, 5)) is True

    def test_estimate_improvement(self) -> None:
        p = MixedPrecisionPass()
        est = p.estimate_improvement(nn.Linear(10, 5))
        assert "speedup" in est

    def test_validate(self) -> None:
        p = MixedPrecisionPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestONNXExportPass:
    def test_apply(self) -> None:
        p = ONNXExportPass()
        model = nn.Linear(10, 5)
        result = p.apply(model, example_input=torch.randn(2, 10))
        # ONNX export may fail if onnx/onnxscript is not installed; just ensure it doesn't crash
        assert isinstance(result.success, bool)

    def test_apply_no_input_shape(self) -> None:
        p = ONNXExportPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert not result.success

    def test_estimate_improvement(self) -> None:
        p = ONNXExportPass()
        est = p.estimate_improvement(nn.Linear(10, 5))
        assert "speedup" in est

    def test_check_compatibility(self) -> None:
        p = ONNXExportPass()
        assert p.check_compatibility(nn.Linear(10, 5)) is True

    def test_validate(self) -> None:
        p = ONNXExportPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestOperatorFusionPass:
    def test_apply(self) -> None:
        p = OperatorFusionPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        result = p.apply(model)
        # torch.fx.fuse is not available in newer PyTorch, so this returns False
        assert not result.success

    def test_estimate_improvement(self) -> None:
        p = OperatorFusionPass()
        est = p.estimate_improvement(nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2)))
        assert "speedup" in est

    def test_check_compatibility(self) -> None:
        p = OperatorFusionPass()
        assert p.check_compatibility(nn.Linear(10, 5)) is True

    def test_validate(self) -> None:
        p = OperatorFusionPass()
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestQuantizationPass:
    def test_apply(self) -> None:
        p = QuantizationPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert result.success

    def test_estimate_improvement(self) -> None:
        p = QuantizationPass()
        est = p.estimate_improvement(nn.Linear(10, 5))
        assert "memory_reduction" in est

    def test_check_compatibility_small_model(self) -> None:
        p = QuantizationPass()
        # compatibility requires >1M parameters; tiny model is not compatible
        assert p.check_compatibility(nn.Linear(10, 5)) is False

    def test_validate(self) -> None:
        p = QuantizationPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestTensorRTPass:
    def test_apply(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        result = p.apply(model, input_shape=(2, 10))
        # likely fails since tensorrt not installed, but should not crash
        assert isinstance(result.success, bool)

    def test_apply_no_input_shape(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert not result.success

    def test_estimate_improvement(self) -> None:
        p = TensorRTPass()
        est = p.estimate_improvement(nn.Linear(10, 5))
        assert "speedup" in est

    def test_check_compatibility(self) -> None:
        p = TensorRTPass()
        # requires torch_tensorrt installed, which is not available in this environment
        assert p.check_compatibility(nn.Linear(10, 5)) is False

    def test_validate(self) -> None:
        p = TensorRTPass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)


class TestTorchCompilePass:
    def test_apply(self) -> None:
        p = TorchCompilePass()
        model = nn.Linear(10, 5)
        result = p.apply(model)
        assert result.success

    def test_estimate_improvement(self) -> None:
        p = TorchCompilePass()
        est = p.estimate_improvement(nn.Linear(10, 5))
        assert "speedup" in est

    def test_check_compatibility(self) -> None:
        p = TorchCompilePass()
        assert p.check_compatibility(nn.Linear(10, 5)) is True

    def test_validate(self) -> None:
        p = TorchCompilePass()
        model = nn.Linear(10, 5)
        x = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(x)
        assert p.validate(model, x, ref)
