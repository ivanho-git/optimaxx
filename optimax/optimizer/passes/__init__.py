"""Optimization passes for Optimax."""

from optimax.optimizer.passes.channels_last import ChannelsLastPass
from optimax.optimizer.passes.torch_compile import TorchCompilePass
from optimax.optimizer.passes.mixed_precision import MixedPrecisionPass
from optimax.optimizer.passes.flash_attention import FlashAttentionPass
from optimax.optimizer.passes.quantization import QuantizationPass
from optimax.optimizer.passes.operator_fusion import OperatorFusionPass
from optimax.optimizer.passes.gradient_checkpoint import GradientCheckpointPass
from optimax.optimizer.passes.onnx_export import ONNXExportPass
from optimax.optimizer.passes.tensorrt import TensorRTPass

__all__ = [
    "ChannelsLastPass",
    "TorchCompilePass",
    "MixedPrecisionPass",
    "FlashAttentionPass",
    "QuantizationPass",
    "OperatorFusionPass",
    "GradientCheckpointPass",
    "ONNXExportPass",
    "TensorRTPass",
]
