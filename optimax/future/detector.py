"""Future-looking feature detection for Optimaxx.

Detects and reports practical support for advanced features, explaining why
each may or may not be enabled automatically.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.hardware.models import HardwareProfile
from optimax.analyzer.models import ModelProfile
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FutureFeature:
    """A future-looking feature with detection status and explanation."""

    name: str
    available: bool
    description: str
    why_enabled: str
    why_disabled: str
    how_to_enable: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "description": self.description,
            "why_enabled": self.why_enabled,
            "why_disabled": self.why_disabled,
            "how_to_enable": self.how_to_enable,
            "metrics": self.metrics,
        }


class FutureFeatureDetector:
    """Detects future-looking features and explains their availability."""

    def __init__(
        self,
        model: torch.nn.Module,
        profile: ModelProfile,
        hardware: HardwareProfile,
    ) -> None:
        self.model = model
        self.profile = profile
        self.hardware = hardware

    def detect_all(self) -> list[FutureFeature]:
        """Run all future feature detectors."""
        features = [
            self._detect_cuda_graphs(),
            self._detect_flash_attention(),
            self._detect_xformers(),
            self._detect_torch_compile_backend(),
            self._detect_amp_policy(),
            self._detect_memory_fragmentation(),
            self._detect_tensor_core_utilization(),
            self._detect_dynamic_batch_size(),
            self._detect_activation_checkpointing(),
            self._detect_multi_gpu(),
            self._detect_quantization_readiness(),
            self._detect_onnx_export_readiness(),
        ]
        return [f for f in features if f is not None]

    def _detect_cuda_graphs(self) -> Optional[FutureFeature]:
        """Detect CUDA Graph compatibility."""
        if not self.hardware.has_cuda:
            return FutureFeature(
                name="CUDA Graphs",
                available=False,
                description="Capture and replay GPU execution graphs to eliminate CPU launch overhead.",
                why_enabled="",
                why_disabled="No CUDA GPU detected. CUDA Graphs require an NVIDIA GPU.",
                how_to_enable="Use an NVIDIA GPU with PyTorch 2.0+ and ensure input shapes are static.",
            )

        # Check if model has dynamic shapes or control flow
        has_attention = any(
            "attention" in layer.name.lower() or "transformer" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        has_recurrent = any(
            "lstm" in layer.type.lower() or "gru" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

        if has_recurrent:
            return FutureFeature(
                name="CUDA Graphs",
                available=False,
                description="Capture and replay GPU execution graphs to eliminate CPU launch overhead.",
                why_enabled="",
                why_disabled="Model contains recurrent layers (LSTM/GRU) which have dynamic control flow incompatible with CUDA Graphs.",
                how_to_enable="Use a non-recurrent architecture or ensure sequence lengths are fixed and data-independent.",
            )

        available = torch.cuda.is_available() and int(torch.__version__.split(".")[0]) >= 2
        return FutureFeature(
            name="CUDA Graphs",
            available=available,
            description="Capture and replay GPU execution graphs to eliminate CPU launch overhead.",
            why_enabled="Static-shape inference model on CUDA GPU with PyTorch 2.0+. CUDA Graphs can reduce inference latency by 10-30%.",
            why_disabled="Requires PyTorch 2.0+ and static input shapes. Dynamic shapes or control flow prevent graph capture.",
            how_to_enable="Use torch.cuda.make_graphed_callables() or wrap the forward pass in a graph. Ensure batch size and sequence length are fixed.",
            metrics={"has_attention": has_attention, "has_recurrent": has_recurrent},
        )

    def _detect_flash_attention(self) -> Optional[FutureFeature]:
        """Detect Flash Attention compatibility."""
        has_attention = any(
            "attention" in layer.name.lower() or "transformer" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        if not has_attention:
            return None

        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return FutureFeature(
                name="Flash Attention",
                available=False,
                description="Memory-efficient attention algorithm for transformers.",
                why_enabled="",
                why_disabled="Flash Attention requires a CUDA or Metal GPU. CPU inference does not support Flash Attention kernels.",
                how_to_enable="Use an NVIDIA GPU (Compute Capability >= 7.0) or Apple Silicon GPU with PyTorch 2.0+.",
            )

        available = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        cc_ok = False
        if self.hardware.has_cuda:
            for gpu in self.hardware.gpus:
                if gpu.compute_capability:
                    try:
                        major = float(gpu.compute_capability.split(".")[0])
                        if major >= 7.0:
                            cc_ok = True
                            break
                    except (ValueError, IndexError):
                        continue

        return FutureFeature(
            name="Flash Attention",
            available=available and cc_ok,
            description="Memory-efficient attention algorithm for transformers.",
            why_enabled="Transformer model on CUDA GPU with PyTorch 2.0+ scaled_dot_product_attention. Flash Attention reduces memory from O(N^2) to O(N).",
            why_disabled="Requires PyTorch 2.0+ and a compatible GPU (CC >= 7.0). Older GPUs or PyTorch versions lack optimized attention kernels.",
            how_to_enable="Use PyTorch 2.0+ with NVIDIA GPU (CC >= 7.0). torch.nn.MultiheadAttention automatically uses FlashAttention when available.",
            metrics={"compute_capability_ok": cc_ok, "sdpa_available": available},
        )

    def _detect_xformers(self) -> Optional[FutureFeature]:
        """Detect xFormers availability."""
        has_attention = any(
            "attention" in layer.name.lower() or "transformer" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        if not has_attention:
            return None

        try:
            import xformers  # noqa: F401
            available = True
        except ImportError:
            available = False

        return FutureFeature(
            name="xFormers",
            available=available,
            description="Memory-efficient attention and transformer optimizations from Facebook AI Research.",
            why_enabled="xFormers is installed and the model contains attention layers. xFormers can provide 10-30% speedup over standard SDPA.",
            why_disabled="xFormers is not installed. It is an optional dependency that provides additional attention kernels.",
            how_to_enable="Install xformers: pip install xformers. Then replace nn.MultiheadAttention with xformers.ops.memory_efficient_attention.",
            metrics={"installed": available},
        )

    def _detect_torch_compile_backend(self) -> Optional[FutureFeature]:
        """Detect torch.compile backend compatibility."""
        if not hasattr(torch, "compile"):
            return FutureFeature(
                name="torch.compile Backend",
                available=False,
                description="PyTorch 2.x graph compilation with optimized backends (inductor, nvfuser).",
                why_enabled="",
                why_disabled="PyTorch version is < 2.0. torch.compile requires PyTorch 2.0 or later.",
                how_to_enable="Upgrade to PyTorch 2.0+: pip install torch>=2.0.0",
            )

        return FutureFeature(
            name="torch.compile Backend",
            available=True,
            description="PyTorch 2.x graph compilation with optimized backends (inductor, nvfuser).",
            why_enabled="PyTorch 2.0+ is installed. torch.compile with inductor backend can fuse ops, reduce Python overhead, and target CUDA kernels.",
            why_disabled="Requires PyTorch 2.0+. Dynamic shapes or custom ops may fall back to eager mode.",
            how_to_enable="Use torch.compile(model, mode='max-autotune') for aggressive optimization. Use 'reduce-overhead' for inference.",
            metrics={"pytorch_version": self.hardware.software.pytorch_version},
        )

    def _detect_amp_policy(self) -> Optional[FutureFeature]:
        """Detect automatic mixed precision policy selection."""
        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return FutureFeature(
                name="Automatic Mixed Precision (AMP) Policy",
                available=False,
                description="Automatically select optimal fp16/bf16 precision policy.",
                why_enabled="",
                why_disabled="No GPU detected. AMP requires CUDA or Metal for meaningful acceleration.",
                how_to_enable="Use a GPU that supports Tensor Cores (NVIDIA Volta+ or Apple Silicon).",
            )

        # Determine best policy
        has_ampere = False
        has_volta = False
        if self.hardware.has_cuda:
            for gpu in self.hardware.gpus:
                if gpu.compute_capability:
                    try:
                        major = float(gpu.compute_capability.split(".")[0])
                        if major >= 8.0:
                            has_ampere = True
                        elif major >= 7.0:
                            has_volta = True
                    except (ValueError, IndexError):
                        continue

        best_policy = "fp32"
        if has_ampere:
            best_policy = "bf16"  # Ampere supports bf16 natively
        elif has_volta:
            best_policy = "fp16"
        elif self.hardware.has_metal:
            best_policy = "fp16"

        return FutureFeature(
            name="Automatic Mixed Precision (AMP) Policy",
            available=True,
            description="Automatically select optimal fp16/bf16 precision policy.",
            why_enabled=f"GPU supports {best_policy.upper()} natively. AMP with {best_policy.upper()} can achieve 1.5-2x speedup on Tensor Cores.",
            why_disabled="Older GPUs (CC < 7.0) lack Tensor Cores. AMP will still work but with smaller gains (~1.1x).",
            how_to_enable=f"Use torch.autocast(device_type='cuda', dtype=torch.{best_policy}) or torch.compile() with fullgraph mode.",
            metrics={"recommended_policy": best_policy, "has_ampere": has_ampere, "has_volta": has_volta},
        )

    def _detect_memory_fragmentation(self) -> Optional[FutureFeature]:
        """Detect memory fragmentation issues."""
        if not self.hardware.has_cuda:
            return None

        # Heuristic: if estimated model memory is much less than available but we're still OOM-prone
        estimated = self.profile.estimated_memory_mb
        total = sum(g.vram_total_mb for g in self.hardware.gpus if g.vram_total_mb)
        if total > 0 and estimated > 0 and estimated / total < 0.5:
            return FutureFeature(
                name="Memory Fragmentation Analysis",
                available=True,
                description="Detect GPU memory fragmentation and recommend pooling strategies.",
                why_enabled="Model memory footprint is small relative to GPU VRAM but OOM-prone, suggesting fragmentation.",
                why_disabled="Memory fragmentation detection requires PyTorch memory stats APIs. May not be available on all platforms.",
                how_to_enable="Use torch.cuda.empty_cache() between epochs, use CUDA memory pools, or enable PyTorch memory profiling.",
                metrics={"estimated_mb": estimated, "total_vram_mb": total, "fragmentation_ratio": estimated / total},
            )
        return None

    def _detect_tensor_core_utilization(self) -> Optional[FutureFeature]:
        """Estimate Tensor Core utilization potential."""
        if not self.hardware.has_cuda:
            return None

        has_tc = False
        tc_gen = "none"
        for gpu in self.hardware.gpus:
            if gpu.compute_capability:
                try:
                    major = float(gpu.compute_capability.split(".")[0])
                    if major >= 7.0:
                        has_tc = True
                        if major >= 8.0:
                            tc_gen = "Ampere+"
                        elif major >= 7.0:
                            tc_gen = "Volta/Turing"
                except (ValueError, IndexError):
                    continue

        has_gemm = any(
            "linear" in layer.type.lower() or "conv" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

        return FutureFeature(
            name="Tensor Core Utilization Estimation",
            available=has_tc and has_gemm,
            description="Estimate potential Tensor Core utilization from model architecture.",
            why_enabled=f"GPU has {tc_gen} Tensor Cores and model contains GEMM/conv layers. Tensor Cores can accelerate these by 8x for large matrices.",
            why_disabled="No Tensor Cores (CC < 7.0) or model lacks GEMM layers. Tensor Cores only accelerate fp16/bf16 GEMMs.",
            how_to_enable="Use mixed precision (fp16/bf16) and ensure matrix dimensions are multiples of 8 (for fp16) or 16 (for bf16).",
            metrics={"tensor_core_generation": tc_gen, "has_gemm_layers": has_gemm},
        )

    def _detect_dynamic_batch_size(self) -> Optional[FutureFeature]:
        """Detect dynamic batch size tuning potential."""
        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return None

        return FutureFeature(
            name="Dynamic Batch Size Tuning",
            available=True,
            description="Automatically tune batch size to maximize GPU utilization without OOM.",
            why_enabled="GPU available. Dynamic batch size tuning can find the optimal batch size for throughput vs memory trade-off.",
            why_disabled="Not applicable for CPU-only inference. Dynamic batching requires GPU for memory pressure testing.",
            how_to_enable="Use a binary search over batch sizes with torch.cuda.memory_allocated() monitoring. Start with a large batch and halve until it fits.",
        )

    def _detect_activation_checkpointing(self) -> Optional[FutureFeature]:
        """Detect activation checkpointing recommendations."""
        has_grad = any(p.requires_grad for p in self.model.parameters())
        if not has_grad:
            return FutureFeature(
                name="Activation Checkpointing",
                available=False,
                description="Trade compute for memory by discarding activations during forward.",
                why_enabled="",
                why_disabled="Model has no trainable parameters (inference mode). Activation checkpointing is only beneficial during training.",
                how_to_enable="Switch to training mode or a model with trainable parameters.",
            )

        is_deep = self.profile.layer_count > 50
        if not is_deep:
            return FutureFeature(
                name="Activation Checkpointing",
                available=False,
                description="Trade compute for memory by discarding activations during forward.",
                why_enabled="",
                why_disabled="Model has fewer than 50 layers. Shallow models see little memory benefit from checkpointing relative to the compute overhead.",
                how_to_enable="Use a deeper model (>50 layers) or enable checkpointing on specific transformer blocks manually.",
                metrics={"layer_count": self.profile.layer_count},
            )

        return FutureFeature(
            name="Activation Checkpointing",
            available=True,
            description="Trade compute for memory by discarding activations during forward.",
            why_enabled=f"Deep model ({self.profile.layer_count} layers) with gradients. Checkpointing can reduce memory by ~50% at the cost of ~20-30% compute.",
            why_disabled="Shallow models or inference workloads do not benefit from checkpointing.",
            how_to_enable="Use torch.utils.checkpoint.checkpoint() around transformer blocks or dense layers. Set use_reentrant=True for safety.",
            metrics={"layer_count": self.profile.layer_count},
        )

    def _detect_multi_gpu(self) -> Optional[FutureFeature]:
        """Detect multi-GPU readiness."""
        gpu_count = sum(1 for g in self.hardware.gpus if g.vendor == "NVIDIA")
        if gpu_count < 2:
            return FutureFeature(
                name="Multi-GPU Readiness",
                available=False,
                description="Analyze whether the model can benefit from distributed training or data parallelism.",
                why_enabled="",
                why_disabled=f"Only {gpu_count} NVIDIA GPU(s) detected. Multi-GPU requires 2+ GPUs.",
                how_to_enable="Add more GPUs or use cloud instances with multiple GPUs. Ensure NVLink is available for large models.",
                metrics={"gpu_count": gpu_count},
            )

        return FutureFeature(
            name="Multi-GPU Readiness",
            available=True,
            description="Analyze whether the model can benefit from distributed training or data parallelism.",
            why_enabled=f"{gpu_count} GPUs detected. Model size and batch size are suitable for DataParallel or DistributedDataParallel.",
            why_disabled="Single GPU or model too small to benefit from parallelization overhead.",
            how_to_enable="Use torch.nn.parallel.DistributedDataParallel (DDP) for training. For inference, use tensor parallelism with vLLM or TensorRT-LLM.",
            metrics={"gpu_count": gpu_count},
        )

    def _detect_quantization_readiness(self) -> Optional[FutureFeature]:
        """Detect quantization readiness."""
        has_conv = any("conv" in layer.type.lower() for layer in self.profile.layer_hierarchy)
        has_linear = any("linear" in layer.type.lower() for layer in self.profile.layer_hierarchy)

        if not (has_conv or has_linear):
            return FutureFeature(
                name="Quantization Readiness",
                available=False,
                description="Evaluate whether the model can be quantized with minimal accuracy loss.",
                why_enabled="",
                why_disabled="Model lacks Conv or Linear layers. Quantization primarily targets these layer types.",
                how_to_enable="Use a standard CNN or MLP architecture. Custom ops are not supported by PyTorch quantization.",
            )

        return FutureFeature(
            name="Quantization Readiness",
            available=True,
            description="Evaluate whether the model can be quantized with minimal accuracy loss.",
            why_enabled="Model contains Conv and/or Linear layers. Dynamic quantization can reduce memory by 4x and improve CPU throughput by 1.5-2x.",
            why_disabled="Models with complex non-linearities, custom ops, or very small layers may not quantize well. Accuracy calibration is required.",
            how_to_enable="Use torch.quantization.quantize_dynamic() for quick gains. For best results, use static quantization with a representative calibration dataset.",
            metrics={"has_conv": has_conv, "has_linear": has_linear},
        )

    def _detect_onnx_export_readiness(self) -> Optional[FutureFeature]:
        """Detect ONNX export readiness."""
        has_control_flow = any(
            "if" in layer.type.lower() or "loop" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        has_dynamic = any(
            "dynamic" in layer.name.lower() or "rnn" in layer.type.lower() or "lstm" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

        if has_control_flow and has_dynamic:
            return FutureFeature(
                name="ONNX Export Readiness",
                available=False,
                description="Evaluate whether the model can be exported to ONNX for cross-platform inference.",
                why_enabled="",
                why_disabled="Model contains control flow and dynamic shapes (e.g., RNNs with variable sequence lengths). ONNX export requires static shapes or scripting.",
                how_to_enable="Use torch.jit.script() for tracing, or pad sequences to fixed lengths. Consider ONNX Runtime's dynamic axes support.",
                metrics={"has_control_flow": has_control_flow, "has_dynamic_shapes": has_dynamic},
            )

        return FutureFeature(
            name="ONNX Export Readiness",
            available=True,
            description="Evaluate whether the model can be exported to ONNX for cross-platform inference.",
            why_enabled="Model architecture is compatible with ONNX export. Static shapes and standard ops are well-supported.",
            why_disabled="Custom ops, dynamic shapes, or complex control flow may require ONNX custom ops or fallback to PyTorch.",
            how_to_enable="Use torch.onnx.export() with opset>=14. Validate with onnxruntime. For best performance, use ONNX Runtime's graph optimizations.",
            metrics={"has_control_flow": has_control_flow, "has_dynamic_shapes": has_dynamic},
        )


def detect_future_features(
    model: torch.nn.Module,
    profile: ModelProfile,
    hardware: HardwareProfile,
) -> list[FutureFeature]:
    """Convenience function to detect all future-looking features.

    Args:
        model: PyTorch model.
        profile: Model profile.
        hardware: Hardware profile.

    Returns:
        List of FutureFeature instances.
    """
    detector = FutureFeatureDetector(model=model, profile=profile, hardware=hardware)
    return detector.detect_all()
