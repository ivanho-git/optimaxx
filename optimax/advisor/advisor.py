"""Optimization Advisor for Optimaxx.

Analyses a model and hardware profile and recommends specific optimizations
with detailed reasoning, expected speedup, memory savings, confidence scores,
and risk levels.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import torch

from optimax.analyzer.models import ModelProfile
from optimax.hardware.models import HardwareProfile
from optimax.logging import get_logger

logger = get_logger(__name__)


class RiskLevel(str, Enum):
    """Risk level for an optimization recommendation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Compatibility(str, Enum):
    """Compatibility assessment for a recommendation."""

    FULL = "full"
    PARTIAL = "partial"
    LIMITED = "limited"
    INCOMPATIBLE = "incompatible"


@dataclass
class Recommendation:
    """A single optimization recommendation with full explainability."""

    name: str
    description: str
    reason: str
    why_it_helps: str
    why_it_is_safe: str
    why_it_may_not_help: str
    expected_speedup: Optional[float] = None
    expected_memory_savings: Optional[float] = None
    confidence: float = 0.5
    risk_level: RiskLevel = RiskLevel.LOW
    compatibility: Compatibility = Compatibility.FULL
    pass_name: Optional[str] = None
    supported_hardware: list[str] = field(default_factory=list)
    required_dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "reason": self.reason,
            "why_it_helps": self.why_it_helps,
            "why_it_is_safe": self.why_it_is_safe,
            "why_it_may_not_help": self.why_it_may_not_help,
            "expected_speedup": self.expected_speedup,
            "expected_memory_savings": self.expected_memory_savings,
            "confidence": self.confidence,
            "risk_level": self.risk_level.value,
            "compatibility": self.compatibility.value,
            "pass_name": self.pass_name,
            "supported_hardware": self.supported_hardware,
            "required_dependencies": self.required_dependencies,
        }


class DependencyChecker:
    """Checks whether required dependencies are available."""

    @staticmethod
    def is_available(module_name: str) -> bool:
        """Check if a Python module is importable."""
        try:
            importlib.import_module(module_name)
            return True
        except ImportError:
            return False

    @staticmethod
    def validate_all(dependencies: list[str]) -> tuple[bool, list[str]]:
        """Validate a list of dependencies.

        Returns:
            Tuple of (all_available, missing_modules).
        """
        missing = []
        for dep in dependencies:
            # Strip version specifiers like >=, ==, <=, ~= and extras like [extra]
            clean = dep.split("[")[0].strip()
            for op in (">=", "<=", "==", "!=", "~=", ">", "<"):
                if op in clean:
                    clean = clean.split(op)[0].strip()
                    break
            if not DependencyChecker.is_available(clean):
                missing.append(dep)
        return len(missing) == 0, missing


class Advisor:
    """Optimization Advisor that analyses model and hardware to recommend optimizations."""

    def __init__(
        self,
        model: torch.nn.Module,
        profile: ModelProfile,
        hardware: HardwareProfile,
    ) -> None:
        """Initialize the advisor.

        Args:
            model: The PyTorch model to analyse.
            profile: Model profile from analysis.
            hardware: Detected hardware profile.
        """
        self.model = model
        self.profile = profile
        self.hardware = hardware
        self._recommendations: list[Recommendation] = []

    def _has_attention(self) -> bool:
        """Check if model contains attention patterns."""
        return any(
            "attention" in layer.name.lower()
            or "attn" in layer.type.lower()
            or "multihead" in layer.type.lower()
            or "transformer" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

    def _has_convolution(self) -> bool:
        """Check if model contains convolution layers."""
        return any(
            "conv" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

    def _has_recurrent(self) -> bool:
        """Check if model contains recurrent layers."""
        return any(
            "lstm" in layer.type.lower()
            or "gru" in layer.type.lower()
            or "rnn" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )

    def _is_large_model(self, threshold: int = 50_000_000) -> bool:
        """Check if model has more than threshold parameters."""
        return self.profile.total_parameters > threshold

    def _is_training_feasible(self) -> bool:
        """Check if model appears to be in training mode or has gradients."""
        return any(p.requires_grad for p in self.model.parameters())

    def _pytorch_version_major(self) -> int:
        """Get major PyTorch version."""
        try:
            return int(self.hardware.software.pytorch_version.split(".")[0])
        except (ValueError, IndexError, AttributeError):
            return 2

    def _has_tensor_cores(self) -> bool:
        """Check if GPU has Tensor Cores (compute capability >= 7.0)."""
        if not self.hardware.has_cuda:
            return False
        for gpu in self.hardware.gpus:
            if gpu.compute_capability:
                try:
                    major = float(gpu.compute_capability.split(".")[0])
                    if major >= 7.0:
                        return True
                except (ValueError, IndexError):
                    continue
        return False

    def _recommend_amp(self) -> Optional[Recommendation]:
        """Recommend Automatic Mixed Precision (AMP)."""
        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return None

        confidence = 0.85
        if self._has_tensor_cores():
            confidence = 0.95

        speedup = 1.5 if self._has_tensor_cores() else 1.2

        return Recommendation(
            name="Automatic Mixed Precision (AMP)",
            description="Use torch.autocast to automatically select fp16/bf16 for compatible ops.",
            reason="Modern GPUs support Tensor Cores/Metal performance shaders that can accelerate fp16/bf16 operations significantly without requiring manual model conversion.",
            why_it_helps="AMP keeps sensitive ops in fp32 while running compute-heavy ops in lower precision. This reduces memory bandwidth pressure and allows Tensor Cores to accelerate GEMMs, often yielding 1.5-2x speedup with minimal accuracy loss.",
            why_it_is_safe="AMP automatically falls back to fp32 for ops that are numerically unstable in lower precision. It does not permanently alter model weights, so the original fp32 weights remain intact.",
            why_it_may_not_help="If the model is already heavily optimized, memory-bound rather than compute-bound, or contains many ops that AMP keeps in fp32, the speedup may be modest (1.1-1.2x).",
            expected_speedup=speedup,
            expected_memory_savings=0.5,
            confidence=confidence,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name="mixed_precision",
            supported_hardware=["cuda", "mps"],
            required_dependencies=["torch>=2.0"],
        )

    def _recommend_torch_compile(self) -> Optional[Recommendation]:
        """Recommend torch.compile()."""
        if self._pytorch_version_major() < 2:
            return None

        confidence = 0.8
        if self.hardware.has_cuda:
            confidence = 0.9
        if self._has_convolution():
            confidence = 0.92

        return Recommendation(
            name="torch.compile()",
            description="Use torch.compile() to optimize model execution graph.",
            reason="PyTorch 2.x supports torch.compile() which can significantly reduce Python overhead, fuse kernels, and apply graph-level optimizations.",
            why_it_helps="torch.compile traces the model into a computational graph, applies operator fusion, eliminates redundant ops, and can target optimized backends (inductor, nvfuser). This reduces Python GIL overhead and improves kernel launch efficiency.",
            why_it_is_safe="torch.compile is a JIT wrapper — it does not modify the original model definition. If compilation fails, PyTorch falls back to eager mode automatically. It preserves the exact same numerical semantics as eager mode by default.",
            why_it_may_not_help="First invocation incurs a warm-up compilation cost. Dynamic shapes or complex control flow may prevent full graph capture. CPU-only models see smaller gains (typically 1.05-1.15x) compared to GPU models.",
            expected_speedup=1.2 if not self.hardware.has_cuda else 1.3,
            expected_memory_savings=None,
            confidence=confidence,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name="torch_compile",
            supported_hardware=["cpu", "cuda", "mps"],
            required_dependencies=["torch>=2.0"],
        )

    def _recommend_quantization(self) -> Optional[Recommendation]:
        """Recommend quantization for inference."""
        if self._is_training_feasible() and not self._is_large_model(10_000_000):
            return None  # Quantization is mainly for inference or large models

        if self._is_large_model(50_000_000):
            confidence = 0.8
        else:
            confidence = 0.6

        return Recommendation(
            name="Post-Training Quantization (INT8)",
            description="Apply dynamic INT8 quantization to reduce model size and improve inference throughput.",
            reason="Large models benefit from INT8 quantization for inference, reducing memory footprint by up to 75% and improving CPU inference throughput.",
            why_it_helps="INT8 weights and activations reduce memory bandwidth by 4x and allow faster integer GEMM operations on supported CPUs and GPUs. For CPU inference, this is often the single most impactful optimization.",
            why_it_is_safe="Dynamic quantization only quantizes weights at runtime; activations are quantized on-the-fly. If accuracy drops, you can disable quantization without retraining. Static quantization with calibration can achieve even better results with a small validation set.",
            why_it_may_not_help="Not all layers quantize well. Models with complex non-linearities, small layers, or ops without INT8 implementations may see limited gains. Accuracy-sensitive models may require QAT (Quantization-Aware Training) instead.",
            expected_speedup=1.5,
            expected_memory_savings=0.75,
            confidence=confidence,
            risk_level=RiskLevel.MEDIUM,
            compatibility=Compatibility.PARTIAL,
            pass_name="quantization",
            supported_hardware=["cpu", "cuda"],
            required_dependencies=["torch"],
        )

    def _recommend_channels_last(self) -> Optional[Recommendation]:
        """Recommend channels-last memory layout for CNNs."""
        if not self._has_convolution():
            return None
        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return None

        confidence = 0.7
        if self._has_tensor_cores():
            confidence = 0.85

        return Recommendation(
            name="Channels-Last Memory Layout (NHWC)",
            description="Convert convolution inputs to channels-last format for Tensor Core acceleration.",
            reason="Channels-last (NHWC) memory layout can improve performance on GPUs with Tensor Cores for convolutional networks because Tensor Cores natively operate on NHWC data.",
            why_it_helps="NHWC layout aligns memory access patterns with Tensor Core requirements, reducing transpose overhead inside cuDNN. For conv-heavy models, this can yield 5-15% speedup with zero accuracy impact.",
            why_it_is_safe="Channels-last is a memory layout change, not a numerical transformation. The tensor values are identical; only the stride order changes. PyTorch handles layout conversions transparently.",
            why_it_may_not_help="If the model has few convolutions, is dominated by fully-connected layers, or runs on non-Tensor Core GPUs, the benefit may be negligible. Some CPU backends may even see a slight slowdown.",
            expected_speedup=1.1,
            expected_memory_savings=None,
            confidence=confidence,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.PARTIAL,
            pass_name="channels_last",
            supported_hardware=["cuda", "mps"],
            required_dependencies=["torch"],
        )

    def _recommend_fusion(self) -> Optional[Recommendation]:
        """Recommend operator fusion."""
        if self.profile.layer_count < 30:
            return None

        confidence = 0.75
        if self._has_convolution() and self._has_tensor_cores():
            confidence = 0.85

        return Recommendation(
            name="Operator Fusion",
            description="Fuse adjacent compatible operations (e.g., Conv+BN+ReLU) to reduce kernel launch overhead.",
            reason="Models with many small layers benefit from operator fusion, reducing kernel launch overhead and improving memory locality.",
            why_it_helps="Each PyTorch op incurs a kernel launch overhead (~5-20 us). Fusing Conv→BN→ReLU into a single kernel eliminates two launches and intermediate memory allocations, improving both latency and memory efficiency.",
            why_it_is_safe="Fusion is a compiler-level transformation that preserves mathematical equivalence. torch.compile and torch.fx handle fusion automatically with full numerical validation.",
            why_it_may_not_help="If the model already has few layers, or if the ops are not fuseable (e.g., custom ops, complex control flow), fusion will have no effect. Large-batch models may be compute-bound rather than launch-bound.",
            expected_speedup=1.1,
            expected_memory_savings=0.1,
            confidence=confidence,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name="operator_fusion",
            supported_hardware=["cpu", "cuda", "mps"],
            required_dependencies=["torch>=2.0"],
        )

    def _recommend_gradient_checkpointing(self) -> Optional[Recommendation]:
        """Recommend gradient checkpointing for large models."""
        if not self._is_training_feasible():
            return None

        memory_pressure = self.hardware.memory.percent_used > 80.0
        large_model = self.profile.estimated_memory_mb > self.hardware.memory.available_mb * 0.5

        if not (memory_pressure or large_model):
            return None

        return Recommendation(
            name="Gradient Checkpointing",
            description="Trade compute for memory by recomputing activations during backward pass.",
            reason="Gradient checkpointing reduces peak memory usage by discarding intermediate activations during forward and recomputing them during backward, at the cost of ~20-30% extra compute.",
            why_it_helps="For deep networks, activations consume 50-70% of training memory. Checkpointing cuts this by half, enabling larger batch sizes or deeper models on the same hardware. The compute overhead is often partially hidden by increased parallelism.",
            why_it_is_safe="Checkpointing is a well-established technique in PyTorch (torch.utils.checkpoint). It does not alter model weights or forward pass semantics. The backward pass produces identical gradients (within floating-point rounding).",
            why_it_may_not_help="If memory is not a constraint, checkpointing adds unnecessary compute overhead (20-30% slower backward). Very shallow models may see little memory benefit. Models with heavy non-linearities may have high recomputation cost.",
            expected_speedup=None,
            expected_memory_savings=0.5,
            confidence=0.8,
            risk_level=RiskLevel.MEDIUM,
            compatibility=Compatibility.PARTIAL,
            pass_name="gradient_checkpointing",
            supported_hardware=["cpu", "cuda", "mps"],
            required_dependencies=["torch"],
        )

    def _recommend_cpu_threading(self) -> Optional[Recommendation]:
        """Recommend CPU threading optimizations."""
        if self.hardware.has_cuda or self.hardware.has_metal or self.hardware.has_tpu:
            return None

        if self.hardware.cpu.threads <= 4:
            return None

        return Recommendation(
            name="CPU Threading Optimization",
            description="Configure OpenMP / MKL-DNN thread counts for CPU inference.",
            reason="CPU inference can be significantly improved by setting optimal thread counts matching physical cores rather than logical threads.",
            why_it_helps="PyTorch's CPU backend uses OpenMP and oneDNN. Setting torch.set_num_threads to the number of physical cores reduces false sharing and cache thrashing compared to using all hyperthreads. This can improve throughput by 10-30%.",
            why_it_is_safe="This is a runtime configuration change (torch.set_num_threads). It does not alter model weights or architecture. It can be reverted instantly by resetting the thread count.",
            why_it_may_not_help="If the model is already running on a single core or is I/O-bound, threading changes will have minimal impact. Very small models may have more overhead from threading than benefit.",
            expected_speedup=1.15,
            expected_memory_savings=None,
            confidence=0.7,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name=None,
            supported_hardware=["cpu"],
            required_dependencies=["torch"],
        )

    def _recommend_cuda_graphs(self) -> Optional[Recommendation]:
        """Recommend CUDA Graphs for static-shape inference."""
        if not self.hardware.has_cuda:
            return None
        if self._is_training_feasible():
            return None  # CUDA graphs are mainly for inference
        if self._pytorch_version_major() < 2:
            return None

        confidence = 0.7
        if not self._has_recurrent() and not self._has_attention():
            confidence = 0.85

        return Recommendation(
            name="CUDA Graphs",
            description="Capture and replay the forward pass as a CUDA graph to eliminate CPU launch overhead.",
            reason="For static-shape inference workloads, CUDA Graphs can eliminate CPU kernel launch overhead by recording the execution graph once and replaying it.",
            why_it_helps="CUDA Graphs remove the CPU→GPU command submission bottleneck. For small models or high-throughput inference, launch overhead can dominate runtime. Graphs can reduce latency by 10-30% and improve throughput by 20-50%.",
            why_it_is_safe="CUDA Graphs are a capture-and-replay mechanism. The captured graph is an exact record of the original execution. If shapes change or an error occurs, PyTorch can fall back to eager execution automatically.",
            why_it_may_not_help="Dynamic shapes (e.g., variable batch sizes, sequence lengths) require re-capturing the graph. Models with control flow or data-dependent ops cannot use graphs. The first warm-up capture adds latency.",
            expected_speedup=1.2,
            expected_memory_savings=None,
            confidence=confidence,
            risk_level=RiskLevel.MEDIUM,
            compatibility=Compatibility.PARTIAL,
            pass_name=None,
            supported_hardware=["cuda"],
            required_dependencies=["torch>=2.0"],
        )

    def _recommend_flash_attention(self) -> Optional[Recommendation]:
        """Recommend Flash Attention for attention-heavy models."""
        if not self._has_attention():
            return None
        if not (self.hardware.has_cuda or self.hardware.has_metal):
            return None

        return Recommendation(
            name="Flash Attention",
            description="Replace standard attention with memory-efficient Flash Attention kernels.",
            reason="FlashAttention reduces attention memory usage from O(N^2) to O(N) and is compute-bound on modern GPUs, yielding significant speedups for transformer models.",
            why_it_helps="Standard attention materializes the N×N attention matrix in HBM, which is slow and memory-intensive. FlashAttention uses tiling and recomputation to keep the matrix in SRAM, reducing HBM reads/writes by ~10x and enabling 2-4x speedup for long sequences.",
            why_it_is_safe="FlashAttention is mathematically equivalent to standard attention (same outputs within floating-point rounding). It requires no model retraining. PyTorch 2.0+ includes scaled_dot_product_attention which automatically selects FlashAttention when available.",
            why_it_may_not_help="For very short sequences (<128), the tiling overhead may outweigh benefits. On non-CUDA hardware (older GPUs, CPU), FlashAttention kernels are unavailable. Some attention variants (e.g., sparse, linear) may not be supported.",
            expected_speedup=1.3,
            expected_memory_savings=0.6,
            confidence=0.75,
            risk_level=RiskLevel.MEDIUM,
            compatibility=Compatibility.PARTIAL,
            pass_name="flash_attention",
            supported_hardware=["cuda", "mps"],
            required_dependencies=["torch>=2.0"],
        )

    def _recommend_xformers(self) -> Optional[Recommendation]:
        """Recommend xFormers if available."""
        if not self._has_attention():
            return None
        if not DependencyChecker.is_available("xformers"):
            return None

        return Recommendation(
            name="xFormers Memory-Efficient Attention",
            description="Use xFormers memory-efficient attention implementations.",
            reason="xFormers provides a suite of optimized attention operators including memory-efficient attention, block-sparse attention, and SwiGLU variants.",
            why_it_helps="xFormers' memory-efficient attention uses a custom CUDA kernel that reduces HBM traffic compared to standard PyTorch SDPA. It can also fuse the attention projection layers, reducing kernel launches further.",
            why_it_is_safe="xFormers is a Facebook AI Research library with extensive testing. It provides drop-in replacements for nn.MultiheadAttention and integrates with torch.compile. Numerical differences are within standard fp16 rounding.",
            why_it_may_not_help="xFormers adds an external dependency. Some attention patterns (e.g., cross-attention with very different Q/K lengths) may not be optimized. Installation can be complex on some platforms.",
            expected_speedup=1.2,
            expected_memory_savings=0.5,
            confidence=0.7,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.PARTIAL,
            pass_name=None,
            supported_hardware=["cuda"],
            required_dependencies=["xformers"],
        )

    def _recommend_better_batch_size(self) -> Optional[Recommendation]:
        """Recommend batch size tuning based on memory."""
        if self.hardware.memory.percent_used < 90.0:
            return None

        return Recommendation(
            name="Batch Size Tuning",
            description="Reduce batch size to fit within available memory and avoid swapping.",
            reason="System memory is under high pressure. Reducing batch size is a straightforward way to decrease peak memory usage and avoid out-of-memory errors.",
            why_it_helps="Peak memory scales approximately linearly with batch size for most models. Halving the batch size can reduce memory by ~50%, eliminate CPU→GPU memory transfers, and sometimes improve throughput per sample due to better cache utilization.",
            why_it_is_safe="Batch size reduction is a pure data-loading change. It does not alter model weights, architecture, or numerical precision. It can be reverted by increasing the batch size again.",
            why_it_may_not_help="If the bottleneck is model weight memory (not activation memory), batch size reduction will have minimal impact. Very small batch sizes may destabilize BatchNorm statistics or reduce GPU utilization.",
            expected_speedup=None,
            expected_memory_savings=0.3,
            confidence=0.9,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name=None,
            supported_hardware=["cpu", "cuda", "mps"],
            required_dependencies=[],
        )

    def _recommend_tensor_cores(self) -> Optional[Recommendation]:
        """Recommend Tensor Core usage configuration."""
        if not self._has_tensor_cores():
            return None

        return Recommendation(
            name="Tensor Core Float32 Precision (TF32)",
            description="Enable TF32 mode on Ampere+ GPUs for faster fp32 matrix multiplications.",
            reason="NVIDIA Ampere and newer GPUs support TF32, which uses Tensor Cores for fp32 GEMMs at 8x the throughput of standard fp32 CUDA cores.",
            why_it_helps="TF32 uses 19 bits of the mantissa (vs 23 for fp32) but executes on Tensor Cores. For most deep learning workloads, the 4-bit precision loss is imperceptible while the throughput gain is substantial (up to 8x for large GEMMs).",
            why_it_is_safe="TF32 is a global PyTorch flag (torch.backends.cudnn.allow_tf32). It does not modify model weights. It can be disabled instantly. PyTorch enables it by default on supported GPUs since v1.7.",
            why_it_may_not_help="If the model is not dominated by large matrix multiplications, the benefit is limited. Some numerically sensitive tasks (e.g., scientific computing, certain generative models) may require strict fp32 precision.",
            expected_speedup=1.2,
            expected_memory_savings=None,
            confidence=0.85,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name=None,
            supported_hardware=["cuda"],
            required_dependencies=["torch"],
        )

    def _recommend_pruning(self) -> Optional[Recommendation]:
        """Recommend model pruning for large models."""
        if not self._is_large_model(100_000_000):
            return None

        return Recommendation(
            name="Structured Pruning (Magnitude)",
            description="Remove low-magnitude weights to reduce model size and improve inference speed.",
            reason="Very large models (>100M params) often contain redundant parameters. Pruning can remove 20-50% of weights with minimal accuracy loss.",
            why_it_helps="Pruning reduces both model size and the number of FLOPs required per inference. Structured pruning (removing entire channels) can yield 1.5-2x speedup on both CPU and GPU by reducing memory bandwidth and computation.",
            why_it_is_safe="Magnitude pruning is a non-destructive process: weights are zeroed out rather than permanently removed. You can evaluate the pruned model before committing. Fine-tuning after pruning usually recovers any accuracy loss.",
            why_it_may_not_help="Pruning requires a calibration dataset to evaluate accuracy. Unstructured pruning (sparse matrices) may not accelerate inference on all hardware. Aggressive pruning (>50%) can cause irreversible accuracy degradation.",
            expected_speedup=1.3,
            expected_memory_savings=0.4,
            confidence=0.65,
            risk_level=RiskLevel.HIGH,
            compatibility=Compatibility.PARTIAL,
            pass_name=None,
            supported_hardware=["cpu", "cuda"],
            required_dependencies=["torch"],
        )

    def generate(self) -> list[Recommendation]:
        """Generate all applicable recommendations sorted by confidence descending."""
        generators = [
            self._recommend_amp,
            self._recommend_torch_compile,
            self._recommend_quantization,
            self._recommend_channels_last,
            self._recommend_fusion,
            self._recommend_gradient_checkpointing,
            self._recommend_cpu_threading,
            self._recommend_cuda_graphs,
            self._recommend_flash_attention,
            self._recommend_xformers,
            self._recommend_better_batch_size,
            self._recommend_tensor_cores,
            self._recommend_pruning,
        ]
        recommendations = []
        for gen in generators:
            try:
                rec = gen()
                if rec is not None:
                    recommendations.append(rec)
            except Exception as e:
                logger.warning("Recommendation generator %s failed: %s", gen.__name__, e)

        recommendations.sort(key=lambda r: r.confidence, reverse=True)
        return recommendations

    def validate_dependencies(self, recommendations: list[Recommendation]) -> list[Recommendation]:
        """Filter recommendations by dependency availability.

        Returns recommendations with validated dependency status.
        """
        validated = []
        for rec in recommendations:
            available, missing = DependencyChecker.validate_all(rec.required_dependencies)
            if not available:
                logger.info(
                    "Recommendation '%s' skipped: missing dependencies %s",
                    rec.name,
                    missing,
                )
                continue
            validated.append(rec)
        return validated


def generate_recommendations(
    model: torch.nn.Module,
    profile: ModelProfile,
    hardware: HardwareProfile,
    validate_deps: bool = True,
) -> list[Recommendation]:
    """Convenience function to generate optimization recommendations.

    Args:
        model: PyTorch model.
        profile: Model profile.
        hardware: Hardware profile.
        validate_deps: Whether to filter out recommendations with missing dependencies.

    Returns:
        List of recommendations sorted by confidence descending.
    """
    advisor = Advisor(model=model, profile=profile, hardware=hardware)
    recs = advisor.generate()
    if validate_deps:
        recs = advisor.validate_dependencies(recs)
    return recs
