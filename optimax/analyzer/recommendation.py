"""Recommendation engine for Optimax."""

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


@dataclass
class Recommendation:
    """A single optimization recommendation."""

    name: str
    description: str
    reason: str
    expected_speedup: Optional[float] = None
    expected_memory_savings: Optional[float] = None
    risk_level: RiskLevel = RiskLevel.LOW
    compatibility: Compatibility = Compatibility.FULL
    pass_name: Optional[str] = None
    confidence: float = 0.5
    supported_hardware: list[str] = field(default_factory=list)
    required_dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "reason": self.reason,
            "expected_speedup": self.expected_speedup,
            "expected_memory_savings": self.expected_memory_savings,
            "risk_level": self.risk_level.value,
            "compatibility": self.compatibility.value,
            "pass_name": self.pass_name,
            "confidence": self.confidence,
            "supported_hardware": self.supported_hardware,
            "required_dependencies": self.required_dependencies,
        }


class RecommendationEngine:
    """Generates optimization recommendations based on model and hardware analysis."""

    def __init__(
        self,
        model: torch.nn.Module,
        profile: ModelProfile,
        hardware: HardwareProfile,
    ) -> None:
        """Initialize the recommendation engine.

        Args:
            model: The PyTorch model.
            profile: The model profile from analysis.
            hardware: The detected hardware profile.
        """
        self.model = model
        self.profile = profile
        self.hardware = hardware
        self._recommendations: list[Recommendation] = []

    def _recommend_torch_compile(self) -> Optional[Recommendation]:
        """Recommend torch.compile if compatible."""
        if self.hardware.software.pytorch_version.startswith("2."):
            reason = "PyTorch 2.x supports torch.compile() which can significantly reduce Python overhead and fuse kernels."
            confidence = 0.8
            if self.hardware.has_cuda:
                confidence = 0.9
            return Recommendation(
                name="Enable torch.compile",
                description="Use torch.compile() to optimize model execution.",
                reason=reason,
                expected_speedup=1.2,
                expected_memory_savings=None,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.FULL,
                pass_name="torch_compile",
                confidence=confidence,
                supported_hardware=["cpu", "cuda", "mps"],
                required_dependencies=["torch>=2.0"],
            )
        return None

    def _recommend_mixed_precision(self) -> Optional[Recommendation]:
        """Recommend mixed precision if GPU supports it."""
        if self.hardware.has_cuda or self.hardware.has_metal:
            reason = "Modern GPUs support Tensor Cores/Metal performance shaders that can accelerate fp16/bf16 operations significantly."
            speedup = 1.5 if self.hardware.has_cuda else 1.2
            memory = 0.5
            confidence = 0.85 if self.hardware.has_cuda else 0.7
            return Recommendation(
                name="Enable Mixed Precision",
                description="Use torch.autocast with fp16 or bf16.",
                reason=reason,
                expected_speedup=speedup,
                expected_memory_savings=memory,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.FULL,
                pass_name="mixed_precision",
                confidence=confidence,
                supported_hardware=["cuda", "mps"],
                required_dependencies=["torch>=2.0"],
            )
        return None

    def _recommend_flash_attention(self) -> Optional[Recommendation]:
        """Recommend FlashAttention if model has attention patterns."""
        has_attention = any(
            "attention" in layer.name.lower() or "attn" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        if has_attention and (self.hardware.has_cuda or self.hardware.has_metal):
            reason = "FlashAttention reduces attention memory usage from O(N^2) to O(N) and is compute-bound on modern GPUs."
            return Recommendation(
                name="Enable FlashAttention",
                description="Replace standard attention with FlashAttention kernels.",
                reason=reason,
                expected_speedup=1.3,
                expected_memory_savings=0.6,
                risk_level=RiskLevel.MEDIUM,
                compatibility=Compatibility.PARTIAL,
                pass_name="flash_attention",
                confidence=0.7,
                supported_hardware=["cuda", "mps"],
                required_dependencies=["torch>=2.0"],
            )
        return None

    def _recommend_quantization(self) -> Optional[Recommendation]:
        """Recommend quantization for large models."""
        if self.profile.total_parameters > 50_000_000:  # 50M params
            reason = "Large models benefit from INT8/INT4 quantization for inference, reducing memory footprint and improving throughput."
            return Recommendation(
                name="Use Quantization",
                description="Apply post-training quantization or QAT.",
                reason=reason,
                expected_speedup=1.5,
                expected_memory_savings=0.75,
                risk_level=RiskLevel.MEDIUM,
                compatibility=Compatibility.PARTIAL,
                pass_name="quantization",
                confidence=0.6,
                supported_hardware=["cpu", "cuda"],
                required_dependencies=["torch"],
            )
        return None

    def _recommend_operator_fusion(self) -> Optional[Recommendation]:
        """Recommend operator fusion if there are many small ops."""
        if self.profile.layer_count > 50:
            reason = "Models with many small layers benefit from operator fusion, reducing kernel launch overhead and improving memory locality."
            return Recommendation(
                name="Fuse Operators",
                description="Fuse adjacent compatible operations.",
                reason=reason,
                expected_speedup=1.1,
                expected_memory_savings=0.1,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.FULL,
                pass_name="operator_fusion",
                confidence=0.75,
                supported_hardware=["cpu", "cuda", "mps"],
                required_dependencies=["torch>=2.0"],
            )
        return None

    def _recommend_channels_last(self) -> Optional[Recommendation]:
        """Recommend channels-last memory layout for CNNs."""
        has_conv = any(
            "conv" in layer.type.lower()
            for layer in self.profile.layer_hierarchy
        )
        if has_conv and (self.hardware.has_cuda or self.hardware.has_metal):
            reason = "Channels-last (NHWC) memory layout can improve performance on GPUs with Tensor Cores for convolutional networks."
            return Recommendation(
                name="Use Channels-Last Layout",
                description="Convert conv inputs to channels-last format.",
                reason=reason,
                expected_speedup=1.1,
                expected_memory_savings=None,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.PARTIAL,
                pass_name="channels_last",
                confidence=0.7,
                supported_hardware=["cuda", "mps"],
                required_dependencies=["torch"],
            )
        return None

    def _recommend_gradient_checkpointing(self) -> Optional[Recommendation]:
        """Recommend gradient checkpointing for large models with limited memory."""
        memory_pressure = self.hardware.memory.percent_used > 80.0
        large_model = self.profile.estimated_memory_mb > self.hardware.memory.available_mb * 0.5
        if memory_pressure and large_model:
            reason = "Gradient checkpointing trades compute for memory by recomputing activations during backward pass instead of storing them."
            return Recommendation(
                name="Use Gradient Checkpointing",
                description="Enable torch.utils.checkpoint for memory-constrained training.",
                reason=reason,
                expected_speedup=None,
                expected_memory_savings=0.5,
                risk_level=RiskLevel.MEDIUM,
                compatibility=Compatibility.PARTIAL,
                pass_name="gradient_checkpointing",
                confidence=0.8,
                supported_hardware=["cpu", "cuda", "mps"],
                required_dependencies=["torch"],
            )
        return None

    def _recommend_reduce_batch_size(self) -> Optional[Recommendation]:
        """Recommend reducing batch size if memory is constrained."""
        if self.hardware.memory.percent_used > 90.0:
            reason = "System memory is under high pressure. Reducing batch size is a straightforward way to decrease peak memory usage."
            return Recommendation(
                name="Reduce Batch Size",
                description="Lower batch size to fit within available memory.",
                reason=reason,
                expected_speedup=None,
                expected_memory_savings=0.3,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.FULL,
                pass_name=None,
                confidence=0.9,
                supported_hardware=["cpu", "cuda", "mps"],
                required_dependencies=[],
            )
        return None

    def generate(self) -> list[Recommendation]:
        """Generate all applicable recommendations.

        Returns:
            A list of Recommendation instances sorted by confidence descending.
        """
        generators = [
            self._recommend_torch_compile,
            self._recommend_mixed_precision,
            self._recommend_flash_attention,
            self._recommend_quantization,
            self._recommend_operator_fusion,
            self._recommend_channels_last,
            self._recommend_gradient_checkpointing,
            self._recommend_reduce_batch_size,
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


def generate_recommendations(
    model: torch.nn.Module,
    profile: ModelProfile,
    hardware: HardwareProfile,
) -> list[Recommendation]:
    """Convenience function to generate recommendations.

    Args:
        model: PyTorch model.
        profile: Model profile.
        hardware: Hardware profile.

    Returns:
        List of recommendations.
    """
    engine = RecommendationEngine(model=model, profile=profile, hardware=hardware)
    return engine.generate()
