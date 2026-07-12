"""Optimization profiles for Optimaxx.

Built-in profiles that automatically enable appropriate optimization passes
for different deployment scenarios.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizationProfile:
    """A predefined optimization profile."""

    name: str
    description: str
    passes: list[str] = field(default_factory=list)
    goal: str = "latency"
    precision: str = "fp32"
    use_compile: bool = False
    use_amp: bool = False
    use_channels_last: bool = False
    use_quantization: bool = False
    use_gradient_checkpointing: bool = False
    use_cuda_graphs: bool = False
    batch_size: Optional[int] = None
    num_threads: Optional[int] = None
    custom_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "passes": self.passes,
            "goal": self.goal,
            "precision": self.precision,
            "use_compile": self.use_compile,
            "use_amp": self.use_amp,
            "use_channels_last": self.use_channels_last,
            "use_quantization": self.use_quantization,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_cuda_graphs": self.use_cuda_graphs,
            "batch_size": self.batch_size,
            "num_threads": self.num_threads,
            "custom_config": self.custom_config,
        }


class ProfileRegistry:
    """Registry of built-in optimization profiles."""

    _profiles: dict[str, OptimizationProfile] = {}

    @classmethod
    def register(cls, profile: OptimizationProfile) -> None:
        """Register a profile."""
        cls._profiles[profile.name] = profile

    @classmethod
    def get(cls, name: str) -> Optional[OptimizationProfile]:
        """Get a profile by name."""
        return cls._profiles.get(name)

    @classmethod
    def list_profiles(cls) -> list[str]:
        """List all registered profile names."""
        return list(cls._profiles.keys())


# Register built-in profiles

ProfileRegistry.register(
    OptimizationProfile(
        name="training",
        description="Optimizations for training workloads: maximize throughput while keeping memory safe.",
        passes=["mixed_precision", "gradient_checkpointing", "torch_compile"],
        goal="throughput",
        precision="amp",
        use_compile=True,
        use_amp=True,
        use_gradient_checkpointing=True,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="inference",
        description="Optimizations for inference: minimize latency and maximize throughput.",
        passes=["torch_compile", "mixed_precision", "channels_last", "quantization"],
        goal="latency",
        precision="fp32",
        use_compile=True,
        use_amp=True,
        use_channels_last=True,
        use_quantization=True,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="edge_device",
        description="Optimizations for edge/embedded devices: minimize memory and model size.",
        passes=["quantization"],
        goal="memory",
        precision="int8",
        use_quantization=True,
        num_threads=1,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="gpu_server",
        description="Optimizations for GPU server deployment: maximize GPU utilization.",
        passes=["torch_compile", "mixed_precision", "channels_last", "operator_fusion"],
        goal="throughput",
        precision="amp",
        use_compile=True,
        use_amp=True,
        use_channels_last=True,
        use_cuda_graphs=True,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="cpu_only",
        description="Optimizations for CPU-only inference: maximize single-core and multi-core performance.",
        passes=["quantization", "operator_fusion"],
        goal="latency",
        precision="int8",
        use_quantization=True,
        num_threads=0,  # use all cores
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="llm",
        description="Optimizations for large language models: memory-efficient attention and inference.",
        passes=["flash_attention", "mixed_precision", "torch_compile", "gradient_checkpointing"],
        goal="memory",
        precision="amp",
        use_compile=True,
        use_amp=True,
        use_gradient_checkpointing=True,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="vision",
        description="Optimizations for vision models: Tensor Core acceleration and memory layout.",
        passes=["channels_last", "mixed_precision", "torch_compile", "operator_fusion"],
        goal="throughput",
        precision="amp",
        use_compile=True,
        use_amp=True,
        use_channels_last=True,
    )
)

ProfileRegistry.register(
    OptimizationProfile(
        name="diffusion",
        description="Optimizations for diffusion models: minimize UNet latency and memory.",
        passes=["torch_compile", "mixed_precision", "channels_last", "operator_fusion"],
        goal="latency",
        precision="amp",
        use_compile=True,
        use_amp=True,
        use_channels_last=True,
        use_cuda_graphs=True,
    )
)


def get_profile(name: str) -> Optional[OptimizationProfile]:
    """Get a built-in optimization profile by name.

    Args:
        name: Profile name.

    Returns:
        OptimizationProfile or None if not found.
    """
    return ProfileRegistry.get(name)


def list_profiles() -> list[str]:
    """List all available built-in optimization profiles.

    Returns:
        List of profile names.
    """
    return ProfileRegistry.list_profiles()
