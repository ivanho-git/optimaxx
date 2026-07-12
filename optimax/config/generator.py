"""Auto Config Generator for Optimaxx.

Generates optimized configuration files based on model analysis,
hardware detection, and user goals. Produces YAML/JSON configs that
can be directly used with Optimaxx or as training configuration files.

Phase 14: Auto Config Generator
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from optimax.analyzer import analyze
from optimax.hardware import detect_hardware
from optimax.hardware.intelligence import detect_intelligence
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GeneratedConfig:
    """A generated optimization configuration.

    Attributes:
        goal: Optimization goal (latency, memory, throughput, balanced).
        device: Target device (cpu, cuda, auto).
        passes: List of recommended optimization passes.
        batch_size: Recommended batch size.
        learning_rate: Recommended learning rate.
        precision: Recommended precision mode (fp32, fp16, bf16).
        compile: Whether to use torch.compile.
        channels_last: Whether to use channels_last memory format.
        gradient_checkpointing: Whether to use gradient checkpointing.
        notes: Human-readable notes about the configuration.
    """

    goal: str = "latency"
    device: str = "auto"
    passes: list[str] = field(default_factory=list)
    batch_size: int = 32
    learning_rate: float = 1e-3
    precision: str = "fp32"
    compile: bool = False
    channels_last: bool = False
    gradient_checkpointing: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "goal": self.goal,
            "device": self.device,
            "passes": self.passes,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "precision": self.precision,
            "compile": self.compile,
            "channels_last": self.channels_last,
            "gradient_checkpointing": self.gradient_checkpointing,
            "notes": self.notes,
        }

    def to_yaml(self) -> str:
        """Return YAML representation."""
        try:
            import yaml

            return yaml.dump({"optimaxx": self.to_dict()}, default_flow_style=False)
        except ImportError:
            logger.warning("yaml not installed, falling back to JSON")
            return json.dumps(self.to_dict(), indent=2)

    def to_json(self) -> str:
        """Return JSON representation."""
        return json.dumps(self.to_dict(), indent=2)


class ConfigGenerator:
    """Generates optimized configurations based on model and hardware analysis."""

    def __init__(self) -> None:
        """Initialize the config generator."""
        self.hardware = detect_hardware()
        self.intelligence = detect_intelligence()

    def generate(
        self,
        model: nn.Module,
        goal: str = "latency",
        device: Optional[str] = None,
    ) -> GeneratedConfig:
        """Generate an optimized configuration for a model.

        Args:
            model: PyTorch model to optimize.
            goal: Optimization goal.
            device: Target device (auto-detected if None).

        Returns:
            GeneratedConfig with optimized settings.
        """
        profile = analyze(model)
        config = GeneratedConfig(goal=goal)

        # Determine device
        if device is None:
            if self.hardware.has_cuda:
                config.device = "cuda"
            else:
                config.device = "cpu"
        else:
            config.device = device

        # Analyze model architecture
        has_conv = any(isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) for m in model.modules())
        has_linear = any(isinstance(m, nn.Linear) for m in model.modules())
        has_attention = any(
            hasattr(m, "num_heads") or "attention" in m.__class__.__name__.lower()
            for m in model.modules()
        )

        # Determine recommended passes based on goal and architecture
        passes: list[str] = []
        notes: list[str] = []

        if goal == "latency":
            passes, notes = self._latency_recommendations(
                has_conv, has_linear, has_attention, config.device
            )
        elif goal == "memory":
            passes, notes = self._memory_recommendations(
                has_conv, has_linear, has_attention, config.device
            )
        elif goal == "throughput":
            passes, notes = self._throughput_recommendations(
                has_conv, has_linear, has_attention, config.device
            )
        else:  # balanced
            passes, notes = self._balanced_recommendations(
                has_conv, has_linear, has_attention, config.device
            )

        config.passes = passes
        config.notes = "\n".join(notes)

        # Determine precision
        if config.device == "cuda" and self.intelligence.fp16:
            config.precision = "fp16"
        elif config.device == "cuda" and self.intelligence.bf16:
            config.precision = "bf16"
        else:
            config.precision = "fp32"

        # Determine batch size based on available memory
        if self.hardware.has_cuda and self.intelligence.vram_total_mb > 0:
            vram_gb = self.intelligence.vram_total_mb / 1024
            if vram_gb >= 24:
                config.batch_size = 64
            elif vram_gb >= 12:
                config.batch_size = 32
            elif vram_gb >= 8:
                config.batch_size = 16
            else:
                config.batch_size = 8
        else:
            # CPU: conservative batch size
            ram_gb = self.hardware.memory.total_mb / 1024
            if ram_gb >= 32:
                config.batch_size = 32
            elif ram_gb >= 16:
                config.batch_size = 16
            else:
                config.batch_size = 8

        # Adjust for memory goal
        if goal == "memory":
            config.batch_size = max(1, config.batch_size // 2)
            config.gradient_checkpointing = True

        # torch.compile recommendation
        if self.intelligence.compile_support and config.device == "cuda":
            config.compile = True

        # Channels last for CNN models
        if has_conv and config.device == "cuda":
            config.channels_last = True

        logger.info(
            "Generated config for %s goal: passes=%s, device=%s, batch_size=%d, precision=%s",
            goal, passes, config.device, config.batch_size, config.precision,
        )

        return config

    def _latency_recommendations(
        self, has_conv: bool, has_linear: bool, has_attention: bool, device: str
    ) -> tuple[list[str], list[str]]:
        """Generate recommendations for latency optimization."""
        passes: list[str] = []
        notes: list[str] = []

        if device == "cuda":
            passes.append("amp")
            notes.append("Use Automatic Mixed Precision (AMP) for faster GPU inference.")
            if has_attention:
                passes.append("flash_attention")
                notes.append("Flash Attention reduces memory overhead for attention layers.")
            if self.intelligence.compile_support:
                passes.append("torch_compile")
                notes.append("torch.compile fuses operators for faster execution.")
        else:
            if has_conv:
                passes.append("channels_last")
                notes.append("Channels Last format improves CPU cache utilization for convolutions.")
            if has_linear:
                passes.append("quantize")
                notes.append("INT8 quantization speeds up CPU inference.")

        if has_linear:
            passes.append("operator_fusion")
            notes.append("Operator fusion combines sequential operations to reduce overhead.")

        notes.append("Lower batch sizes generally improve latency.")
        return passes, notes

    def _memory_recommendations(
        self, has_conv: bool, has_linear: bool, has_attention: bool, device: str
    ) -> tuple[list[str], list[str]]:
        """Generate recommendations for memory optimization."""
        passes: list[str] = []
        notes: list[str] = []

        passes.append("gradient_checkpointing")
        notes.append("Gradient checkpointing trades compute for memory during training.")

        if device == "cuda":
            passes.append("amp")
            notes.append("AMP reduces memory usage with FP16 activations.")
            if has_attention:
                passes.append("flash_attention")
                notes.append("Flash Attention reduces memory overhead for attention layers.")

        if has_linear:
            passes.append("quantize")
            notes.append("INT8 quantization reduces model size by ~4x.")

        notes.append("Reduce batch size to lower memory consumption.")
        notes.append("Consider using smaller model variants or pruning.")
        return passes, notes

    def _throughput_recommendations(
        self, has_conv: bool, has_linear: bool, has_attention: bool, device: str
    ) -> tuple[list[str], list[str]]:
        """Generate recommendations for throughput optimization."""
        passes: list[str] = []
        notes: list[str] = []

        if device == "cuda":
            passes.append("amp")
            notes.append("AMP enables Tensor Cores for maximum throughput.")
            if self.intelligence.compile_support:
                passes.append("torch_compile")
                notes.append("torch.compile optimizes the computation graph for throughput.")
            if has_attention:
                passes.append("flash_attention")
                notes.append("Flash Attention improves throughput for transformer models.")
        else:
            if has_conv:
                passes.append("channels_last")
                notes.append("Channels Last format improves CPU throughput for convolutions.")

        notes.append("Larger batch sizes generally improve throughput.")
        notes.append("Consider using DataLoader with multiple workers.")
        return passes, notes

    def _balanced_recommendations(
        self, has_conv: bool, has_linear: bool, has_attention: bool, device: str
    ) -> tuple[list[str], list[str]]:
        """Generate balanced recommendations."""
        passes: list[str] = []
        notes: list[str] = []

        if device == "cuda":
            passes.append("amp")
            notes.append("AMP provides a good balance of speed and accuracy.")
            if self.intelligence.compile_support:
                passes.append("torch_compile")
                notes.append("torch.compile improves both latency and throughput.")
        else:
            if has_conv:
                passes.append("channels_last")
                notes.append("Channels Last improves CPU performance for CNNs.")

        notes.append("Use a moderate batch size for balanced performance.")
        return passes, notes

    def export(
        self,
        config: GeneratedConfig,
        path: str = "optimax_config.yaml",
        format: str = "yaml",
    ) -> Path:
        """Export a generated configuration to a file.

        Args:
            config: Configuration to export.
            path: Output file path.
            format: Output format (yaml or json).

        Returns:
            Path to the exported file.
        """
        output = Path(path)
        if format.lower() == "json":
            output.write_text(config.to_json(), encoding="utf-8")
        else:
            output.write_text(config.to_yaml(), encoding="utf-8")
        logger.info("Config exported to %s", output)
        return output


def generate_config(
    model: nn.Module,
    goal: str = "latency",
    device: Optional[str] = None,
) -> GeneratedConfig:
    """Convenience function to generate an optimized configuration.

    Args:
        model: PyTorch model to optimize.
        goal: Optimization goal.
        device: Target device.

    Returns:
        GeneratedConfig with optimized settings.
    """
    generator = ConfigGenerator()
    return generator.generate(model, goal=goal, device=device)
