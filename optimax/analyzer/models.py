"""Data models for the analyzer."""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class LayerInfo:
    """Information about a single layer/module."""

    name: str
    type: str
    parameters: int
    trainable_parameters: int
    frozen_parameters: int
    input_shapes: list[Optional[tuple[int, ...]]] = field(default_factory=list)
    output_shapes: list[Optional[tuple[int, ...]]] = field(default_factory=list)
    memory_mb: float = 0.0
    flops: Optional[int] = None
    children: list["LayerInfo"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "type": self.type,
            "parameters": self.parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.frozen_parameters,
            "input_shapes": [list(s) if s else None for s in self.input_shapes],
            "output_shapes": [list(s) if s else None for s in self.output_shapes],
            "memory_mb": self.memory_mb,
            "flops": self.flops,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class TensorProfile:
    """Profile of tensor activations."""

    shape: tuple[int, ...]
    dtype: str
    elements: int
    memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "elements": self.elements,
            "memory_bytes": self.memory_bytes,
        }


@dataclass
class ModelProfile:
    """Complete profile of a PyTorch model."""

    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    model_size_mb: float
    estimated_memory_mb: float
    estimated_flops: Optional[int] = None
    layer_hierarchy: list[LayerInfo] = field(default_factory=list)
    layer_count: int = 0
    tensor_profiles: list[TensorProfile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.frozen_parameters,
            "model_size_mb": self.model_size_mb,
            "estimated_memory_mb": self.estimated_memory_mb,
            "estimated_flops": self.estimated_flops,
            "layer_hierarchy": [l.to_dict() for l in self.layer_hierarchy],
            "layer_count": self.layer_count,
            "tensor_profiles": [t.to_dict() for t in self.tensor_profiles],
        }
