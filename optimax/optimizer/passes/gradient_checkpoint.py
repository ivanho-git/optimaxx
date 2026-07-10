"""Gradient checkpointing optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class GradientCheckpointPass(OptimizationPass):
    """Optimization pass that enables gradient checkpointing."""

    name = "gradient_checkpointing"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """Gradient checkpointing requires a model that supports training."""
        has_trainable = any(p.requires_grad for p in model.parameters())
        return has_trainable

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from gradient checkpointing.

        Gradient checkpointing trades ~20% compute for ~50% memory reduction.
        """
        if goal == "memory":
            return {"memory_reduction": 0.5, "speedup": 0.8}
        return {"speedup": 0.8, "memory_reduction": 0.5}

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Enable gradient checkpointing on the model.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments (e.g., 'use_reentrant' for checkpoint).

        Returns:
            PassResult with checkpointing enabled.
        """
        self._save_state(model)
        try:
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
                return PassResult(
                    success=True,
                    pass_name=self.name,
                    message="Gradient checkpointing enabled via model method.",
                    model=model,
                )

            original_forward = model.forward
            use_reentrant = kwargs.get("use_reentrant", True)

            def checkpointed_forward(*args: Any, **fwd_kwargs: Any) -> Any:
                return torch.utils.checkpoint.checkpoint(
                    original_forward, *args, use_reentrant=use_reentrant, **fwd_kwargs
                )

            model.forward = checkpointed_forward  # type: ignore[method-assign]
            return PassResult(
                success=True,
                pass_name=self.name,
                message="Gradient checkpointing wrapped around model.forward.",
                model=model,
            )
        except Exception as e:
            logger.error("Gradient checkpointing failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"Gradient checkpointing failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the model with gradient checkpointing.

        Args:
            model: The model.
            example_input: Example input tensor.
            reference_output: Optional reference output.
            tolerance: Optional tolerance dict.

        Returns:
            True if validation passes.
        """
        try:
            output = model(example_input)
            if isinstance(output, torch.Tensor) and output.requires_grad:
                output.sum().backward()
            return True
        except Exception as e:
            logger.warning("Validation failed for gradient checkpointing: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback gradient checkpointing.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
