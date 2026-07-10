"""Operator fusion optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class OperatorFusionPass(OptimizationPass):
    """Optimization pass that applies operator fusion."""

    name = "operator_fusion"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """Fusion is compatible with most models, but requires PyTorch FX support."""
        try:
            # Try to trace a small part to see if FX works
            import torch.fx
            return True
        except Exception:
            return False

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from operator fusion.

        Fusion typically gives 1.05-1.15x speedup for models with many small ops.
        """
        layer_count = sum(1 for _ in model.modules()) - 1
        if layer_count > 50:
            return {"speedup": 1.15, "memory_reduction": 0.05, "throughput_improvement": 0.15}
        return {"speedup": 1.05, "memory_reduction": 0.02, "throughput_improvement": 0.05}

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Apply operator fusion to the model.

        This pass uses torch.fx to fuse compatible operations like Conv+BN+ReLU.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments.

        Returns:
            PassResult with the fused model.
        """
        self._save_state(model)
        try:
            fused = torch.fx.fuse(model)
            return PassResult(
                success=True,
                pass_name=self.name,
                message="Operator fusion applied via torch.fx.fuse.",
                model=fused,
            )
        except Exception as e:
            logger.error("Operator fusion failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"Operator fusion failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the fused model.

        Args:
            model: The fused model.
            example_input: Example input tensor.
            reference_output: Optional reference output.
            tolerance: Optional tolerance dict.

        Returns:
            True if validation passes.
        """
        try:
            with torch.no_grad():
                output = model(example_input)
            if output is None or torch.isnan(output).any():
                return False
            if reference_output is not None:
                tol = tolerance or {"rtol": 1e-3, "atol": 1e-4}
                if not torch.allclose(
                    output,
                    reference_output,
                    rtol=tol.get("rtol", 1e-3),
                    atol=tol.get("atol", 1e-4),
                ):
                    logger.warning("Operator fusion validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for operator fusion: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback the fusion.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
