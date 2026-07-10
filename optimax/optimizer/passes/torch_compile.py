"""Torch compile optimization pass."""

from typing import Any

import torch

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class TorchCompilePass(OptimizationPass):
    """Optimization pass that applies torch.compile()."""

    name = "torch_compile"

    def check_compatibility(
        self,
        model: torch.nn.Module,
        hardware: Any = None,
    ) -> bool:
        """Check if torch.compile is available (PyTorch 2.x)."""
        if not hasattr(torch, "compile"):
            return False
        if hardware is not None and hasattr(hardware, "has_cuda") and not hardware.has_cuda:
            # torch.compile works on CPU too, but benefits are smaller
            pass
        return True

    def estimate_improvement(
        self,
        model: torch.nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from torch.compile.

        torch.compile typically gives 1.1-1.5x speedup depending on model size.
        """
        speedup = 1.2
        if hardware is not None and getattr(hardware, "has_cuda", False):
            speedup = 1.3
        return {"speedup": speedup, "throughput_improvement": speedup - 1.0}

    def apply(self, model: torch.nn.Module, **kwargs: Any) -> PassResult:
        """Apply torch.compile to the model.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments forwarded to torch.compile.

        Returns:
            PassResult with the compiled model.
        """
        try:
            compiled = torch.compile(model, **kwargs)
            return PassResult(
                success=True,
                pass_name=self.name,
                message="Model successfully compiled with torch.compile.",
                model=compiled,
            )
        except Exception as e:
            logger.error("torch.compile failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"torch.compile failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: torch.nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the compiled model.

        Args:
            model: The compiled model.
            example_input: Example input tensor.
            reference_output: Optional reference output.
            tolerance: Optional tolerance dict.

        Returns:
            True if outputs match expectations.
        """
        try:
            with torch.no_grad():
                output = model(example_input)
            if output is None or not isinstance(output, torch.Tensor):
                return False
            if torch.isnan(output).any():
                return False
            if reference_output is not None:
                tol = tolerance or {"rtol": 1e-3, "atol": 1e-4}
                if not torch.allclose(
                    output,
                    reference_output,
                    rtol=tol.get("rtol", 1e-3),
                    atol=tol.get("atol", 1e-4),
                ):
                    logger.warning("torch.compile validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for torch.compile: %s", e)
            return False

    def rollback(self, model: torch.nn.Module) -> torch.nn.Module:
        """Rollback to the original model.

        Args:
            model: The compiled model.

        Returns:
            The original model.
        """
        return self._original_state if isinstance(self._original_state, torch.nn.Module) else model
