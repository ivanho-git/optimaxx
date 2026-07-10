"""Channels-last memory layout optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class ChannelsLastPass(OptimizationPass):
    """Optimization pass that converts conv models to channels-last format."""

    name = "channels_last"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """Channels-last benefits CNNs on GPUs with Tensor Cores."""
        has_conv = any(
            isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
            for m in model.modules()
        )
        if not has_conv:
            return False
        has_gpu = False
        if hardware is not None:
            has_gpu = getattr(hardware, "has_cuda", False) or getattr(hardware, "has_metal", False)
        else:
            has_gpu = torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        return has_gpu

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from channels-last.

        Typically gives 1.05-1.15x speedup for conv models on Tensor Core GPUs.
        """
        return {"speedup": 1.1, "memory_reduction": 0.0, "throughput_improvement": 0.1}

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Convert model to channels-last memory format.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments.

        Returns:
            PassResult with the optimized model.
        """
        self._save_state(model)
        try:
            model = model.to(memory_format=torch.channels_last)
            return PassResult(
                success=True,
                pass_name=self.name,
                message="Model converted to channels-last memory format.",
                model=model,
            )
        except Exception as e:
            logger.error("Channels-last conversion failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"Channels-last conversion failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the model with channels-last format.

        Args:
            model: The optimized model.
            example_input: Example input tensor.
            reference_output: Optional reference output.
            tolerance: Optional tolerance dict.

        Returns:
            True if validation passes.
        """
        try:
            with torch.no_grad():
                # Convert input to channels-last for validation if it's an image
                if example_input.dim() == 4:
                    inp = example_input.to(memory_format=torch.channels_last)
                else:
                    inp = example_input
                output = model(inp)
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
                    logger.warning("Channels-last validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for channels-last: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback the channels-last conversion.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
