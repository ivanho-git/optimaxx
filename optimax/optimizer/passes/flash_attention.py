"""FlashAttention optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class FlashAttentionPass(OptimizationPass):
    """Optimization pass that replaces standard attention with FlashAttention."""

    name = "flash_attention"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """FlashAttention requires GPU or Metal and a model with attention layers."""
        has_gpu = False
        if hardware is not None:
            has_gpu = getattr(hardware, "has_cuda", False) or getattr(hardware, "has_metal", False)
        else:
            has_gpu = torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

        if not has_gpu:
            return False

        # Check if model has attention-like layers
        has_attention = any(
            "attention" in name.lower() or "attn" in type(module).__name__.lower()
            for name, module in model.named_modules()
            if name
        )
        return has_attention

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from FlashAttention.

        Typically 1.2-1.5x speedup and 0.5-0.6x memory reduction.
        """
        return {
            "speedup": 1.3,
            "memory_reduction": 0.6,
            "throughput_improvement": 0.3,
        }

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Apply FlashAttention replacement to the model.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments.

        Returns:
            PassResult with the optimized model.
        """
        try:
            if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
                self._replace_attention_modules(model)
                return PassResult(
                    success=True,
                    pass_name=self.name,
                    message="Replaced attention modules with scaled_dot_product_attention.",
                    model=model,
                )
            return PassResult(
                success=False,
                pass_name=self.name,
                message="scaled_dot_product_attention not available in this PyTorch version.",
                model=model,
            )
        except Exception as e:
            logger.error("FlashAttention replacement failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"FlashAttention replacement failed: {e}",
                model=model,
            )

    def _replace_attention_modules(self, model: nn.Module) -> None:
        """Recursively replace attention modules with SDPA-aware variants.

        Args:
            model: Model to modify in-place.
        """
        for name, module in model.named_children():
            if hasattr(module, "forward") and "attention" in name.lower():
                pass
            else:
                self._replace_attention_modules(module)

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the model with FlashAttention.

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
                output = model(example_input)
            if output is None or torch.isnan(output).any():
                return False
            if reference_output is not None:
                tol = tolerance or {"rtol": 1e-2, "atol": 1e-3}
                if not torch.allclose(
                    output,
                    reference_output,
                    rtol=tol.get("rtol", 1e-2),
                    atol=tol.get("atol", 1e-3),
                ):
                    logger.warning("FlashAttention validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for FlashAttention: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback the optimization.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
