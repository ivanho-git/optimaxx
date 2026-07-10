"""Mixed precision optimization pass."""

from typing import Any

import torch

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class MixedPrecisionPass(OptimizationPass):
    """Optimization pass that applies automatic mixed precision (AMP)."""

    name = "mixed_precision"

    def check_compatibility(
        self,
        model: torch.nn.Module,
        hardware: Any = None,
    ) -> bool:
        """Mixed precision requires GPU or Metal support for meaningful gains."""
        if hardware is None:
            return torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        return getattr(hardware, "has_cuda", False) or getattr(hardware, "has_metal", False)

    def estimate_improvement(
        self,
        model: torch.nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from mixed precision.

        fp16/bf16 typically gives 1.5-2x speedup on Tensor Core GPUs and 0.5x memory savings.
        """
        has_cuda = getattr(hardware, "has_cuda", False) if hardware else torch.cuda.is_available()
        speedup = 1.5 if has_cuda else 1.2
        return {
            "speedup": speedup,
            "memory_reduction": 0.5,
            "throughput_improvement": speedup - 1.0,
        }

    def apply(self, model: torch.nn.Module, **kwargs: Any) -> PassResult:
        """Apply AMP configuration to the model.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments (e.g., 'dtype' for target dtype).

        Returns:
            PassResult with the optimized model.
        """
        self._save_state(model)
        dtype_str = kwargs.get("dtype", "fp16")
        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        dtype = dtype_map.get(dtype_str, torch.float16)
        device_type = kwargs.get("device_type", "cuda")

        try:
            import copy
            converted = copy.deepcopy(model).to(dtype)
            return PassResult(
                success=True,
                pass_name=self.name,
                message=f"Model converted to {dtype_str} for {device_type}.",
                model=converted,
                metrics={"dtype": dtype_str, "device_type": device_type},
            )
        except Exception as e:
            logger.error("Mixed precision conversion failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"Mixed precision conversion failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: torch.nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the mixed precision model.

        Args:
            model: The optimized model.
            example_input: Example input tensor.
            reference_output: Optional reference output.
            tolerance: Optional tolerance dict.

        Returns:
            True if the model runs and produces valid output.
        """
        try:
            with torch.no_grad():
                # Convert input to model dtype for validation
                input_dtype = next(model.parameters()).dtype
                example_input_converted = example_input.to(input_dtype)
                output = model(example_input_converted)
            if output is None or torch.isnan(output).any():
                return False
            if reference_output is not None:
                tol = tolerance or {"rtol": 1e-2, "atol": 1e-3}
                if not torch.allclose(
                    output.float(),
                    reference_output.float(),
                    rtol=tol.get("rtol", 1e-2),
                    atol=tol.get("atol", 1e-3),
                ):
                    logger.warning("Mixed precision validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for mixed precision: %s", e)
            return False

    def rollback(self, model: torch.nn.Module) -> torch.nn.Module:
        """Rollback to the original model state.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
