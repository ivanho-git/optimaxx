"""TensorRT optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class TensorRTPass(OptimizationPass):
    """Optimization pass that prepares the model for TensorRT."""

    name = "tensorrt"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """TensorRT requires NVIDIA GPU and optional torch_tensorrt."""
        if hardware is not None and not getattr(hardware, "has_cuda", False):
            return False
        if not torch.cuda.is_available():
            return False
        try:
            import torch_tensorrt  # noqa: F401
            return True
        except ImportError:
            return False

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from TensorRT compilation.

        TensorRT typically gives 1.5-3x speedup for inference on NVIDIA GPUs.
        """
        return {
            "speedup": 2.0,
            "memory_reduction": 0.2,
            "throughput_improvement": 1.0,
        }

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Prepare the model for TensorRT inference.

        Args:
            model: The model to optimize.
            **kwargs: Additional arguments (e.g., 'example_input', 'path').

        Returns:
            PassResult with the optimized model or path.
        """
        example_input = kwargs.get("example_input")
        path = kwargs.get("path", "model.trt")
        if example_input is None:
            return PassResult(
                success=False,
                pass_name=self.name,
                message="TensorRT pass requires example_input.",
                model=model,
            )
        try:
            import torch_tensorrt  # type: ignore[import-untyped]
            trt_model = torch_tensorrt.compile(
                model,
                inputs=[example_input],
                enabled_precisions={torch.float32, torch.float16},
            )
            return PassResult(
                success=True,
                pass_name=self.name,
                message="Model compiled with Torch-TensorRT.",
                model=trt_model,
                metrics={"tensorrt_path": path},
            )
        except ImportError:
            logger.warning("torch_tensorrt not available; skipping TensorRT compilation.")
            return PassResult(
                success=False,
                pass_name=self.name,
                message="torch_tensorrt not installed.",
                model=model,
            )
        except Exception as e:
            logger.error("TensorRT compilation failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"TensorRT compilation failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the model before TensorRT compilation.

        Args:
            model: The model.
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
                    logger.warning("TensorRT validation: outputs differ beyond tolerance")
                    return False
            return True
        except Exception as e:
            logger.warning("Validation failed for TensorRT: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback TensorRT optimization.

        Args:
            model: The current model.

        Returns:
            The model with restored state.
        """
        return self._restore_state(model)
