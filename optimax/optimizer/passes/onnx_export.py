"""ONNX export optimization pass."""

from typing import Any

import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


@PassRegistry.register
class ONNXExportPass(OptimizationPass):
    """Optimization pass that exports the model to ONNX."""

    name = "onnx_export"

    def check_compatibility(
        self,
        model: nn.Module,
        hardware: Any = None,
    ) -> bool:
        """ONNX export requires the model to be traceable."""
        try:
            import torch.onnx
            return True
        except Exception:
            return False

    def estimate_improvement(
        self,
        model: nn.Module,
        goal: str = "latency",
        hardware: Any = None,
    ) -> dict[str, float]:
        """Estimate improvement from ONNX export.

        ONNX export is primarily a format conversion, not an in-place optimization.
        It enables downstream optimizations via ONNX Runtime.
        """
        return {"speedup": 1.0, "memory_reduction": 0.0, "throughput_improvement": 0.0}

    def apply(self, model: nn.Module, **kwargs: Any) -> PassResult:
        """Export the model to ONNX format.

        Args:
            model: The model to export.
            **kwargs: Additional arguments (e.g., 'example_input', 'path' for export path).

        Returns:
            PassResult with the exported model path.
        """
        example_input = kwargs.get("example_input")
        path = kwargs.get("path", "model.onnx")
        if example_input is None:
            return PassResult(
                success=False,
                pass_name=self.name,
                message="ONNX export requires example_input.",
                model=model,
            )
        try:
            torch.onnx.export(
                model,
                example_input,
                path,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            )
            return PassResult(
                success=True,
                pass_name=self.name,
                message=f"Model exported to ONNX at {path}.",
                model=model,
                metrics={"onnx_path": path},
            )
        except Exception as e:
            logger.error("ONNX export failed: %s", e)
            return PassResult(
                success=False,
                pass_name=self.name,
                message=f"ONNX export failed: {e}",
                model=model,
            )

    def validate(
        self,
        model: nn.Module,
        example_input: torch.Tensor,
        reference_output: Any = None,
        tolerance: Any = None,
    ) -> bool:
        """Validate the model before ONNX export.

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
            return output is not None
        except Exception as e:
            logger.warning("Validation failed for ONNX export: %s", e)
            return False

    def rollback(self, model: nn.Module) -> nn.Module:
        """Rollback ONNX export (no-op since model is unchanged).

        Args:
            model: The current model.

        Returns:
            The model unchanged.
        """
        return model
