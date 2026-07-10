"""Base classes for optimization passes."""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PassResult:
    """Result of an optimization pass."""

    success: bool
    pass_name: str
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)
    model: Optional[torch.nn.Module] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "success": self.success,
            "pass_name": self.pass_name,
            "message": self.message,
            "metrics": self.metrics,
        }


class OptimizationPass:
    """Base class for an optimization pass.

    Each pass must be independent and support validation and rollback.
    Passes declare their compatibility, estimate improvements, and
    support numerical validation via torch.allclose().
    """

    name: str = "base"

    def __init__(self) -> None:
        """Initialize the pass."""
        self._original_state: Optional[torch.nn.Module] = None

    def check_compatibility(
        self,
        model: torch.nn.Module,
        hardware: Optional[Any] = None,
    ) -> bool:
        """Check whether this pass is compatible with the model and hardware.

        Args:
            model: The model to check compatibility against.
            hardware: Optional hardware profile.

        Returns:
            True if the pass can be applied.
        """
        return True

    def estimate_improvement(
        self,
        model: torch.nn.Module,
        goal: str = "latency",
        hardware: Optional[Any] = None,
    ) -> dict[str, float]:
        """Estimate the expected improvement from this pass.

        Returns a dictionary with keys like 'speedup', 'memory_reduction',
        'throughput_improvement' depending on what the pass targets.

        Args:
            model: The model to estimate for.
            goal: The optimization goal.
            hardware: Optional hardware profile.

        Returns:
            Dictionary of estimated metric improvements.
        """
        return {}

    def score(
        self,
        model: torch.nn.Module,
        goal: str = "latency",
        hardware: Optional[Any] = None,
    ) -> float:
        """Score this pass for the given goal. Higher is better.

        Args:
            model: The model to score for.
            goal: The optimization goal.
            hardware: Optional hardware profile.

        Returns:
            A numeric score. Higher means the pass is more beneficial.
        """
        estimates = self.estimate_improvement(model, goal, hardware)
        if not estimates:
            return 0.0

        # Goal-aware scoring
        if goal == "latency" and "speedup" in estimates:
            return estimates["speedup"]
        elif goal == "memory" and "memory_reduction" in estimates:
            return estimates["memory_reduction"]
        elif goal == "throughput" and "throughput_improvement" in estimates:
            return estimates["throughput_improvement"]
        elif goal == "balanced":
            # Average of available metrics
            values = list(estimates.values())
            return sum(values) / len(values) if values else 0.0
        else:
            return max(estimates.values()) if estimates else 0.0

    def apply(self, model: torch.nn.Module, **kwargs: Any) -> PassResult:
        """Apply the optimization pass to a model.

        Args:
            model: The model to optimize.
            **kwargs: Additional pass-specific arguments.

        Returns:
            PassResult indicating success or failure.
        """
        raise NotImplementedError

    def validate(
        self,
        model: torch.nn.Module,
        example_input: torch.Tensor,
        reference_output: Optional[torch.Tensor] = None,
        tolerance: Optional[dict[str, float]] = None,
    ) -> bool:
        """Validate that the optimized model produces correct outputs.

        Performs numerical validation using torch.allclose() against a
        reference output when provided.

        Args:
            model: The optimized model.
            example_input: An example input tensor.
            reference_output: Optional reference output from the original model.
            tolerance: Optional dict with 'rtol' and 'atol' keys.

        Returns:
            True if validation passes, False otherwise.
        """
        try:
            with torch.no_grad():
                output = model(example_input)
            if output is None:
                return False
            if isinstance(output, torch.Tensor):
                if torch.isnan(output).any():
                    return False
                if reference_output is not None:
                    tol = tolerance or {"rtol": 1e-3, "atol": 1e-4}
                    if not torch.allclose(output, reference_output, rtol=tol.get("rtol", 1e-3), atol=tol.get("atol", 1e-4)):
                        logger.warning(
                            "Validation failed: outputs not within tolerance "
                            "(rtol=%s, atol=%s)",
                            tol.get("rtol", 1e-3),
                            tol.get("atol", 1e-4),
                        )
                        return False
            return True
        except Exception as e:
            logger.warning("Validation failed with exception: %s", e)
            return False

    def rollback(self, model: torch.nn.Module) -> torch.nn.Module:
        """Rollback the optimization if possible.

        Args:
            model: The current model state.

        Returns:
            The original model state (or best effort reconstruction).
        """
        return model

    def _save_state(self, model: torch.nn.Module) -> None:
        """Save the model for rollback.

        Args:
            model: Model to save state from.
        """
        import copy

        try:
            self._original_state = copy.deepcopy(model)
        except Exception as e:
            logger.warning("Failed to save model for rollback: %s", e)

    def _restore_state(self, model: torch.nn.Module) -> torch.nn.Module:
        """Restore the original model.

        Args:
            model: Model to restore state into (ignored if deep copy succeeded).

        Returns:
            The original model snapshot.
        """
        if self._original_state is not None:
            return self._original_state
        return model
