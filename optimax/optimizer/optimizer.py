"""Optimization orchestrator for Optimax."""

from typing import Any, Optional

import torch

from optimax.config import Config
from optimax.hardware import HardwareProfile, detect_hardware
from optimax.optimizer.base import PassResult
from optimax.optimizer.pipeline import OptimizationPipeline
from optimax.optimizer.result import OptimizationResult
from optimax.logging import get_logger

logger = get_logger(__name__)


class Optimizer:
    """Orchestrates model optimization using the OptimizationPipeline."""

    def __init__(
        self,
        config: Optional[Config] = None,
        hardware: Optional[HardwareProfile] = None,
    ) -> None:
        """Initialize the optimizer.

        Args:
            config: Optional configuration.
            hardware: Optional hardware profile. Auto-detected if not provided.
        """
        self.config = config or Config()
        self.hardware = hardware or detect_hardware()
        self._pipeline = OptimizationPipeline(config=self.config, hardware=self.hardware)

    def optimize(
        self,
        model: torch.nn.Module,
        goal: Optional[str] = None,
        passes: Optional[list[str]] = None,
        example_input: Optional[torch.Tensor] = None,
        validate: bool = True,
        input_fn: Optional[Any] = None,
        device: Optional[torch.device] = None,
        return_full_result: bool = False,
        tolerance: Optional[dict[str, float]] = None,
    ) -> OptimizationResult | torch.nn.Module | tuple[torch.nn.Module, list[PassResult]]:
        """Optimize a model using the intelligent pipeline.

        Args:
            model: The model to optimize.
            goal: Optimization goal (overrides config.goal).
            passes: List of pass names to apply. Defaults to auto-selected passes.
            example_input: Example input for validation.
            validate: Whether to validate each pass.
            input_fn: Callable returning input tensors for benchmarking. Required
                unless example_input is provided and you are using the old API.
            device: Device to run on.
            return_full_result: If True, return a full OptimizationResult.
            tolerance: Validation tolerance dict with 'rtol' and 'atol'.

        Returns:
            If return_full_result is True: OptimizationResult.
            If input_fn is provided: the optimized model (or OptimizationResult).
            For backwards compatibility: (model, pass_results) if using old API.
        """
        goal = goal or self.config.goal

        # If no input_fn provided, fall back to old behavior (no benchmarking, just apply passes)
        if input_fn is None:
            logger.warning(
                "No input_fn provided. Running in legacy mode without performance benchmarking. "
                "Pass input_fn to enable intelligent optimization decisions."
            )
            current_model = model
            results: list[PassResult] = []
            from optimax.analyzer import analyze
            from optimax.analyzer.recommendation import RecommendationEngine
            from optimax.optimizer.pass_registry import PassRegistry

            if passes is None:
                profile = analyze(current_model)
                recs = RecommendationEngine(
                    model=current_model,
                    profile=profile,
                    hardware=self.hardware,
                ).generate()
                passes = [r.pass_name for r in recs if r.pass_name is not None]
                logger.info("Auto-selected passes: %s", passes)

            for pass_name in passes or []:
                pass_class = PassRegistry.get(pass_name)
                if pass_class is None:
                    logger.warning("Unknown pass: %s", pass_name)
                    results.append(
                        PassResult(
                            success=False,
                            pass_name=pass_name,
                            message=f"Pass {pass_name} is not registered.",
                        )
                    )
                    continue

                instance = pass_class()
                logger.info("Applying pass: %s", pass_name)
                try:
                    result = instance.apply(current_model)
                    if result.model is not None:
                        current_model = result.model

                    if validate and example_input is not None and result.success:
                        valid = instance.validate(current_model, example_input)
                        if not valid:
                            logger.warning("Validation failed for pass %s; rolling back.", pass_name)
                            current_model = instance.rollback(current_model)
                            result = PassResult(
                                success=False,
                                pass_name=pass_name,
                                message="Validation failed; rollback performed.",
                                model=current_model,
                            )

                    results.append(result)
                except Exception as e:
                    logger.error("Pass %s raised an exception: %s", pass_name, e)
                    results.append(
                        PassResult(
                            success=False,
                            pass_name=pass_name,
                            message=f"Exception: {e}",
                            model=current_model,
                        )
                    )

            return (current_model, results)

        # Use the intelligent pipeline
        return self._pipeline.run(
            model=model,
            input_fn=input_fn,
            goal=goal,
            passes=passes,
            example_input=example_input,
            validate=validate,
            device=device,
            return_full_result=return_full_result,
            tolerance=tolerance,
        )


def optimize(
    model: torch.nn.Module,
    goal: str = "latency",
    hardware: str = "auto",
    passes: Optional[list[str]] = None,
    example_input: Optional[torch.Tensor] = None,
    config: Optional[Config] = None,
    validate: bool = True,
    input_fn: Optional[Any] = None,
    device: Optional[torch.device] = None,
    return_full_result: bool = False,
    tolerance: Optional[dict[str, float]] = None,
) -> OptimizationResult | torch.nn.Module | tuple[torch.nn.Module, list[PassResult]]:
    """Convenience function to optimize a model.

    Args:
        model: The model to optimize.
        goal: Optimization goal.
        hardware: Hardware target ('auto' detects).
        passes: List of pass names to apply.
        example_input: Example input for validation.
        config: Optional configuration.
        validate: Whether to validate passes.
        input_fn: Callable returning input tensors for benchmarking.
        device: Device to use.
        return_full_result: If True, return a full OptimizationResult.
        tolerance: Validation tolerance dict with 'rtol' and 'atol'.

    Returns:
        The optimized model by default, or OptimizationResult if return_full_result is True.
    """
    cfg = config or Config(goal=goal, hardware=hardware)
    hw = detect_hardware() if hardware == "auto" else None
    optimizer = Optimizer(config=cfg, hardware=hw)
    return optimizer.optimize(
        model=model,
        goal=goal,
        passes=passes,
        example_input=example_input,
        validate=validate,
        input_fn=input_fn,
        device=device,
        return_full_result=return_full_result,
        tolerance=tolerance,
    )
