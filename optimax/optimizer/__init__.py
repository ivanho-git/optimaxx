"""Optimizer module for Optimax."""

# Import passes to ensure registration side-effects run
import optimax.optimizer.passes as _passes_module  # noqa: F401

from optimax.optimizer.optimizer import optimize, Optimizer
from optimax.optimizer.pass_registry import PassRegistry
from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.result import OptimizationResult
from optimax.optimizer.pipeline import OptimizationPipeline

__all__ = [
    "optimize",
    "Optimizer",
    "PassRegistry",
    "OptimizationPass",
    "PassResult",
    "OptimizationResult",
    "OptimizationPipeline",
]