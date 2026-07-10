"""Optimax: An intelligent AI model optimization framework for PyTorch."""

from optimax.analyzer import analyze
from optimax.optimizer import optimize, OptimizationResult
from optimax.benchmark import benchmark
from optimax.hardware import detect_hardware
from optimax.report import Report, generate_report
from optimax.config import load_config
from optimax.version import __version__

__all__ = [
    "analyze",
    "optimize",
    "benchmark",
    "detect_hardware",
    "generate_report",
    "load_config",
    "OptimizationResult",
    "Report",
    "__version__",
]
