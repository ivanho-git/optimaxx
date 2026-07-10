"""Optimization result types for Optimax."""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.benchmark.models import BenchmarkResult
from optimax.optimizer.base import PassResult


@dataclass
class OptimizationResult:
    """Complete result of an optimization run.

    Attributes:
        optimized_model: The final optimized model.
        original_latency_ms: Mean forward latency of the original model.
        optimized_latency_ms: Mean forward latency of the optimized model.
        speedup: Speedup factor (original / optimized).
        memory_saved_mb: GPU memory saved, if measurable.
        applied_passes: List of pass names that were successfully applied and kept.
        failed_passes: List of pass names that failed or were rolled back.
        skipped_passes: List of pass names that were skipped due to incompatibility.
        benchmark_before: Benchmark result for the original model.
        benchmark_after: Benchmark result for the optimized model.
        validation_passed: Whether all applied passes passed validation.
        messages: List of human-readable messages from the optimization run.
        pass_results: Detailed results for every pass attempted.
    """

    optimized_model: torch.nn.Module
    original_latency_ms: float
    optimized_latency_ms: float
    speedup: float
    memory_saved_mb: Optional[float] = None
    applied_passes: list[str] = field(default_factory=list)
    failed_passes: list[str] = field(default_factory=list)
    skipped_passes: list[str] = field(default_factory=list)
    benchmark_before: Optional[BenchmarkResult] = None
    benchmark_after: Optional[BenchmarkResult] = None
    validation_passed: bool = True
    messages: list[str] = field(default_factory=list)
    pass_results: list[PassResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "original_latency_ms": self.original_latency_ms,
            "optimized_latency_ms": self.optimized_latency_ms,
            "speedup": self.speedup,
            "memory_saved_mb": self.memory_saved_mb,
            "applied_passes": self.applied_passes,
            "failed_passes": self.failed_passes,
            "skipped_passes": self.skipped_passes,
            "validation_passed": self.validation_passed,
            "messages": self.messages,
            "pass_results": [p.to_dict() for p in self.pass_results],
            "benchmark_before": self.benchmark_before.to_dict() if self.benchmark_before else None,
            "benchmark_after": self.benchmark_after.to_dict() if self.benchmark_after else None,
        }
