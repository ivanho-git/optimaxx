"""Data models for benchmarking."""

from dataclasses import dataclass, field
from typing import Any, Optional

from optimax.profiler.models import ProfileResult


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""

    name: str
    profile: ProfileResult
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "profile": self.profile.to_dict(),
            "metadata": self.metadata,
        }


@dataclass
class ComparisonResult:
    """Comparison between two benchmark results."""

    baseline: BenchmarkResult
    optimized: BenchmarkResult
    speedup: float
    memory_reduction: Optional[float] = None
    throughput_improvement: Optional[float] = None
    is_significant: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "baseline": self.baseline.to_dict(),
            "optimized": self.optimized.to_dict(),
            "speedup": self.speedup,
            "memory_reduction": self.memory_reduction,
            "throughput_improvement": self.throughput_improvement,
            "is_significant": self.is_significant,
        }
