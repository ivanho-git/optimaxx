"""Report generation for Optimax."""

from dataclasses import dataclass, field
from typing import Any, Optional

import json

from optimax.analyzer.models import ModelProfile
from optimax.analyzer.recommendation import Recommendation
from optimax.benchmark.models import BenchmarkResult, ComparisonResult
from optimax.hardware.models import HardwareProfile
from optimax.optimizer.base import PassResult
from optimax.optimizer.result import OptimizationResult
from optimax.profiler.models import ProfileResult
from optimax.report.formatters import ConsoleFormatter, HTMLFormatter, JSONFormatter, MarkdownFormatter
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Report:
    """A comprehensive optimization report."""

    hardware: Optional[HardwareProfile] = None
    profile: Optional[ModelProfile] = None
    recommendations: list[Recommendation] = field(default_factory=list)
    pass_results: list[PassResult] = field(default_factory=list)
    benchmark: Optional[BenchmarkResult] = None
    comparison: Optional[ComparisonResult] = None
    optimization_result: Optional[OptimizationResult] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "hardware": self.hardware.to_dict() if self.hardware else None,
            "profile": self.profile.to_dict() if self.profile else None,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "pass_results": [p.to_dict() for p in self.pass_results],
            "benchmark": self.benchmark.to_dict() if self.benchmark else None,
            "comparison": self.comparison.to_dict() if self.comparison else None,
            "optimization_result": self.optimization_result.to_dict() if self.optimization_result else None,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the report to JSON.

        Args:
            indent: JSON indentation.

        Returns:
            JSON string.
        """
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_html(self) -> str:
        """Generate an HTML report.

        Returns:
            HTML string.
        """
        return HTMLFormatter().format(self)

    def to_markdown(self) -> str:
        """Generate a Markdown report.

        Returns:
            Markdown string.
        """
        return MarkdownFormatter().format(self)

    def to_console(self) -> str:
        """Generate a console-formatted report.

        Returns:
            Console-formatted string.
        """
        return ConsoleFormatter().format(self)


def generate_report(
    hardware: Optional[HardwareProfile] = None,
    profile: Optional[ModelProfile] = None,
    recommendations: Optional[list[Recommendation]] = None,
    pass_results: Optional[list[PassResult]] = None,
    benchmark: Optional[BenchmarkResult] = None,
    comparison: Optional[ComparisonResult] = None,
    optimization_result: Optional[OptimizationResult] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Report:
    """Convenience function to create a report.

    Args:
        hardware: Hardware profile.
        profile: Model profile.
        recommendations: Optimization recommendations.
        pass_results: Results from optimization passes.
        benchmark: Benchmark result.
        comparison: Comparison result.
        optimization_result: Full optimization result.
        metadata: Additional metadata.

    Returns:
        A Report instance.
    """
    return Report(
        hardware=hardware,
        profile=profile,
        recommendations=recommendations or [],
        pass_results=pass_results or [],
        benchmark=benchmark,
        comparison=comparison,
        optimization_result=optimization_result,
        metadata=metadata or {},
    )
