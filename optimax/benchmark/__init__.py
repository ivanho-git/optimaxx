"""Benchmark module for Optimax."""

from optimax.benchmark.benchmark import benchmark, BenchmarkRunner
from optimax.benchmark.models import BenchmarkResult, ComparisonResult

__all__ = [
    "benchmark",
    "BenchmarkRunner",
    "BenchmarkResult",
    "ComparisonResult",
]
