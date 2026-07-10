"""Profiler module for Optimax."""

from optimax.profiler.profiler import ModelProfiler, profile
from optimax.profiler.models import ProfileResult, LatencyStats, MemoryStats

__all__ = [
    "profile",
    "ModelProfiler",
    "ProfileResult",
    "LatencyStats",
    "MemoryStats",
]
