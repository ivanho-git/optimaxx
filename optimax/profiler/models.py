"""Data models for the profiler."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LatencyStats:
    """Latency statistics from profiling."""

    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    samples: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "std_ms": self.std_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "samples": self.samples,
        }


@dataclass
class MemoryStats:
    """Memory statistics from profiling."""

    peak_gpu_mb: Optional[float] = None
    peak_cpu_mb: Optional[float] = None
    allocated_gpu_mb: Optional[float] = None
    reserved_gpu_mb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "peak_gpu_mb": self.peak_gpu_mb,
            "peak_cpu_mb": self.peak_cpu_mb,
            "allocated_gpu_mb": self.allocated_gpu_mb,
            "reserved_gpu_mb": self.reserved_gpu_mb,
        }


@dataclass
class ProfileResult:
    """Complete profiling result."""

    forward_latency: LatencyStats
    backward_latency: Optional[LatencyStats] = None
    throughput: Optional[float] = None
    memory: MemoryStats = field(default_factory=MemoryStats)
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "forward_latency": self.forward_latency.to_dict(),
            "backward_latency": self.backward_latency.to_dict() if self.backward_latency else None,
            "throughput": self.throughput,
            "memory": self.memory.to_dict(),
            "device": self.device,
        }
