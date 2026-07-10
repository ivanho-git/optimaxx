"""Memory tracking for Optimax."""

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import psutil
import torch

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class MemorySnapshot:
    """A single memory snapshot."""

    timestamp: float
    cpu_rss_mb: float
    cpu_vms_mb: float
    gpu_allocated_mb: Optional[float] = None
    gpu_reserved_mb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "timestamp": self.timestamp,
            "cpu_rss_mb": self.cpu_rss_mb,
            "cpu_vms_mb": self.cpu_vms_mb,
            "gpu_allocated_mb": self.gpu_allocated_mb,
            "gpu_reserved_mb": self.gpu_reserved_mb,
        }


@dataclass
class MemoryTimeline:
    """A timeline of memory snapshots."""

    snapshots: list[MemorySnapshot] = field(default_factory=list)

    def peak_cpu_rss_mb(self) -> float:
        """Return the peak CPU RSS memory."""
        if not self.snapshots:
            return 0.0
        return max(s.cpu_rss_mb for s in self.snapshots)

    def peak_gpu_allocated_mb(self) -> Optional[float]:
        """Return the peak GPU allocated memory."""
        if not self.snapshots:
            return None
        values = [s.gpu_allocated_mb for s in self.snapshots if s.gpu_allocated_mb is not None]
        return max(values) if values else None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "snapshots": [s.to_dict() for s in self.snapshots],
            "peak_cpu_rss_mb": self.peak_cpu_rss_mb(),
            "peak_gpu_allocated_mb": self.peak_gpu_allocated_mb(),
        }


class MemoryTracker:
    """Tracks memory usage over time."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        """Initialize the tracker.

        Args:
            device: Optional torch device for GPU tracking.
        """
        self.device = device
        self._timeline = MemoryTimeline()
        self._running = False

    def _snapshot(self) -> MemorySnapshot:
        """Take a memory snapshot."""
        process = psutil.Process()
        mem_info = process.memory_info()
        gpu_allocated: Optional[float] = None
        gpu_reserved: Optional[float] = None
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated(self.device) / (1024 * 1024)
            gpu_reserved = torch.cuda.memory_reserved(self.device) / (1024 * 1024)
        return MemorySnapshot(
            timestamp=time.perf_counter(),
            cpu_rss_mb=mem_info.rss / (1024 * 1024),
            cpu_vms_mb=mem_info.vms / (1024 * 1024),
            gpu_allocated_mb=gpu_allocated,
            gpu_reserved_mb=gpu_reserved,
        )

    def start(self) -> None:
        """Start tracking memory."""
        self._timeline.snapshots.clear()
        self._running = True
        self._timeline.snapshots.append(self._snapshot())

    def record(self) -> None:
        """Record a memory snapshot."""
        if self._running:
            self._timeline.snapshots.append(self._snapshot())

    def stop(self) -> MemoryTimeline:
        """Stop tracking and return the timeline.

        Returns:
            MemoryTimeline with all recorded snapshots.
        """
        self._running = False
        self._timeline.snapshots.append(self._snapshot())
        return self._timeline

    @property
    def timeline(self) -> MemoryTimeline:
        """Return the current timeline.

        Returns:
            MemoryTimeline with recorded snapshots.
        """
        return self._timeline

    def get_timeline(self) -> MemoryTimeline:
        """Return the current timeline.

        Returns:
            MemoryTimeline with recorded snapshots.
        """
        return self._timeline


class track_memory:
    """Context manager for tracking memory around a block of code."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        """Initialize the context manager.

        Args:
            device: Optional torch device for GPU tracking.
        """
        self.tracker = MemoryTracker(device=device)
        self.timeline: Optional[MemoryTimeline] = None

    def __enter__(self) -> MemoryTracker:
        """Start tracking."""
        self.tracker.start()
        return self.tracker

    def __exit__(self, *args: object) -> None:
        """Stop tracking."""
        self.timeline = self.tracker.stop()
