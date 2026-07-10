"""Tests for the memory tracker."""

import pytest
import torch

from optimax.memory import MemoryTracker, track_memory, MemorySnapshot, MemoryTimeline


class TestMemoryTracker:
    """Test suite for memory tracking."""

    def test_snapshot(self) -> None:
        tracker = MemoryTracker()
        tracker.start()
        snapshot = tracker._snapshot()
        assert isinstance(snapshot, MemorySnapshot)
        assert snapshot.timestamp > 0
        assert snapshot.cpu_rss_mb > 0

    def test_timeline(self) -> None:
        tracker = MemoryTracker()
        tracker.start()
        tracker.record()
        tracker.record()
        timeline = tracker.stop()
        assert isinstance(timeline, MemoryTimeline)
        assert len(timeline.snapshots) >= 3
        assert timeline.peak_cpu_rss_mb() > 0

    def test_track_memory_context(self) -> None:
        with track_memory() as tracker:
            tracker.record()
        assert tracker.timeline is not None
        assert tracker.timeline.peak_cpu_rss_mb() > 0

    def test_timeline_to_dict(self) -> None:
        tracker = MemoryTracker()
        tracker.start()
        tracker.record()
        timeline = tracker.stop()
        d = timeline.to_dict()
        assert "snapshots" in d
        assert "peak_cpu_rss_mb" in d

    def test_gpu_memory_if_available(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        tracker = MemoryTracker(device=torch.device("cuda"))
        tracker.start()
        x = torch.randn(1000, 1000, device="cuda")
        tracker.record()
        del x
        timeline = tracker.stop()
        peak_gpu = timeline.peak_gpu_allocated_mb()
        assert peak_gpu is not None
        assert peak_gpu > 0
