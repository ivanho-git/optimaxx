"""Optimization History Store for Optimaxx.

Tracks and stores optimization runs in a .optimaxx/ directory, enabling
comparison between different configurations and historical performance analysis.

CLI Usage:
    optimaxx history
    optimaxx compare

Python API:
    from optimax.history import HistoryStore
    store = HistoryStore()
    store.save(entry)
    entries = store.list_entries()
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from optimax.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_HISTORY_DIR = ".optimaxx"


@dataclass
class HistoryEntry:
    """A single optimization history record.

    Attributes:
        id: Unique identifier for this entry.
        timestamp: ISO 8601 timestamp of when the entry was created.
        name: Human-readable name for this run.
        hardware: Hardware profile as dictionary.
        configuration: Optimization configuration used.
        performance: Performance metrics (latency, throughput).
        memory: Memory usage metrics.
        optimization_passes: List of optimization passes applied.
        benchmark: Full benchmark result dictionary.
        tags: Optional tags for categorization.
        notes: Optional free-text notes.
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    name: str = ""
    hardware: dict[str, Any] = field(default_factory=dict)
    configuration: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    optimization_passes: list[str] = field(default_factory=list)
    benchmark: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "name": self.name,
            "hardware": self.hardware,
            "configuration": self.configuration,
            "performance": self.performance,
            "memory": self.memory,
            "optimization_passes": self.optimization_passes,
            "benchmark": self.benchmark,
            "tags": self.tags,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistoryEntry:
        """Create a HistoryEntry from a dictionary.

        Args:
            data: Dictionary representation.

        Returns:
            A HistoryEntry instance.
        """
        return cls(
            id=data.get("id", uuid.uuid4().hex[:12]),
            timestamp=data.get("timestamp", ""),
            name=data.get("name", ""),
            hardware=data.get("hardware", {}),
            configuration=data.get("configuration", {}),
            performance=data.get("performance", {}),
            memory=data.get("memory", {}),
            optimization_passes=data.get("optimization_passes", []),
            benchmark=data.get("benchmark", {}),
            tags=data.get("tags", []),
            notes=data.get("notes", ""),
        )


class HistoryStore:
    """Persistent storage for optimization history.

    Stores entries as JSON files in a .optimaxx/ directory.
    Each entry is stored as a separate file for easy comparison.
    """

    def __init__(self, history_dir: Optional[str] = None) -> None:
        """Initialize HistoryStore.

        Args:
            history_dir: Directory to store history files.
                Defaults to .optimaxx/ in the current working directory.
        """
        self.history_dir = Path(history_dir or _DEFAULT_HISTORY_DIR)
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, entry_id: str) -> Path:
        """Get the file path for an entry.

        Args:
            entry_id: Entry identifier.

        Returns:
            Path to the entry file.
        """
        return self.history_dir / f"history_{entry_id}.json"

    def save(self, entry: HistoryEntry) -> Path:
        """Save a history entry.

        Args:
            entry: HistoryEntry to save.

        Returns:
            Path to the saved file.
        """
        path = self._entry_path(entry.id)
        path.write_text(
            json.dumps(entry.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        logger.info("History entry saved: %s (%s)", entry.name, entry.id)
        return path

    def load(self, entry_id: str) -> Optional[HistoryEntry]:
        """Load a history entry by ID.

        Args:
            entry_id: Entry identifier.

        Returns:
            HistoryEntry if found, None otherwise.
        """
        path = self._entry_path(entry_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return HistoryEntry.from_dict(data)
        except Exception as e:
            logger.warning("Failed to load history entry %s: %s", entry_id, e)
            return None

    def list_entries(
        self,
        tags: Optional[list[str]] = None,
        limit: Optional[int] = None,
    ) -> list[HistoryEntry]:
        """List all history entries, optionally filtered by tags.

        Args:
            tags: Optional tags to filter by.

        Returns:
            List of HistoryEntry objects, sorted by timestamp descending.
        """
        entries: list[HistoryEntry] = []
        for path in self.history_dir.glob("history_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entry = HistoryEntry.from_dict(data)
                if tags is not None:
                    if not any(t in entry.tags for t in tags):
                        continue
                entries.append(entry)
            except Exception as e:
                logger.warning("Failed to load history file %s: %s", path, e)

        entries.sort(key=lambda e: e.timestamp, reverse=True)
        if limit is not None:
            return entries[:limit]
        return entries

    def delete(self, entry_id: str) -> bool:
        """Delete a history entry.

        Args:
            entry_id: Entry identifier.

        Returns:
            True if deleted, False if not found.
        """
        path = self._entry_path(entry_id)
        if path.exists():
            path.unlink()
            logger.info("History entry deleted: %s", entry_id)
            return True
        return False

    def compare(
        self, entry_id_a: str, entry_id_b: str
    ) -> Optional[dict[str, Any]]:
        """Compare two history entries.

        Args:
            entry_id_a: First entry identifier.
            entry_id_b: Second entry identifier.

        Returns:
            Comparison dictionary, or None if either entry not found.
        """
        entry_a = self.load(entry_id_a)
        entry_b = self.load(entry_id_b)

        if entry_a is None or entry_b is None:
            return None

        perf_a = entry_a.performance
        perf_b = entry_b.performance

        latency_a = perf_a.get("latency_ms", 0)
        latency_b = perf_b.get("latency_ms", 0)
        throughput_a = perf_a.get("throughput", 0)
        throughput_b = perf_b.get("throughput", 0)

        speedup = 0.0
        if latency_b > 0:
            speedup = latency_a / latency_b

        throughput_change = 0.0
        if throughput_a > 0:
            throughput_change = (throughput_b - throughput_a) / throughput_a

        return {
            "entry_a": entry_a.to_dict(),
            "entry_b": entry_b.to_dict(),
            "latency_a_ms": latency_a,
            "latency_b_ms": latency_b,
            "speedup_b_vs_a": round(speedup, 2),
            "throughput_a": throughput_a,
            "throughput_b": throughput_b,
            "throughput_change_pct": round(throughput_change * 100, 1),
            "passes_a": entry_a.optimization_passes,
            "passes_b": entry_b.optimization_passes,
        }

    def clear(self) -> int:
        """Clear all history entries.

        Returns:
            Number of entries deleted.
        """
        count = 0
        for path in self.history_dir.glob("history_*.json"):
            path.unlink()
            count += 1
        logger.info("Cleared %d history entries", count)
        return count

    def export_all(self, path: str) -> None:
        """Export all history entries to a single JSON file.

        Args:
            path: Output file path.
        """
        entries = self.list_entries()
        data = [e.to_dict() for e in entries]
        Path(path).write_text(
            json.dumps(data, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Exported %d entries to %s", len(data), path)


def get_history(history_dir: Optional[str] = None) -> HistoryStore:
    """Convenience function to get a HistoryStore instance.

    Args:
        history_dir: Optional directory path.

    Returns:
        A HistoryStore instance.
    """
    return HistoryStore(history_dir=history_dir)
