"""Benchmark Leaderboard Store for Optimaxx.

Stores every benchmark result and provides leaderboard views:
Top configurations, Fastest, Lowest Memory, Best Latency, Best Throughput.

CLI Usage:
    optimaxx leaderboard

Python API:
    from optimax.leaderboard import LeaderboardStore
    store = LeaderboardStore()
    store.add(entry)
    top = store.get_top_configs()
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

_DEFAULT_LEADERBOARD_DIR = ".optimaxx"


@dataclass
class LeaderboardEntry:
    """A single benchmark entry in the leaderboard.

    Attributes:
        id: Unique identifier for this entry.
        timestamp: ISO 8601 timestamp.
        name: Human-readable name for this configuration.
        model_name: Name of the model benchmarked.
        configuration: The optimization configuration used.
        latency_ms: Mean forward latency in milliseconds.
        throughput: Throughput in samples per second.
        memory_mb: Peak memory usage in MB.
        speedup: Speedup over baseline (1.0 for baseline).
        hardware_summary: Brief hardware description.
        tags: Optional tags for categorization.
        notes: Optional free-text notes.
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    name: str = ""
    model_name: str = ""
    configuration: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    throughput: float = 0.0
    memory_mb: float = 0.0
    speedup: float = 1.0
    hardware_summary: str = ""
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "name": self.name,
            "model_name": self.model_name,
            "configuration": self.configuration,
            "latency_ms": self.latency_ms,
            "throughput": self.throughput,
            "memory_mb": self.memory_mb,
            "speedup": self.speedup,
            "hardware_summary": self.hardware_summary,
            "tags": self.tags,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeaderboardEntry:
        """Create a LeaderboardEntry from a dictionary.

        Args:
            data: Dictionary representation.

        Returns:
            A LeaderboardEntry instance.
        """
        return cls(
            id=data.get("id", uuid.uuid4().hex[:12]),
            timestamp=data.get("timestamp", ""),
            name=data.get("name", ""),
            model_name=data.get("model_name", ""),
            configuration=data.get("configuration", {}),
            latency_ms=data.get("latency_ms", 0.0),
            throughput=data.get("throughput", 0.0),
            memory_mb=data.get("memory_mb", 0.0),
            speedup=data.get("speedup", 1.0),
            hardware_summary=data.get("hardware_summary", ""),
            tags=data.get("tags", []),
            notes=data.get("notes", ""),
        )


class LeaderboardStore:
    """Persistent storage for benchmark leaderboard.

    Stores entries as JSON files in a .optimaxx/ directory.
    Provides multiple leaderboard views.
    """

    def __init__(self, leaderboard_dir: Optional[str] = None) -> None:
        """Initialize LeaderboardStore.

        Args:
            leaderboard_dir: Directory to store leaderboard files.
                Defaults to .optimaxx/ in the current working directory.
        """
        self.leaderboard_dir = Path(leaderboard_dir or _DEFAULT_LEADERBOARD_DIR)
        self.leaderboard_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, entry_id: str) -> Path:
        """Get the file path for an entry.

        Args:
            entry_id: Entry identifier.

        Returns:
            Path to the entry file.
        """
        return self.leaderboard_dir / f"leaderboard_{entry_id}.json"

    def add(self, entry: LeaderboardEntry) -> Path:
        """Add a benchmark entry to the leaderboard.

        Args:
            entry: LeaderboardEntry to add.

        Returns:
            Path to the saved file.
        """
        path = self._entry_path(entry.id)
        path.write_text(
            json.dumps(entry.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        logger.info("Leaderboard entry added: %s (%s)", entry.name, entry.id)
        return path

    def get(self, entry_id: str) -> Optional[LeaderboardEntry]:
        """Load a leaderboard entry by ID.

        Args:
            entry_id: Entry identifier.

        Returns:
            LeaderboardEntry if found, None otherwise.
        """
        path = self._entry_path(entry_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return LeaderboardEntry.from_dict(data)
        except Exception as e:
            logger.warning("Failed to load leaderboard entry %s: %s", entry_id, e)
            return None

    def list_all(
        self,
        model_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[LeaderboardEntry]:
        """List all leaderboard entries, optionally filtered by model name.

        Args:
            model_name: Optional model name to filter by.

        Returns:
            List of LeaderboardEntry objects.
        """
        entries: list[LeaderboardEntry] = []
        for path in self.leaderboard_dir.glob("leaderboard_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entry = LeaderboardEntry.from_dict(data)
                if model_name is not None and entry.model_name != model_name:
                    continue
                entries.append(entry)
            except Exception as e:
                logger.warning("Failed to load leaderboard file %s: %s", path, e)
        entries.sort(key=lambda e: e.timestamp, reverse=True)
        if limit is not None:
            return entries[:limit]
        return entries

    def get_top_configs(
        self, model_name: Optional[str] = None, limit: int = 10
    ) -> list[LeaderboardEntry]:
        """Get top configurations sorted by speedup.

        Args:
            model_name: Optional model name to filter by.
            limit: Maximum number of entries to return.

        Returns:
            List of top LeaderboardEntry objects.
        """
        entries = self.list_all(model_name=model_name)
        entries.sort(key=lambda e: e.speedup, reverse=True)
        return entries[:limit]

    def get_fastest(
        self, model_name: Optional[str] = None, limit: int = 10
    ) -> list[LeaderboardEntry]:
        """Get fastest configurations sorted by latency (ascending).

        Args:
            model_name: Optional model name to filter by.
            limit: Maximum number of entries to return.

        Returns:
            List of fastest LeaderboardEntry objects.
        """
        entries = self.list_all(model_name=model_name)
        # Filter out entries with 0 latency
        entries = [e for e in entries if e.latency_ms > 0]
        entries.sort(key=lambda e: e.latency_ms)
        return entries[:limit]

    def get_lowest_memory(
        self, model_name: Optional[str] = None, limit: int = 10
    ) -> list[LeaderboardEntry]:
        """Get configurations with lowest memory usage.

        Args:
            model_name: Optional model name to filter by.
            limit: Maximum number of entries to return.

        Returns:
            List of LeaderboardEntry objects with lowest memory.
        """
        entries = self.list_all(model_name=model_name)
        entries = [e for e in entries if e.memory_mb > 0]
        entries.sort(key=lambda e: e.memory_mb)
        return entries[:limit]

    def get_best_latency(
        self, model_name: Optional[str] = None, limit: int = 10
    ) -> list[LeaderboardEntry]:
        """Get configurations with best (lowest) latency.

        Alias for get_fastest for semantic clarity.

        Args:
            model_name: Optional model name to filter by.
            limit: Maximum number of entries to return.

        Returns:
            List of LeaderboardEntry objects.
        """
        return self.get_fastest(model_name=model_name, limit=limit)

    def get_best_throughput(
        self, model_name: Optional[str] = None, limit: int = 10
    ) -> list[LeaderboardEntry]:
        """Get configurations with best (highest) throughput.

        Args:
            model_name: Optional model name to filter by.
            limit: Maximum number of entries to return.

        Returns:
            List of LeaderboardEntry objects.
        """
        entries = self.list_all(model_name=model_name)
        entries = [e for e in entries if e.throughput > 0]
        entries.sort(key=lambda e: e.throughput, reverse=True)
        return entries[:limit]

    def delete(self, entry_id: str) -> bool:
        """Delete a leaderboard entry.

        Args:
            entry_id: Entry identifier.

        Returns:
            True if deleted, False if not found.
        """
        path = self._entry_path(entry_id)
        if path.exists():
            path.unlink()
            logger.info("Leaderboard entry deleted: %s", entry_id)
            return True
        return False

    def clear(self) -> int:
        """Clear all leaderboard entries.

        Returns:
            Number of entries deleted.
        """
        count = 0
        for path in self.leaderboard_dir.glob("leaderboard_*.json"):
            path.unlink()
            count += 1
        logger.info("Cleared %d leaderboard entries", count)
        return count

    def generate_table(
        self,
        entries: list[LeaderboardEntry],
        title: str = "Leaderboard",
    ) -> str:
        """Generate a human-readable leaderboard table.

        Args:
            entries: Entries to display.
            title: Table title.

        Returns:
            Formatted table string.
        """
        lines = [
            "=" * 90,
            title,
            "=" * 90,
            f"{'Rank':<6} {'Name':<25} {'Latency (ms)':<15} {'Throughput':<15} {'Memory (MB)':<15} {'Speedup':<10}",
            "-" * 90,
        ]
        for i, entry in enumerate(entries, 1):
            lines.append(
                f"{i:<6} {entry.name:<25} {entry.latency_ms:<15.2f} "
                f"{entry.throughput:<15.2f} {entry.memory_mb:<15.1f} "
                f"{entry.speedup:<10.2f}x"
            )
        lines.append("=" * 90)
        return "\n".join(lines)

    def display(self, model_name: Optional[str] = None) -> str:
        """Display a formatted leaderboard.

        Args:
            model_name: Optional model name to filter by.

        Returns:
            Formatted leaderboard string.
        """
        sections: list[str] = []

        # Top configs
        top = self.get_top_configs(model_name=model_name, limit=5)
        if top:
            sections.append(self.generate_table(top, "Top Configurations (by Speedup)"))

        # Fastest
        fastest = self.get_fastest(model_name=model_name, limit=5)
        if fastest:
            sections.append(self.generate_table(fastest, "Fastest (by Latency)"))

        # Lowest memory
        lowest_mem = self.get_lowest_memory(model_name=model_name, limit=5)
        if lowest_mem:
            sections.append(self.generate_table(lowest_mem, "Lowest Memory Usage"))

        # Best throughput
        best_tp = self.get_best_throughput(model_name=model_name, limit=5)
        if best_tp:
            sections.append(self.generate_table(best_tp, "Best Throughput"))

        if not sections:
            return "No benchmark entries found in leaderboard."

        return "\n\n".join(sections)


def get_leaderboard(leaderboard_dir: Optional[str] = None) -> LeaderboardStore:
    """Convenience function to get a LeaderboardStore instance.

    Args:
        leaderboard_dir: Optional directory path.

    Returns:
        A LeaderboardStore instance.
    """
    return LeaderboardStore(leaderboard_dir=leaderboard_dir)
