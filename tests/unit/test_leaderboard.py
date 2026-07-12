"""Tests for the Leaderboard Store."""

import json
from pathlib import Path

import pytest

from optimax.leaderboard.store import LeaderboardEntry, LeaderboardStore, get_leaderboard


class TestLeaderboardEntry:
    def test_default_creation(self) -> None:
        entry = LeaderboardEntry()
        assert entry.id
        assert entry.timestamp
        assert entry.name == ""
        assert entry.model_name == ""
        assert entry.latency_ms == 0.0
        assert entry.throughput == 0.0
        assert entry.memory_mb == 0.0
        assert entry.speedup == 1.0

    def test_custom_creation(self) -> None:
        entry = LeaderboardEntry(
            name="fast_config",
            model_name="resnet50",
            latency_ms=5.0,
            throughput=200.0,
            memory_mb=256.0,
            speedup=2.5,
            hardware_summary="RTX 3090",
            tags=["gpu"],
        )
        assert entry.name == "fast_config"
        assert entry.speedup == 2.5

    def test_to_dict(self) -> None:
        entry = LeaderboardEntry(name="test", speedup=3.0)
        d = entry.to_dict()
        assert d["name"] == "test"
        assert d["speedup"] == 3.0
        assert "id" in d
        assert "timestamp" in d

    def test_from_dict(self) -> None:
        data = {
            "id": "xyz789",
            "timestamp": "2024-01-01T00:00:00",
            "name": "from_dict",
            "model_name": "vgg16",
            "configuration": {},
            "latency_ms": 10.0,
            "throughput": 100.0,
            "memory_mb": 512.0,
            "speedup": 2.0,
            "hardware_summary": "A100",
            "tags": ["test"],
            "notes": "notes",
        }
        entry = LeaderboardEntry.from_dict(data)
        assert entry.id == "xyz789"
        assert entry.model_name == "vgg16"
        assert entry.speedup == 2.0

    def test_from_dict_defaults(self) -> None:
        entry = LeaderboardEntry.from_dict({})
        assert entry.id
        assert entry.latency_ms == 0.0

    def test_roundtrip(self) -> None:
        entry = LeaderboardEntry(name="rt", speedup=1.5, tags=["a"])
        d = entry.to_dict()
        entry2 = LeaderboardEntry.from_dict(d)
        assert entry2.name == "rt"
        assert entry2.speedup == 1.5
        assert entry2.tags == ["a"]


class TestLeaderboardStore:
    def test_init_creates_dir(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        assert lb_dir.exists()

    def test_add_and_get(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        entry = LeaderboardEntry(name="test_entry", speedup=2.0)
        store.add(entry)
        loaded = store.get(entry.id)
        assert loaded is not None
        assert loaded.name == "test_entry"

    def test_get_nonexistent(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        assert store.get("nonexistent") is None

    def test_get_corrupted(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        corrupt_path = store._entry_path("corrupt")
        corrupt_path.write_text("not json {{{", encoding="utf-8")
        assert store.get("corrupt") is None

    def test_list_all(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="e1", model_name="resnet"))
        store.add(LeaderboardEntry(name="e2", model_name="vgg"))
        entries = store.list_all()
        assert len(entries) == 2

    def test_list_all_filter(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="e1", model_name="resnet"))
        store.add(LeaderboardEntry(name="e2", model_name="vgg"))
        store.add(LeaderboardEntry(name="e3", model_name="resnet"))
        entries = store.list_all(model_name="resnet")
        assert len(entries) == 2

    def test_get_top_configs(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="slow", speedup=1.0))
        store.add(LeaderboardEntry(name="fast", speedup=3.0))
        store.add(LeaderboardEntry(name="medium", speedup=2.0))
        top = store.get_top_configs(limit=2)
        assert len(top) == 2
        assert top[0].name == "fast"
        assert top[1].name == "medium"

    def test_get_fastest(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="slow", latency_ms=20.0))
        store.add(LeaderboardEntry(name="fast", latency_ms=5.0))
        store.add(LeaderboardEntry(name="medium", latency_ms=10.0))
        fastest = store.get_fastest(limit=2)
        assert len(fastest) == 2
        assert fastest[0].name == "fast"

    def test_get_lowest_memory(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="big", memory_mb=1024.0))
        store.add(LeaderboardEntry(name="small", memory_mb=128.0))
        store.add(LeaderboardEntry(name="medium", memory_mb=512.0))
        lowest = store.get_lowest_memory(limit=2)
        assert len(lowest) == 2
        assert lowest[0].name == "small"

    def test_get_best_latency(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="slow", latency_ms=20.0))
        store.add(LeaderboardEntry(name="fast", latency_ms=5.0))
        best = store.get_best_latency(limit=1)
        assert len(best) == 1
        assert best[0].name == "fast"

    def test_get_best_throughput(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="low", throughput=50.0))
        store.add(LeaderboardEntry(name="high", throughput=200.0))
        best = store.get_best_throughput(limit=1)
        assert len(best) == 1
        assert best[0].name == "high"

    def test_delete(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        entry = LeaderboardEntry(name="to_delete")
        store.add(entry)
        assert store.delete(entry.id) is True
        assert store.get(entry.id) is None

    def test_delete_nonexistent(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        assert store.delete("nonexistent") is False

    def test_clear(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="e1"))
        store.add(LeaderboardEntry(name="e2"))
        count = store.clear()
        assert count == 2
        assert len(store.list_all()) == 0

    def test_generate_table(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        entries = [
            LeaderboardEntry(name="c1", latency_ms=10, throughput=100, memory_mb=256, speedup=2.0),
            LeaderboardEntry(name="c2", latency_ms=20, throughput=50, memory_mb=512, speedup=1.0),
        ]
        table = store.generate_table(entries, "Test Table")
        assert "Test Table" in table
        assert "c1" in table
        assert "c2" in table

    def test_display(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(
            name="fast", model_name="resnet", latency_ms=5, throughput=200, memory_mb=128, speedup=3.0
        ))
        store.add(LeaderboardEntry(
            name="slow", model_name="resnet", latency_ms=20, throughput=50, memory_mb=512, speedup=1.0
        ))
        display = store.display()
        assert "fast" in display
        assert "slow" in display

    def test_display_empty(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        display = store.display()
        assert "No benchmark entries" in display

    def test_get_leaderboard_convenience(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = get_leaderboard(leaderboard_dir=str(lb_dir))
        assert isinstance(store, LeaderboardStore)

    def test_default_leaderboard_dir(self) -> None:
        store = LeaderboardStore()
        assert store.leaderboard_dir == Path(".optimaxx")

    def test_entry_path(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        path = store._entry_path("abc")
        assert "leaderboard_abc.json" in str(path)

    def test_get_top_configs_limit(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        for i in range(10):
            store.add(LeaderboardEntry(name=f"e{i}", speedup=float(i)))
        top = store.get_top_configs(limit=3)
        assert len(top) == 3

    def test_get_fastest_filters_zero(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="zero", latency_ms=0.0))
        store.add(LeaderboardEntry(name="fast", latency_ms=5.0))
        fastest = store.get_fastest()
        assert all(e.latency_ms > 0 for e in fastest)

    def test_get_best_throughput_filters_zero(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="zero", throughput=0.0))
        store.add(LeaderboardEntry(name="high", throughput=100.0))
        best = store.get_best_throughput()
        assert all(e.throughput > 0 for e in best)

    def test_get_lowest_memory_filters_zero(self, tmp_path: object) -> None:
        lb_dir = Path(str(tmp_path)) / "leaderboard"
        store = LeaderboardStore(leaderboard_dir=str(lb_dir))
        store.add(LeaderboardEntry(name="zero", memory_mb=0.0))
        store.add(LeaderboardEntry(name="small", memory_mb=100.0))
        lowest = store.get_lowest_memory()
        assert all(e.memory_mb > 0 for e in lowest)
