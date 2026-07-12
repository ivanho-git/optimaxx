"""Tests for the History Store."""

import json
from pathlib import Path

import pytest

from optimax.history.store import HistoryEntry, HistoryStore, get_history


class TestHistoryEntry:
    def test_default_creation(self) -> None:
        entry = HistoryEntry()
        assert entry.id
        assert entry.timestamp
        assert entry.name == ""
        assert entry.hardware == {}
        assert entry.configuration == {}
        assert entry.performance == {}
        assert entry.optimization_passes == []
        assert entry.tags == []
        assert entry.notes == ""

    def test_custom_creation(self) -> None:
        entry = HistoryEntry(
            name="test_run",
            hardware={"gpu": "RTX 3090"},
            configuration={"batch_size": 32},
            performance={"latency_ms": 10.0},
            optimization_passes=["amp", "compile"],
            tags=["test"],
            notes="Test run",
        )
        assert entry.name == "test_run"
        assert entry.hardware["gpu"] == "RTX 3090"
        assert entry.optimization_passes == ["amp", "compile"]

    def test_to_dict(self) -> None:
        entry = HistoryEntry(name="test", tags=["a", "b"])
        d = entry.to_dict()
        assert d["name"] == "test"
        assert d["tags"] == ["a", "b"]
        assert "id" in d
        assert "timestamp" in d

    def test_from_dict(self) -> None:
        data = {
            "id": "abc123",
            "timestamp": "2024-01-01T00:00:00",
            "name": "from_dict",
            "hardware": {"cpu": "Intel"},
            "configuration": {},
            "performance": {"latency_ms": 5.0},
            "memory": {},
            "optimization_passes": ["quantize"],
            "benchmark": {},
            "tags": ["test"],
            "notes": "notes",
        }
        entry = HistoryEntry.from_dict(data)
        assert entry.id == "abc123"
        assert entry.name == "from_dict"
        assert entry.optimization_passes == ["quantize"]

    def test_from_dict_defaults(self) -> None:
        entry = HistoryEntry.from_dict({})
        assert entry.id  # should generate a new id
        assert entry.name == ""

    def test_roundtrip(self) -> None:
        entry = HistoryEntry(name="roundtrip", tags=["a"])
        d = entry.to_dict()
        entry2 = HistoryEntry.from_dict(d)
        assert entry2.name == "roundtrip"
        assert entry2.tags == ["a"]


class TestHistoryStore:
    def test_init_creates_dir(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        assert history_dir.exists()

    def test_save_and_load(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        entry = HistoryEntry(name="test_save")
        store.save(entry)
        loaded = store.load(entry.id)
        assert loaded is not None
        assert loaded.name == "test_save"

    def test_load_nonexistent(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        loaded = store.load("nonexistent")
        assert loaded is None

    def test_load_corrupted_file(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        # Write corrupted JSON
        corrupt_path = store._entry_path("corrupt")
        corrupt_path.write_text("not valid json {{{", encoding="utf-8")
        loaded = store.load("corrupt")
        assert loaded is None

    def test_list_entries(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        store.save(HistoryEntry(name="entry1", tags=["a"]))
        store.save(HistoryEntry(name="entry2", tags=["b"]))
        entries = store.list_entries()
        assert len(entries) == 2

    def test_list_entries_with_tags(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        store.save(HistoryEntry(name="entry1", tags=["a"]))
        store.save(HistoryEntry(name="entry2", tags=["b"]))
        store.save(HistoryEntry(name="entry3", tags=["a", "b"]))
        entries = store.list_entries(tags=["a"])
        assert len(entries) == 2

    def test_delete(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        entry = HistoryEntry(name="to_delete")
        store.save(entry)
        assert store.delete(entry.id) is True
        assert store.load(entry.id) is None

    def test_delete_nonexistent(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        assert store.delete("nonexistent") is False

    def test_compare(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        a = HistoryEntry(name="a", performance={"latency_ms": 20.0, "throughput": 50.0})
        b = HistoryEntry(name="b", performance={"latency_ms": 10.0, "throughput": 100.0})
        store.save(a)
        store.save(b)
        result = store.compare(a.id, b.id)
        assert result is not None
        assert result["latency_a_ms"] == 20.0
        assert result["latency_b_ms"] == 10.0
        assert result["speedup_b_vs_a"] == 2.0
        assert result["throughput_change_pct"] == 100.0

    def test_compare_one_missing(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        a = HistoryEntry(name="a")
        store.save(a)
        result = store.compare(a.id, "nonexistent")
        assert result is None

    def test_clear(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        store.save(HistoryEntry(name="e1"))
        store.save(HistoryEntry(name="e2"))
        count = store.clear()
        assert count == 2
        assert len(store.list_entries()) == 0

    def test_export_all(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        store.save(HistoryEntry(name="e1"))
        store.save(HistoryEntry(name="e2"))
        export_path = str(Path(str(tmp_path)) / "export.json")
        store.export_all(export_path)
        data = json.loads(Path(export_path).read_text(encoding="utf-8"))
        assert len(data) == 2

    def test_get_history_convenience(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = get_history(history_dir=str(history_dir))
        assert isinstance(store, HistoryStore)

    def test_list_entries_sorted_by_timestamp(self, tmp_path: object) -> None:
        from pathlib import Path
        import time
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        store.save(HistoryEntry(name="first"))
        time.sleep(0.01)
        store.save(HistoryEntry(name="second"))
        entries = store.list_entries()
        assert entries[0].name == "second"

    def test_entry_path(self, tmp_path: object) -> None:
        from pathlib import Path
        history_dir = Path(str(tmp_path)) / "history"
        store = HistoryStore(history_dir=str(history_dir))
        path = store._entry_path("abc")
        assert "history_abc.json" in str(path)

    def test_default_history_dir(self) -> None:
        store = HistoryStore()
        assert store.history_dir == Path(".optimaxx")
