"""Tests for history and leaderboard limit support."""

from optimax.history import HistoryEntry, HistoryStore
from optimax.leaderboard import LeaderboardEntry, LeaderboardStore


class TestStoreLimits:
	def test_history_list_entries_limit(self, tmp_path) -> None:
		store = HistoryStore(history_dir=str(tmp_path / "history"))
		store.save(HistoryEntry(name="first"))
		store.save(HistoryEntry(name="second"))

		entries = store.list_entries(limit=1)
		assert len(entries) == 1

	def test_leaderboard_list_all_limit(self, tmp_path) -> None:
		store = LeaderboardStore(leaderboard_dir=str(tmp_path / "leaderboard"))
		store.add(LeaderboardEntry(name="first", model_name="m1"))
		store.add(LeaderboardEntry(name="second", model_name="m2"))

		entries = store.list_all(limit=1)
		assert len(entries) == 1

