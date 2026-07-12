"""Benchmark Leaderboard for Optimaxx.

Stores every benchmark result and provides leaderboard views:
Top configurations, Fastest, Lowest Memory, Best Latency, Best Throughput.
"""

from optimax.leaderboard.store import LeaderboardEntry, LeaderboardStore, get_leaderboard

__all__ = [
    "LeaderboardEntry",
    "LeaderboardStore",
    "get_leaderboard",
]
