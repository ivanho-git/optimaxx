"""Optimization History for Optimaxx.

Tracks and stores optimization runs, enabling comparison between
different configurations and historical performance analysis.
"""

from optimax.history.store import HistoryEntry, HistoryStore, get_history

__all__ = [
    "HistoryEntry",
    "HistoryStore",
    "get_history",
]
