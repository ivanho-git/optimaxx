"""Optimization Search Engine for Optimaxx.

Benchmarks combinations of optimization techniques (AMP, Compile,
Channels Last, etc.) and scores every configuration to find the best.
"""

from optimax.search.engine import SearchConfig, SearchEngine, SearchResult, search_optimizations

__all__ = [
    "SearchConfig",
    "SearchEngine",
    "SearchResult",
    "search_optimizations",
]
