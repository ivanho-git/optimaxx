"""Optimaxx: An intelligent AI model optimization framework for PyTorch.

Public symbols are exposed lazily through PEP 562 ``__getattr__`` so importing
``optimax`` does not eagerly load heavy dependencies (torch, numpy, psutil,
pydantic) at interpreter startup.
"""

from typing import Any

__all__ = [
    # Core analysis & optimization
    "analyze",
    "optimize",
    "benchmark",
    "detect_hardware",
    "generate_report",
    "load_config",
    # Recommendations, scoring, bottlenecks, future features
    "generate_recommendations",
    "detect_bottlenecks",
    "score_optimization",
    "detect_future_features",
    # Profiles
    "get_profile",
    "list_profiles",
    # Plugin marketplace
    "register_pass",
    "get_pass",
    "list_passes",
    "create_pass",
    # Local-only enhancements
    "simulate",
    "search_optimizations",
    "track_memory",
    "build_graph",
    "generate_html_report",
    # Dataclasses / types
    "OptimizationResult",
    "Report",
    "HistoryStore",
    "LeaderboardStore",
    "AutoTune",
    "AutoTuneResult",
    "SearchConfig",
    "SearchResult",
    "SimulationResult",
    "HistoryEntry",
    "LeaderboardEntry",
    # Decorators / metadata
    "__version__",
]

_import_cache: dict[str, Any] = {}


def __getattr__(name: str) -> Any:
    if name in _import_cache:
        return _import_cache[name]

    if name == "analyze":
        from optimax.analyzer import analyze as _value
    elif name == "optimize":
        from optimax.optimizer import optimize as _value
    elif name == "benchmark":
        from optimax.benchmark import benchmark as _value
    elif name == "detect_hardware":
        from optimax.hardware import detect_hardware as _value
    elif name == "generate_report":
        from optimax.report import generate_report as _value
    elif name == "load_config":
        from optimax.config import load_config as _value
    elif name == "generate_recommendations":
        from optimax.advisor import generate_recommendations as _value
    elif name == "detect_bottlenecks":
        from optimax.bottleneck import detect_bottlenecks as _value
    elif name == "score_optimization":
        from optimax.scoring import score_optimization as _value
    elif name == "detect_future_features":
        from optimax.future import detect_future_features as _value
    elif name == "get_profile":
        from optimax.profiles import get_profile as _value
    elif name == "list_profiles":
        from optimax.profiles import list_profiles as _value
    elif name == "register_pass":
        from optimax.plugins import register_pass as _value
    elif name == "get_pass":
        from optimax.plugins import get_pass as _value
    elif name == "list_passes":
        from optimax.plugins import list_passes as _value
    elif name == "create_pass":
        from optimax.plugins import create_pass as _value
    elif name == "simulate":
        from optimax.simulate import simulate as _value
    elif name == "search_optimizations":
        from optimax.search import search_optimizations as _value
    elif name == "track_memory":
        from optimax.memory import track_memory as _value
    elif name == "build_graph":
        from optimax.graph import build_graph as _value
    elif name == "generate_html_report":
        from optimax.report.html_report import generate_html_report as _value
    elif name == "OptimizationResult":
        from optimax.optimizer import OptimizationResult as _value
    elif name == "Report":
        from optimax.report import Report as _value
    elif name == "HistoryStore":
        from optimax.history import HistoryStore as _value
    elif name == "LeaderboardStore":
        from optimax.leaderboard import LeaderboardStore as _value
    elif name == "AutoTune":
        from optimax.autotune import AutoTune as _value
    elif name == "AutoTuneResult":
        from optimax.autotune import AutoTuneResult as _value
    elif name == "SearchConfig":
        from optimax.search import SearchConfig as _value
    elif name == "SearchResult":
        from optimax.search import SearchResult as _value
    elif name == "SimulationResult":
        from optimax.simulate import SimulationResult as _value
    elif name == "HistoryEntry":
        from optimax.history import HistoryEntry as _value
    elif name == "LeaderboardEntry":
        from optimax.leaderboard import LeaderboardEntry as _value
    elif name == "__version__":
        from optimax.version import __version__ as _value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    _import_cache[name] = _value
    return _value


def __dir__() -> list[str]:
    return sorted(list(globals().get("__all__", [])) + list(_import_cache.keys()))
