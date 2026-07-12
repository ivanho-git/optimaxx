"""Simulation Engine for Optimaxx.

Predicts optimization impact without modifying the model. Estimates
speedup, memory savings, latency improvement, and accuracy risk for
various optimization configurations.
"""

from optimax.simulate.engine import SimulationEngine, SimulationResult, simulate

__all__ = [
    "SimulationEngine",
    "SimulationResult",
    "simulate",
]
