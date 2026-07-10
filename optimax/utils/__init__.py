"""Utilities module for Optimax."""

from optimax.utils.timing import Timer, timed
from optimax.utils.torch_utils import get_device, set_seed, count_parameters

__all__ = [
    "Timer",
    "timed",
    "get_device",
    "set_seed",
    "count_parameters",
]
