"""Timing utilities for Optimax."""

import time
from contextlib import contextmanager
from typing import Callable, Optional

from optimax.logging import get_logger

logger = get_logger(__name__)


class Timer:
    """A simple timer for measuring elapsed time."""

    def __init__(self, name: Optional[str] = None) -> None:
        """Initialize the Timer.

        Args:
            name: Optional name for the timer.
        """
        self.name = name
        self._start: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        """Start the timer."""
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        """Stop the timer and record elapsed time."""
        if self._start is not None:
            self.elapsed = time.perf_counter() - self._start
            self._start = None

    def reset(self) -> None:
        """Reset the timer."""
        self._start = None
        self.elapsed = 0.0


@contextmanager
def timed(name: Optional[str] = None) -> None:
    """Context manager for timing a block of code.

    Args:
        name: Optional name to log with the elapsed time.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        label = f" [{name}]" if name else ""
        logger.debug("Elapsed%s: %.4f ms", label, elapsed * 1000)
