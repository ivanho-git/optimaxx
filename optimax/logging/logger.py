"""Structured logging for Optimax."""

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler

_DEFAULT_FORMAT = "%(message)s"
_DEBUG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging(
    level: int = logging.INFO,
    debug: bool = False,
    verbose: bool = False,
    log_file: Optional[str] = None,
) -> None:
    """Configure Optimax structured logging.

    Args:
        level: Base logging level.
        debug: Enable debug mode with detailed formatting.
        verbose: Enable verbose output (sets level to DEBUG).
        log_file: Optional file path to write logs to.
    """
    if verbose:
        level = logging.DEBUG

    if debug:
        level = logging.DEBUG
        fmt = _DEBUG_FORMAT
    else:
        fmt = _DEFAULT_FORMAT

    handlers: list[logging.Handler] = []

    # Rich console handler
    console = Console(stderr=True)
    rich_handler = RichHandler(
        console=console,
        show_path=debug,
        show_time=debug,
        rich_tracebacks=debug,
    )
    rich_handler.setLevel(level)
    rich_handler.setFormatter(logging.Formatter(fmt))
    handlers.append(rich_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(_DEBUG_FORMAT))
        handlers.append(file_handler)

    # Configure root logger for optimax
    logger = logging.getLogger("optimax")
    logger.setLevel(level)
    logger.handlers = []
    for h in handlers:
        logger.addHandler(h)

    # Suppress overly verbose third-party loggers unless in debug
    if not debug:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name.

    Args:
        name: Logger name, typically __name__.

    Returns:
        A logging.Logger instance.
    """
    return logging.getLogger(f"optimax.{name}")
