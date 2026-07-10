"""Tests for logging utilities."""

import logging

import pytest

from optimax.logging import get_logger, setup_logging


class TestLogging:
    """Test suite for logging."""

    def test_setup_logging(self) -> None:
        setup_logging(level=logging.DEBUG)
        logger = logging.getLogger("optimax")
        assert logger.level == logging.DEBUG

    def test_get_logger(self) -> None:
        logger = get_logger("test")
        assert logger.name == "optimax.test"

    def test_debug_mode(self) -> None:
        setup_logging(debug=True)
        logger = logging.getLogger("optimax")
        assert logger.level == logging.DEBUG

    def test_verbose_mode(self) -> None:
        setup_logging(verbose=True)
        logger = logging.getLogger("optimax")
        assert logger.level == logging.DEBUG
