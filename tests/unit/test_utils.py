"""Tests for utility functions."""

import pytest
import torch

from optimax.utils import get_device, set_seed, count_parameters
from optimax.utils.timing import Timer, timed


class TestTorchUtils:
    """Test suite for torch utilities."""

    def test_get_device(self) -> None:
        device = get_device()
        assert isinstance(device, torch.device)

    def test_set_seed(self) -> None:
        set_seed(42)
        a = torch.rand(10)
        set_seed(42)
        b = torch.rand(10)
        assert torch.allclose(a, b)

    def test_count_parameters(self) -> None:
        model = torch.nn.Linear(10, 5)
        assert count_parameters(model) == 55
        assert count_parameters(model, trainable_only=True) == 55

    def test_count_parameters_with_frozen(self) -> None:
        model = torch.nn.Linear(10, 5)
        for p in model.parameters():
            p.requires_grad = False
        assert count_parameters(model) == 55
        assert count_parameters(model, trainable_only=True) == 0


class TestTimer:
    """Test suite for Timer."""

    def test_timer_elapsed(self) -> None:
        with Timer() as t:
            pass
        assert t.elapsed >= 0.0

    def test_timer_context_manager(self) -> None:
        with Timer() as t:
            import time
            time.sleep(0.01)
        assert t.elapsed >= 0.001

    def test_timer_reset(self) -> None:
        t = Timer()
        t.elapsed = 1.0
        t.reset()
        assert t.elapsed == 0.0

    def test_timed_context(self, caplog: pytest.LogCaptureFixture) -> None:
        import time
        with timed("test_block"):
            time.sleep(0.001)
        # Should not raise
