"""Tests for low-coverage utility modules."""

from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn

from optimax.utils.torch_utils import get_device, set_seed, count_parameters
from optimax import __version__


class TestGetDevice:
    def test_get_device_cpu(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with patch("torch.backends.mps.is_available", return_value=False):
                device = get_device(prefer_gpu=True)
                assert device.type == "cpu"

    def test_get_device_mps(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with patch("torch.backends.mps.is_available", return_value=True):
                device = get_device(prefer_gpu=True)
                assert device.type == "mps"


class TestSetSeed:
    def test_set_seed_cuda(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.manual_seed_all") as mock_seed:
                set_seed(42)
                mock_seed.assert_called_with(42)


class TestCountParameters:
    def test_count_parameters_trainable_only(self) -> None:
        model = nn.Linear(10, 5)
        for p in model.parameters():
            p.requires_grad = False
        assert count_parameters(model, trainable_only=True) == 0
        assert count_parameters(model, trainable_only=False) == 55


class TestVersion:
    def test_version_import(self) -> None:
        assert isinstance(__version__, str)
        assert len(__version__.split(".")) >= 2

    def test_version_fallback(self) -> None:
        with patch("importlib.metadata.version", side_effect=Exception("not found")):
            import importlib
            import optimax.version as version_mod
            importlib.reload(version_mod)
            assert version_mod.__version__ == "0.2.0"
