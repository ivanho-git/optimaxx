"""Shared pytest fixtures for Optimax tests."""

import pytest
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    """Simple model fixture."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


@pytest.fixture
def simple_model() -> nn.Module:
    """Return a simple model for testing."""
    return SimpleModel()


@pytest.fixture
def example_input() -> torch.Tensor:
    """Return a standard example input tensor."""
    return torch.randn(2, 10)
