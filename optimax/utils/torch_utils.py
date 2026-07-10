"""Utility functions for Optimax."""

import random
from typing import Optional

import numpy as np
import torch

from optimax.logging import get_logger

logger = get_logger(__name__)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Get the best available torch device.

    Args:
        prefer_gpu: Whether to prefer GPU over CPU.

    Returns:
        A torch.device instance.
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Count the number of parameters in a model.

    Args:
        model: A PyTorch model.
        trainable_only: If True, count only trainable parameters.

    Returns:
        Number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
