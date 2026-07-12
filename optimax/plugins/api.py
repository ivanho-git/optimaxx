"""Plugin API for Optimaxx.

Users can write custom optimization passes and register them dynamically.
"""

from typing import Any, Optional, Type

import torch

from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.logging import get_logger

logger = get_logger(__name__)


class PluginAPI:
    """Public API for registering custom optimization plugins."""

    @staticmethod
    def register_pass(pass_class: Type[OptimizationPass]) -> Type[OptimizationPass]:
        """Register a custom optimization pass.

        Args:
            pass_class: A subclass of OptimizationPass.

        Returns:
            The decorated class (unchanged).

        Example:
            @PluginAPI.register_pass
            class MyOptimization(OptimizationPass):
                name = "my_optimization"

                def apply(self, model, **kwargs):
                    # ... optimize ...
                    return PassResult(success=True, pass_name=self.name, message="ok", model=model)
        """
        return PassRegistry.register(pass_class)

    @staticmethod
    def get_pass(name: str) -> Optional[Type[OptimizationPass]]:
        """Get a registered pass by name.

        Args:
            name: Pass name.

        Returns:
            The pass class or None.
        """
        return PassRegistry.get(name)

    @staticmethod
    def list_passes() -> list[str]:
        """List all registered optimization passes.

        Returns:
            List of pass names.
        """
        return PassRegistry.list_passes()

    @staticmethod
    def create_pass(name: str) -> Optional[OptimizationPass]:
        """Create an instance of a registered pass.

        Args:
            name: Pass name.

        Returns:
            An instance of the pass or None.
        """
        return PassRegistry.create(name)


# Convenience aliases for user-facing API
def register_pass(pass_class: Type[OptimizationPass]) -> Type[OptimizationPass]:
    """Register a custom optimization pass."""
    return PluginAPI.register_pass(pass_class)


def get_pass(name: str) -> Optional[Type[OptimizationPass]]:
    """Get a registered pass by name."""
    return PluginAPI.get_pass(name)


def list_passes() -> list[str]:
    """List all registered passes."""
    return PluginAPI.list_passes()


def create_pass(name: str) -> Optional[OptimizationPass]:
    """Create an instance of a registered pass."""
    return PluginAPI.create_pass(name)
