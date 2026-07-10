"""Optimization pass registry for Optimax."""

from typing import Optional, Type

from optimax.optimizer.base import OptimizationPass
from optimax.logging import get_logger

logger = get_logger(__name__)


class PassRegistry:
    """Registry for optimization passes."""

    _passes: dict[str, Type[OptimizationPass]] = {}

    @classmethod
    def register(cls, pass_class: Type[OptimizationPass]) -> Type[OptimizationPass]:
        """Register an optimization pass.

        Args:
            pass_class: The optimization pass class to register.

        Returns:
            The registered class (for use as decorator).
        """
        name = pass_class.name
        cls._passes[name] = pass_class
        logger.debug("Registered optimization pass: %s", name)
        return pass_class

    @classmethod
    def get(cls, name: str) -> Optional[Type[OptimizationPass]]:
        """Get an optimization pass by name.

        Args:
            name: Pass name.

        Returns:
            The pass class, or None if not found.
        """
        return cls._passes.get(name)

    @classmethod
    def list_passes(cls) -> list[str]:
        """List all registered pass names.

        Returns:
            List of registered pass names.
        """
        return list(cls._passes.keys())

    @classmethod
    def create(cls, name: str) -> Optional[OptimizationPass]:
        """Instantiate an optimization pass by name.

        Args:
            name: Pass name.

        Returns:
            An instance of the pass, or None if not found.
        """
        pass_class = cls.get(name)
        if pass_class is not None:
            return pass_class()
        return None
