"""Plugin API for Optimaxx."""

from optimax.plugins.api import (
    PluginAPI,
    create_pass,
    get_pass,
    list_passes,
    register_pass,
)

__all__ = ["PluginAPI", "create_pass", "get_pass", "list_passes", "register_pass"]
