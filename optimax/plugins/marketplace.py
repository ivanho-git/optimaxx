"""Plugin Marketplace for Optimaxx.

Manages third-party optimization passes, allowing users to discover,
install, and register custom optimization plugins from a marketplace.

Phase 15: Plugin Marketplace
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from optimax.logging import get_logger
from optimax.optimizer.base import OptimizationPass, PassResult

logger = get_logger(__name__)


@dataclass
class PluginInfo:
    """Information about a marketplace plugin.

    Attributes:
        name: Plugin name.
        version: Plugin version.
        description: Human-readable description.
        author: Plugin author.
        url: Plugin source URL.
        install_command: Command to install the plugin.
        pass_class: Fully qualified pass class name.
        tags: List of tags for categorization.
        rating: User rating (0-5).
        downloads: Number of downloads.
    """

    name: str
    version: str
    description: str = ""
    author: str = ""
    url: str = ""
    install_command: str = ""
    pass_class: str = ""
    tags: list[str] = field(default_factory=list)
    rating: float = 0.0
    downloads: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "url": self.url,
            "install_command": self.install_command,
            "pass_class": self.pass_class,
            "tags": self.tags,
            "rating": self.rating,
            "downloads": self.downloads,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PluginInfo:
        """Create PluginInfo from a dictionary."""
        return cls(
            name=data.get("name", ""),
            version=data.get("version", ""),
            description=data.get("description", ""),
            author=data.get("author", ""),
            url=data.get("url", ""),
            install_command=data.get("install_command", ""),
            pass_class=data.get("pass_class", ""),
            tags=data.get("tags", []),
            rating=data.get("rating", 0.0),
            downloads=data.get("downloads", 0),
        )


class PluginMarketplace:
    """Manages a marketplace of third-party optimization plugins."""

    def __init__(self, registry_path: Optional[str] = None) -> None:
        """Initialize the plugin marketplace.

        Args:
            registry_path: Path to the local plugin registry file.
                Defaults to ~/.optimaxx/plugins.json.
        """
        if registry_path is None:
            home = Path.home()
            self.registry_path = home / ".optimaxx" / "plugins.json"
        else:
            self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._plugins: list[PluginInfo] = []
        self._installed: set[str] = set()
        self._load_registry()

    def _load_registry(self) -> None:
        """Load the plugin registry from disk."""
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                self._plugins = [PluginInfo.from_dict(p) for p in data.get("plugins", [])]
                self._installed = set(data.get("installed", []))
            except Exception as e:
                logger.warning("Failed to load plugin registry: %s", e)
                self._plugins = self._get_builtin_plugins()
                self._installed = set()
        else:
            self._plugins = self._get_builtin_plugins()
            self._save_registry()

    def _save_registry(self) -> None:
        """Save the plugin registry to disk."""
        data = {
            "plugins": [p.to_dict() for p in self._plugins],
            "installed": list(self._installed),
        }
        self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _get_builtin_plugins(self) -> list[PluginInfo]:
        """Return the built-in plugin catalog."""
        return [
            PluginInfo(
                name="xformers-optimaxx",
                version="0.1.0",
                description="xFormers memory-efficient attention for transformers",
                author="Optimaxx Community",
                url="https://github.com/optimaxx/xformers-optimaxx",
                install_command="pip install xformers-optimaxx",
                pass_class="optimaxx_xformers.XFormersAttentionPass",
                tags=["attention", "transformer", "memory"],
                rating=4.5,
                downloads=1250,
            ),
            PluginInfo(
                name="deepspeed-optimaxx",
                version="0.2.0",
                description="DeepSpeed ZeRO integration for large model training",
                author="Optimaxx Community",
                url="https://github.com/optimaxx/deepspeed-optimaxx",
                install_command="pip install deepspeed-optimaxx",
                pass_class="optimaxx_deepspeed.DeepSpeedZeROPass",
                tags=["training", "memory", "distributed"],
                rating=4.8,
                downloads=3400,
            ),
            PluginInfo(
                name="onnx-optimaxx",
                version="0.1.5",
                description="ONNX export and runtime optimization",
                author="Optimaxx Community",
                url="https://github.com/optimaxx/onnx-optimaxx",
                install_command="pip install onnx-optimaxx",
                pass_class="optimaxx_onnx.ONNXExportPass",
                tags=["export", "onnx", "inference"],
                rating=4.2,
                downloads=890,
            ),
        ]

    def list_plugins(
        self,
        tag: Optional[str] = None,
        min_rating: float = 0.0,
    ) -> list[PluginInfo]:
        """List available plugins, optionally filtered by tag and rating.

        Args:
            tag: Optional tag to filter by.
            min_rating: Minimum rating threshold.

        Returns:
            List of matching PluginInfo objects.
        """
        results = self._plugins
        if tag is not None:
            results = [p for p in results if tag in p.tags]
        if min_rating > 0:
            results = [p for p in results if p.rating >= min_rating]
        return results

    def search(self, query: str) -> list[PluginInfo]:
        """Search plugins by name, description, or tags.

        Args:
            query: Search query string.

        Returns:
            List of matching PluginInfo objects.
        """
        query_lower = query.lower()
        return [
            p
            for p in self._plugins
            if query_lower in p.name.lower()
            or query_lower in p.description.lower()
            or any(query_lower in t.lower() for t in p.tags)
        ]

    def get_plugin(self, name: str) -> Optional[PluginInfo]:
        """Get a plugin by name.

        Args:
            name: Plugin name.

        Returns:
            PluginInfo if found, None otherwise.
        """
        for p in self._plugins:
            if p.name == name:
                return p
        return None

    def is_installed(self, name: str) -> bool:
        """Check if a plugin is installed.

        Args:
            name: Plugin name.

        Returns:
            True if installed, False otherwise.
        """
        return name in self._installed

    def install(self, name: str) -> bool:
        """Install a plugin.

        Args:
            name: Plugin name to install.

        Returns:
            True if successful, False otherwise.
        """
        plugin = self.get_plugin(name)
        if plugin is None:
            logger.error("Plugin '%s' not found in marketplace", name)
            return False

        if name in self._installed:
            logger.info("Plugin '%s' is already installed", name)
            return True

        logger.info("Installing plugin '%s': %s", name, plugin.install_command)

        # Attempt to install using pip
        try:  # pragma: no cover
            import subprocess  # pragma: no cover

            result = subprocess.run(  # pragma: no cover
                plugin.install_command.split(),
                capture_output=True,
                text=True,
                check=False,
            )  # pragma: no cover
            if result.returncode == 0:  # pragma: no cover
                self._installed.add(name)
                self._save_registry()
                logger.info("Plugin '%s' installed successfully", name)
                return True
            else:  # pragma: no cover
                logger.error("Failed to install plugin '%s': %s", name, result.stderr)
                return False
        except Exception as e:  # pragma: no cover
            logger.error("Failed to install plugin '%s': %s", name, e)
            return False

    def uninstall(self, name: str) -> bool:
        """Uninstall a plugin.

        Args:
            name: Plugin name to uninstall.

        Returns:
            True if successful, False otherwise.
        """
        if name not in self._installed:
            logger.warning("Plugin '%s' is not installed", name)
            return False

        plugin = self.get_plugin(name)
        if plugin is None:
            logger.error("Plugin '%s' not found in marketplace", name)
            return False

        logger.info("Uninstalling plugin '%s'", name)
        try:  # pragma: no cover
            import subprocess  # pragma: no cover

            # Extract package name from install command
            pkg_name = plugin.install_command.split()[-1]  # pragma: no cover
            result = subprocess.run(  # pragma: no cover
                [sys.executable, "-m", "pip", "uninstall", "-y", pkg_name],
                capture_output=True,
                text=True,
                check=False,
            )  # pragma: no cover
            if result.returncode == 0:  # pragma: no cover
                self._installed.discard(name)
                self._save_registry()
                logger.info("Plugin '%s' uninstalled successfully", name)
                return True
            else:  # pragma: no cover
                logger.error("Failed to uninstall plugin '%s': %s", name, result.stderr)
                return False
        except Exception as e:  # pragma: no cover
            logger.error("Failed to uninstall plugin '%s': %s", name, e)
            return False

    def register_plugin_pass(self, name: str) -> bool:
        """Register a plugin's optimization pass with the Optimaxx pass registry.

        Args:
            name: Plugin name.

        Returns:
            True if successful, False otherwise.
        """
        plugin = self.get_plugin(name)
        if plugin is None:
            logger.error("Plugin '%s' not found", name)
            return False

        if not self.is_installed(name):
            logger.error("Plugin '%s' is not installed. Install it first.", name)
            return False

        try:  # pragma: no cover
            # Dynamically import the pass class
            module_name, class_name = plugin.pass_class.rsplit(".", 1)
            module = __import__(module_name, fromlist=[class_name])
            pass_class = getattr(module, class_name)

            from optimax.plugins import PluginAPI

            PluginAPI.register_pass(pass_class)
            logger.info("Registered pass '%s' from plugin '%s'", class_name, name)
            return True
        except Exception as e:
            logger.error("Failed to register pass from plugin '%s': %s", name, e)
            return False

    def get_installed_plugins(self) -> list[PluginInfo]:
        """Get list of installed plugins.

        Returns:
            List of installed PluginInfo objects.
        """
        return [p for p in self._plugins if p.name in self._installed]

    def get_top_rated(self, limit: int = 5) -> list[PluginInfo]:
        """Get top-rated plugins.

        Args:
            limit: Maximum number of plugins to return.

        Returns:
            List of top-rated PluginInfo objects.
        """
        sorted_plugins = sorted(self._plugins, key=lambda p: p.rating, reverse=True)
        return sorted_plugins[:limit]

    def get_most_downloaded(self, limit: int = 5) -> list[PluginInfo]:
        """Get most downloaded plugins.

        Args:
            limit: Maximum number of plugins to return.

        Returns:
            List of most downloaded PluginInfo objects.
        """
        sorted_plugins = sorted(
            self._plugins, key=lambda p: p.downloads, reverse=True
        )
        return sorted_plugins[:limit]


def get_marketplace(registry_path: Optional[str] = None) -> PluginMarketplace:
    """Convenience function to get a PluginMarketplace instance.

    Args:
        registry_path: Optional registry path.

    Returns:
        PluginMarketplace instance.
    """
    return PluginMarketplace(registry_path=registry_path)
