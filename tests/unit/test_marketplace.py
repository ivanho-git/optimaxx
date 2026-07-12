"""Tests for the Plugin Marketplace."""

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from optimax.plugins.marketplace import PluginInfo, PluginMarketplace, get_marketplace


class TestPluginInfo:
    def test_default_creation(self) -> None:
        p = PluginInfo(name="test", version="1.0.0")
        assert p.name == "test"
        assert p.version == "1.0.0"
        assert p.description == ""
        assert p.tags == []
        assert p.rating == 0.0
        assert p.downloads == 0

    def test_to_dict(self) -> None:
        p = PluginInfo(name="test", version="1.0.0", description="desc", rating=4.5)
        d = p.to_dict()
        assert d["name"] == "test"
        assert d["rating"] == 4.5

    def test_from_dict(self) -> None:
        data = {"name": "test", "version": "1.0.0", "description": "desc", "tags": ["a"], "rating": 4.0, "downloads": 100}
        p = PluginInfo.from_dict(data)
        assert p.name == "test"
        assert p.tags == ["a"]
        assert p.rating == 4.0

    def test_roundtrip(self) -> None:
        p = PluginInfo(name="test", version="1.0.0", tags=["a"])
        d = p.to_dict()
        p2 = PluginInfo.from_dict(d)
        assert p2.name == "test"
        assert p2.tags == ["a"]


class TestPluginMarketplace:
    def test_init_default(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        assert m.registry_path == registry
        assert len(m._plugins) > 0

    def test_init_loads_builtin(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        assert any(p.name == "xformers-optimaxx" for p in m._plugins)

    def test_list_plugins(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        plugins = m.list_plugins()
        assert len(plugins) > 0

    def test_list_plugins_by_tag(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        plugins = m.list_plugins(tag="attention")
        assert all("attention" in p.tags for p in plugins)

    def test_list_plugins_by_rating(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        plugins = m.list_plugins(min_rating=4.5)
        assert all(p.rating >= 4.5 for p in plugins)

    def test_search(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        results = m.search("xformers")
        assert any("xformers" in r.name for r in results)

    def test_search_by_tag(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        results = m.search("memory")
        assert len(results) > 0

    def test_get_plugin_found(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        p = m.get_plugin("xformers-optimaxx")
        assert p is not None
        assert p.name == "xformers-optimaxx"

    def test_get_plugin_not_found(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        p = m.get_plugin("nonexistent")
        assert p is None

    def test_is_installed(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        assert m.is_installed("xformers-optimaxx") is False

    def test_install_not_found(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        result = m.install("nonexistent")
        assert result is False

    def test_install_already_installed(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        m._installed.add("xformers-optimaxx")
        result = m.install("xformers-optimaxx")
        assert result is True

    def test_uninstall_not_installed(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        result = m.uninstall("xformers-optimaxx")
        assert result is False

    def test_uninstall_not_found(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        m._installed.add("fake-plugin")
        result = m.uninstall("fake-plugin")
        assert result is False

    def test_get_installed_plugins(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        m._installed.add("xformers-optimaxx")
        installed = m.get_installed_plugins()
        assert len(installed) == 1
        assert installed[0].name == "xformers-optimaxx"

    def test_get_top_rated(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        top = m.get_top_rated(limit=2)
        assert len(top) <= 2
        assert top[0].rating >= top[1].rating if len(top) > 1 else True

    def test_get_most_downloaded(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        top = m.get_most_downloaded(limit=2)
        assert len(top) <= 2
        assert top[0].downloads >= top[1].downloads if len(top) > 1 else True

    def test_register_plugin_pass_not_installed(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        result = m.register_plugin_pass("xformers-optimaxx")
        assert result is False

    def test_register_plugin_pass_not_found(self, tmp_path: object) -> None:
        from pathlib import Path
        m = PluginMarketplace(registry_path=str(Path(str(tmp_path)) / "plugins.json"))
        result = m.register_plugin_pass("nonexistent")
        assert result is False

    def test_save_and_load_registry(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        m._installed.add("xformers-optimaxx")
        m._save_registry()

        m2 = PluginMarketplace(registry_path=str(registry))
        assert m2.is_installed("xformers-optimaxx")

    def test_load_corrupted_registry(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        registry.write_text("not valid json {{{", encoding="utf-8")
        m = PluginMarketplace(registry_path=str(registry))
        assert len(m._plugins) > 0  # Should load builtins on failure

    def test_convenience_function(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = get_marketplace(registry_path=str(registry))
        assert isinstance(m, PluginMarketplace)

    def test_list_plugins_by_tag_match(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        results = m.list_plugins(tag="attention")
        assert len(results) >= 1
        assert all("attention" in p.tags for p in results)

    def test_list_plugins_by_tag_no_match(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        results = m.list_plugins(tag="nonexistent")
        assert len(results) == 0

    def test_list_plugins_by_rating_match(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        results = m.list_plugins(min_rating=4.5)
        assert len(results) >= 1
        assert all(p.rating >= 4.5 for p in results)

    def test_list_plugins_by_rating_no_match(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        results = m.list_plugins(min_rating=5.0)
        assert len(results) == 0

    def test_get_installed_plugins_empty(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        assert len(m.get_installed_plugins()) == 0

    def test_get_installed_plugins_with_installed(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        m._installed.add("xformers-optimaxx")
        assert len(m.get_installed_plugins()) == 1

    def test_is_installed_false(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        assert m.is_installed("xformers-optimaxx") is False

    def test_register_plugin_pass_installed_not_found(self, tmp_path: object) -> None:
        from pathlib import Path
        registry = Path(str(tmp_path)) / "plugins.json"
        m = PluginMarketplace(registry_path=str(registry))
        m._installed.add("xformers-optimaxx")
        result = m.register_plugin_pass("xformers-optimaxx")
        assert result is False  # Plugin has invalid pass_class
