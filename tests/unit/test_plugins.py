"""Tests for the plugin API."""

import pytest
import torch
import torch.nn as nn

from optimax.plugins import (
    PluginAPI,
    create_pass,
    get_pass,
    list_passes,
    register_pass,
)
from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry


class MyCustomPass(OptimizationPass):
    """A custom test pass."""

    name = "my_custom_pass"

    def apply(self, model, **kwargs):
        return PassResult(success=True, pass_name=self.name, message="Custom pass applied", model=model)


class TestPluginAPI:
    """Test the plugin API."""

    def test_register_pass(self) -> None:
        result = register_pass(MyCustomPass)
        assert result is MyCustomPass
        assert "my_custom_pass" in list_passes()

    def test_get_pass(self) -> None:
        register_pass(MyCustomPass)
        cls = get_pass("my_custom_pass")
        assert cls is MyCustomPass

    def test_get_pass_unknown(self) -> None:
        assert get_pass("unknown_pass_12345") is None

    def test_list_passes(self) -> None:
        passes = list_passes()
        assert isinstance(passes, list)
        assert "torch_compile" in passes
        assert "mixed_precision" in passes

    def test_create_pass(self) -> None:
        register_pass(MyCustomPass)
        instance = create_pass("my_custom_pass")
        assert isinstance(instance, MyCustomPass)

    def test_create_pass_unknown(self) -> None:
        assert create_pass("unknown_pass_12345") is None

    def test_plugin_api_register(self) -> None:
        result = PluginAPI.register_pass(MyCustomPass)
        assert result is MyCustomPass

    def test_plugin_api_list(self) -> None:
        passes = PluginAPI.list_passes()
        assert isinstance(passes, list)

    def test_plugin_api_get(self) -> None:
        cls = PluginAPI.get_pass("torch_compile")
        assert cls is not None

    def test_plugin_api_create(self) -> None:
        instance = PluginAPI.create_pass("torch_compile")
        assert instance is not None

    def test_custom_pass_apply(self) -> None:
        register_pass(MyCustomPass)
        instance = create_pass("my_custom_pass")
        model = nn.Linear(10, 5)
        result = instance.apply(model)
        assert result.success
        assert result.pass_name == "my_custom_pass"
