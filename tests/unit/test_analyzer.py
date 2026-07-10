"""Tests for the model analyzer."""

import pytest
import torch
import torch.nn as nn

from optimax.analyzer import analyze, ModelAnalyzer, ModelProfile, LayerInfo, TensorProfile


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class NestedModel(nn.Module):
    """Nested model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TestModelAnalyzer:
    """Test suite for the analyzer."""

    def test_analyze_returns_profile(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        assert isinstance(profile, ModelProfile)

    def test_parameter_counts(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        expected_params = (10 * 20 + 20) + (20 * 5 + 5)
        assert profile.total_parameters == expected_params
        assert profile.trainable_parameters == expected_params
        assert profile.frozen_parameters == 0

    def test_model_size(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        assert profile.model_size_mb > 0

    def test_layer_count(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        # SimpleModel has fc1, relu, fc2 => 3 children + root
        assert profile.layer_count >= 3

    def test_with_example_input(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        profile = analyze(model, example_input=example)
        assert len(profile.tensor_profiles) > 0

    def test_nested_model(self) -> None:
        model = NestedModel()
        profile = analyze(model)
        assert profile.layer_count >= 3

    def test_layer_info_structure(self) -> None:
        model = SimpleModel()
        analyzer = ModelAnalyzer(model)
        profile = analyzer.analyze()
        for layer in profile.layer_hierarchy:
            assert isinstance(layer, LayerInfo)
            assert layer.name
            assert layer.type

    def test_to_dict(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        d = profile.to_dict()
        assert isinstance(d, dict)
        assert "total_parameters" in d

    def test_flops_estimation(self) -> None:
        model = nn.Linear(10, 5)
        analyzer = ModelAnalyzer(model)
        # Manually set activation shapes for internal method
        analyzer._activation_shapes["fc"] = [(2, 10)]
        layer = LayerInfo(
            name="fc",
            type="Linear",
            parameters=55,
            trainable_parameters=55,
            frozen_parameters=0,
            input_shapes=[(2, 10)],
        )
        flops = analyzer._estimate_module_flops(model, [(2, 10)])
        assert flops is not None
        assert flops > 0

    def test_analyze_with_frozen_params(self) -> None:
        model = SimpleModel()
        for p in model.fc1.parameters():
            p.requires_grad = False
        profile = analyze(model)
        assert profile.frozen_parameters > 0
        assert profile.trainable_parameters < profile.total_parameters
