"""Tests for the Optimization Advisor."""

import pytest
import torch
import torch.nn as nn

from optimax.advisor import (
    Advisor,
    Compatibility,
    DependencyChecker,
    Recommendation,
    RiskLevel,
    generate_recommendations,
)
from optimax.analyzer import analyze
from optimax.hardware import detect_hardware


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CNNModel(nn.Module):
    """CNN model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class TransformerModel(nn.Module):
    """Transformer model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True)
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return self.fc(x.mean(dim=1))


class TestDependencyChecker:
    """Test dependency checker."""

    def test_is_available_torch(self) -> None:
        assert DependencyChecker.is_available("torch")

    def test_is_available_missing(self) -> None:
        assert not DependencyChecker.is_available("nonexistent_module_12345")

    def test_validate_all_available(self) -> None:
        ok, missing = DependencyChecker.validate_all(["torch"])
        assert ok
        assert missing == []

    def test_validate_all_missing(self) -> None:
        ok, missing = DependencyChecker.validate_all(["torch", "nonexistent_module_12345"])
        assert not ok
        assert missing == ["nonexistent_module_12345"]

    def test_validate_all_with_version_spec(self) -> None:
        ok, missing = DependencyChecker.validate_all(["torch>=2.0"])
        assert ok


class TestAdvisor:
    """Test the optimization advisor."""

    def test_advisor_with_simple_model(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        assert isinstance(recs, list)
        for rec in recs:
            assert isinstance(rec, Recommendation)
            assert rec.name
            assert rec.reason
            assert rec.why_it_helps
            assert rec.why_it_is_safe
            assert rec.why_it_may_not_help
            assert 0.0 <= rec.confidence <= 1.0

    def test_advisor_with_cnn(self) -> None:
        model = CNNModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        names = [r.name for r in recs]
        # CNN should trigger channels-last recommendation if GPU present
        if hardware.has_cuda or hardware.has_metal:
            assert any("Channels-Last" in n for n in names)

    def test_advisor_with_transformer(self) -> None:
        model = TransformerModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        names = [r.name for r in recs]
        if hardware.has_cuda or hardware.has_metal:
            assert any("Flash Attention" in n for n in names)

    def test_advisor_torch_compile(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        names = [r.name for r in recs]
        assert any("torch.compile" in n for n in names)

    def test_advisor_amp(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        names = [r.name for r in recs]
        if hardware.has_cuda or hardware.has_metal:
            assert any("Mixed Precision" in n for n in names)

    def test_advisor_quantization(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        names = [r.name for r in recs]
        # Small model may not trigger quantization
        # But we should still have recommendations
        assert len(recs) > 0

    def test_advisor_validate_dependencies(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        validated = advisor.validate_dependencies(recs)
        assert isinstance(validated, list)
        # All recommendations should pass dependency check since torch is available
        for rec in validated:
            for dep in rec.required_dependencies:
                clean = dep.split("[")[0].strip()
                for op in (">=", "<=", "==", "!=", "~=", ">", "<"):
                    if op in clean:
                        clean = clean.split(op)[0].strip()
                        break
                assert DependencyChecker.is_available(clean)

    def test_recommendation_to_dict(self) -> None:
        rec = Recommendation(
            name="Test",
            description="Desc",
            reason="R",
            why_it_helps="H",
            why_it_is_safe="S",
            why_it_may_not_help="M",
            expected_speedup=1.2,
            expected_memory_savings=0.5,
            confidence=0.8,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
            pass_name="test_pass",
            supported_hardware=["cpu"],
            required_dependencies=["torch"],
        )
        d = rec.to_dict()
        assert d["name"] == "Test"
        assert d["expected_speedup"] == 1.2
        assert d["risk_level"] == "low"
        assert d["compatibility"] == "full"
        assert d["pass_name"] == "test_pass"

    def test_generate_recommendations_convenience(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_generate_recommendations_validate_deps(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware, validate_deps=True)
        assert isinstance(recs, list)

    def test_generate_recommendations_no_validate_deps(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware, validate_deps=False)
        assert isinstance(recs, list)
