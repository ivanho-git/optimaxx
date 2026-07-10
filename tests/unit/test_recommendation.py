"""Tests for the recommendation engine."""

import pytest
import torch
import torch.nn as nn

from optimax.analyzer import analyze
from optimax.analyzer.recommendation import (
    RecommendationEngine,
    generate_recommendations,
    Recommendation,
    RiskLevel,
    Compatibility,
)
from optimax.hardware import HardwareProfile
from optimax.hardware.models import CPUInfo, MemoryInfo, SoftwareInfo


def _make_hardware(cuda: bool = False, memory_used: float = 50.0) -> HardwareProfile:
    return HardwareProfile(
        cpu=CPUInfo(brand="Test", cores=4, threads=8, frequency_mhz=2400.0, architecture="x86_64"),
        gpus=[],
        memory=MemoryInfo(total_mb=16384, available_mb=8192, used_mb=8192, percent_used=memory_used),
        software=SoftwareInfo(os="Linux", os_version="5.0", python_version="3.10", pytorch_version="2.1.0", cuda_version="12.1" if cuda else None),
        has_cuda=cuda,
    )


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class LargeModel(nn.Module):
    """Large model to trigger quantization recommendation."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(100000, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class AttentionModel(nn.Module):
    """Model with attention for FlashAttention recommendation."""

    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(64, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(x, x, x)[0]


class TestRecommendationEngine:
    """Test suite for recommendation engine."""

    def test_generates_recommendations(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=True)
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_recommend_torch_compile(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=True)
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        compile_rec = next((r for r in recs if r.pass_name == "torch_compile"), None)
        assert compile_rec is not None
        assert compile_rec.risk_level == RiskLevel.LOW

    def test_recommend_mixed_precision(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=True)
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        mp_rec = next((r for r in recs if r.pass_name == "mixed_precision"), None)
        assert mp_rec is not None
        assert mp_rec.expected_speedup is not None

    def test_recommend_quantization_for_large_model(self) -> None:
        model = LargeModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=True)
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        q_rec = next((r for r in recs if r.pass_name == "quantization"), None)
        assert q_rec is not None

    def test_recommend_flash_attention(self) -> None:
        model = AttentionModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=True)
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        fa_rec = next((r for r in recs if r.pass_name == "flash_attention"), None)
        assert fa_rec is not None
        assert fa_rec.risk_level == RiskLevel.MEDIUM

    def test_recommend_reduce_batch_size(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = _make_hardware(cuda=False, memory_used=95.0)
        engine = RecommendationEngine(model, profile, hardware)
        recs = engine.generate()
        batch_rec = next((r for r in recs if "Reduce Batch Size" in r.name), None)
        assert batch_rec is not None

    def test_recommendation_to_dict(self) -> None:
        rec = Recommendation(
            name="Test",
            description="A test recommendation.",
            reason="Because testing.",
            expected_speedup=1.5,
            risk_level=RiskLevel.LOW,
            compatibility=Compatibility.FULL,
        )
        d = rec.to_dict()
        assert d["name"] == "Test"
        assert d["risk_level"] == "low"
