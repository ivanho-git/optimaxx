"""Tests for future-looking feature detection."""

import pytest
import torch
import torch.nn as nn

from optimax.future import FutureFeature, FutureFeatureDetector, detect_future_features
from optimax.analyzer import analyze
from optimax.hardware import detect_hardware


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


class TestFutureFeatureDetector:
    """Test future feature detection."""

    def test_detect_all_simple_model(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        features = detect_future_features(model, profile, hardware)
        assert isinstance(features, list)
        for f in features:
            assert isinstance(f, FutureFeature)
            assert f.name
            assert f.description
            assert f.why_enabled or f.why_disabled
            assert f.how_to_enable

    def test_detect_all_transformer(self) -> None:
        model = TransformerModel()
        profile = analyze(model)
        hardware = detect_hardware()
        features = detect_future_features(model, profile, hardware)
        assert isinstance(features, list)
        names = [f.name for f in features]
        if hardware.has_cuda or hardware.has_metal:
            assert any("Flash Attention" in n for n in names)

    def test_cuda_graphs_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_cuda_graphs()
        if hardware.has_cuda:
            assert feature is not None
            assert feature.name == "CUDA Graphs"

    def test_flash_attention_detection(self) -> None:
        model = TransformerModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_flash_attention()
        if hardware.has_cuda or hardware.has_metal:
            assert feature is not None
            assert feature.name == "Flash Attention"

    def test_torch_compile_backend_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_torch_compile_backend()
        assert feature is not None
        assert feature.name == "torch.compile Backend"

    def test_amp_policy_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_amp_policy()
        if hardware.has_cuda or hardware.has_metal:
            assert feature is not None
            assert feature.name == "Automatic Mixed Precision (AMP) Policy"

    def test_quantization_readiness_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_quantization_readiness()
        assert feature is not None
        assert feature.name == "Quantization Readiness"

    def test_onnx_export_readiness_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_onnx_export_readiness()
        assert feature is not None
        assert feature.name == "ONNX Export Readiness"

    def test_feature_to_dict(self) -> None:
        f = FutureFeature(
            name="Test Feature",
            available=True,
            description="A test feature",
            why_enabled="It works",
            why_disabled="It doesn't",
            how_to_enable="Install it",
            metrics={"version": 1.0},
        )
        d = f.to_dict()
        assert d["name"] == "Test Feature"
        assert d["available"] is True
        assert d["metrics"]["version"] == 1.0

    def test_memory_fragmentation_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_memory_fragmentation()
        # This may or may not be detected depending on memory ratios
        if feature is not None:
            assert feature.name == "Memory Fragmentation Analysis"

    def test_tensor_core_utilization_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_tensor_core_utilization()
        if hardware.has_cuda:
            assert feature is not None
            assert feature.name == "Tensor Core Utilization Estimation"

    def test_dynamic_batch_size_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_dynamic_batch_size()
        if hardware.has_cuda or hardware.has_metal:
            assert feature is not None

    def test_activation_checkpointing_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_activation_checkpointing()
        assert feature is not None
        assert feature.name == "Activation Checkpointing"

    def test_multi_gpu_detection(self) -> None:
        model = SimpleModel()
        profile = analyze(model)
        hardware = detect_hardware()
        detector = FutureFeatureDetector(model, profile, hardware)
        feature = detector._detect_multi_gpu()
        assert feature is not None
        assert feature.name == "Multi-GPU Readiness"
