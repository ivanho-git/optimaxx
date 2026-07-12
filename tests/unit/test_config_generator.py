"""Tests for the Config Generator."""

import pytest
import torch
import torch.nn as nn

from optimax.config.generator import ConfigGenerator, GeneratedConfig, generate_config


class SimpleLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class SimpleConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class AttentionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.attn(x, x, x)
        return self.fc(x)


class TestGeneratedConfig:
    def test_default_creation(self) -> None:
        cfg = GeneratedConfig()
        assert cfg.goal == "latency"
        assert cfg.device == "auto"
        assert cfg.passes == []
        assert cfg.batch_size == 32
        assert cfg.precision == "fp32"

    def test_to_dict(self) -> None:
        cfg = GeneratedConfig(goal="memory", passes=["quantize"], batch_size=16)
        d = cfg.to_dict()
        assert d["goal"] == "memory"
        assert d["passes"] == ["quantize"]
        assert d["batch_size"] == 16

    def test_to_json(self) -> None:
        cfg = GeneratedConfig(goal="latency")
        json_str = cfg.to_json()
        assert "latency" in json_str
        assert "goal" in json_str

    def test_to_yaml(self) -> None:
        cfg = GeneratedConfig(goal="latency")
        yaml_str = cfg.to_yaml()
        assert "latency" in yaml_str


class TestConfigGenerator:
    def test_init(self) -> None:
        gen = ConfigGenerator()
        assert gen.hardware is not None
        assert gen.intelligence is not None

    def test_generate_latency_linear(self) -> None:
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="latency", device="cpu")
        assert cfg.goal == "latency"
        assert cfg.device == "cpu"
        assert isinstance(cfg.passes, list)
        assert cfg.batch_size > 0

    def test_generate_memory_linear(self) -> None:
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="memory", device="cpu")
        assert cfg.goal == "memory"
        assert cfg.gradient_checkpointing is True
        assert cfg.batch_size <= 16

    def test_generate_throughput_linear(self) -> None:
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="throughput", device="cpu")
        assert cfg.goal == "throughput"
        assert cfg.batch_size > 0

    def test_generate_balanced_linear(self) -> None:
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="balanced", device="cpu")
        assert cfg.goal == "balanced"
        assert cfg.batch_size > 0

    def test_generate_conv_model(self) -> None:
        gen = ConfigGenerator()
        model = SimpleConvModel()
        cfg = gen.generate(model, goal="latency", device="cpu")
        assert cfg.goal == "latency"
        if cfg.device == "cuda":
            assert cfg.channels_last is True

    def test_generate_attention_model(self) -> None:
        gen = ConfigGenerator()
        model = AttentionModel()
        cfg = gen.generate(model, goal="latency", device="cpu")
        assert cfg.goal == "latency"
        assert isinstance(cfg.passes, list)

    def test_generate_auto_device(self) -> None:
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="latency", device=None)
        assert cfg.device in ("cpu", "cuda")

    def test_generate_with_cuda(self) -> None:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        gen = ConfigGenerator()
        model = SimpleLinearModel()
        cfg = gen.generate(model, goal="latency", device="cuda")
        assert cfg.device == "cuda"
        if gen.intelligence.fp16:
            assert cfg.precision in ("fp16", "bf16", "fp32")

    def test_latency_recommendations(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._latency_recommendations(True, True, False, "cpu")
        assert isinstance(passes, list)
        assert isinstance(notes, list)
        assert len(passes) > 0

    def test_latency_recommendations_cuda(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._latency_recommendations(True, True, True, "cuda")
        assert isinstance(passes, list)
        assert isinstance(notes, list)

    def test_memory_recommendations(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._memory_recommendations(True, True, False, "cpu")
        assert "gradient_checkpointing" in passes

    def test_memory_recommendations_cuda(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._memory_recommendations(True, True, True, "cuda")
        assert "gradient_checkpointing" in passes

    def test_throughput_recommendations(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._throughput_recommendations(True, True, False, "cpu")
        assert isinstance(passes, list)
        assert isinstance(notes, list)

    def test_balanced_recommendations(self) -> None:
        gen = ConfigGenerator()
        passes, notes = gen._balanced_recommendations(True, True, False, "cpu")
        assert isinstance(passes, list)
        assert isinstance(notes, list)

    def test_export_yaml(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = ConfigGenerator()
        cfg = GeneratedConfig(goal="latency", passes=["amp"])
        out = gen.export(cfg, path=str(Path(str(tmp_path)) / "config.yaml"), format="yaml")
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "latency" in content

    def test_export_json(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = ConfigGenerator()
        cfg = GeneratedConfig(goal="memory", passes=["quantize"])
        out = gen.export(cfg, path=str(Path(str(tmp_path)) / "config.json"), format="json")
        assert out.exists()
        import json
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["goal"] == "memory"

    def test_convenience_function(self) -> None:
        model = SimpleLinearModel()
        cfg = generate_config(model, goal="latency", device="cpu")
        assert isinstance(cfg, GeneratedConfig)
        assert cfg.goal == "latency"
