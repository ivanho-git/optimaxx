"""Tests to boost autotune coverage."""

import json
from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn

from optimax.autotune.engine import (
    AutoTune, AutoTuneConfig, AutoTuneResult, autotune
)
from optimax.hardware.intelligence import HardwareIntelligence, detect_intelligence


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _train_fn(model, config):
    """Simple training function."""
    x = torch.randn(2, 10)
    y = model(x)
    loss = y.sum()
    loss.backward()
    return loss.item()


def _val_fn(model):
    """Simple validation function."""
    return 0.5


class TestAutotuneMoreCoverage:
    def test_run_with_train_val_fn(self) -> None:
        model = SimpleModel()
        result = autotune(
            model=model,
            train_fn=_train_fn,
            val_fn=_val_fn,
            config=AutoTuneConfig(max_trials=1),
            device=torch.device("cpu"),
        )
        assert isinstance(result, AutoTuneResult)
        assert len(result.all_trials) == 1

    def test_run_with_hardware_no_cuda(self) -> None:
        model = SimpleModel()
        engine = AutoTune(
            model=model,
            config=AutoTuneConfig(
                max_trials=2,
                amp_modes=["fp16", "bf16"],
                tf32=[True],
                cuda_graphs=[True],
            ),
            device=torch.device("cpu"),
        )
        # Override detected hardware with a no-CUDA mock
        fake_hw = MagicMock()
        fake_hw.has_cuda = False
        fake_hw.has_metal = False
        fake_hw.compile_support = True
        engine.hardware = fake_hw
        configs = engine._generate_configs()
        # Should filter out GPU-specific options
        assert all(c["amp_mode"] == "none" for c in configs)
        assert all(not c["cuda_graphs"] for c in configs)
        assert all(not c["tf32"] for c in configs)

    def test_run_no_compile_support(self) -> None:
        model = SimpleModel()
        engine = AutoTune(
            model=model,
            config=AutoTuneConfig(
                max_trials=2,
                compile_modes=["default", "reduce-overhead"],
            ),
            device=torch.device("cpu"),
        )
        fake_hw = MagicMock()
        fake_hw.has_cuda = False
        fake_hw.has_metal = False
        fake_hw.compile_support = False
        engine.hardware = fake_hw
        configs = engine._generate_configs()
        # Should filter out compile modes
        assert all(c["compile_mode"] == "none" for c in configs)

    def test_export_json_fallback(self, tmp_path: object) -> None:
        """Test JSON fallback when yaml is not available."""
        model = SimpleModel()
        result = AutoTuneResult(
            best_config={"batch_size": 32},
            expected_throughput=100.0,
            expected_memory_mb=None,
            expected_latency_ms=10.0,
            estimated_speedup=1.5,
            all_trials=[],
            hardware=detect_intelligence(),
            search_time_seconds=1.0,
        )
        import sys
        # Simulate yaml not being available
        with patch.dict(sys.modules, {"yaml": None}):
            config_path = tmp_path / "test_config.yaml"
            result.export_yaml(str(config_path))
            # Should have written a .json file instead
            assert config_path.with_suffix(".json").exists()

    def test_evaluate_all_paths(self) -> None:
        """Exercise _evaluate_config with all config flags."""
        model = SimpleModel()
        engine = AutoTune(
            model=model,
            config=AutoTuneConfig(max_trials=1),
            device=torch.device("cpu"),
        )
        fake_hw = MagicMock()
        fake_hw.has_cuda = False
        fake_hw.has_metal = False
        fake_hw.compile_support = False
        engine.hardware = fake_hw
        config = {
            "batch_size": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "sgd",
            "scheduler": "cosine",
            "amp_mode": "none",
            "compile_mode": "none",
            "channels_last": False,
            "tf32": False,
            "cuda_graphs": False,
            "grad_accum": 1,
            "num_workers": 0,
            "pin_memory": False,
            "warmup_steps": 0,
            "early_stopping": False,
        }
        result = engine._evaluate_config(config)
        assert result["config"] == config
        assert "throughput" in result

    def test_evaluate_with_channels_last(self) -> None:
        """Test _evaluate_config with channels_last to hit channels_last branch."""
        class ConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 3, padding=1)
                self.fc = nn.Linear(8 * 32 * 32, 5)

            def forward(self, x):
                x = self.conv(x)
                x = x.flatten(1)
                return self.fc(x)

        model = ConvModel()
        engine = AutoTune(
            model=model,
            config=AutoTuneConfig(max_trials=1, batch_sizes=[4]),
            device=torch.device("cpu"),
        )
        fake_hw = MagicMock()
        fake_hw.has_cuda = False
        fake_hw.has_metal = False
        fake_hw.compile_support = False
        engine.hardware = fake_hw
        config = {
            "batch_size": 4,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "adamw",
            "scheduler": "none",
            "amp_mode": "none",
            "compile_mode": "none",
            "channels_last": True,
            "tf32": False,
            "cuda_graphs": False,
            "grad_accum": 1,
            "num_workers": 0,
            "pin_memory": False,
            "warmup_steps": 0,
            "early_stopping": False,
        }
        result = engine._evaluate_config(config)
        assert result["config"] == config

    def test_run_with_cuda_graphs_branch(self) -> None:
        """Hit the cuda_graphs setting branch in generate_configs."""
        model = SimpleModel()
        engine = AutoTune(
            model=model,
            config=AutoTuneConfig(
                max_trials=2,
                batch_sizes=[2],
            ),
            device=torch.device("cpu"),
        )
        # Mock hardware to claim CUDA + CUDAGraph support
        fake_hw = MagicMock()
        fake_hw.has_cuda = True
        fake_hw.compile_support = True
        fake_hw.has_metal = False
        # Provide a tensor_cores property so config generation works
        fake_hw.tensor_cores = 0
        engine.hardware = fake_hw
        configs = engine._generate_configs()
        assert len(configs) >= 1
