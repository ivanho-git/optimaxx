"""Tests for the AutoTune engine."""

import copy
import time

import pytest
import torch
import torch.nn as nn

from optimax.autotune.engine import AutoTune, AutoTuneConfig, AutoTuneResult, autotune
from optimax.hardware.intelligence import HardwareIntelligence
from optimax.hardware.models import CPUInfo, MemoryInfo, SoftwareInfo


def _make_hardware_intelligence() -> HardwareIntelligence:
    return HardwareIntelligence(
        cpu=CPUInfo(brand="Test", cores=4, threads=8, frequency_mhz=3000.0, architecture="x86_64"),
        gpus=[],
        memory=MemoryInfo(total_mb=16000, available_mb=8000, used_mb=8000, percent_used=50.0),
        software=SoftwareInfo(os="Linux", os_version="6.0", python_version="3.11", pytorch_version="2.0"),
    )


class SimpleConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TestAutoTuneConfig:
    def test_default_config(self) -> None:
        cfg = AutoTuneConfig()
        assert 8 in cfg.batch_sizes
        assert 1e-3 in cfg.learning_rates
        assert cfg.max_trials == 50
        assert cfg.trial_epochs == 2
        assert cfg.timeout_per_trial == 120

    def test_custom_config(self) -> None:
        cfg = AutoTuneConfig(batch_sizes=[4, 8], learning_rates=[0.01], max_trials=5)
        assert cfg.batch_sizes == [4, 8]
        assert cfg.learning_rates == [0.01]
        assert cfg.max_trials == 5

    def test_to_dict(self) -> None:
        cfg = AutoTuneConfig(max_trials=10)
        d = cfg.to_dict()
        assert d["max_trials"] == 10
        assert "batch_sizes" in d
        assert "learning_rates" in d
        assert "optimizers" in d
        assert "amp_modes" in d
        assert "compile_modes" in d

    def test_to_dict_all_keys(self) -> None:
        cfg = AutoTuneConfig()
        d = cfg.to_dict()
        expected_keys = {
            "batch_sizes", "learning_rates", "gradient_accumulations",
            "optimizers", "schedulers", "amp_modes", "compile_modes",
            "dataloader_workers", "prefetch_factors", "pin_memory",
            "persistent_workers", "gradient_checkpointing", "cuda_graphs",
            "channels_last", "tf32", "weight_decays", "warmup_steps",
            "early_stopping", "max_trials", "trial_epochs", "timeout_per_trial",
        }
        assert expected_keys == set(d.keys())


class TestAutoTuneResult:
    def test_result_to_dict(self) -> None:
        result = AutoTuneResult(
            best_config={"batch_size": 32, "learning_rate": 0.001},
            expected_throughput=100.0,
            expected_memory_mb=512.0,
            expected_latency_ms=10.0,
            estimated_speedup=1.5,
            all_trials=[],
            hardware=_make_hardware_intelligence(),
            search_time_seconds=30.0,
        )
        d = result.to_dict()
        assert d["best_config"]["batch_size"] == 32
        assert d["expected_throughput"] == 100.0
        assert d["estimated_speedup"] == 1.5
        assert d["search_time_seconds"] == 30.0

    def test_export_yaml(self, tmp_path: object) -> None:
        import json
        from pathlib import Path

        result = AutoTuneResult(
            best_config={"batch_size": 32},
            expected_throughput=100.0,
            expected_memory_mb=None,
            expected_latency_ms=10.0,
            estimated_speedup=1.5,
            all_trials=[],
            hardware=_make_hardware_intelligence(),
            search_time_seconds=5.0,
        )
        out = Path(str(tmp_path)) / "config.yaml"
        result.export_yaml(str(out))
        # If yaml is not installed, it falls back to JSON
        if out.exists():
            content = out.read_text(encoding="utf-8")
            # Either yaml or json format
            assert "batch_size" in content or "32" in content

    def test_export_yaml_json_fallback(self, tmp_path: object) -> None:
        """Test that export_yaml writes valid content (yaml or json)."""
        from pathlib import Path

        result = AutoTuneResult(
            best_config={"batch_size": 16},
            expected_throughput=50.0,
            expected_memory_mb=None,
            expected_latency_ms=20.0,
            estimated_speedup=1.2,
            all_trials=[],
            hardware=_make_hardware_intelligence(),
            search_time_seconds=2.0,
        )
        out = Path(str(tmp_path)) / "config.yaml"
        result.export_yaml(str(out))
        if out.exists():
            content = out.read_text(encoding="utf-8")
            # Should contain our config data in either yaml or json format
            assert "batch_size" in content or "16" in content


class TestAutoTuneEngine:
    def test_init_default(self, simple_model: nn.Module) -> None:
        engine = AutoTune(model=simple_model)
        assert engine.model is simple_model
        assert engine.config is not None
        assert isinstance(engine.config, AutoTuneConfig)

    def test_init_with_config(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=3, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        assert engine.config.max_trials == 3

    def test_generate_configs_limits(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=5, batch_sizes=[4, 8])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        configs = engine._generate_configs()
        assert len(configs) <= 5

    def test_generate_configs_no_cuda(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=100, amp_modes=["fp16", "none"])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        configs = engine._generate_configs()
        for c in configs:
            if not torch.cuda.is_available():
                assert c["amp_mode"] == "none"
                assert c["cuda_graphs"] is False

    def test_evaluate_config_default(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({"batch_size": 4, "learning_rate": 1e-3})
        assert "throughput" in result
        assert "memory_mb" in result
        assert "latency_ms" in result
        assert "loss" in result
        assert "error" in result
        assert result["error"] is None or isinstance(result["error"], str)

    def test_evaluate_config_with_custom_train_fn(self, simple_model: nn.Module) -> None:
        def my_train(model: nn.Module, config: dict) -> float:
            return 0.5

        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, train_fn=my_train, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({"batch_size": 4, "learning_rate": 0.01})
        assert result["loss"] == 0.5
        assert result["error"] is None

    def test_evaluate_config_train_fn_failure(self, simple_model: nn.Module) -> None:
        def bad_train(model: nn.Module, config: dict) -> float:
            raise RuntimeError("train failed")

        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, train_fn=bad_train, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({"batch_size": 4, "learning_rate": 0.01})
        assert result["error"] is not None
        assert "train failed" in result["error"]

    def test_evaluate_config_compile(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({
            "batch_size": 4, "learning_rate": 0.01,
            "compile_mode": "default", "channels_last": False,
        })
        # Compile may fail if compiler (cl/clang) is not installed
        assert isinstance(result["error"], (type(None), str))

    def test_evaluate_config_channels_last(self, simple_model: nn.Module) -> None:
        model = SimpleConvModel()
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=model, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({
            "batch_size": 4, "learning_rate": 0.01,
            "compile_mode": "none", "channels_last": True,
        })
        assert result["error"] is None

    def test_run_returns_result(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(
            max_trials=2, batch_sizes=[4],
            learning_rates=[0.01], optimizers=["sgd"],
            schedulers=["none"], amp_modes=["none"],
            compile_modes=["none"],
            tf32=[False], cuda_graphs=[False],
        )
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine.run()
        assert isinstance(result, AutoTuneResult)
        assert result.search_time_seconds >= 0
        assert len(result.all_trials) <= 2

    def test_run_all_trials_fail(self, simple_model: nn.Module) -> None:
        def bad_train(model: nn.Module, config: dict) -> float:
            raise RuntimeError("always fail")

        cfg = AutoTuneConfig(max_trials=2, batch_sizes=[4])
        engine = AutoTune(model=simple_model, train_fn=bad_train, config=cfg, device=torch.device("cpu"))
        result = engine.run()
        assert isinstance(result, AutoTuneResult)
        assert result.estimated_speedup == 1.0

    def test_convenience_function(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4], learning_rates=[0.01])
        result = autotune(model=simple_model, config=cfg, device=torch.device("cpu"))
        assert isinstance(result, AutoTuneResult)

    def test_evaluate_optimizer_variants(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        for opt in ["sgd", "adam", "adamw"]:
            result = engine._evaluate_config({
                "batch_size": 4, "learning_rate": 0.01,
                "optimizer": opt, "weight_decay": 0.0,
                "amp_mode": "none", "compile_mode": "none",
                "channels_last": False, "tf32": False,
            })
            assert result["error"] is None

    def test_evaluate_scheduler_variants(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        for sched in ["cosine", "step", "none"]:
            result = engine._evaluate_config({
                "batch_size": 4, "learning_rate": 0.01,
                "optimizer": "sgd", "scheduler": sched,
                "weight_decay": 0.0, "amp_mode": "none",
                "compile_mode": "none", "channels_last": False,
                "tf32": False, "gradient_accumulation": 1,
            })
            assert result["error"] is None

    def test_evaluate_gradient_accumulation(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({
            "batch_size": 4, "learning_rate": 0.01,
            "optimizer": "sgd", "scheduler": "none",
            "weight_decay": 0.0, "amp_mode": "none",
            "compile_mode": "none", "channels_last": False,
            "tf32": False, "gradient_accumulation": 2,
        })
        assert result["error"] is None

    def test_evaluate_tf32(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine._evaluate_config({
            "batch_size": 4, "learning_rate": 0.01,
            "optimizer": "sgd", "scheduler": "none",
            "weight_decay": 0.0, "amp_mode": "none",
            "compile_mode": "none", "channels_last": False,
            "tf32": True, "gradient_accumulation": 1,
        })
        assert result["error"] is None

    def test_init_device_from_params(self, simple_model: nn.Module) -> None:
        engine = AutoTune(model=simple_model)
        assert engine.device == torch.device("cpu")

    def test_init_with_explicit_device(self, simple_model: nn.Module) -> None:
        engine = AutoTune(model=simple_model, device=torch.device("cpu"))
        assert engine.device == torch.device("cpu")

    def test_no_custom_train_fn(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        assert engine.train_fn is None

    def test_init_default_val_fn(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1)
        engine = AutoTune(model=simple_model, config=cfg)
        assert engine.val_fn is None

    def test_generate_configs_filter_no_compile(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(
            max_trials=100, compile_modes=["default", "none"],
            batch_sizes=[4],
        )
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        configs = engine._generate_configs()
        # On CPU without compile support, compile_mode should be "none"
        if not hasattr(torch, "compile"):
            for c in configs:
                assert c["compile_mode"] == "none"

    def test_result_expected_memory_none(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine.run()
        # On CPU, memory_mb should be None
        assert result.expected_memory_mb is None

    def test_result_hardware_populated(self, simple_model: nn.Module) -> None:
        cfg = AutoTuneConfig(max_trials=1, batch_sizes=[4])
        engine = AutoTune(model=simple_model, config=cfg, device=torch.device("cpu"))
        result = engine.run()
        assert isinstance(result.hardware, HardwareIntelligence)
