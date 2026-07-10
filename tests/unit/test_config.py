"""Tests for configuration management."""

import os
from pathlib import Path

import pytest

from optimax.config import Config, load_config


class TestConfig:
    """Test suite for configuration."""

    def test_default_config(self) -> None:
        cfg = Config()
        assert cfg.goal == "latency"
        assert cfg.hardware == "auto"
        assert cfg.precision == "fp32"
        assert cfg.benchmark_runs == 10
        assert cfg.warmup_runs == 3

    def test_config_from_dict(self) -> None:
        data = {"goal": "memory", "benchmark_runs": 20, "custom": {"foo": "bar"}}
        cfg = Config.from_dict(data)
        assert cfg.goal == "memory"
        assert cfg.benchmark_runs == 20
        assert cfg.custom == {"foo": "bar"}

    def test_config_merge(self) -> None:
        a = Config(goal="latency", verbose=True)
        b = Config(goal="throughput", benchmark_runs=5)
        merged = a.merge(b)
        assert merged.goal == "throughput"
        assert merged.verbose is True
        assert merged.benchmark_runs == 5

    def test_load_config_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPTIMAX_GOAL", "throughput")
        monkeypatch.setenv("OPTIMAX_BENCHMARK_RUNS", "25")
        monkeypatch.setenv("OPTIMAX_VERBOSE", "true")
        cfg = load_config()
        assert cfg.goal == "throughput"
        assert cfg.benchmark_runs == 25
        assert cfg.verbose is True

    def test_load_config_from_file(self, tmp_path: Path) -> None:
        config_file = tmp_path / "optimax.yaml"
        config_file.write_text("goal: memory\nbenchmark_runs: 15\n")
        cfg = load_config(path=config_file)
        assert cfg.goal == "memory"
        assert cfg.benchmark_runs == 15

    def test_load_config_from_json(self, tmp_path: Path) -> None:
        config_file = tmp_path / "optimax.json"
        config_file.write_text('{"goal": "throughput", "warmup_runs": 7}')
        cfg = load_config(path=config_file)
        assert cfg.goal == "throughput"
        assert cfg.warmup_runs == 7

    def test_custom_values(self) -> None:
        data = {"foo": 1, "bar": "baz"}
        cfg = Config.from_dict(data)
        assert cfg.custom == {"foo": 1, "bar": "baz"}
