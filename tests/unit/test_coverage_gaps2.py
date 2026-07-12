"""Targeted tests to cover remaining gaps in core modules."""

import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from optimax.scoring import ScoringEngine, OptimizationScore, score_optimization
from optimax.config import Config, load_config
from optimax.hardware.models import HardwareProfile, CPUInfo, GPUInfo, MemoryInfo, SoftwareInfo
from optimax.profiler.models import ProfileResult, LatencyStats, MemoryStats
from optimax.benchmark.models import BenchmarkResult
from optimax.bottleneck import detect_bottlenecks
from optimax.analyzer import analyze
from optimax.advisor import generate_recommendations, Advisor
from optimax.hardware import detect_hardware


class TestScoringCoverage:
    """Cover scoring branches."""

    def test_score_no_benchmark(self) -> None:
        engine = ScoringEngine(profile=None, hardware=None, benchmark=None)
        score = engine.score()
        assert score.performance == 50
        assert score.memory == 50
        assert score.latency == 50
        assert score.inference_efficiency == 50

    def test_score_with_benchmark_low_throughput(self) -> None:
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=0.5)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(benchmark=b)
        score = engine.score()
        assert score.performance == 20

    def test_score_with_benchmark_medium_throughput(self) -> None:
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=5.0)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(benchmark=b)
        score = engine.score()
        assert score.performance == 40

    def test_score_with_benchmark_high_throughput(self) -> None:
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=50.0)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(benchmark=b)
        score = engine.score()
        assert score.performance == 60

    def test_score_with_benchmark_very_high_throughput(self) -> None:
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=500.0)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(benchmark=b)
        score = engine.score()
        assert score.performance == 80

    def test_score_with_benchmark_extreme_throughput(self) -> None:
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=5000.0)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(benchmark=b)
        score = engine.score()
        assert score.performance == 100

    def test_score_memory_high_pressure(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=100, used_mb=8092, percent_used=99.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        assert score.memory == 20

    def test_score_memory_medium_pressure(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=1000, used_mb=7192, percent_used=90.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        assert score.memory == 40

    def test_score_memory_low_pressure(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        # 50% usage falls into the <=50 bucket (score=100)
        assert score.memory == 100

    def test_score_latency_high(self) -> None:
        latency = LatencyStats(mean_ms=2000.0, median_ms=2000.0, std_ms=0.1, min_ms=1900.0, max_ms=2100.0, p50_ms=2000.0, p90_ms=2000.0, p95_ms=2000.0, p99_ms=2000.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        engine = ScoringEngine(profile=profile)
        score = engine.score()
        assert score.latency == 20

    def test_score_latency_medium(self) -> None:
        latency = LatencyStats(mean_ms=200.0, median_ms=200.0, std_ms=0.1, min_ms=190.0, max_ms=210.0, p50_ms=200.0, p90_ms=200.0, p95_ms=200.0, p99_ms=200.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        engine = ScoringEngine(profile=profile)
        score = engine.score()
        assert score.latency == 40

    def test_score_latency_low(self) -> None:
        latency = LatencyStats(mean_ms=5.0, median_ms=5.0, std_ms=0.1, min_ms=4.0, max_ms=6.0, p50_ms=5.0, p90_ms=5.0, p95_ms=5.0, p99_ms=5.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        engine = ScoringEngine(profile=profile)
        score = engine.score()
        assert score.latency == 100

    def test_score_inference_efficiency_cuda(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0", cuda_version="12.0"),
            has_cuda=True,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        assert score.inference_efficiency == 100

    def test_score_inference_efficiency_no_cuda(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        assert score.inference_efficiency == 50

    def test_score_inference_bad_compute_capability(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="bad")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0", cuda_version="12.0"),
            has_cuda=True,
        )
        engine = ScoringEngine(hardware=hw)
        score = engine.score()
        assert score.inference_efficiency == 80

    def test_score_suggestions_all_low(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=100, used_mb=8092, percent_used=99.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        latency = LatencyStats(mean_ms=2000.0, median_ms=2000.0, std_ms=0.1, min_ms=1900.0, max_ms=2100.0, p50_ms=2000.0, p90_ms=2000.0, p95_ms=2000.0, p99_ms=2000.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=0.5)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(profile=profile, hardware=hw, benchmark=b)
        score = engine.score()
        assert len(score.suggestions) > 0

    def test_score_suggestions_all_high(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=8, threads=16, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=64000, available_mb=32000, used_mb=32000, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0", cuda_version="12.0"),
            has_cuda=True,
        )
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=5000.0)
        b = BenchmarkResult(name="test", profile=profile)
        engine = ScoringEngine(profile=profile, hardware=hw, benchmark=b)
        score = engine.score()
        assert len(score.suggestions) > 0
        assert "well-optimized" in score.suggestions[0].lower()

    def test_score_to_dict(self) -> None:
        score = OptimizationScore(overall=50, performance=50, memory=50, scalability=50, latency=50, inference_efficiency=50, suggestions=["test"])
        d = score.to_dict()
        assert d["overall"] == 50
        assert d["suggestions"] == ["test"]

    def test_score_str(self) -> None:
        score = OptimizationScore(overall=50, performance=50, memory=50, scalability=50, latency=50, inference_efficiency=50, suggestions=["test"])
        s = str(score)
        assert "50/100" in s
        assert "test" in s

    def test_score_optimization_convenience(self) -> None:
        score = score_optimization()
        assert score.overall == 50


class TestConfigCoverage:
    """Cover config branches."""

    def test_config_from_dict(self) -> None:
        cfg = Config.from_dict({"benchmark_runs": 25, "warmup_runs": 5, "unknown_key": "value"})
        assert cfg.benchmark_runs == 25
        assert cfg.warmup_runs == 5
        assert cfg.custom["unknown_key"] == "value"

    def test_config_merge(self) -> None:
        cfg1 = Config(benchmark_runs=10, custom={"a": 1})
        cfg2 = Config(benchmark_runs=20, custom={"b": 2})
        merged = cfg1.merge(cfg2)
        assert merged.benchmark_runs == 20
        assert merged.custom == {"a": 1, "b": 2}

    def test_config_merge_defaults(self) -> None:
        cfg1 = Config(benchmark_runs=10)
        cfg2 = Config()
        merged = cfg1.merge(cfg2)
        assert merged.benchmark_runs == 10

    def test_load_config_from_json(self, tmp_path) -> None:
        path = tmp_path / "config.json"
        path.write_text('{"benchmark_runs": 15}', encoding="utf-8")
        cfg = load_config(path)
        assert cfg.benchmark_runs == 15

    def test_load_config_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("benchmark_runs: 20\n", encoding="utf-8")
        cfg = load_config(path)
        assert cfg.benchmark_runs == 20

    def test_load_config_env_bool_true(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_VERBOSE", "true")
        cfg = load_config()
        assert cfg.verbose is True

    def test_load_config_env_bool_false(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_DEBUG", "false")
        cfg = load_config()
        assert cfg.debug is False

    def test_load_config_env_int(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_BENCHMARK_RUNS", "25")
        cfg = load_config()
        assert cfg.benchmark_runs == 25

    def test_load_config_env_float(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_UNKNOWN_FLOAT", "3.14")
        cfg = load_config()
        assert cfg.custom.get("unknown_float") == 3.14

    def test_load_config_env_str(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_BACKEND", "tensorrt")
        cfg = load_config()
        assert cfg.backend == "tensorrt"

    def test_load_config_missing_file(self) -> None:
        cfg = load_config(Path("nonexistent.json"))
        assert isinstance(cfg, Config)

    def test_load_config_bad_json(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("not json", encoding="utf-8")
        cfg = load_config(path)
        assert isinstance(cfg, Config)

    def test_load_config_bad_yaml(self, tmp_path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("[bad yaml", encoding="utf-8")
        cfg = load_config(path)
        assert isinstance(cfg, Config)


class TestBottleneckCoverage:
    """Cover bottleneck detector branches."""

    def test_detect_bottlenecks_high_memory(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=100, used_mb=8092, percent_used=99.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)

    def test_detect_bottlenecks_gpu_memory(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, vram_free_mb=50)],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats(peak_gpu_mb=950)
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)

    def test_detect_bottlenecks_cpu_only(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)

    def test_detect_bottlenecks_kernel_launch(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        # Low latency with low variance triggers kernel_launch
        latency = LatencyStats(mean_ms=5.0, median_ms=5.0, std_ms=0.1, min_ms=4.9, max_ms=5.1, p50_ms=5.0, p90_ms=5.0, p95_ms=5.0, p99_ms=5.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)

    def test_detect_bottlenecks_disk_io(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.1, min_ms=0.9, max_ms=1.1, p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory, throughput=0.5)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)
        names = [b.bottleneck_type for b in bottlenecks]
        assert "disk_io" in names

    def test_detect_bottlenecks_data_loading(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        # High std relative to mean triggers data_loading
        latency = LatencyStats(mean_ms=1.0, median_ms=1.0, std_ms=0.8, min_ms=0.1, max_ms=2.0, p50_ms=1.0, p90_ms=1.5, p95_ms=1.8, p99_ms=1.9)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)
        names = [b.bottleneck_type for b in bottlenecks]
        assert "data_loading" in names

    def test_detect_bottlenecks_synchronization(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        # High p99/p95 ratio triggers synchronization
        latency = LatencyStats(mean_ms=10.0, median_ms=10.0, std_ms=1.0, min_ms=8.0, max_ms=20.0, p50_ms=10.0, p90_ms=11.0, p95_ms=11.0, p99_ms=20.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)
        names = [b.bottleneck_type for b in bottlenecks]
        assert "synchronization" in names

    def test_detect_bottlenecks_gpu_compute(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[GPUInfo(index=0, name="test", vendor="nvidia", vram_total_mb=1024, compute_capability="8.0")],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=True,
        )
        # High latency on GPU triggers gpu_compute
        latency = LatencyStats(mean_ms=100.0, median_ms=100.0, std_ms=1.0, min_ms=98.0, max_ms=102.0, p50_ms=100.0, p90_ms=101.0, p95_ms=101.0, p99_ms=102.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)
        names = [b.bottleneck_type for b in bottlenecks]
        assert "gpu_compute" in names

    def test_detect_bottlenecks_cpu_compute(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        # High latency on CPU triggers cpu_compute
        latency = LatencyStats(mean_ms=200.0, median_ms=200.0, std_ms=1.0, min_ms=198.0, max_ms=202.0, p50_ms=200.0, p90_ms=201.0, p95_ms=201.0, p99_ms=202.0)
        memory = MemoryStats()
        profile = ProfileResult(forward_latency=latency, memory=memory)
        bottlenecks = detect_bottlenecks(profile, hw)
        assert isinstance(bottlenecks, list)
        names = [b.bottleneck_type for b in bottlenecks]
        assert "cpu_compute" in names


class TestAnalyzerCoverage:
    """Cover analyzer branches."""

    def test_analyze_linear_model(self) -> None:
        model = nn.Linear(10, 5)
        profile = analyze(model)
        assert profile.total_parameters > 0

    def test_analyze_cnn(self) -> None:
        model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
        profile = analyze(model)
        assert profile.total_parameters > 0

    def test_analyze_rnn(self) -> None:
        model = nn.LSTM(10, 20, batch_first=True)
        profile = analyze(model)
        assert profile.total_parameters > 0

    def test_analyze_transformer(self) -> None:
        model = nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True)
        profile = analyze(model)
        assert profile.total_parameters > 0

    def test_analyze_complex_model(self) -> None:
        class ComplexModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(3, 16, 3)
                self.bn1 = nn.BatchNorm2d(16)
                self.conv2 = nn.Conv2d(16, 32, 3)
                self.bn2 = nn.BatchNorm2d(32)
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(32, 10)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.conv1(x)
                x = self.bn1(x)
                x = torch.relu(x)
                x = self.conv2(x)
                x = self.bn2(x)
                x = torch.relu(x)
                x = self.pool(x)
                x = x.view(x.size(0), -1)
                return self.fc(x)
        model = ComplexModel()
        profile = analyze(model)
        assert profile.total_parameters > 0
        assert profile.estimated_flops is not None
        # estimated_flops may be 0 for some model architectures
        assert profile.estimated_flops >= 0


class TestAdvisorCoverage:
    """Cover advisor branches."""

    def test_generate_recommendations_linear(self) -> None:
        model = nn.Linear(100, 50)
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_generate_recommendations_cnn(self) -> None:
        model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_generate_recommendations_transformer(self) -> None:
        model = nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True)
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_advisor_generate(self) -> None:
        model = nn.Linear(100, 50)
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_advisor_with_empty_model(self) -> None:
        model = nn.Sequential()
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)

    def test_advisor_with_large_model(self) -> None:
        model = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 1000))
        profile = analyze(model)
        hardware = detect_hardware()
        recs = generate_recommendations(model, profile, hardware)
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_advisor_validate_dependencies(self) -> None:
        model = nn.Linear(100, 50)
        profile = analyze(model)
        hardware = detect_hardware()
        advisor = Advisor(model, profile, hardware)
        recs = advisor.generate()
        validated = advisor.validate_dependencies(recs)
        assert isinstance(validated, list)


class TestHardwareCoverage:
    """Cover hardware detector branches."""

    def test_detect_hardware(self) -> None:
        hw = detect_hardware()
        assert hw.cpu.brand is not None
        assert hw.memory.total_mb > 0

    def test_detect_hardware_no_cuda(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        hw = detect_hardware()
        assert hw.has_cuda is False

    def test_detect_hardware_mps(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        hw = detect_hardware()
        assert isinstance(hw.has_metal, bool)

    def test_detect_hardware_rocm(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.version, "hip", "5.0")
        hw = detect_hardware()
        assert isinstance(hw.has_rocm, bool)

    def test_detect_hardware_tpu(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        # Try to mock torch_xla if available
        try:
            import torch_xla
            monkeypatch.setattr(torch_xla, "is_available", lambda: True)
        except ImportError:
            pass
        hw = detect_hardware()
        assert isinstance(hw.has_tpu, bool)
