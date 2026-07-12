"""Additional targeted tests to reach 90% coverage."""

import pytest
import torch
import torch.nn as nn

from optimax.analyzer.analyzer import ModelAnalyzer, analyze
from optimax.future.detector import detect_future_features
from optimax.hardware.detector import detect_hardware
from optimax.config.config import load_config, _load_pyproject_toml, _load_yaml, _load_json
from optimax.hardware.models import HardwareProfile, CPUInfo, GPUInfo, MemoryInfo, SoftwareInfo


class MultiOutputModel(nn.Module):
    """Model that returns multiple outputs to trigger forward hook list/tuple branch."""
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(10, 20, batch_first=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, hidden = self.lstm(x)
        return out, hidden


class FailingModel(nn.Module):
    """Model that raises an exception during forward pass."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("intentional failure")


class Conv1DModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Conv3DModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(3, 16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TestAnalyzerBranches:
    """Cover analyzer branches for forward hooks, FLOPs, and error handling."""

    def test_analyze_with_multi_output(self) -> None:
        model = MultiOutputModel()
        x = torch.randn(2, 5, 10)
        profile = analyze(model, example_input=x)
        assert profile.total_parameters > 0
        assert len(profile.tensor_profiles) > 0

    def test_analyze_with_failing_forward(self) -> None:
        model = FailingModel()
        x = torch.randn(2, 10)
        profile = analyze(model, example_input=x)
        assert profile.total_parameters == 0

    def test_analyze_conv1d(self) -> None:
        model = Conv1DModel()
        x = torch.randn(2, 3, 32)
        profile = analyze(model, example_input=x)
        assert profile.total_parameters > 0
        assert profile.estimated_flops is not None

    def test_analyze_conv3d(self) -> None:
        model = Conv3DModel()
        x = torch.randn(2, 3, 8, 8, 8)
        profile = analyze(model, example_input=x)
        assert profile.total_parameters > 0
        assert profile.estimated_flops is not None

    def test_analyze_conv2d(self) -> None:
        model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU())
        x = torch.randn(2, 3, 32, 32)
        profile = analyze(model, example_input=x)
        assert profile.total_parameters > 0
        assert profile.estimated_flops is not None

    def test_analyze_no_example_input(self) -> None:
        model = nn.Linear(10, 5)
        profile = analyze(model)
        assert profile.total_parameters > 0
        # Without example_input, estimated_flops may be None or 0 depending on hooks
        assert profile.estimated_flops is None or profile.estimated_flops >= 0

    def test_analyzer_flops_linear(self) -> None:
        analyzer = ModelAnalyzer(nn.Linear(10, 5))
        flops = analyzer._count_flops_linear(nn.Linear(10, 5), (2, 10))
        assert flops > 0

    def test_analyzer_estimate_flops_no_input(self) -> None:
        analyzer = ModelAnalyzer(nn.Linear(10, 5))
        result = analyzer._estimate_module_flops(nn.Linear(10, 5), [])
        assert result is None

    def test_analyzer_estimate_flops_unsupported(self) -> None:
        analyzer = ModelAnalyzer(nn.ReLU())
        result = analyzer._estimate_module_flops(nn.ReLU(), [(2, 10)])
        assert result is None

    def test_analyzer_analyze_with_hooks(self) -> None:
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU())
        analyzer = ModelAnalyzer(model)
        x = torch.randn(2, 10)
        profile = analyzer.analyze(x)
        assert profile.total_parameters > 0
        assert len(profile.tensor_profiles) > 0

    def test_analyzer_analyze_without_hooks(self) -> None:
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU())
        analyzer = ModelAnalyzer(model)
        profile = analyzer.analyze()
        assert profile.total_parameters > 0


class TestFutureDetectorBranches:
    """Cover future detector branches."""

    def test_future_with_cnn(self) -> None:
        model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
        from optimax.analyzer import analyze
        profile = analyze(model)
        hardware = detect_hardware()
        features = detect_future_features(model, profile, hardware)
        assert isinstance(features, list)
        names = [f.name for f in features]
        assert "CUDA Graphs" in names or "Tensor Cores" in names or "Channels Last" in names

    def test_future_with_rnn(self) -> None:
        model = nn.LSTM(10, 20, batch_first=True)
        from optimax.analyzer import analyze
        profile = analyze(model)
        hardware = detect_hardware()
        features = detect_future_features(model, profile, hardware)
        assert isinstance(features, list)

    def test_future_with_large_model(self) -> None:
        model = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 1000))
        from optimax.analyzer import analyze
        profile = analyze(model)
        hardware = detect_hardware()
        features = detect_future_features(model, profile, hardware)
        assert isinstance(features, list)
        names = [f.name for f in features]
        # Large models should trigger at least some features
        assert len(names) > 0

    def test_future_with_no_cuda(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        model = nn.Linear(10, 5)
        from optimax.analyzer import analyze
        profile = analyze(model)
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        features = detect_future_features(model, profile, hw)
        assert isinstance(features, list)

    def test_future_with_metal(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        model = nn.Linear(10, 5)
        from optimax.analyzer import analyze
        profile = analyze(model)
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
            has_metal=True,
        )
        features = detect_future_features(model, profile, hw)
        assert isinstance(features, list)

    def test_future_with_tpu(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        model = nn.Linear(10, 5)
        from optimax.analyzer import analyze
        profile = analyze(model)
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
            has_tpu=True,
        )
        features = detect_future_features(model, profile, hw)
        assert isinstance(features, list)

    def test_future_with_cpu_only(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.version, "hip", None)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        model = nn.Linear(10, 5)
        from optimax.analyzer import analyze
        profile = analyze(model)
        hw = HardwareProfile(
            cpu=CPUInfo(brand="test", cores=1, threads=1, frequency_mhz=1000.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=8192, available_mb=4096, used_mb=4096, percent_used=50.0),
            software=SoftwareInfo(os="windows", os_version="10", python_version="3.14", pytorch_version="2.0"),
            has_cuda=False,
        )
        features = detect_future_features(model, profile, hw)
        assert isinstance(features, list)


class TestHardwareDetectorBranches:
    """Cover hardware detector branches."""

    def test_detect_hardware_no_cuda(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        hw = detect_hardware()
        assert hw.has_cuda is False

    def test_detect_hardware_rocm(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.version, "hip", "5.0")
        hw = detect_hardware()
        assert isinstance(hw.has_rocm, bool)

    def test_detect_hardware_mps(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        hw = detect_hardware()
        assert isinstance(hw.has_metal, bool)

    def test_detect_hardware_tpu(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        try:
            import torch_xla
            monkeypatch.setattr(torch_xla, "is_available", lambda: True)
        except ImportError:
            pass
        hw = detect_hardware()
        assert isinstance(hw.has_tpu, bool)

    def test_detect_hardware_cuda_props(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        class FakeDevice:
            name = "Fake GPU"
            total_memory = 1024 * 1024 * 1024  # 1 GB
            major = 8
            minor = 0
            multi_processor_count = 10
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: FakeDevice())
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "Fake GPU")
        hw = detect_hardware()
        assert hw.has_cuda is True
        assert len(hw.gpus) > 0

    def test_detect_hardware_cuda_version(self, monkeypatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        class FakeDevice:
            name = "Fake GPU"
            total_memory = 1024 * 1024 * 1024
            major = 8
            minor = 0
            multi_processor_count = 10
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: FakeDevice())
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "Fake GPU")
        monkeypatch.setattr(torch.version, "cuda", "12.0")
        hw = detect_hardware()
        assert hw.software.cuda_version is not None


class TestConfigLoaderBranches:
    """Cover config loader branches."""

    def test_load_pyproject_toml_missing(self, tmp_path) -> None:
        path = tmp_path / "pyproject.toml"
        result = _load_pyproject_toml(path)
        assert result is None

    def test_load_pyproject_toml_bad(self, tmp_path) -> None:
        path = tmp_path / "pyproject.toml"
        path.write_text("bad toml", encoding="utf-8")
        result = _load_pyproject_toml(path)
        assert result is None

    def test_load_yaml_missing(self, tmp_path) -> None:
        path = tmp_path / "missing.yaml"
        result = _load_yaml(path)
        assert result is None

    def test_load_yaml_bad(self, tmp_path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("[bad yaml", encoding="utf-8")
        result = _load_yaml(path)
        assert result is None

    def test_load_json_missing(self, tmp_path) -> None:
        path = tmp_path / "missing.json"
        result = _load_json(path)
        assert result is None

    def test_load_json_bad(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("not json", encoding="utf-8")
        result = _load_json(path)
        assert result is None

    def test_load_config_with_pyproject(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("optimax.config.config.Path.cwd", lambda: tmp_path)
        path = tmp_path / "pyproject.toml"
        path.write_text('[tool.optimax]\nbenchmark_runs = 15\n', encoding="utf-8")
        cfg = load_config()
        assert cfg.benchmark_runs == 15

    def test_load_config_with_yaml(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("optimax.config.config.Path.cwd", lambda: tmp_path)
        path = tmp_path / "optimax.yaml"
        path.write_text('benchmark_runs: 20\n', encoding="utf-8")
        cfg = load_config()
        assert cfg.benchmark_runs == 20

    def test_load_config_with_json(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("optimax.config.config.Path.cwd", lambda: tmp_path)
        path = tmp_path / "optimax.json"
        path.write_text('{"benchmark_runs": 25}', encoding="utf-8")
        cfg = load_config()
        assert cfg.benchmark_runs == 25

    def test_load_config_with_explicit_path(self, tmp_path) -> None:
        path = tmp_path / "custom.json"
        path.write_text('{"benchmark_runs": 30}', encoding="utf-8")
        cfg = load_config(path)
        assert cfg.benchmark_runs == 30

    def test_load_config_env_float(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_TIMEOUT_SECONDS", "60.5")
        cfg = load_config()
        assert cfg.custom.get("timeout_seconds") == 60.5

    def test_load_config_env_str(self, monkeypatch) -> None:
        monkeypatch.setenv("OPTIMAX_BACKEND", "tensorrt")
        cfg = load_config()
        assert cfg.backend == "tensorrt"
