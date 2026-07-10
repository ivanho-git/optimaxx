"""Tests for hardware detection."""

import pytest
import torch

from optimax.hardware import detect_hardware, HardwareDetector, HardwareProfile
from optimax.hardware.models import CPUInfo, GPUInfo, MemoryInfo, SoftwareInfo


class TestHardwareDetector:
    """Test suite for hardware detection."""

    def test_detect_hardware_returns_profile(self) -> None:
        profile = detect_hardware()
        assert isinstance(profile, HardwareProfile)

    def test_cpu_info(self) -> None:
        cpu = HardwareDetector._get_cpu_info()
        assert isinstance(cpu, CPUInfo)
        assert cpu.cores > 0
        assert cpu.threads >= cpu.cores
        assert isinstance(cpu.brand, str)
        assert cpu.architecture in ("x86_64", "AMD64", "arm64", "aarch64", "i386", "unknown")

    def test_memory_info(self) -> None:
        mem = HardwareDetector._get_memory_info()
        assert isinstance(mem, MemoryInfo)
        assert mem.total_mb > 0
        assert mem.available_mb >= 0
        assert 0.0 <= mem.percent_used <= 100.0

    def test_software_info(self) -> None:
        sw = HardwareDetector._get_software_info()
        assert isinstance(sw, SoftwareInfo)
        assert sw.python_version
        assert sw.pytorch_version
        assert sw.os

    def test_gpu_info(self) -> None:
        gpus = HardwareDetector._get_gpu_info()
        assert isinstance(gpus, list)
        if torch.cuda.is_available():
            assert len(gpus) > 0
            assert gpus[0].vendor == "NVIDIA"
            assert gpus[0].vram_total_mb > 0

    def test_profile_to_dict(self) -> None:
        profile = detect_hardware()
        d = profile.to_dict()
        assert isinstance(d, dict)
        assert "cpu" in d
        assert "memory" in d
        assert "software" in d
        assert "has_cuda" in d

    def test_has_cuda_consistent(self) -> None:
        profile = detect_hardware()
        assert profile.has_cuda == torch.cuda.is_available()

    def test_has_metal_consistent(self) -> None:
        profile = detect_hardware()
        assert profile.has_metal == torch.backends.mps.is_available()
