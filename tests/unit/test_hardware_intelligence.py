"""Tests for the Hardware Intelligence module."""

import pytest
import torch
from unittest.mock import patch, MagicMock

from optimax.hardware.intelligence import (
    HardwareIntelligence,
    detect_intelligence,
    _detect_tensor_cores,
    _detect_bf16,
    _detect_fp16,
    _detect_avx_flags,
    _detect_pcie_bandwidth,
    _detect_cpu_cache,
    _detect_pytorch_version,
    _detect_cudnn_version,
    _detect_onnx_runtime,
    _detect_tensorrt,
    _detect_compile_support,
)
from optimax.hardware.models import CPUInfo, GPUInfo, MemoryInfo, SoftwareInfo


def _make_hardware_intelligence(**kwargs) -> HardwareIntelligence:
    defaults = dict(
        cpu=CPUInfo(brand="Test CPU", cores=4, threads=8, frequency_mhz=3000.0, architecture="x86_64"),
        gpus=[],
        memory=MemoryInfo(total_mb=16000, available_mb=8000, used_mb=8000, percent_used=50.0),
        software=SoftwareInfo(os="Linux", os_version="6.0", python_version="3.11", pytorch_version="2.0"),
    )
    defaults.update(kwargs)
    return HardwareIntelligence(**defaults)


class TestHardwareIntelligence:
    def test_default_creation(self) -> None:
        hi = _make_hardware_intelligence()
        assert hi.tensor_cores == 0
        assert hi.bf16 is False
        assert hi.fp16 is False
        assert hi.avx is False
        assert hi.vram_total_mb == 0
        assert hi.compile_support is False

    def test_custom_creation(self) -> None:
        hi = _make_hardware_intelligence(
            tensor_cores=384, bf16=True, fp16=True, avx=True, avx2=True, avx512=True,
            vram_total_mb=24000, vram_free_mb=20000, pcie_bandwidth_gbps=25.0,
            cpu_cache_l1_kb=32, cpu_cache_l2_kb=1024, cpu_cache_l3_kb=16384,
            pytorch_version="2.0.0", cuda_version="11.8", cudnn_version="8.9.0",
            onnx_runtime=True, onnxruntime_version="1.15.0",
            tensorrt=True, tensorrt_version="8.6.0",
            compile_support=True, mps_available=False,
        )
        assert hi.tensor_cores == 384
        assert hi.bf16 is True
        assert hi.vram_total_mb == 24000

    def test_to_dict(self) -> None:
        hi = _make_hardware_intelligence(tensor_cores=64, bf16=True)
        d = hi.to_dict()
        assert d["tensor_cores"] == 64
        assert d["bf16"] is True
        assert "cpu" in d
        assert "gpus" in d
        assert "memory" in d
        assert "has_cuda" in d

    def test_to_dict_all_fields(self) -> None:
        hi = _make_hardware_intelligence(
            tensor_cores=128, bf16=True, fp16=True, avx=True, avx2=True, avx512=False,
            vram_total_mb=8000, pytorch_version="2.1.0",
        )
        d = hi.to_dict()
        for key in ["tensor_cores", "bf16", "fp16", "avx", "avx2", "avx512",
                     "vram_total_mb", "vram_free_mb", "pcie_bandwidth_gbps",
                     "cpu_cache_l1_kb", "cpu_cache_l2_kb", "cpu_cache_l3_kb",
                     "pytorch_version", "cuda_version", "cudnn_version",
                     "onnx_runtime", "tensorrt", "compile_support", "mps_available"]:
            assert key in d

    def test_to_dict_inherits_base(self) -> None:
        hi = _make_hardware_intelligence()
        d = hi.to_dict()
        assert d["cpu"]["brand"] == "Test CPU"


class TestDetectTensorCores:
    def test_cpu_returns_zero(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            assert _detect_tensor_cores() == 0

    def test_exception_returns_zero(self) -> None:
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", side_effect=Exception("error")):
            assert _detect_tensor_cores() == 0

    def test_with_tensor_cores_attr(self) -> None:
        mock_props = MagicMock()
        mock_props.tensor_cores = 384
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_tensor_cores() == 384

    def test_ampere_estimate(self) -> None:
        mock_props = MagicMock(spec=[])
        mock_props.major = 8
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_tensor_cores() == 384

    def test_volta_estimate(self) -> None:
        mock_props = MagicMock(spec=[])
        mock_props.major = 7
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_tensor_cores() == 64

    def test_old_gpu_returns_zero(self) -> None:
        mock_props = MagicMock(spec=[])
        mock_props.major = 6
        mock_props.minor = 1
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_tensor_cores() == 0


class TestDetectBf16:
    def test_cpu_no_cuda(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            result = _detect_bf16()
            assert isinstance(result, bool)

    def test_gpu_ampere(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 8
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_bf16() is True

    def test_gpu_volta(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 7
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_bf16() is False

    def test_exception(self) -> None:
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", side_effect=Exception("error")):
            assert _detect_bf16() is False


class TestDetectFp16:
    def test_cpu(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            assert _detect_fp16() is False

    def test_gpu_fp16_capable(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 7
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_fp16() is True

    def test_gpu_old(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 5
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_fp16() is False

    def test_gpu_exception(self) -> None:
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", side_effect=Exception("error")):
            assert _detect_fp16() is True


class TestDetectAvxFlags:
    def test_cpuinfo_success(self) -> None:
        mock_info = {"flags": ["avx", "avx2", "avx512f"]}
        mock_cpuinfo = MagicMock()
        mock_cpuinfo.get_cpu_info.return_value = mock_info
        with patch.dict("sys.modules", {"cpuinfo": mock_cpuinfo}):
            avx, avx2, avx512 = _detect_avx_flags()
            assert avx is True
            assert avx2 is True
            assert avx512 is True

    def test_cpuinfo_missing(self) -> None:
        with patch.dict("sys.modules", {"cpuinfo": None}):
            avx, avx2, avx512 = _detect_avx_flags()
            assert avx is False
            assert avx2 is False
            assert avx512 is False

    def test_cpuinfo_exception(self) -> None:
        mock_cpuinfo = MagicMock()
        mock_cpuinfo.get_cpu_info.side_effect = Exception("error")
        with patch.dict("sys.modules", {"cpuinfo": mock_cpuinfo}):
            avx, avx2, avx512 = _detect_avx_flags()
            assert avx is False


class TestDetectPcieBandwidth:
    def test_cpu(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            assert _detect_pcie_bandwidth() is None

    def test_gpu_blackwell(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 9
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_pcie_bandwidth() == 64.0

    def test_gpu_ada(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 8
        mock_props.minor = 9
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_pcie_bandwidth() == 32.0

    def test_gpu_ampere(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 8
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_pcie_bandwidth() == 25.0

    def test_gpu_volta(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 7
        mock_props.minor = 0
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_pcie_bandwidth() == 16.0

    def test_gpu_old(self) -> None:
        mock_props = MagicMock()
        mock_props.major = 6
        mock_props.minor = 1
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=mock_props):
            assert _detect_pcie_bandwidth() == 8.0

    def test_gpu_exception(self) -> None:
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", side_effect=Exception("error")):
            assert _detect_pcie_bandwidth() is None


class TestDetectCpuCache:
    def test_cpuinfo_success(self) -> None:
        mock_info = {
            "l1_cache_size": 32768,
            "l2_cache_size": 1048576,
            "l3_cache_size": 16777216,
        }
        mock_cpuinfo = MagicMock()
        mock_cpuinfo.get_cpu_info.return_value = mock_info
        with patch.dict("sys.modules", {"cpuinfo": mock_cpuinfo}):
            l1, l2, l3 = _detect_cpu_cache()
            assert l1 == 32
            assert l2 == 1024
            assert l3 == 16384

    def test_cpuinfo_small_values(self) -> None:
        mock_info = {
            "l1_cache_size": 32,
            "l2_cache_size": 256,
            "l3_cache_size": 512,
        }
        mock_cpuinfo = MagicMock()
        mock_cpuinfo.get_cpu_info.return_value = mock_info
        with patch.dict("sys.modules", {"cpuinfo": mock_cpuinfo}):
            l1, l2, l3 = _detect_cpu_cache()
            # Values < 1024 should be kept as-is
            assert l1 == 32
            assert l2 == 256
            assert l3 == 512

    def test_cpuinfo_missing(self) -> None:
        with patch.dict("sys.modules", {"cpuinfo": None}):
            l1, l2, l3 = _detect_cpu_cache()
            assert l1 is None
            assert l2 is None
            assert l3 is None

    def test_cpuinfo_exception(self) -> None:
        mock_cpuinfo = MagicMock()
        mock_cpuinfo.get_cpu_info.side_effect = Exception("error")
        with patch.dict("sys.modules", {"cpuinfo": mock_cpuinfo}):
            l1, l2, l3 = _detect_cpu_cache()
            assert l1 is None


class TestDetectPytorchVersion:
    def test_returns_version(self) -> None:
        version = _detect_pytorch_version()
        assert version == torch.__version__


class TestDetectCudnnVersion:
    def test_not_available(self) -> None:
        with patch.object(torch.backends, "cudnn", MagicMock(is_available=MagicMock(return_value=False))):
            assert _detect_cudnn_version() is None

    def test_available(self) -> None:
        mock_cudnn = MagicMock()
        mock_cudnn.is_available.return_value = True
        mock_cudnn.version.return_value = 8907
        with patch.object(torch.backends, "cudnn", mock_cudnn):
            version = _detect_cudnn_version()
            # 8907 // 10000 = 0, (8907 % 10000) // 100 = 89, 8907 % 100 = 7
            assert version == "0.89.7"

    def test_exception(self) -> None:
        mock_cudnn = MagicMock()
        mock_cudnn.is_available.side_effect = Exception("error")
        with patch.object(torch.backends, "cudnn", mock_cudnn):
            assert _detect_cudnn_version() is None


class TestDetectOnnxRuntime:
    def test_not_installed(self) -> None:
        with patch.dict("sys.modules", {"onnxruntime": None}):
            available, version = _detect_onnx_runtime()
            assert available is False

    def test_installed(self) -> None:
        mock_ort = MagicMock()
        mock_ort.__version__ = "1.15.0"
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            available, version = _detect_onnx_runtime()
            assert available is True
            assert version == "1.15.0"


class TestDetectTensorrt:
    def test_not_installed(self) -> None:
        with patch.dict("sys.modules", {"tensorrt": None}):
            available, version = _detect_tensorrt()
            assert available is False

    def test_installed(self) -> None:
        mock_trt = MagicMock()
        mock_trt.__version__ = "8.6.0"
        with patch.dict("sys.modules", {"tensorrt": mock_trt}):
            available, version = _detect_tensorrt()
            assert available is True
            assert version == "8.6.0"


class TestDetectCompileSupport:
    def test_available(self) -> None:
        assert _detect_compile_support() is True

    def test_not_available(self) -> None:
        with patch.object(torch, "compile", None, create=True):
            result = _detect_compile_support()
            assert isinstance(result, bool)


class TestDetectIntelligence:
    def test_returns_hardware_intelligence(self) -> None:
        hi = detect_intelligence()
        assert isinstance(hi, HardwareIntelligence)

    def test_has_basic_fields(self) -> None:
        hi = detect_intelligence()
        assert isinstance(hi.pytorch_version, str)
        assert hi.compile_support is True or hi.compile_support is False

    def test_to_dict_roundtrip(self) -> None:
        hi = detect_intelligence()
        d = hi.to_dict()
        assert isinstance(d, dict)
        assert "tensor_cores" in d
        assert "bf16" in d

    def test_hardware_fields_populated(self) -> None:
        hi = detect_intelligence()
        assert hi.cpu is not None
        assert hi.memory is not None
        assert hi.software is not None
