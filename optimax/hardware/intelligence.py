"""Enhanced Hardware Intelligence Engine for Optimaxx.

Detects advanced hardware capabilities including Tensor Cores, BF16 support,
PCIe bandwidth, CPU cache, and more. Extends HardwareProfile with deep
intelligence attributes for optimization decisions.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.hardware.detector import HardwareDetector
from optimax.hardware.models import HardwareProfile
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HardwareIntelligence(HardwareProfile):
    """Extended hardware profile with deep intelligence attributes.

    Attributes:
        tensor_cores: Number of Tensor Cores available.
        bf16: Whether BF16 (bfloat16) is supported.
        fp16: Whether FP16 (float16) is supported.
        avx: Whether AVX instructions are available.
        avx2: Whether AVX2 instructions are available.
        avx512: Whether AVX-512 instructions are available.
        vram_total_mb: Total VRAM in MB (from first GPU).
        vram_free_mb: Free VRAM in MB (from first GPU).
        pcie_bandwidth_gbps: Estimated PCIe bandwidth in GB/s.
        cpu_cache_l1_kb: L1 cache size in KB.
        cpu_cache_l2_kb: L2 cache size in KB.
        cpu_cache_l3_kb: L3 cache size in KB.
        pytorch_version: PyTorch version string.
        cuda_version: CUDA version string.
        cudnn_version: cuDNN version string.
        onnx_runtime: Whether ONNX Runtime is available.
        onnxruntime_version: ONNX Runtime version string.
        tensorrt: Whether TensorRT is available.
        tensorrt_version: TensorRT version string.
        compile_support: Whether torch.compile is supported.
        mps_available: Whether Apple MPS is available.
        rocm_version: ROCm/HIP version string.
    """

    tensor_cores: int = 0
    bf16: bool = False
    fp16: bool = False
    avx: bool = False
    avx2: bool = False
    avx512: bool = False
    vram_total_mb: int = 0
    vram_free_mb: Optional[int] = None
    pcie_bandwidth_gbps: Optional[float] = None
    cpu_cache_l1_kb: Optional[int] = None
    cpu_cache_l2_kb: Optional[int] = None
    cpu_cache_l3_kb: Optional[int] = None
    pytorch_version: str = ""
    cuda_version: Optional[str] = None
    cudnn_version: Optional[str] = None
    onnx_runtime: bool = False
    onnxruntime_version: Optional[str] = None
    tensorrt: bool = False
    tensorrt_version: Optional[str] = None
    compile_support: bool = False
    mps_available: bool = False
    rocm_version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        base = super().to_dict()
        base.update({
            "tensor_cores": self.tensor_cores,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "avx": self.avx,
            "avx2": self.avx2,
            "avx512": self.avx512,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "pcie_bandwidth_gbps": self.pcie_bandwidth_gbps,
            "cpu_cache_l1_kb": self.cpu_cache_l1_kb,
            "cpu_cache_l2_kb": self.cpu_cache_l2_kb,
            "cpu_cache_l3_kb": self.cpu_cache_l3_kb,
            "pytorch_version": self.pytorch_version,
            "cuda_version": self.cuda_version,
            "cudnn_version": self.cudnn_version,
            "onnx_runtime": self.onnx_runtime,
            "onnxruntime_version": self.onnxruntime_version,
            "tensorrt": self.tensorrt,
            "tensorrt_version": self.tensorrt_version,
            "compile_support": self.compile_support,
            "mps_available": self.mps_available,
            "rocm_version": self.rocm_version,
        })
        return base


def _detect_tensor_cores() -> int:
    """Detect the number of Tensor Cores on the GPU.

    Returns:
        Number of Tensor Cores, or 0 if not available.
    """
    if not torch.cuda.is_available():
        return 0
    try:
        props = torch.cuda.get_device_properties(0)
        # Ampere+ GPUs expose tensor_cores attribute
        if hasattr(props, "tensor_cores"):
            return props.tensor_cores
        # Estimate from compute capability
        cc = (props.major, props.minor)
        if cc >= (8, 0):  # Ampere
            return 384
        elif cc >= (7, 0):  # Volta/Turing
            return 64
        elif cc >= (7, 5):  # Turing
            return 64
    except Exception as e:
        logger.debug("Tensor Core detection failed: %s", e)
    return 0


def _detect_bf16() -> bool:
    """Detect if BF16 is supported on this hardware.

    Returns:
        True if BF16 is supported.
    """
    if not torch.cuda.is_available():
        # CPU BF16: check for AVX-512 BF16 (Sapphire Rapids+)
        try:
            import cpuinfo
            info = cpuinfo.get_cpu_info()
            flags = info.get("flags", [])
            return "avx512_bf16" in flags
        except Exception:
            return False
    try:
        props = torch.cuda.get_device_properties(0)
        # Ampere (sm_80+) and above support BF16
        return props.major >= 8
    except Exception:
        return False


def _detect_fp16() -> bool:
    """Detect if FP16 is supported.

    Returns:
        True if FP16 is supported.
    """
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            # FP16 supported on GPUs with compute capability >= 5.3
            return props.major > 5 or (props.major == 5 and props.minor >= 3)
        except Exception:
            return True  # Assume yes for CUDA
    return False


def _detect_avx_flags() -> tuple[bool, bool, bool]:
    """Detect AVX, AVX2, and AVX-512 support.

    Returns:
        Tuple of (avx, avx2, avx512) booleans.
    """
    avx = False
    avx2 = False
    avx512 = False
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        flags = info.get("flags", [])
        avx = "avx" in flags
        avx2 = "avx2" in flags
        avx512 = any(f in flags for f in ("avx512f", "avx512bw", "avx512vl"))
    except Exception:
        pass
    return avx, avx2, avx512


def _detect_pcie_bandwidth() -> Optional[float]:
    """Estimate PCIe bandwidth in GB/s.

    Returns:
        Bandwidth in GB/s, or None if not detectable.
    """
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(0)
        # Estimate based on compute capability
        cc = (props.major, props.minor)
        if cc >= (9, 0):  # Blackwell
            return 64.0
        elif cc >= (8, 6):  # Ada Lovelace
            return 32.0
        elif cc >= (8, 0):  # Ampere
            return 25.0
        elif cc >= (7, 0):  # Volta/Turing
            return 16.0
        else:
            return 8.0
    except Exception:
        return None


def _detect_cpu_cache() -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Detect CPU cache sizes.

    Returns:
        Tuple of (l1_kb, l2_kb, l3_kb).
    """
    l1: Optional[int] = None
    l2: Optional[int] = None
    l3: Optional[int] = None
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        cache = info.get("l3_cache_size", None)
        if cache is not None:
            # cpuinfo returns bytes, convert to KB
            l3 = int(cache) // 1024 if int(cache) > 1024 else int(cache)
        cache_l2 = info.get("l2_cache_size", None)
        if cache_l2 is not None:
            l2 = int(cache_l2) // 1024 if int(cache_l2) > 1024 else int(cache_l2)
        cache_l1 = info.get("l1_cache_size", None)
        if cache_l1 is not None:
            l1 = int(cache_l1) // 1024 if int(cache_l1) > 1024 else int(cache_l1)
    except Exception:
        pass
    return l1, l2, l3


def _detect_pytorch_version() -> str:
    """Get PyTorch version."""
    return torch.__version__


def _detect_cudnn_version() -> Optional[str]:
    """Detect cuDNN version.

    Returns:
        cuDNN version string, or None if not available.
    """
    try:
        if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
            version_num = torch.backends.cudnn.version()
            if version_num is not None:
                major = version_num // 10000
                minor = (version_num % 10000) // 100
                patch = version_num % 100
                return f"{major}.{minor}.{patch}"
    except Exception as e:
        logger.debug("cuDNN detection failed: %s", e)
    return None


def _detect_onnx_runtime() -> tuple[bool, Optional[str]]:
    """Detect ONNX Runtime availability and version.

    Returns:
        Tuple of (available, version_string).
    """
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        return True, ort.__version__
    except ImportError:
        return False, None
    except Exception:
        return False, None


def _detect_tensorrt() -> tuple[bool, Optional[str]]:
    """Detect TensorRT availability and version.

    Returns:
        Tuple of (available, version_string).
    """
    try:
        import tensorrt as trt  # type: ignore[import-untyped]

        return True, trt.__version__
    except ImportError:
        return False, None
    except Exception:
        return False, None


def _detect_compile_support() -> bool:
    """Detect if torch.compile is supported.

    Returns:
        True if torch.compile is available.
    """
    return hasattr(torch, "compile")


def detect_intelligence() -> HardwareIntelligence:
    """Detect comprehensive hardware intelligence.

    Extends the base hardware profile with advanced capability detection
    including Tensor Cores, precision support, cache sizes, and software
    ecosystem availability.

    Returns:
        HardwareIntelligence instance with all detected attributes.
    """
    # Get base profile
    profile = HardwareDetector.detect()

    # Detect advanced capabilities
    tensor_cores = _detect_tensor_cores()
    bf16 = _detect_bf16()
    fp16 = _detect_fp16()
    avx, avx2, avx512 = _detect_avx_flags()
    pcie_bw = _detect_pcie_bandwidth()
    l1, l2, l3 = _detect_cpu_cache()
    pytorch_ver = _detect_pytorch_version()
    cudnn_ver = _detect_cudnn_version()
    onnx_avail, onnx_ver = _detect_onnx_runtime()
    trt_avail, trt_ver = _detect_tensorrt()
    compile_ok = _detect_compile_support()
    mps_ok = torch.backends.mps.is_available()

    # Get CUDA version from profile
    cuda_ver = profile.software.cuda_version
    rocm_ver = profile.software.rocm_version

    # VRAM from first GPU
    vram_total = 0
    vram_free: Optional[int] = None
    if profile.gpus:
        vram_total = profile.gpus[0].vram_total_mb
        vram_free = profile.gpus[0].vram_free_mb

    intelligence = HardwareIntelligence(
        cpu=profile.cpu,
        gpus=profile.gpus,
        memory=profile.memory,
        software=profile.software,
        has_cuda=profile.has_cuda,
        has_rocm=profile.has_rocm,
        has_metal=profile.has_metal,
        has_tpu=profile.has_tpu,
        tensor_cores=tensor_cores,
        bf16=bf16,
        fp16=fp16,
        avx=avx,
        avx2=avx2,
        avx512=avx512,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        pcie_bandwidth_gbps=pcie_bw,
        cpu_cache_l1_kb=l1,
        cpu_cache_l2_kb=l2,
        cpu_cache_l3_kb=l3,
        pytorch_version=pytorch_ver,
        cuda_version=cuda_ver,
        cudnn_version=cudnn_ver,
        onnx_runtime=onnx_avail,
        onnxruntime_version=onnx_ver,
        tensorrt=trt_avail,
        tensorrt_version=trt_ver,
        compile_support=compile_ok,
        mps_available=mps_ok,
        rocm_version=rocm_ver,
    )

    logger.info(
        "Hardware intelligence detected: Tensor Cores=%d, BF16=%s, FP16=%s, "
        "CUDA=%s, Compile=%s",
        tensor_cores,
        bf16,
        fp16,
        cuda_ver or "N/A",
        compile_ok,
    )

    return intelligence
