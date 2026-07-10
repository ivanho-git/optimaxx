"""Hardware detection for Optimax."""

import os
import platform
import sys
from typing import Any, Optional

import psutil
import torch
from packaging import version

from optimax.hardware.models import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    MemoryInfo,
    SoftwareInfo,
)
from optimax.logging import get_logger

logger = get_logger(__name__)


class HardwareDetector:
    """Detects hardware and software environment details."""

    @staticmethod
    def _get_cpu_info() -> CPUInfo:
        """Gather CPU information."""
        brand = platform.processor()
        if not brand:
            brand = "Unknown"
        cores = psutil.cpu_count(logical=False) or 1
        threads = psutil.cpu_count(logical=True) or 1
        freq = psutil.cpu_freq()
        frequency_mhz = freq.max if freq else 0.0
        architecture = platform.machine()
        # Best-effort flags detection
        flags: list[str] = []
        try:
            import cpuinfo

            info = cpuinfo.get_cpu_info()
            if info and "flags" in info:
                flags = info["flags"]
            if not brand or brand == "Unknown":
                brand = info.get("brand_raw", brand)
        except Exception:
            pass
        return CPUInfo(
            brand=brand,
            cores=cores,
            threads=threads,
            frequency_mhz=frequency_mhz,
            architecture=architecture,
            flags=flags,
        )

    @staticmethod
    def _get_gpu_info() -> list[GPUInfo]:
        """Gather GPU information."""
        gpus: list[GPUInfo] = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                total_memory = torch.cuda.get_device_properties(i).total_memory
                total_mb = total_memory // (1024 * 1024)
                try:
                    free_bytes = torch.cuda.mem_get_info(i)[0]
                    free_mb = free_bytes // (1024 * 1024)
                except Exception:
                    free_mb = None
                props = torch.cuda.get_device_properties(i)
                cc = f"{props.major}.{props.minor}"
                driver = torch.cuda.get_device_properties(i).multi_processor_count
                # Best-effort driver version via nvml if available
                driver_version: Optional[str] = None
                try:
                    from pynvml import nvmlDeviceGetDriverVersion, nvmlDeviceGetHandleByIndex, nvmlInit

                    nvmlInit()
                    handle = nvmlDeviceGetHandleByIndex(i)
                    driver_version = nvmlDeviceGetDriverVersion(handle)
                except Exception:
                    pass
                gpus.append(
                    GPUInfo(
                        index=i,
                        name=name,
                        vendor="NVIDIA",
                        vram_total_mb=total_mb,
                        vram_free_mb=free_mb,
                        compute_capability=cc,
                        driver_version=driver_version,
                    )
                )
        elif torch.backends.mps.is_available():
            # Apple Metal
            gpus.append(
                GPUInfo(
                    index=0,
                    name="Apple Metal",
                    vendor="Apple",
                    vram_total_mb=0,  # Not directly available via PyTorch API
                )
            )
        # TPU detection via torch_xla if available
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm

            tpu_devices = xm.get_xla_supported_devices("TPU")
            if tpu_devices:
                for i, dev in enumerate(tpu_devices):
                    gpus.append(
                        GPUInfo(
                            index=i,
                            name=f"TPU {dev}",
                            vendor="Google",
                            vram_total_mb=0,
                        )
                    )
        except Exception:
            pass
        return gpus

    @staticmethod
    def _get_memory_info() -> MemoryInfo:
        """Gather system memory information."""
        vm = psutil.virtual_memory()
        total_mb = vm.total // (1024 * 1024)
        available_mb = vm.available // (1024 * 1024)
        used_mb = vm.used // (1024 * 1024)
        percent_used = vm.percent
        return MemoryInfo(
            total_mb=total_mb,
            available_mb=available_mb,
            used_mb=used_mb,
            percent_used=percent_used,
        )

    @staticmethod
    def _get_software_info() -> SoftwareInfo:
        """Gather software environment information."""
        os_name = platform.system()
        os_version = platform.release()
        python_version = platform.python_version()
        pytorch_version = torch.__version__
        cuda_version: Optional[str] = None
        rocm_version: Optional[str] = None
        if torch.cuda.is_available():
            # Parse CUDA version from torch.version.cuda
            cuda_v = torch.version.cuda
            if cuda_v:
                cuda_version = cuda_v
            # ROCm
            if hasattr(torch.version, "hip") and torch.version.hip:
                rocm_version = torch.version.hip
        return SoftwareInfo(
            os=os_name,
            os_version=os_version,
            python_version=python_version,
            pytorch_version=pytorch_version,
            cuda_version=cuda_version,
            rocm_version=rocm_version,
        )

    @classmethod
    def detect(cls) -> HardwareProfile:
        """Detect and return the full hardware profile.

        Returns:
            A HardwareProfile instance with all detected information.
        """
        cpu = cls._get_cpu_info()
        gpus = cls._get_gpu_info()
        memory = cls._get_memory_info()
        software = cls._get_software_info()
        has_cuda = torch.cuda.is_available()
        has_rocm = (
            hasattr(torch.version, "hip")
            and torch.version.hip is not None
        )
        has_metal = torch.backends.mps.is_available()
        has_tpu = any(g.vendor == "Google" for g in gpus)
        return HardwareProfile(
            cpu=cpu,
            gpus=gpus,
            memory=memory,
            software=software,
            has_cuda=has_cuda,
            has_rocm=has_rocm,
            has_metal=has_metal,
            has_tpu=has_tpu,
        )


def detect_hardware() -> HardwareProfile:
    """Convenience function to detect hardware.

    Returns:
        A HardwareProfile instance.
    """
    return HardwareDetector.detect()
