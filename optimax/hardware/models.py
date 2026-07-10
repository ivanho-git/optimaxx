"""Data models for hardware detection."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CPUInfo:
    """CPU information."""

    brand: str
    cores: int
    threads: int
    frequency_mhz: float
    architecture: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "brand": self.brand,
            "cores": self.cores,
            "threads": self.threads,
            "frequency_mhz": self.frequency_mhz,
            "architecture": self.architecture,
            "flags": self.flags,
        }


@dataclass
class GPUInfo:
    """GPU information."""

    index: int
    name: str
    vendor: str
    vram_total_mb: int
    vram_free_mb: Optional[int] = None
    compute_capability: Optional[str] = None
    driver_version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "index": self.index,
            "name": self.name,
            "vendor": self.vendor,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "compute_capability": self.compute_capability,
            "driver_version": self.driver_version,
        }


@dataclass
class MemoryInfo:
    """System memory information."""

    total_mb: int
    available_mb: int
    used_mb: int
    percent_used: float

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "total_mb": self.total_mb,
            "available_mb": self.available_mb,
            "used_mb": self.used_mb,
            "percent_used": self.percent_used,
        }


@dataclass
class SoftwareInfo:
    """Software environment information."""

    os: str
    os_version: str
    python_version: str
    pytorch_version: str
    cuda_version: Optional[str] = None
    rocm_version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "os": self.os,
            "os_version": self.os_version,
            "python_version": self.python_version,
            "pytorch_version": self.pytorch_version,
            "cuda_version": self.cuda_version,
            "rocm_version": self.rocm_version,
        }


@dataclass
class HardwareProfile:
    """Complete hardware and software profile."""

    cpu: CPUInfo
    gpus: list[GPUInfo]
    memory: MemoryInfo
    software: SoftwareInfo
    has_cuda: bool = False
    has_rocm: bool = False
    has_metal: bool = False
    has_tpu: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "cpu": self.cpu.to_dict(),
            "gpus": [g.to_dict() for g in self.gpus],
            "memory": self.memory.to_dict(),
            "software": self.software.to_dict(),
            "has_cuda": self.has_cuda,
            "has_rocm": self.has_rocm,
            "has_metal": self.has_metal,
            "has_tpu": self.has_tpu,
        }
