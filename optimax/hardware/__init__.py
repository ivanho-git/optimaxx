"""Hardware detection module for Optimax."""

from optimax.hardware.detector import HardwareDetector, detect_hardware
from optimax.hardware.models import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    MemoryInfo,
    SoftwareInfo,
)

__all__ = [
    "CPUInfo",
    "GPUInfo",
    "HardwareProfile",
    "MemoryInfo",
    "SoftwareInfo",
    "HardwareDetector",
    "detect_hardware",
]
