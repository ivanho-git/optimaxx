"""Bottleneck detection and root cause analysis for Optimaxx.

Identifies whether performance is limited by GPU, CPU, RAM, VRAM, disk,
data loading, kernel launch overhead, Python overhead, or synchronization.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.hardware.models import HardwareProfile
from optimax.profiler.models import ProfileResult
from optimax.logging import get_logger

logger = get_logger(__name__)


class BottleneckType(str):
    """Type of bottleneck detected."""

    GPU_COMPUTE = "gpu_compute"
    GPU_MEMORY = "gpu_memory"
    CPU_COMPUTE = "cpu_compute"
    CPU_MEMORY = "cpu_memory"
    DISK_IO = "disk_io"
    DATA_LOADING = "data_loading"
    KERNEL_LAUNCH = "kernel_launch"
    PYTHON_OVERHEAD = "python_overhead"
    SYNCHRONIZATION = "synchronization"
    UNKNOWN = "unknown"


@dataclass
class Bottleneck:
    """A detected bottleneck with root cause analysis."""

    bottleneck_type: str
    severity: str  # "critical", "high", "medium", "low"
    description: str
    root_cause: str
    recommendation: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bottleneck_type": self.bottleneck_type,
            "severity": self.severity,
            "description": self.description,
            "root_cause": self.root_cause,
            "recommendation": self.recommendation,
            "metrics": self.metrics,
        }


class BottleneckDetector:
    """Detects performance bottlenecks from profiling and hardware data."""

    def __init__(
        self,
        profile: ProfileResult,
        hardware: HardwareProfile,
    ) -> None:
        self.profile = profile
        self.hardware = hardware

    def detect(self) -> list[Bottleneck]:
        """Run all bottleneck detection heuristics and return findings."""
        bottlenecks: list[Bottleneck] = []

        # GPU memory bottleneck
        gpu_mem = self._detect_gpu_memory()
        if gpu_mem:
            bottlenecks.append(gpu_mem)

        # CPU memory bottleneck
        cpu_mem = self._detect_cpu_memory()
        if cpu_mem:
            bottlenecks.append(cpu_mem)

        # Data loading bottleneck
        data_loading = self._detect_data_loading()
        if data_loading:
            bottlenecks.append(data_loading)

        # Python overhead
        python_overhead = self._detect_python_overhead()
        if python_overhead:
            bottlenecks.append(python_overhead)

        # Synchronization bottleneck
        sync = self._detect_synchronization()
        if sync:
            bottlenecks.append(sync)

        # Kernel launch overhead
        kernel_launch = self._detect_kernel_launch()
        if kernel_launch:
            bottlenecks.append(kernel_launch)

        # Disk I/O bottleneck
        disk_io = self._detect_disk_io()
        if disk_io:
            bottlenecks.append(disk_io)

        # GPU compute bottleneck (if no other major bottleneck found)
        gpu_compute = self._detect_gpu_compute()
        if gpu_compute and not any(b.severity in ("critical", "high") for b in bottlenecks):
            bottlenecks.append(gpu_compute)

        # CPU compute bottleneck (if no GPU and no other major bottleneck)
        cpu_compute = self._detect_cpu_compute()
        if cpu_compute and not any(b.severity in ("critical", "high") for b in bottlenecks):
            bottlenecks.append(cpu_compute)

        return bottlenecks

    def _detect_gpu_memory(self) -> Optional[Bottleneck]:
        """Detect GPU memory pressure."""
        if not self.hardware.has_cuda:
            return None

        for gpu in self.hardware.gpus:
            if gpu.vendor == "NVIDIA" and gpu.vram_total_mb and gpu.vram_free_mb is not None:
                used_pct = (gpu.vram_total_mb - gpu.vram_free_mb) / gpu.vram_total_mb * 100
                if used_pct > 95:
                    return Bottleneck(
                        bottleneck_type=BottleneckType.GPU_MEMORY,
                        severity="critical",
                        description=f"GPU VRAM is nearly full ({used_pct:.1f}% used).",
                        root_cause="Model weights and activations exceed available GPU memory, causing memory allocation overhead or OOM errors.",
                        recommendation="Enable gradient checkpointing, reduce batch size, use mixed precision, or apply model pruning/quantization.",
                        metrics={"vram_used_pct": used_pct, "vram_total_mb": gpu.vram_total_mb, "vram_free_mb": gpu.vram_free_mb},
                    )
                elif used_pct > 85:
                    return Bottleneck(
                        bottleneck_type=BottleneckType.GPU_MEMORY,
                        severity="high",
                        description=f"GPU VRAM is under high pressure ({used_pct:.1f}% used).",
                        root_cause="Large activations or insufficient memory headroom for intermediate tensors.",
                        recommendation="Reduce batch size, enable mixed precision, or use gradient checkpointing.",
                        metrics={"vram_used_pct": used_pct, "vram_total_mb": gpu.vram_total_mb, "vram_free_mb": gpu.vram_free_mb},
                    )
        return None

    def _detect_cpu_memory(self) -> Optional[Bottleneck]:
        """Detect CPU memory pressure."""
        mem = self.hardware.memory
        if mem.percent_used > 95:
            return Bottleneck(
                bottleneck_type=BottleneckType.CPU_MEMORY,
                severity="critical",
                description=f"System RAM is nearly exhausted ({mem.percent_used:.1f}% used).",
                root_cause="Host memory is insufficient for model loading, data preprocessing, or CPU offloading. Swapping to disk may occur.",
                recommendation="Reduce model size, use quantization, increase system RAM, or enable memory-mapped data loading.",
                metrics={"ram_used_pct": mem.percent_used, "ram_total_mb": mem.total_mb, "ram_available_mb": mem.available_mb},
            )
        elif mem.percent_used > 85:
            return Bottleneck(
                bottleneck_type=BottleneckType.CPU_MEMORY,
                severity="high",
                description=f"System RAM is under high pressure ({mem.percent_used:.1f}% used).",
                root_cause="Large datasets, model parameters, or intermediate tensors are consuming significant host memory.",
                recommendation="Reduce batch size, use smaller data types, or enable streaming data loading.",
                metrics={"ram_used_pct": mem.percent_used, "ram_total_mb": mem.total_mb, "ram_available_mb": mem.available_mb},
            )
        return None

    def _detect_data_loading(self) -> Optional[Bottleneck]:
        """Detect data loading bottlenecks."""
        # Heuristic: if latency std is very high, data loading might be inconsistent
        std = self.profile.forward_latency.std_ms
        mean = self.profile.forward_latency.mean_ms
        if mean > 0 and std / mean > 0.5:
            return Bottleneck(
                bottleneck_type=BottleneckType.DATA_LOADING,
                severity="medium",
                description=f"High latency variance (std/mean = {std/mean:.2f}) suggests inconsistent input preparation.",
                root_cause="Data loading, preprocessing, or augmentation may be CPU-bound or I/O-bound, causing pipeline stalls.",
                recommendation="Use DataLoader with multiple workers, pin_memory=True, prefetch_factor>2, or move preprocessing to GPU.",
                metrics={"latency_std_ms": std, "latency_mean_ms": mean, "variance_ratio": std / mean},
            )
        return None

    def _detect_python_overhead(self) -> Optional[Bottleneck]:
        """Detect Python GIL overhead."""
        mean = self.profile.forward_latency.mean_ms
        if mean < 5.0 and self.hardware.has_cuda:
            # Very fast models on GPU are often Python-overhead bound
            return Bottleneck(
                bottleneck_type=BottleneckType.PYTHON_OVERHEAD,
                severity="medium",
                description=f"Very fast forward pass ({mean:.2f} ms) on GPU suggests Python overhead dominates.",
                root_cause="PyTorch's Python frontend and dispatcher overhead (5-20 us per op) become significant for small models or short sequences.",
                recommendation="Use torch.compile() to reduce Python overhead, or CUDA Graphs for inference. Consider batching more samples.",
                metrics={"forward_latency_ms": mean},
            )
        return None

    def _detect_synchronization(self) -> Optional[Bottleneck]:
        """Detect GPU-CPU synchronization issues."""
        # If p99 is much higher than p95, there may be synchronization stalls
        p95 = self.profile.forward_latency.p95_ms
        p99 = self.profile.forward_latency.p99_ms
        if p95 > 0 and p99 / p95 > 1.5:
            return Bottleneck(
                bottleneck_type=BottleneckType.SYNCHRONIZATION,
                severity="medium",
                description=f"P99 latency ({p99:.2f} ms) is significantly higher than P95 ({p95:.2f} ms), suggesting intermittent stalls.",
                root_cause="Periodic GPU-CPU synchronization (e.g., torch.cuda.synchronize(), implicit device-to-host copies, or logging) causes tail latency spikes.",
                recommendation="Remove unnecessary .item() or .cpu() calls from the hot path. Use non-blocking transfers. Profile with Nsight Systems to find sync points.",
                metrics={"p95_ms": p95, "p99_ms": p99, "tail_ratio": p99 / p95},
            )
        return None

    def _detect_kernel_launch(self) -> Optional[Bottleneck]:
        """Detect kernel launch overhead."""
        mean = self.profile.forward_latency.mean_ms
        if mean < 10.0 and self.profile.forward_latency.std_ms < 0.5 * mean and self.hardware.has_cuda:
            return Bottleneck(
                bottleneck_type=BottleneckType.KERNEL_LAUNCH,
                severity="low",
                description=f"Low latency ({mean:.2f} ms) with low variance suggests kernel launch overhead may be significant.",
                root_cause="Many small GPU kernels with short execution time are dominated by CPU launch latency (~5-20 us each).",
                recommendation="Use torch.compile() or CUDA Graphs to batch kernel launches. Fuse operations where possible.",
                metrics={"forward_latency_ms": mean, "std_ms": self.profile.forward_latency.std_ms},
            )
        return None

    def _detect_disk_io(self) -> Optional[Bottleneck]:
        """Detect disk I/O bottlenecks."""
        # Heuristic: if latency is very high but throughput is low, disk may be involved
        if self.profile.throughput is not None and self.profile.throughput < 1.0:
            return Bottleneck(
                bottleneck_type=BottleneckType.DISK_IO,
                severity="medium",
                description=f"Very low throughput ({self.profile.throughput:.2f} samples/sec) suggests I/O bottleneck.",
                root_cause="Model loading, data reading from disk, or network storage latency is blocking the pipeline.",
                recommendation="Use SSD storage, memory-map datasets, increase DataLoader prefetch_factor, or cache data in RAM.",
                metrics={"throughput": self.profile.throughput},
            )
        return None

    def _detect_gpu_compute(self) -> Optional[Bottleneck]:
        """Detect GPU compute bound."""
        if not self.hardware.has_cuda:
            return None
        mean = self.profile.forward_latency.mean_ms
        if mean > 50.0:
            return Bottleneck(
                bottleneck_type=BottleneckType.GPU_COMPUTE,
                severity="medium",
                description=f"High forward latency ({mean:.2f} ms) on GPU suggests compute-bound workload.",
                root_cause="The model requires significant FLOPs per forward pass. GPU utilization is likely high but the model is too large for real-time requirements.",
                recommendation="Use torch.compile(), mixed precision, or model distillation. Consider using a smaller architecture or pruning.",
                metrics={"forward_latency_ms": mean},
            )
        return None

    def _detect_cpu_compute(self) -> Optional[Bottleneck]:
        """Detect CPU compute bound."""
        if self.hardware.has_cuda or self.hardware.has_metal or self.hardware.has_tpu:
            return None
        mean = self.profile.forward_latency.mean_ms
        if mean > 100.0:
            return Bottleneck(
                bottleneck_type=BottleneckType.CPU_COMPUTE,
                severity="medium",
                description=f"High forward latency ({mean:.2f} ms) on CPU suggests compute-bound workload.",
                root_cause="CPU inference is limited by available cores and SIMD width. Large matrix multiplications are not efficiently parallelized.",
                recommendation="Quantize to INT8 for CPU inference, reduce model size, use OpenVINO/ONNX Runtime, or move to GPU.",
                metrics={"forward_latency_ms": mean, "cpu_cores": self.hardware.cpu.cores},
            )
        return None


def detect_bottlenecks(
    profile: ProfileResult,
    hardware: HardwareProfile,
) -> list[Bottleneck]:
    """Convenience function to detect bottlenecks.

    Args:
        profile: Profile result from benchmarking.
        hardware: Hardware profile.

    Returns:
        List of detected bottlenecks sorted by severity.
    """
    detector = BottleneckDetector(profile=profile, hardware=hardware)
    bottlenecks = detector.detect()
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    bottlenecks.sort(key=lambda b: severity_order.get(b.severity, 4))
    return bottlenecks
