"""Model profiling for Optimax."""

import statistics
import time
from typing import Any, Callable, Optional

import psutil
import torch

from optimax.profiler.models import LatencyStats, MemoryStats, ProfileResult
from optimax.logging import get_logger

logger = get_logger(__name__)


class ModelProfiler:
    """Profiles PyTorch model forward and backward passes."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
        warmup_runs: int = 3,
        benchmark_runs: int = 10,
    ) -> None:
        """Initialize the profiler.

        Args:
            model: PyTorch model to profile.
            device: Device to run on. Defaults to CPU if not specified.
            warmup_runs: Number of warmup iterations before benchmarking.
            benchmark_runs: Number of benchmark iterations.
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs

    def _measure_latency(
        self,
        fn: Callable[[], torch.Tensor],
        backward: bool = False,
    ) -> LatencyStats:
        """Measure latency statistics for a callable.

        Args:
            fn: Callable that returns a tensor.
            backward: Whether to also run backward on the output.

        Returns:
            LatencyStats with timing percentiles.
        """
        model_device = next(self.model.parameters()).device
        samples: list[float] = []
        for _ in range(self.warmup_runs):
            if model_device.type == "cuda":
                torch.cuda.synchronize()
            output = fn()
            if backward and output.requires_grad:
                output.sum().backward()
            if model_device.type == "cuda":
                torch.cuda.synchronize()

        for _ in range(self.benchmark_runs):
            if model_device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = fn()
            if backward and output.requires_grad:
                output.sum().backward()
            if model_device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            samples.append((end - start) * 1000.0)  # ms

        samples_sorted = sorted(samples)
        n = len(samples_sorted)
        def percentile(p: float) -> float:
            idx = int(p / 100.0 * (n - 1))
            return samples_sorted[idx]

        return LatencyStats(
            mean_ms=statistics.mean(samples),
            median_ms=statistics.median(samples),
            std_ms=statistics.stdev(samples) if len(samples) > 1 else 0.0,
            min_ms=min(samples),
            max_ms=max(samples),
            p50_ms=percentile(50.0),
            p90_ms=percentile(90.0),
            p95_ms=percentile(95.0),
            p99_ms=percentile(99.0),
            samples=samples,
        )

    def _capture_memory(self) -> MemoryStats:
        """Capture memory statistics.

        Returns:
            MemoryStats with GPU and CPU memory usage.
        """
        peak_gpu: Optional[float] = None
        allocated_gpu: Optional[float] = None
        reserved_gpu: Optional[float] = None
        model_device = next(self.model.parameters()).device
        if model_device.type == "cuda" and torch.cuda.is_available():
            peak_gpu = torch.cuda.max_memory_allocated(model_device) / (1024 * 1024)
            allocated_gpu = torch.cuda.memory_allocated(model_device) / (1024 * 1024)
            reserved_gpu = torch.cuda.memory_reserved(model_device) / (1024 * 1024)
            torch.cuda.reset_peak_memory_stats(model_device)
        elif model_device.type == "mps" and torch.backends.mps.is_available():
            # Limited MPS memory introspection in current PyTorch versions
            pass
        process = psutil.Process()
        mem_info = process.memory_info()
        peak_cpu = mem_info.rss / (1024 * 1024)
        return MemoryStats(
            peak_gpu_mb=peak_gpu,
            peak_cpu_mb=peak_cpu,
            allocated_gpu_mb=allocated_gpu,
            reserved_gpu_mb=reserved_gpu,
        )

    def profile(
        self,
        input_fn: Callable[[], torch.Tensor],
        backward: bool = False,
    ) -> ProfileResult:
        """Profile the model.

        Args:
            input_fn: Callable that returns a new input tensor on each call.
            backward: Whether to profile backward pass as well.

        Returns:
            A ProfileResult with latency and memory statistics.
        """
        # Forward profiling
        forward_fn = lambda: self.model(input_fn())
        forward_latency = self._measure_latency(forward_fn, backward=False)

        # Backward profiling
        backward_latency: Optional[LatencyStats] = None
        if backward:
            def forward_backward_fn() -> torch.Tensor:
                inp = input_fn()
                inp.requires_grad_(True)
                out = self.model(inp)
                return out

            backward_latency = self._measure_latency(forward_backward_fn, backward=True)

        # Throughput estimate (samples per second)
        mean_forward_s = forward_latency.mean_ms / 1000.0
        throughput = 1.0 / mean_forward_s if mean_forward_s > 0 else None

        memory = self._capture_memory()

        model_device = next(self.model.parameters()).device
        return ProfileResult(
            forward_latency=forward_latency,
            backward_latency=backward_latency,
            throughput=throughput,
            memory=memory,
            device=str(model_device),
        )


def profile(
    model: torch.nn.Module,
    input_fn: Callable[[], torch.Tensor],
    backward: bool = False,
    device: Optional[torch.device] = None,
    warmup_runs: int = 3,
    benchmark_runs: int = 10,
) -> ProfileResult:
    """Convenience function to profile a model.

    Args:
        model: PyTorch model to profile.
        input_fn: Callable returning input tensors.
        backward: Whether to profile backward pass.
        device: Device to use.
        warmup_runs: Number of warmup iterations.
        benchmark_runs: Number of benchmark iterations.

    Returns:
        A ProfileResult instance.
    """
    profiler = ModelProfiler(
        model=model,
        device=device,
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
    )
    return profiler.profile(input_fn=input_fn, backward=backward)
