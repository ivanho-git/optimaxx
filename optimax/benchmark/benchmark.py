"""Benchmarking for Optimax."""

from typing import Any, Callable, Optional

import torch

from optimax.benchmark.models import BenchmarkResult, ComparisonResult
from optimax.config import Config
from optimax.profiler import ModelProfiler, ProfileResult
from optimax.logging import get_logger

logger = get_logger(__name__)


class BenchmarkRunner:
    """Runs benchmarks and compares model performance."""

    def __init__(
        self,
        config: Optional[Config] = None,
    ) -> None:
        """Initialize the benchmark runner.

        Args:
            config: Optional configuration.
        """
        self.config = config or Config()

    def run(
        self,
        model: torch.nn.Module,
        input_fn: Callable[[], torch.Tensor],
        device: Optional[torch.device] = None,
        backward: bool = False,
        name: str = "benchmark",
        metadata: Optional[dict[str, Any]] = None,
        warmup_runs: Optional[int] = None,
        benchmark_runs: Optional[int] = None,
    ) -> BenchmarkResult:
        """Run a benchmark on a model.

        Args:
            model: PyTorch model to benchmark.
            input_fn: Callable returning input tensors.
            device: Device to use.
            backward: Whether to include backward pass.
            name: Benchmark name.
            metadata: Optional metadata dictionary.

        Returns:
            A BenchmarkResult instance.
        """
        profiler = ModelProfiler(
            model=model,
            device=device,
            warmup_runs=warmup_runs if warmup_runs is not None else self.config.warmup_runs,
            benchmark_runs=benchmark_runs if benchmark_runs is not None else self.config.benchmark_runs,
        )
        profile = profiler.profile(input_fn=input_fn, backward=backward)
        return BenchmarkResult(
            name=name,
            profile=profile,
            metadata=metadata or {},
        )

    def compare(
        self,
        baseline: BenchmarkResult,
        optimized: BenchmarkResult,
        significance_threshold: float = 0.05,
    ) -> ComparisonResult:
        """Compare two benchmark results.

        Args:
            baseline: Baseline benchmark result.
            optimized: Optimized benchmark result.
            significance_threshold: Threshold for statistical significance.

        Returns:
            A ComparisonResult instance.
        """
        # Speedup: baseline / optimized mean latency
        baseline_mean = baseline.profile.forward_latency.mean_ms
        optimized_mean = optimized.profile.forward_latency.mean_ms
        speedup = baseline_mean / optimized_mean if optimized_mean > 0 else 1.0

        # Memory reduction
        memory_reduction: Optional[float] = None
        if baseline.profile.memory.peak_gpu_mb is not None and optimized.profile.memory.peak_gpu_mb is not None:
            base_mem = baseline.profile.memory.peak_gpu_mb
            opt_mem = optimized.profile.memory.peak_gpu_mb
            if base_mem > 0:
                memory_reduction = (base_mem - opt_mem) / base_mem

        # Throughput improvement
        throughput_improvement: Optional[float] = None
        if baseline.profile.throughput is not None and optimized.profile.throughput is not None:
            base_tp = baseline.profile.throughput
            opt_tp = optimized.profile.throughput
            if base_tp > 0:
                throughput_improvement = (opt_tp - base_tp) / base_tp

        # Simple significance check: speedup > 1 + threshold
        is_significant = speedup > (1.0 + significance_threshold)

        return ComparisonResult(
            baseline=baseline,
            optimized=optimized,
            speedup=speedup,
            memory_reduction=memory_reduction,
            throughput_improvement=throughput_improvement,
            is_significant=is_significant,
        )


def benchmark(
    model: torch.nn.Module,
    input_fn: Callable[[], torch.Tensor],
    device: Optional[torch.device] = None,
    backward: bool = False,
    name: str = "benchmark",
    config: Optional[Config] = None,
    metadata: Optional[dict[str, Any]] = None,
    warmup_runs: Optional[int] = None,
    benchmark_runs: Optional[int] = None,
) -> BenchmarkResult:
    """Convenience function to benchmark a model.

    Args:
        model: PyTorch model to benchmark.
        input_fn: Callable returning input tensors.
        device: Device to use.
        backward: Whether to include backward pass.
        name: Benchmark name.
        config: Optional configuration.
        metadata: Optional metadata.

    Returns:
        A BenchmarkResult instance.
    """
    runner = BenchmarkRunner(config=config)
    return runner.run(
        model=model,
        input_fn=input_fn,
        device=device,
        backward=backward,
        name=name,
        metadata=metadata,
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
    )
