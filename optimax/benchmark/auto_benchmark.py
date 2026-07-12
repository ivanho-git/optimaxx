"""Auto Benchmark for Optimaxx.

Automatically benchmarks FP32, AMP, torch.compile, quantized, different batch sizes,
and different thread counts, then generates a ranking table.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from optimax.analyzer import analyze
from optimax.benchmark import benchmark, BenchmarkRunner
from optimax.benchmark.models import BenchmarkResult, ComparisonResult
from optimax.hardware import detect_hardware
from optimax.logging import get_logger
from optimax.optimizer.passes.channels_last import ChannelsLastPass
from optimax.optimizer.passes.mixed_precision import MixedPrecisionPass
from optimax.optimizer.passes.torch_compile import TorchCompilePass
from optimax.optimizer.passes.quantization import QuantizationPass

logger = get_logger(__name__)


@dataclass
class AutoBenchmarkResult:
    """Result of an auto benchmark run."""

    name: str
    benchmark: BenchmarkResult
    speedup_vs_baseline: float
    memory_vs_baseline: Optional[float]
    throughput_vs_baseline: Optional[float]
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "benchmark": self.benchmark.to_dict(),
            "speedup_vs_baseline": self.speedup_vs_baseline,
            "memory_vs_baseline": self.memory_vs_baseline,
            "throughput_vs_baseline": self.throughput_vs_baseline,
            "config": self.config,
        }


class AutoBenchmark:
    """Automatically benchmarks multiple configurations and ranks them."""

    def __init__(
        self,
        model: torch.nn.Module,
        input_fn: Callable[[], torch.Tensor],
        device: Optional[torch.device] = None,
        warmup_runs: int = 3,
        benchmark_runs: int = 10,
    ) -> None:
        self.original_model = model
        self.input_fn = input_fn
        self.device = device or next(model.parameters()).device
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.hardware = detect_hardware()

    def _clone_model(self) -> torch.nn.Module:
        """Deep clone the model."""
        import copy
        return copy.deepcopy(self.original_model).to(self.device).eval()

    def _run_benchmark(
        self,
        model: torch.nn.Module,
        name: str,
        config: dict[str, Any],
    ) -> AutoBenchmarkResult:
        """Run a single benchmark configuration."""
        result = benchmark(
            model=model,
            input_fn=self.input_fn,
            device=self.device,
            warmup_runs=self.warmup_runs,
            benchmark_runs=self.benchmark_runs,
            name=name,
        )
        return AutoBenchmarkResult(
            name=name,
            benchmark=result,
            speedup_vs_baseline=1.0,
            memory_vs_baseline=None,
            throughput_vs_baseline=None,
            config=config,
        )

    def run(self) -> list[AutoBenchmarkResult]:
        """Run all benchmark configurations and return ranked results.

        Benchmarks:
        - FP32 baseline
        - AMP (automatic mixed precision)
        - torch.compile
        - Quantized (INT8 dynamic)
        - Channels-last (if CNN)
        - torch.compile + AMP
        - torch.compile + channels-last
        - Different thread counts (CPU only)
        - Different batch sizes (if provided by user via input_fn)

        Returns:
            List of AutoBenchmarkResult sorted by speedup descending.
        """
        results: list[AutoBenchmarkResult] = []

        # 1. FP32 Baseline
        baseline_model = self._clone_model()
        baseline = self._run_benchmark(baseline_model, "FP32 Baseline", {"precision": "fp32", "compile": False})
        results.append(baseline)
        baseline_latency = baseline.benchmark.profile.forward_latency.mean_ms
        baseline_memory = baseline.benchmark.profile.memory.peak_gpu_mb or baseline.benchmark.profile.memory.peak_cpu_mb
        baseline_throughput = baseline.benchmark.profile.throughput

        # 2. AMP
        if self.hardware.has_cuda or self.hardware.has_metal:
            try:
                amp_model = self._clone_model()
                with torch.autocast(device_type=self.device.type, dtype=torch.float16 if self.device.type != "cpu" else torch.bfloat16):
                    # Note: autocast is a context manager; for a fair benchmark we benchmark the model with AMP applied
                    pass
                # For a true AMP benchmark, we need to wrap the forward pass
                # We'll approximate by using the mixed_precision pass
                mp_pass = MixedPrecisionPass()
                mp_result = mp_pass.apply(amp_model)
                if mp_result.success and mp_result.model is not None:
                    amp_bench = self._run_benchmark(mp_result.model, "AMP (Mixed Precision)", {"precision": "amp", "compile": False})
                    results.append(amp_bench)
            except Exception as e:
                logger.warning("AMP benchmark failed: %s", e)

        # 3. torch.compile
        if hasattr(torch, "compile"):
            try:
                compile_model = self._clone_model()
                tc_pass = TorchCompilePass()
                tc_result = tc_pass.apply(compile_model)
                if tc_result.success and tc_result.model is not None:
                    compile_bench = self._run_benchmark(tc_result.model, "torch.compile", {"precision": "fp32", "compile": True})
                    results.append(compile_bench)
            except Exception as e:
                logger.warning("torch.compile benchmark failed: %s", e)

        # 4. Quantized
        try:
            quant_model = self._clone_model()
            q_pass = QuantizationPass()
            q_result = q_pass.apply(quant_model)
            if q_result.success and q_result.model is not None:
                quant_bench = self._run_benchmark(q_result.model, "INT8 Quantized", {"precision": "int8", "compile": False})
                results.append(quant_bench)
        except Exception as e:
            logger.warning("Quantization benchmark failed: %s", e)

        # 5. Channels-last (if CNN)
        try:
            cl_model = self._clone_model()
            cl_pass = ChannelsLastPass()
            if cl_pass.check_compatibility(cl_model, self.hardware):
                cl_result = cl_pass.apply(cl_model)
                if cl_result.success and cl_result.model is not None:
                    cl_bench = self._run_benchmark(cl_result.model, "Channels-Last", {"precision": "fp32", "compile": False, "channels_last": True})
                    results.append(cl_bench)
        except Exception as e:
            logger.warning("Channels-last benchmark failed: %s", e)

        # 6. torch.compile + AMP
        if hasattr(torch, "compile") and (self.hardware.has_cuda or self.hardware.has_metal):
            try:
                combo_model = self._clone_model()
                mp_pass = MixedPrecisionPass()
                mp_result = mp_pass.apply(combo_model)
                if mp_result.success and mp_result.model is not None:
                    tc_pass = TorchCompilePass()
                    tc_result = tc_pass.apply(mp_result.model)
                    if tc_result.success and tc_result.model is not None:
                        combo_bench = self._run_benchmark(tc_result.model, "torch.compile + AMP", {"precision": "amp", "compile": True})
                        results.append(combo_bench)
            except Exception as e:
                logger.warning("torch.compile + AMP benchmark failed: %s", e)

        # 7. CPU thread counts (CPU only)
        if not (self.hardware.has_cuda or self.hardware.has_metal or self.hardware.has_tpu):
            original_threads = torch.get_num_threads()
            for threads in [1, self.hardware.cpu.cores, self.hardware.cpu.threads]:
                if threads == original_threads:
                    continue
                try:
                    torch.set_num_threads(threads)
                    thread_model = self._clone_model()
                    thread_bench = self._run_benchmark(
                        thread_model,
                        f"CPU threads={threads}",
                        {"precision": "fp32", "compile": False, "threads": threads},
                    )
                    results.append(thread_bench)
                except Exception as e:
                    logger.warning("CPU thread benchmark (threads=%d) failed: %s", threads, e)
            torch.set_num_threads(original_threads)

        # Compute speedups vs baseline
        for result in results:
            if result.benchmark.profile.forward_latency.mean_ms > 0:
                result.speedup_vs_baseline = baseline_latency / result.benchmark.profile.forward_latency.mean_ms
            if baseline_memory is not None and result.benchmark.profile.memory.peak_gpu_mb is not None:
                result.memory_vs_baseline = baseline_memory - result.benchmark.profile.memory.peak_gpu_mb
            if baseline_throughput is not None and result.benchmark.profile.throughput is not None:
                result.throughput_vs_baseline = result.benchmark.profile.throughput - baseline_throughput

        # Sort by speedup descending
        results.sort(key=lambda r: r.speedup_vs_baseline, reverse=True)
        return results

    def generate_ranking_table(self, results: list[AutoBenchmarkResult]) -> str:
        """Generate a human-readable ranking table."""
        lines = [
            "=" * 80,
            "Auto Benchmark Ranking Table",
            "=" * 80,
            f"{'Rank':<6} {'Configuration':<30} {'Latency (ms)':<15} {'Speedup':<10} {'Memory (MB)':<15} {'Throughput':<12}",
            "-" * 80,
        ]
        for i, result in enumerate(results, 1):
            latency = result.benchmark.profile.forward_latency.mean_ms
            speedup = result.speedup_vs_baseline
            memory = result.benchmark.profile.memory.peak_gpu_mb or result.benchmark.profile.memory.peak_cpu_mb or 0.0
            throughput = result.benchmark.profile.throughput or 0.0
            lines.append(
                f"{i:<6} {result.name:<30} {latency:<15.3f} {speedup:<10.2f}x {memory:<15.1f} {throughput:<12.2f}"
            )
        lines.append("=" * 80)
        return "\n".join(lines)


def auto_benchmark(
    model: torch.nn.Module,
    input_fn: Callable[[], torch.Tensor],
    device: Optional[torch.device] = None,
    warmup_runs: int = 3,
    benchmark_runs: int = 10,
) -> list[AutoBenchmarkResult]:
    """Convenience function to run auto benchmark.

    Args:
        model: PyTorch model.
        input_fn: Callable returning input tensors.
        device: Device to run on.
        warmup_runs: Warmup iterations.
        benchmark_runs: Benchmark iterations.

    Returns:
        List of AutoBenchmarkResult sorted by speedup descending.
    """
    runner = AutoBenchmark(
        model=model,
        input_fn=input_fn,
        device=device,
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
    )
    return runner.run()
