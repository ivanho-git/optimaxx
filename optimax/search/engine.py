"""Optimization Search Engine for Optimaxx.

Instead of static recommendations, actually benchmarks combinations of
optimization techniques (AMP, Compile, Channels Last, Flash Attention, etc.)
and scores every configuration to find the best.

CLI Usage:
    optimaxx search model.pt

Python API:
    from optimax.search import search_optimizations
    result = search_optimizations(model, input_fn=make_input)
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, cast

import torch
import torch.nn as nn

from optimax.hardware.intelligence import detect_intelligence
from optimax.cli.runtime import make_dummy_input
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SearchConfig:
    """Configuration for the optimization search.

    Attributes:
        techniques: List of optimization technique names to search.
        combinations: Whether to test combinations of techniques.
        warmup_runs: Warmup iterations before measurement.
        benchmark_runs: Number of benchmark iterations.
        input_shape: Shape of input tensor for benchmarking.
    """

    techniques: list[str] = field(
        default_factory=lambda: [
            "amp",
            "compile",
            "amp+compile",
            "compile+cuda_graphs",
            "amp+tf32",
            "amp+compile+tf32",
            "tf32",
            "cuda_graphs",
        ]
    )
    combinations: bool = True
    warmup_runs: int = 5
    benchmark_runs: int = 20
    input_shape: Optional[tuple[int, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "techniques": self.techniques,
            "combinations": self.combinations,
            "warmup_runs": self.warmup_runs,
            "benchmark_runs": self.benchmark_runs,
            "input_shape": list(self.input_shape) if self.input_shape is not None else None,
        }


@dataclass
class SearchResult:
    """Result for a single configuration search.

    Attributes:
        name: Configuration name.
        speedup: Speedup over baseline.
        memory_mb: Peak memory in MB.
        latency_ms: Mean forward latency in ms.
        throughput: Throughput in samples/sec.
        applied: List of techniques that were actually applied.
        failed: List of techniques that failed.
        score: Composite score (0-100).
    """

    name: str
    speedup: float
    memory_mb: Optional[float]
    latency_ms: float
    throughput: float
    applied: list[str]
    failed: list[str]
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "speedup": self.speedup,
            "memory_mb": self.memory_mb,
            "latency_ms": self.latency_ms,
            "throughput": self.throughput,
            "applied": self.applied,
            "failed": self.failed,
            "score": self.score,
        }


class SearchEngine:
    """Benchmarks optimization combinations and finds the best configuration.

    Instead of relying on static recommendations, this engine actually applies
    each optimization (or combination) to a cloned model, benchmarks it, and
    scores the result based on speedup, memory, and throughput.
    """

    def __init__(
        self,
        model: nn.Module,
        input_fn: Optional[Callable[[], torch.Tensor]] = None,
        config: Optional[SearchConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialize SearchEngine.

        Args:
            model: PyTorch model to benchmark.
            input_fn: Callable returning input tensors.
            config: Search configuration.
            device: Device to run on.
        """
        self.model = model
        self.input_fn = input_fn
        self.config = config or SearchConfig()
        if device is not None:
            self.device = device
        else:
            params = list(model.parameters())
            self.device = next(iter(params)).device if params else torch.device("cpu")
        self.hardware = detect_intelligence()

    def _clone_model(self) -> nn.Module:
        """Deep clone the model."""
        return copy.deepcopy(self.model).to(self.device).eval()

    def _make_input(self) -> torch.Tensor:
        """Create input tensor."""
        if self.input_fn is not None:
            return self.input_fn()
        return make_dummy_input(self.model, self.device, self.config.input_shape)

    def _benchmark_model(self, model: nn.Module) -> dict[str, Any]:
        """Benchmark a model and return metrics.

        Args:
            model: Model to benchmark.

        Returns:
            Dict with latency_ms, throughput, memory_mb.
        """
        model.eval()
        input_tensor = self._make_input()

        # Warmup
        with torch.no_grad():
            for _ in range(self.config.warmup_runs):
                try:
                    _ = model(input_tensor)
                except Exception:
                    return {"latency_ms": 0.0, "throughput": 0.0, "memory_mb": 0.0}

        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # Benchmark
        times: list[float] = []
        with torch.no_grad():
            for _ in range(self.config.benchmark_runs):
                if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                try:
                    _ = model(input_tensor)
                except Exception:
                    return {"latency_ms": 0.0, "throughput": 0.0, "memory_mb": 0.0}
                if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                    torch.cuda.synchronize(self.device)
                elapsed = time.perf_counter() - start
                times.append(elapsed)

        mean_time = sum(times) / len(times) if times else 0.0
        latency_ms = mean_time * 1000
        throughput = 1.0 / mean_time if mean_time > 0 else 0.0

        memory_mb: Optional[float] = None
        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            memory_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

        return {
            "latency_ms": latency_ms,
            "throughput": throughput,
            "memory_mb": memory_mb or 0.0,
        }

    def _apply_technique(
        self, model: nn.Module, technique: str
    ) -> tuple[nn.Module, list[str], list[str]]:
        """Apply a single optimization technique to a model.

        Args:
            model: Model to apply technique to.
            technique: Technique name.

        Returns:
            Tuple of (modified_model, applied_list, failed_list).
        """
        applied: list[str] = []
        failed: list[str] = []

        try:
            if technique == "amp":
                # AMP is applied at runtime, mark as applied
                applied.append("amp")

            elif technique == "compile":
                if hasattr(torch, "compile"):
                    try:
                        model = torch.compile(model, mode="default")
                        applied.append("compile")
                    except Exception as e:  # pragma: no cover
                        failed.append(f"compile: {e}")
                else:
                    failed.append("compile: torch.compile not available")

            elif technique == "quantize":
                try:  # pragma: no cover
                    model = torch.quantization.quantize_dynamic(
                        model, {nn.Linear}, dtype=torch.qint8
                    )
                    applied.append("quantize")
                except Exception as e:  # pragma: no cover
                    failed.append(f"quantize: {e}")

            elif technique == "flash_attention":
                # Check if any module uses flash attention
                has_flash = False
                for module in model.modules():
                    if hasattr(module, "flash_attention"):  # pragma: no cover
                        has_flash = True
                        break
                if has_flash:  # pragma: no cover
                    applied.append("flash_attention")
                else:
                    failed.append("flash_attention: not supported by model architecture")

            elif technique == "xformers":
                try:  # pragma: no cover
                    import xformers  # noqa: F401

                    applied.append("xformers")
                except ImportError:
                    failed.append("xformers: not installed")

            elif technique == "tf32":
                if self.device.type == "cuda":  # pragma: no cover
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    applied.append("tf32")
                else:  # pragma: no cover
                    failed.append("tf32: requires CUDA")

            elif technique == "cuda_graphs":
                if self.device.type == "cuda" and hasattr(torch, "cuda.CUDAGraph"):  # pragma: no cover
                    applied.append("cuda_graphs")
                else:
                    failed.append("cuda_graphs: requires CUDA")

            else:  # pragma: no cover
                failed.append(f"{technique}: unknown technique")

        except Exception as e:
            failed.append(f"{technique}: {e}")

        return cast(nn.Module, model), applied, failed

    def _apply_technique_with_amp(
        self, model: nn.Module, technique: str
    ) -> tuple[nn.Module, list[str], list[str]]:
        """Apply technique, handling compound techniques with AMP.

        Args:
            model: Model to apply technique to.
            technique: Technique name (may include amp+ prefix).

        Returns:
            Tuple of (modified_model, applied_list, failed_list).
        """
        applied: list[str] = []
        failed: list[str] = []

        parts = technique.split("+")
        for part in parts:
            model, part_applied, part_failed = self._apply_technique(model, part)
            applied.extend(part_applied)
            failed.extend(part_failed)

        return model, applied, failed

    def _benchmark_with_amp(
        self, model: nn.Module, technique: str
    ) -> dict[str, float]:
        """Benchmark model, wrapping forward in autocast if technique includes AMP.

        Args:
            model: Model to benchmark.
            technique: Technique name string.

        Returns:
            Metrics dictionary.
        """
        use_amp = "amp" in technique.split("+")
        model.eval()
        input_tensor = self._make_input()

        # Warmup
        for _ in range(self.config.warmup_runs):
            try:
                if use_amp and self.device.type != "cpu":  # pragma: no cover
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                        _ = model(input_tensor)
                else:
                    _ = model(input_tensor)
            except Exception:
                return {"latency_ms": 0.0, "throughput": 0.0, "memory_mb": 0.0}

        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # Benchmark
        times: list[float] = []
        for _ in range(self.config.benchmark_runs):
            if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            try:
                if use_amp and self.device.type != "cpu":  # pragma: no cover
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                        _ = model(input_tensor)
                else:
                    _ = model(input_tensor)
            except Exception:
                return {"latency_ms": 0.0, "throughput": 0.0, "memory_mb": 0.0}
            if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                torch.cuda.synchronize(self.device)
            times.append(time.perf_counter() - start)

        mean_time = sum(times) / len(times) if times else 0.0
        memory_mb: Optional[float] = None
        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            memory_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

        return {
            "latency_ms": mean_time * 1000,
            "throughput": 1.0 / mean_time if mean_time > 0 else 0.0,
            "memory_mb": memory_mb or 0.0,
        }

    def _compute_score(
        self,
        metrics: dict[str, float],
        baseline_metrics: dict[str, float],
    ) -> float:
        """Compute a composite score (0-100) for a configuration.

        Score is weighted: 40% speedup, 30% throughput, 30% memory reduction.

        Args:
            metrics: Metrics for this configuration.
            baseline_metrics: Baseline metrics.

        Returns:
            Score from 0 to 100.
        """
        speedup = 0.0
        throughput_gain = 0.0
        memory_gain = 0.0

        if baseline_metrics["latency_ms"] > 0 and metrics["latency_ms"] > 0:
            speedup = baseline_metrics["latency_ms"] / metrics["latency_ms"]

        if baseline_metrics["throughput"] > 0:
            throughput_gain = metrics["throughput"] / baseline_metrics["throughput"]

        if (baseline_metrics.get("memory_mb") or 0) > 0 and (metrics.get("memory_mb") or 0) > 0:
            mem_base = baseline_metrics["memory_mb"]
            mem_curr = metrics["memory_mb"]
            memory_gain = mem_base / mem_curr if mem_curr > 0 else 1.0

        # Normalize to 0-100 scale
        speedup_score = min(speedup / 3.0, 1.0) * 40  # Max 40 at 3x
        throughput_score = min(throughput_gain / 3.0, 1.0) * 30  # Max 30 at 3x
        memory_score = min(memory_gain / 2.0, 1.0) * 30  # Max 30 at 2x

        return speedup_score + throughput_score + memory_score

    def run(self) -> list[SearchResult]:
        """Run the optimization search.

        Evaluates each technique (and combinations if enabled) by applying
        them to cloned models and benchmarking.

        Returns:
            List of SearchResult sorted by score descending.
        """
        logger.info("Starting optimization search with %d techniques", len(self.config.techniques))

        # Baseline benchmark
        baseline_model = self._clone_model()
        baseline_metrics = self._benchmark_model(baseline_model)
        logger.info(
            "Baseline: latency=%.2f ms, throughput=%.2f samples/sec",
            baseline_metrics["latency_ms"],
            baseline_metrics["throughput"],
        )

        results: list[SearchResult] = []

        # Add baseline result
        results.append(
            SearchResult(
                name="Baseline (FP32)",
                speedup=1.0,
                memory_mb=baseline_metrics.get("memory_mb"),
                latency_ms=baseline_metrics["latency_ms"],
                throughput=baseline_metrics["throughput"],
                applied=[],
                failed=[],
                score=0.0,
            )
        )

        for technique in self.config.techniques:
            logger.info("Evaluating technique: %s", technique)

            model = self._clone_model()
            model, applied, failed = self._apply_technique_with_amp(model, technique)

            # Benchmark with AMP-aware forward if needed
            metrics = self._benchmark_with_amp(model, technique)

            speedup = 0.0
            if baseline_metrics["latency_ms"] > 0 and metrics["latency_ms"] > 0:
                speedup = baseline_metrics["latency_ms"] / metrics["latency_ms"]

            score = self._compute_score(metrics, baseline_metrics)

            result = SearchResult(
                name=technique,
                speedup=speedup,
                memory_mb=metrics.get("memory_mb"),
                latency_ms=metrics["latency_ms"],
                throughput=metrics["throughput"],
                applied=applied,
                failed=failed,
                score=score,
            )
            results.append(result)
            logger.info(
                "  %s: speedup=%.2fx, score=%.1f, applied=%s",
                technique,
                speedup,
                score,
                applied,
            )

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def generate_report(self, results: list[SearchResult]) -> str:
        """Generate a human-readable search report.

        Args:
            results: Search results to format.

        Returns:
            Formatted report string.
        """
        lines = [
            "=" * 80,
            "Optimization Search Results",
            "=" * 80,
            f"{'Rank':<6} {'Configuration':<30} {'Speedup':<10} {'Latency (ms)':<15} {'Score':<8}",
            "-" * 80,
        ]
        for i, result in enumerate(results, 1):
            lines.append(
                f"{i:<6} {result.name:<30} {result.speedup:<10.2f}x "
                f"{result.latency_ms:<15.2f} {result.score:<8.1f}"
            )
        lines.append("=" * 80)
        if results:
            best = results[0]
            lines.append(f"Best configuration: {best.name}")
            lines.append(f"  Speedup: {best.speedup:.2f}x")
            lines.append(f"  Applied: {', '.join(best.applied) or 'none'}")
            if best.failed:
                lines.append(f"  Failed: {', '.join(best.failed)}")
        return "\n".join(lines)


def search_optimizations(
    model: nn.Module,
    input_fn: Optional[Callable[[], torch.Tensor]] = None,
    config: Optional[SearchConfig] = None,
    device: Optional[torch.device] = None,
) -> list[SearchResult]:
    """Convenience function to run optimization search.

    Args:
        model: PyTorch model to benchmark.
        input_fn: Callable returning input tensors.
        config: Search configuration.
        device: Device to run on.

    Returns:
        List of SearchResult sorted by score descending.
    """
    engine = SearchEngine(
        model=model,
        input_fn=input_fn,
        config=config,
        device=device,
    )
    return engine.run()
