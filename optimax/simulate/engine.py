"""Simulation Engine for Optimaxx.

Predicts optimization impact without modifying the model. Estimates
speedup, memory savings, latency improvement, and accuracy risk for
various optimization configurations.

CLI Usage:
    optimaxx simulate model.pt

Python API:
    from optimax.simulate import simulate
    result = simulate(model, input_fn=make_input)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from optimax.cli.runtime import make_dummy_input
from optimax.hardware.intelligence import detect_intelligence
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SimulationResult:
    """Result of a simulation for a single optimization technique.

    Attributes:
        name: Optimization technique name.
        estimated_speedup: Predicted speedup factor.
        estimated_memory_mb: Predicted peak memory in MB.
        estimated_latency_ms: Predicted forward latency in ms.
        accuracy_risk: Risk of accuracy degradation (none, low, medium, high).
        confidence: Confidence in the prediction (0-1).
        reasoning: Explanation of the prediction.
    """

    name: str
    estimated_speedup: float
    estimated_memory_mb: Optional[float]
    estimated_latency_ms: Optional[float]
    accuracy_risk: str
    confidence: float
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "name": self.name,
            "estimated_speedup": self.estimated_speedup,
            "estimated_memory_mb": self.estimated_memory_mb,
            "estimated_latency_ms": self.estimated_latency_ms,
            "accuracy_risk": self.accuracy_risk,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


class SimulationEngine:
    """Predicts optimization impact without modifying the model.

    Uses hardware intelligence, model profiling, and empirical heuristics
    to estimate the effect of various optimization techniques.
    """

    def __init__(
        self,
        model: nn.Module,
        input_fn: Optional[Callable[[], torch.Tensor]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialize SimulationEngine.

        Args:
            model: PyTorch model to simulate optimizations for.
            input_fn: Callable returning input tensors.
            device: Device to run on.
        """
        self.model = model
        self.input_fn = input_fn
        if device is not None:
            self.device = device
        else:
            params = list(model.parameters())
            self.device = next(iter(params)).device if params else torch.device("cpu")
        self.hardware = detect_intelligence()
        self._baseline_latency: Optional[float] = None
        self._baseline_memory: Optional[float] = None

    def _get_input(self) -> torch.Tensor:
        """Get input tensor for profiling."""
        if self.input_fn is not None:
            return self.input_fn()
        return make_dummy_input(self.model, self.device, None)

    def _profile_baseline(self) -> tuple[float, Optional[float]]:
        """Profile the baseline model to get reference metrics.

        Returns:
            Tuple of (latency_ms, memory_mb).
        """
        if self._baseline_latency is not None:
            return self._baseline_latency, self._baseline_memory

        model = self.model.to(self.device).eval()
        input_tensor = self._get_input()

        # Warmup
        with torch.no_grad():
            for _ in range(5):
                try:
                    _ = model(input_tensor)
                except Exception:
                    break

        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # Profile
        times: list[float] = []
        with torch.no_grad():
            for _ in range(20):
                if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                try:
                    _ = model(input_tensor)
                except Exception:
                    break
                if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
                    torch.cuda.synchronize(self.device)
                times.append(time.perf_counter() - start)

        latency_ms = (sum(times) / len(times) * 1000) if times else 0.0

        memory_mb: Optional[float] = None
        if self.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover
            memory_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

        self._baseline_latency = latency_ms
        self._baseline_memory = memory_mb

        return latency_ms, memory_mb

    def _estimate_amp(self) -> SimulationResult:
        """Estimate impact of AMP (Automatic Mixed Precision).

        Returns:
            SimulationResult for AMP.
        """
        latency, memory = self._profile_baseline()

        if not self.hardware.has_cuda and not self.hardware.has_metal:
            return SimulationResult(
                name="AMP",
                estimated_speedup=1.0,
                estimated_memory_mb=memory,
                estimated_latency_ms=latency,
                accuracy_risk="none",
                confidence=0.0,
                reasoning="AMP requires GPU support (CUDA or Metal). Not available on CPU.",
            )

        # AMP typically provides 1.5-2x speedup on GPU with Tensor Cores
        speedup = 1.0
        if self.hardware.tensor_cores > 0:
            speedup = 1.8
        elif self.hardware.has_cuda:
            speedup = 1.4
        elif self.hardware.has_metal:
            speedup = 1.3

        # Memory reduction: FP16 halves activation memory
        mem_reduction = 0.7 if memory is not None else None
        est_memory = memory * mem_reduction if memory is not None else None

        return SimulationResult(
            name="AMP",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="low",
            confidence=0.85,
            reasoning=(
                f"AMP uses FP16/BF16 for eligible ops. "
                f"Tensor Cores: {self.hardware.tensor_cores}. "
                f"Typical speedup 1.5-2x with minimal accuracy impact."
            ),
        )

    def _estimate_compile(self) -> SimulationResult:
        """Estimate impact of torch.compile.

        Returns:
            SimulationResult for torch.compile.
        """
        latency, memory = self._profile_baseline()

        if not self.hardware.compile_support:
            return SimulationResult(
                name="Compile",
                estimated_speedup=1.0,
                estimated_memory_mb=memory,
                estimated_latency_ms=latency,
                accuracy_risk="none",
                confidence=0.0,
                reasoning="torch.compile is not available in this PyTorch version.",
            )

        # Compile typically provides 1.2-1.5x speedup
        speedup = 1.3
        if self.hardware.has_cuda:
            speedup = 1.4

        est_memory = memory * 1.05 if memory is not None else None  # Slightly more memory

        return SimulationResult(
            name="Compile",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="none",
            confidence=0.8,
            reasoning=(
                "torch.compile fuses operators and optimizes the computation graph. "
                "First call has compilation overhead, subsequent calls are faster."
            ),
        )

    def _estimate_compile_cuda_graphs(self) -> SimulationResult:
        """Estimate impact of torch.compile + CUDA Graphs.

        Returns:
            SimulationResult for compile+cuda_graphs.
        """
        latency, memory = self._profile_baseline()

        if not self.hardware.has_cuda or not self.hardware.compile_support:
            return SimulationResult(
                name="Compile+CUDA Graphs",
                estimated_speedup=1.0,
                estimated_memory_mb=memory,
                estimated_latency_ms=latency,
                accuracy_risk="none",
                confidence=0.0,
                reasoning="CUDA Graphs require CUDA and torch.compile support.",
            )

        speedup = 1.5
        est_memory = memory * 1.1 if memory is not None else None

        return SimulationResult(
            name="Compile+CUDA Graphs",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="low",
            confidence=0.7,
            reasoning=(
                "CUDA Graphs capture the computation graph and replay it, "
                "reducing kernel launch overhead. Best for fixed-shape inputs."
            ),
        )

    def _estimate_amp_compile(self) -> SimulationResult:
        """Estimate impact of AMP + Compile combined.

        Returns:
            SimulationResult for AMP+Compile.
        """
        amp_result = self._estimate_amp()
        compile_result = self._estimate_compile()

        # Combined speedup is typically multiplicative but with diminishing returns
        combined_speedup = 1.0 + (amp_result.estimated_speedup - 1.0) + (
            compile_result.estimated_speedup - 1.0
        ) * 0.7
        combined_speedup = min(combined_speedup, 3.0)  # Cap at 3x

        latency, memory = self._profile_baseline()
        est_memory = memory * 0.7 if memory is not None else None

        return SimulationResult(
            name="AMP+Compile",
            estimated_speedup=round(combined_speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / combined_speedup, 2) if latency > 0 else None,
            accuracy_risk="low",
            confidence=0.75,
            reasoning=(
                "AMP reduces precision while Compile fuses ops. "
                "The two optimizations are complementary."
            ),
        )

    def _estimate_amp_tf32(self) -> SimulationResult:
        """Estimate impact of AMP + TF32.

        Returns:
            SimulationResult for AMP+TF32.
        """
        amp_result = self._estimate_amp()

        speedup = amp_result.estimated_speedup * 1.1  # Small additional boost from TF32
        latency, memory = self._profile_baseline()
        est_memory = memory * 0.65 if memory is not None else None

        return SimulationResult(
            name="AMP+TF32",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="low",
            confidence=0.7,
            reasoning=(
                "TF32 provides fast FP32 matrix multiplication on Ampere+ GPUs. "
                "Combined with AMP for maximum throughput."
            ),
        )

    def _estimate_amp_compile_tf32(self) -> SimulationResult:
        """Estimate impact of AMP + Compile + TF32.

        Returns:
            SimulationResult for AMP+Compile+TF32.
        """
        latency, memory = self._profile_baseline()
        speedup = 2.2
        est_memory = memory * 0.65 if memory is not None else None

        return SimulationResult(
            name="AMP+Compile+TF32",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="low",
            confidence=0.65,
            reasoning=(
                "Full optimization stack: AMP for precision, Compile for fusion, "
                "TF32 for fast matrix math. Maximum throughput configuration."
            ),
        )

    def _estimate_channels_last(self) -> SimulationResult:
        """Estimate impact of Channels Last memory format.

        Returns:
            SimulationResult for channels_last.
        """
        latency, memory = self._profile_baseline()

        # Channels Last benefits depend on model architecture (CNN-heavy models benefit most)
        speedup = 1.2
        reasoning = (
            "Channels Last memory format can improve CPU cache utilization "
            "for convolutional models. Benefits vary by architecture."
        )

        # Check if model has conv layers
        has_conv = any(isinstance(m, nn.Conv2d) for m in self.model.modules())
        if not has_conv:
            speedup = 1.0
            reasoning = "No Conv2d layers found. Channels Last has minimal impact."

        est_memory = memory * 0.95 if memory is not None else None

        return SimulationResult(
            name="Channels Last",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="none",
            confidence=0.7,
            reasoning=reasoning,
        )

    def _estimate_quantize(self) -> SimulationResult:
        """Estimate impact of INT8 dynamic quantization.

        Returns:
            SimulationResult for quantization.
        """
        latency, memory = self._profile_baseline()

        speedup = 1.3
        est_memory = memory * 0.5 if memory is not None else None

        return SimulationResult(
            name="INT8 Quantize",
            estimated_speedup=round(speedup, 2),
            estimated_memory_mb=round(est_memory, 1) if est_memory is not None else None,
            estimated_latency_ms=round(latency / speedup, 2) if latency > 0 else None,
            accuracy_risk="medium",
            confidence=0.6,
            reasoning=(
                "Dynamic INT8 quantization reduces model size by ~4x and can speed up "
                "inference on CPU. May cause slight accuracy degradation."
            ),
        )

    def simulate(self) -> list[SimulationResult]:
        """Run simulation for all optimization techniques.

        Returns:
            List of SimulationResult sorted by estimated speedup descending.
        """
        logger.info("Running simulation for optimization techniques")

        results = [
            self._estimate_amp(),
            self._estimate_compile(),
            self._estimate_amp_compile(),
            self._estimate_compile_cuda_graphs(),
            self._estimate_amp_tf32(),
            self._estimate_amp_compile_tf32(),
            self._estimate_channels_last(),
            self._estimate_quantize(),
        ]

        # Sort by speedup descending
        results.sort(key=lambda r: r.estimated_speedup, reverse=True)

        logger.info(
            "Simulation complete. Best estimated speedup: %.2fx (%s)",
            results[0].estimated_speedup if results else 1.0,
            results[0].name if results else "N/A",
        )

        return results

    def generate_report(self, results: list[SimulationResult]) -> str:
        """Generate a human-readable simulation report.

        Args:
            results: Simulation results to format.

        Returns:
            Formatted report string.
        """
        latency, memory = self._profile_baseline()
        lines = [
            "=" * 80,
            "Optimization Simulation Report",
            "=" * 80,
            f"Baseline: Latency={latency:.2f}ms, Memory={memory:.1f}MB"
            if memory
            else f"Baseline: Latency={latency:.2f}ms",
            "",
            f"{'Technique':<25} {'Speedup':<10} {'Latency (ms)':<15} {'Memory (MB)':<15} {'Risk':<10}",
            "-" * 80,
        ]
        for result in results:
            mem_str = f"{result.estimated_memory_mb:.1f}" if result.estimated_memory_mb else "N/A"
            lat_str = f"{result.estimated_latency_ms:.2f}" if result.estimated_latency_ms else "N/A"
            lines.append(
                f"{result.name:<25} {result.estimated_speedup:<10.2f}x "
                f"{lat_str:<15} {mem_str:<15} {result.accuracy_risk:<10}"
            )
        lines.append("=" * 80)
        lines.append("")
        lines.append("Recommended optimizations (sorted by impact):")
        for i, result in enumerate(results[:3], 1):
            if result.estimated_speedup > 1.05:
                lines.append(
                    f"  {i}. {result.name}: {result.estimated_speedup:.2f}x speedup "
                    f"(confidence: {result.confidence:.0%})"
                )
                lines.append(f"     {result.reasoning}")
        return "\n".join(lines)


def simulate(
    model: nn.Module,
    input_fn: Optional[Callable[[], torch.Tensor]] = None,
    device: Optional[torch.device] = None,
) -> list[SimulationResult]:
    """Convenience function to run simulation.

    Args:
        model: PyTorch model to simulate optimizations for.
        input_fn: Callable returning input tensors.
        device: Device to run on.

    Returns:
        List of SimulationResult sorted by estimated speedup descending.
    """
    engine = SimulationEngine(
        model=model,
        input_fn=input_fn,
        device=device,
    )
    return engine.simulate()
