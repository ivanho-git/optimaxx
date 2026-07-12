"""Optimization scoring for Optimaxx.

Generates a 0-100 score based on performance, memory, scalability, latency,
and inference efficiency, with actionable improvement suggestions.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from optimax.benchmark.models import BenchmarkResult
from optimax.hardware.models import HardwareProfile
from optimax.profiler.models import ProfileResult
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizationScore:
    """Comprehensive optimization score with sub-scores."""

    overall: int
    performance: int
    memory: int
    scalability: int
    latency: int
    inference_efficiency: int
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "performance": self.performance,
            "memory": self.memory,
            "scalability": self.scalability,
            "latency": self.latency,
            "inference_efficiency": self.inference_efficiency,
            "suggestions": self.suggestions,
        }

    def __str__(self) -> str:
        lines = [
            "=" * 50,
            "Overall Optimization Score: {}/100".format(self.overall),
            "=" * 50,
            f"  Performance Score:        {self.performance}/100",
            f"  Memory Score:             {self.memory}/100",
            f"  Scalability Score:        {self.scalability}/100",
            f"  Latency Score:            {self.latency}/100",
            f"  Inference Efficiency:     {self.inference_efficiency}/100",
            "",
            "Improvement Suggestions:",
        ]
        for suggestion in self.suggestions:
            lines.append(f"  - {suggestion}")
        lines.append("=" * 50)
        return "\n".join(lines)


class ScoringEngine:
    """Calculates optimization scores from benchmark and hardware data."""

    def __init__(
        self,
        profile: Optional[ProfileResult] = None,
        hardware: Optional[HardwareProfile] = None,
        benchmark: Optional[BenchmarkResult] = None,
    ) -> None:
        self.profile = profile
        self.hardware = hardware
        self.benchmark = benchmark

    def score(self) -> OptimizationScore:
        """Calculate the overall optimization score.

        Returns:
            An OptimizationScore with sub-scores and suggestions.
        """
        performance = self._score_performance()
        memory = self._score_memory()
        scalability = self._score_scalability()
        latency = self._score_latency()
        inference_efficiency = self._score_inference_efficiency()

        overall = int(
            (performance * 0.25 + memory * 0.20 + scalability * 0.15 + latency * 0.25 + inference_efficiency * 0.15)
        )

        suggestions = self._generate_suggestions(performance, memory, scalability, latency, inference_efficiency)

        return OptimizationScore(
            overall=overall,
            performance=performance,
            memory=memory,
            scalability=scalability,
            latency=latency,
            inference_efficiency=inference_efficiency,
            suggestions=suggestions,
        )

    def _score_performance(self) -> int:
        """Score based on throughput."""
        if self.benchmark is None or self.benchmark.profile.throughput is None:
            return 50  # Neutral if no data
        throughput = self.benchmark.profile.throughput
        # Scale: <1 = 20, 1-10 = 40, 10-100 = 60, 100-1000 = 80, >1000 = 100
        if throughput < 1.0:
            return 20
        elif throughput < 10.0:
            return 40
        elif throughput < 100.0:
            return 60
        elif throughput < 1000.0:
            return 80
        return 100

    def _score_memory(self) -> int:
        """Score based on memory efficiency."""
        if self.hardware is None:
            return 50
        mem = self.hardware.memory
        if mem.percent_used > 95:
            return 20
        elif mem.percent_used > 85:
            return 40
        elif mem.percent_used > 70:
            return 60
        elif mem.percent_used > 50:
            return 80
        return 100

    def _score_scalability(self) -> int:
        """Score based on hardware capability and model size."""
        if self.hardware is None:
            return 50
        score = 50
        if self.hardware.has_cuda:
            score += 20
        if self.hardware.has_metal:
            score += 10
        if self.hardware.cpu.threads >= 8:
            score += 10
        if self.hardware.memory.total_mb > 32_000:
            score += 10
        return min(100, score)

    def _score_latency(self) -> int:
        """Score based on forward latency."""
        if self.profile is None:
            return 50
        mean_ms = self.profile.forward_latency.mean_ms
        if mean_ms > 1000.0:
            return 20
        elif mean_ms > 100.0:
            return 40
        elif mean_ms > 50.0:
            return 60
        elif mean_ms > 10.0:
            return 80
        return 100

    def _score_inference_efficiency(self) -> int:
        """Score based on GPU utilization and efficiency."""
        if self.hardware is None:
            return 50
        score = 50
        if self.hardware.has_cuda:
            score += 30
            # Check if Tensor Cores are available
            for gpu in self.hardware.gpus:
                if gpu.compute_capability:
                    try:
                        major = float(gpu.compute_capability.split(".")[0])
                        if major >= 7.0:
                            score += 20
                            break
                    except (ValueError, IndexError):
                        continue
        return min(100, score)

    def _generate_suggestions(
        self,
        performance: int,
        memory: int,
        scalability: int,
        latency: int,
        inference_efficiency: int,
    ) -> list[str]:
        """Generate actionable improvement suggestions."""
        suggestions = []

        if performance < 60:
            suggestions.append("Enable torch.compile() to improve throughput via kernel fusion and reduced Python overhead.")
            suggestions.append("Consider using mixed precision (AMP) to double Tensor Core throughput on supported GPUs.")
            suggestions.append("Increase batch size to improve GPU utilization and amortize kernel launch overhead.")

        if memory < 60:
            suggestions.append("Enable gradient checkpointing to reduce peak activation memory by ~50% during training.")
            suggestions.append("Apply dynamic INT8 quantization to reduce model memory footprint by up to 75%.")
            suggestions.append("Reduce batch size or use CPU offloading for large models.")

        if scalability < 60:
            suggestions.append("Use DataLoader with multiple workers and pin_memory=True to overlap data transfer with compute.")
            suggestions.append("Consider distributed training (DataParallel / DDP) for multi-GPU setups.")

        if latency < 60:
            suggestions.append("Use torch.compile() or CUDA Graphs to reduce kernel launch overhead for latency-sensitive inference.")
            suggestions.append("Apply operator fusion to reduce the number of kernel launches per forward pass.")
            suggestions.append("Use a smaller model architecture or pruning to reduce FLOPs.")

        if inference_efficiency < 60:
            suggestions.append("Enable TF32 mode on Ampere+ GPUs to accelerate fp32 GEMMs via Tensor Cores.")
            suggestions.append("Use channels-last (NHWC) memory layout for convolutional models on Tensor Core GPUs.")
            suggestions.append("Convert to ONNX or TensorRT for optimized inference runtime.")

        if not suggestions:
            suggestions.append("Your model is well-optimized! Consider profiling with Nsight Systems for micro-optimizations.")

        return suggestions


def score_optimization(
    profile: Optional[ProfileResult] = None,
    hardware: Optional[HardwareProfile] = None,
    benchmark: Optional[BenchmarkResult] = None,
) -> OptimizationScore:
    """Convenience function to calculate an optimization score.

    Args:
        profile: Optional profiling result.
        hardware: Optional hardware profile.
        benchmark: Optional benchmark result.

    Returns:
        An OptimizationScore instance.
    """
    engine = ScoringEngine(profile=profile, hardware=hardware, benchmark=benchmark)
    return engine.score()
