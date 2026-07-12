"""Tests for the Optimization Pipeline."""

import copy
from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn

from optimax.config import Config
from optimax.optimizer.pipeline import OptimizationPipeline, _infer_device, _infer_dtype


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestInferDevice:
    def test_infer_device_cpu(self) -> None:
        model = SimpleModel()
        assert _infer_device(model) == torch.device("cpu")

    def test_infer_device_no_params(self) -> None:
        model = nn.Module()
        assert _infer_device(model) == torch.device("cpu")


class TestInferDtype:
    def test_infer_dtype_float32(self) -> None:
        model = SimpleModel()
        assert _infer_dtype(model) == torch.float32

    def test_infer_dtype_no_params(self) -> None:
        model = nn.Module()
        assert _infer_dtype(model) == torch.float32


class TestOptimizationPipeline:
    def test_init_default(self) -> None:
        pipeline = OptimizationPipeline()
        assert pipeline.config is not None
        assert pipeline.hardware is not None

    def test_init_with_config(self) -> None:
        config = Config(goal="memory")
        pipeline = OptimizationPipeline(config=config)
        assert pipeline.config.goal == "memory"

    def test_init_with_hardware(self) -> None:
        from optimax.hardware import detect_hardware
        hw = detect_hardware()
        pipeline = OptimizationPipeline(hardware=hw)
        assert pipeline.hardware is hw

    def test_prepare_model(self) -> None:
        pipeline = OptimizationPipeline()
        model = SimpleModel()
        model.train()
        result = pipeline._prepare_model(model, torch.device("cpu"))
        assert result is model
        assert not model.training  # eval mode

    def test_get_profile(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        profile = pipeline._get_profile(simple_model)
        assert profile is not None
        # Second call should return cached
        profile2 = pipeline._get_profile(simple_model)
        assert profile is profile2

    def test_benchmark(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline._benchmark(simple_model, input_fn, name="test")
        assert result is not None
        assert result.profile.forward_latency.mean_ms > 0

    def test_wrap_input_fn(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        wrapped = pipeline._wrap_input_fn(simple_model, input_fn)
        tensor = wrapped()
        assert tensor.device == torch.device("cpu")

    def test_should_keep_latency(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 5.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 80.0
        after.profile.throughput = 200.0
        keep, reason = pipeline._should_keep("test", before, after, "latency")
        assert keep is True
        assert "speedup" in reason.lower()

    def test_should_keep_latency_no_improvement(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.5  # Worse
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "latency")
        assert keep is False

    def test_should_keep_memory(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 200.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 150.0  # Reduced
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "memory")
        assert keep is True
        assert "memory" in reason.lower()

    def test_should_keep_memory_no_improvement(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "memory")
        assert keep is False

    def test_should_keep_throughput(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 120.0  # Improved
        keep, reason = pipeline._should_keep("test", before, after, "throughput")
        assert keep is True
        assert "throughput" in reason.lower()

    def test_should_keep_throughput_no_improvement(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "throughput")
        assert keep is False

    def test_should_keep_balanced(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 5.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 200.0
        keep, reason = pipeline._should_keep("test", before, after, "balanced")
        assert keep is True
        assert "balanced" in reason.lower()

    def test_should_keep_balanced_no_improvement(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.5
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "balanced")
        assert keep is False

    def test_should_keep_unknown_goal(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 5.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "unknown")
        assert keep is True
        assert "default goal" in reason.lower()

    def test_should_keep_gpu_memory(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = 1000.0
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = 800.0
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "memory")
        assert keep is True
        assert "GPU" in reason

    def test_get_passes_to_try_explicit(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        passes = pipeline._get_passes_to_try(simple_model, passes=["channels_last"])
        # Should return the specified pass if registered
        names = [p[0] for p in passes]
        assert "channels_last" in names or len(passes) == 0

    def test_get_passes_to_try_auto(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        passes = pipeline._get_passes_to_try(simple_model, passes=None)
        assert isinstance(passes, list)

    def test_run_dry_run(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            dry_run=True,
            return_full_result=True,
        )
        assert result.dry_run is True

    def test_run_no_passes(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["nonexistent_pass"],
            return_full_result=True,
        )
        assert result.speedup == 1.0

    def test_run_return_model(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        model = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            return_full_result=False,
        )
        assert isinstance(model, nn.Module)

    def test_run_no_validate(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            validate=False,
            return_full_result=True,
        )
        assert result is not None

    def test_run_with_example_input(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        example_input = torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            example_input=example_input,
            return_full_result=True,
        )
        assert result is not None

    def test_run_with_explicit_device(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            device=torch.device("cpu"),
            return_full_result=True,
        )
        assert result is not None

    def test_run_memory_goal(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="memory",
            passes=["channels_last"],
            return_full_result=True,
        )
        assert result is not None

    def test_run_throughput_goal(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="throughput",
            passes=["channels_last"],
            return_full_result=True,
        )
        assert result is not None

    def test_run_balanced_goal(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="balanced",
            passes=["channels_last"],
            return_full_result=True,
        )
        assert result is not None

    def test_run_custom_tolerance(self, simple_model: nn.Module) -> None:
        pipeline = OptimizationPipeline()
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal="latency",
            passes=["channels_last"],
            tolerance={"rtol": 0.1, "atol": 0.01},
            return_full_result=True,
        )
        assert result is not None

    def test_run_goal_none_uses_config(self, simple_model: nn.Module) -> None:
        config = Config(goal="throughput")
        pipeline = OptimizationPipeline(config=config)
        input_fn = lambda: torch.randn(2, 10)
        result = pipeline.run(
            model=simple_model,
            input_fn=input_fn,
            goal=None,
            passes=["channels_last"],
            return_full_result=True,
        )
        assert result is not None

    def test_should_keep_memory_no_gpu(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 50.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "memory")
        assert keep is True
        assert "CPU memory" in reason

    def test_should_keep_memory_no_change(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = 100.0
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = 100.0
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "memory")
        assert keep is False
        assert "Memory not reduced" in reason

    def test_should_keep_throughput(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 200.0
        keep, reason = pipeline._should_keep("test", before, after, "throughput")
        assert keep is True
        assert "Throughput" in reason

    def test_should_keep_throughput_no_change(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "throughput")
        assert keep is False
        assert "Throughput" in reason

    def test_should_keep_balanced(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = 100.0
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 5.0
        after.profile.memory.peak_gpu_mb = 90.0
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 200.0
        keep, reason = pipeline._should_keep("test", before, after, "balanced")
        assert keep is True

    def test_should_keep_balanced_no_improvement(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = 100.0
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = 100.0
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "balanced")
        assert keep is False

    def test_should_keep_unknown_goal(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 10.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 10.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 100.0
        keep, reason = pipeline._should_keep("test", before, after, "unknown")
        assert keep is False
        assert "default goal" in reason
