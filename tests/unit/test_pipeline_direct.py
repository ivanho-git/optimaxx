"""Direct tests for pipeline branches to boost coverage."""

from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn

from optimax.optimizer.pipeline import OptimizationPipeline, _infer_device, _infer_dtype
from optimax.config import Config


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _input_fn():
    return torch.randn(2, 10)


class TestShouldKeepBranches:
    def test_memory_goal_cpu_saves(self) -> None:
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

    def test_memory_goal_no_change(self) -> None:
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

    def test_unknown_goal_speedup(self) -> None:
        pipeline = OptimizationPipeline()
        before = MagicMock()
        before.profile.forward_latency.mean_ms = 2.0
        before.profile.memory.peak_gpu_mb = None
        before.profile.memory.peak_cpu_mb = None
        before.profile.throughput = 100.0
        after = MagicMock()
        after.profile.forward_latency.mean_ms = 1.0
        after.profile.memory.peak_gpu_mb = None
        after.profile.memory.peak_cpu_mb = None
        after.profile.throughput = 200.0
        keep, reason = pipeline._should_keep("test", before, after, "unknown")
        assert keep is True
        assert "Latency improved" in reason


class TestGetPassesToTryBranches:
    def test_pass_registry_get_none(self) -> None:
        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=None):
            result = pipeline._get_passes_to_try(SimpleModel(), passes=["nonexistent"], goal="latency")
            assert result == []

    def test_pass_scoring_exception(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class BadPass(OptimizationPass):
            name = "bad_pass"
            description = "A pass that throws on scoring"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                return PassResult(success=True, model=model)

            def score(self, model, goal, hardware):
                raise Exception("scoring failed")

        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["bad_pass"]):
            with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=BadPass):
                result = pipeline._get_passes_to_try(SimpleModel(), passes=None, goal="latency")
                assert result == []  # Bad pass is skipped due to scoring exception


class TestRunBranches:
    def test_deep_copy_exception(self) -> None:
        pipeline = OptimizationPipeline()
        with patch("copy.deepcopy", side_effect=Exception("cannot copy")):
            result = pipeline.run(SimpleModel(), _input_fn, passes=["channels_last"], return_full_result=True)
            assert result is not None

    def test_dry_run_exception(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class BadCompatPass(OptimizationPass):
            name = "bad_compat"
            description = "Compat check fails"

            def check_compatibility(self, model, hardware):
                raise Exception("compat failed")

            def apply(self, model):
                return PassResult(success=True, model=model)

        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["bad_compat"]):
            with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=BadCompatPass):
                result = pipeline.run(SimpleModel(), _input_fn, goal="latency", dry_run=True, return_full_result=True)
                assert result is not None
                assert result.dry_run is True

    def test_apply_exception(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class BadApplyPass(OptimizationPass):
            name = "bad_apply"
            description = "Apply fails"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                raise Exception("apply failed")

            def rollback(self, model):
                return model

        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["bad_apply"]):
            with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=BadApplyPass):
                result = pipeline.run(SimpleModel(), _input_fn, passes=None, return_full_result=True)
                assert result is not None
                assert "bad_apply" in result.failed_passes

    def test_apply_returns_false(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class FalsePass(OptimizationPass):
            name = "false_pass"
            description = "Returns success=False"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                return PassResult(success=False, model=None, message="failed")

            def rollback(self, model):
                return model

        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["false_pass"]):
            with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=FalsePass):
                result = pipeline.run(SimpleModel(), _input_fn, passes=None, return_full_result=True)
                assert result is not None
                assert "false_pass" in result.failed_passes

    def test_no_backup_rollback(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class FalsePass(OptimizationPass):
            name = "false_pass"
            description = "Returns success=False"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                return PassResult(success=False, model=None, message="failed")

            def rollback(self, model):
                return model

        pipeline = OptimizationPipeline()
        # Make deepcopy fail for backup so rollback() is called
        original_deepcopy = __import__("copy").deepcopy
        call_count = 0
        def counting_deepcopy(obj):
            nonlocal call_count
            call_count += 1
            if call_count > 1:  # First call succeeds (model copy), second fails (backup)
                raise Exception("backup failed")
            return original_deepcopy(obj)

        with patch("optimax.optimizer.pipeline.copy.deepcopy", side_effect=counting_deepcopy):
            with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["false_pass"]):
                with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=FalsePass):
                    result = pipeline.run(SimpleModel(), _input_fn, passes=None, return_full_result=True)
                    assert result is not None
                    assert "false_pass" in result.failed_passes

    def test_no_keep_rollback(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class SlowPass(OptimizationPass):
            name = "slow_pass"
            description = "Makes model slower"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                return PassResult(success=True, model=model)

        pipeline = OptimizationPipeline()
        with patch.object(pipeline, "_should_keep", return_value=(False, "too slow")):
            with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["slow_pass"]):
                with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=SlowPass):
                    result = pipeline.run(SimpleModel(), _input_fn, passes=None, return_full_result=True)
                    assert result is not None

    def test_final_validation_shape_mismatch(self) -> None:
        from optimax.optimizer.base import OptimizationPass, PassResult

        class ShapePass(OptimizationPass):
            name = "shape_pass"
            description = "Changes shape"

            def check_compatibility(self, model, hardware):
                return True

            def apply(self, model):
                return PassResult(success=True, model=nn.Linear(10, 3))

        pipeline = OptimizationPipeline()
        with patch("optimax.optimizer.pipeline.PassRegistry.list_passes", return_value=["shape_pass"]):
            with patch("optimax.optimizer.pipeline.PassRegistry.get", return_value=ShapePass):
                result = pipeline.run(SimpleModel(), _input_fn, passes=None, return_full_result=True)
                assert result is not None

