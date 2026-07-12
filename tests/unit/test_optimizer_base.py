"""Tests for optimizer base classes."""

import pytest
import torch
import torch.nn as nn

from optimax.optimizer.base import OptimizationPass, PassResult


class DummyPass(OptimizationPass):
    """A dummy pass for testing."""

    name = "dummy"

    def apply(self, model, **kwargs):
        return PassResult(success=True, pass_name=self.name, message="ok", model=model)


class FailingPass(OptimizationPass):
    """A pass that always fails."""

    name = "failing"

    def apply(self, model, **kwargs):
        return PassResult(success=False, pass_name=self.name, message="failed", model=model)


class TestPassResult:
    """Test PassResult dataclass."""

    def test_to_dict(self) -> None:
        result = PassResult(success=True, pass_name="test", message="ok", metrics={"x": 1})
        d = result.to_dict()
        assert d["success"] is True
        assert d["pass_name"] == "test"
        assert d["metrics"]["x"] == 1

    def test_to_dict_no_metrics(self) -> None:
        result = PassResult(success=True, pass_name="test", message="ok")
        d = result.to_dict()
        assert d["metrics"] == {}


class TestOptimizationPass:
    """Test OptimizationPass base class."""

    def test_check_compatibility_default(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        assert pass_instance.check_compatibility(model) is True

    def test_estimate_improvement_empty(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        estimates = pass_instance.estimate_improvement(model)
        assert estimates == {}

    def test_score_no_estimates(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        score = pass_instance.score(model)
        assert score == 0.0

    def test_score_with_estimates(self) -> None:
        class ScoringPass(OptimizationPass):
            name = "scoring"

            def estimate_improvement(self, model, goal="latency", hardware=None):
                return {"speedup": 1.5, "memory_reduction": 0.5}

        pass_instance = ScoringPass()
        model = nn.Linear(10, 5)
        # Goal latency
        score = pass_instance.score(model, goal="latency")
        assert score == 1.5
        # Goal memory
        score = pass_instance.score(model, goal="memory")
        assert score == 0.5
        # Goal throughput falls through to else (max of estimates)
        score = pass_instance.score(model, goal="throughput")
        assert score == 1.5  # max of estimates since no throughput_improvement
        # Goal balanced
        score = pass_instance.score(model, goal="balanced")
        assert score == 1.0  # Average of 1.5 and 0.5
        # Unknown goal
        score = pass_instance.score(model, goal="unknown")
        assert score == 1.5  # Max of available

    def test_apply(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        result = pass_instance.apply(model)
        assert result.success
        assert result.pass_name == "dummy"

    def test_validate_with_reference(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        example = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(example)
        assert pass_instance.validate(model, example, ref) is True

    def test_validate_without_reference(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is True

    def test_validate_nan_output(self) -> None:
        class NaNModel(nn.Module):
            def forward(self, x):
                return torch.tensor([float("nan")])

        pass_instance = DummyPass()
        model = NaNModel()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is False

    def test_rollback(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        rolled = pass_instance.rollback(model)
        assert isinstance(rolled, nn.Module)

    def test_save_and_restore_state(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        pass_instance._save_state(model)
        restored = pass_instance._restore_state(model)
        assert isinstance(restored, nn.Module)

    def test_save_state_failure(self) -> None:
        pass_instance = DummyPass()
        # _save_state catches exceptions, so it shouldn't raise
        pass_instance._save_state(None)  # type: ignore[arg-type]
        assert pass_instance._original_state is None

    def test_restore_state_without_save(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        restored = pass_instance._restore_state(model)
        assert restored is model

    def test_validate_with_mismatch_tolerance(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        example = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(example) + 1.0  # Different output
        tol = {"rtol": 1e-8, "atol": 1e-8}
        assert pass_instance.validate(model, example, ref, tolerance=tol) is False

    def test_validate_with_close_tolerance(self) -> None:
        pass_instance = DummyPass()
        model = nn.Linear(10, 5)
        example = torch.randn(2, 10)
        with torch.no_grad():
            ref = model(example)
        tol = {"rtol": 1e-3, "atol": 1e-4}
        assert pass_instance.validate(model, example, ref, tolerance=tol) is True

    def test_validate_exception(self) -> None:
        class BadModel(nn.Module):
            def forward(self, x):
                raise RuntimeError("bad")

        pass_instance = DummyPass()
        model = BadModel()
        example = torch.randn(2, 10)
        assert pass_instance.validate(model, example) is False

    def test_failing_pass(self) -> None:
        pass_instance = FailingPass()
        model = nn.Linear(10, 5)
        result = pass_instance.apply(model)
        assert not result.success
        assert result.pass_name == "failing"
