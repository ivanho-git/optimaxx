"""CLI intelligence and friendly error handling tests."""

from pathlib import Path

import torch
import torch.nn as nn
from typer.testing import CliRunner

from optimax.cli.main import app

runner = CliRunner()


class LinearOnlyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 20)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class NoShapeHintModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TestCliIntelligence:
    def test_benchmark_infers_linear_input_shape(self, tmp_path: Path) -> None:
        model_path = tmp_path / "linear.pt"
        torch.save(LinearOnlyModel(), model_path)

        result = runner.invoke(app, ["benchmark", str(model_path), "--device", "cpu", "--runs", "2"])

        assert result.exit_code == 0
        assert "Mean forward latency" in result.output or "Throughput" in result.output
        assert "Traceback" not in result.output

    def test_benchmark_reports_friendly_shape_hint(self, tmp_path: Path) -> None:
        model_path = tmp_path / "unshaped.pt"
        torch.save(NoShapeHintModel(), model_path)

        result = runner.invoke(app, ["benchmark", str(model_path), "--device", "cpu"])

        assert result.exit_code != 0
        assert "Could not infer input shape" in result.output
        assert "Please provide" in result.output
        assert "Traceback" not in result.output

    def test_unsupported_checkpoint_is_friendly(self, tmp_path: Path) -> None:
        model_path = tmp_path / "state_dict_only.pt"
        torch.save({"state_dict": LinearOnlyModel().state_dict()}, model_path)

        result = runner.invoke(app, ["analyze", str(model_path)])

        assert result.exit_code != 0
        assert "Unsupported model checkpoint" in result.output
        assert "Traceback" not in result.output


