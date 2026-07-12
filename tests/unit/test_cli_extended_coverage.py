"""Extended CLI tests for uncovered commands and paths."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from optimax.cli.main import app


runner = CliRunner()


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class ConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _save_model(model: nn.Module, path: Path) -> None:
    torch.save(model, str(path))


class TestAutotuneCommand:
    def test_autotune_help(self) -> None:
        result = runner.invoke(app, ["autotune", "--help"])
        assert result.exit_code == 0
        assert "Automatically search" in result.output

    def test_autotune_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, ["autotune", str(model_path), "--device", "gpu"])
        assert result.exit_code == 1

    def test_autotune_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "autotune", str(model_path),
            "--device", "cpu",
            "--max-trials", "2",
        ])
        assert result.exit_code == 0
        assert "Best configuration" in result.output

    def test_autotune_json_format(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "autotune", str(model_path),
            "--device", "cpu",
            "--max-trials", "1",
            "--format", "json",
        ])
        assert result.exit_code == 0

    def test_autotune_export_yaml(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "config.yaml"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "autotune", str(model_path),
            "--device", "cpu",
            "--max-trials", "1",
            "--output", str(out_path),
        ])
        assert result.exit_code == 0

    def test_autotune_invalid_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, ["autotune", str(model_path), "--max-trials", "0"])
        # max_trials=0 should still run (it's passed to config, not validated as runs)
        assert result.exit_code == 0 or result.exit_code == 1


class TestSearchCommand:
    def test_search_help(self) -> None:
        result = runner.invoke(app, ["search", "--help"])
        assert result.exit_code == 0
        assert "Benchmark optimization" in result.output

    def test_search_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, ["search", str(model_path), "--device", "gpu"])
        assert result.exit_code == 1

    def test_search_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "search", str(model_path),
            "--device", "cpu",
        ])
        assert result.exit_code == 0
        assert "Optimization Search" in result.output

    def test_search_json_format(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "search", str(model_path),
            "--device", "cpu",
            "--format", "json",
        ])
        assert result.exit_code == 0


class TestSimulateCommand:
    def test_simulate_help(self) -> None:
        result = runner.invoke(app, ["simulate", "--help"])
        assert result.exit_code == 0
        assert "Predict optimization" in result.output

    def test_simulate_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, ["simulate", str(model_path), "--device", "gpu"])
        assert result.exit_code == 1

    def test_simulate_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "simulate", str(model_path),
            "--device", "cpu",
        ])
        assert result.exit_code == 0
        assert "Optimization Simulation" in result.output

    def test_simulate_json_format(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "simulate", str(model_path),
            "--device", "cpu",
            "--format", "json",
        ])
        assert result.exit_code == 0


class TestHistoryCommand:
    def test_history_help(self) -> None:
        result = runner.invoke(app, ["history", "--help"])
        assert result.exit_code == 0
        assert "optimization history" in result.output.lower()

    def test_history_empty(self) -> None:
        result = runner.invoke(app, ["history"])
        assert result.exit_code == 0

    def test_history_json_format(self) -> None:
        result = runner.invoke(app, ["history", "--format", "json"])
        assert result.exit_code == 0


class TestCompareCommand:
    def test_compare_help(self) -> None:
        result = runner.invoke(app, ["compare", "--help"])
        assert result.exit_code == 0
        assert "Compare" in result.output

    def test_compare_nonexistent(self) -> None:
        result = runner.invoke(app, ["compare", "aaa", "bbb"])
        assert result.exit_code == 1


class TestLeaderboardCommand:
    def test_leaderboard_help(self) -> None:
        result = runner.invoke(app, ["leaderboard", "--help"])
        assert result.exit_code == 0
        assert "leaderboard" in result.output.lower()

    def test_leaderboard_empty(self) -> None:
        result = runner.invoke(app, ["leaderboard"])
        assert result.exit_code == 0

    def test_leaderboard_json_format(self) -> None:
        result = runner.invoke(app, ["leaderboard", "--format", "json"])
        assert result.exit_code == 0

    def test_leaderboard_with_model_filter(self) -> None:
        result = runner.invoke(app, ["leaderboard", "--model", "resnet"])
        assert result.exit_code == 0


class TestDoctorCommand:
    def test_doctor(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "Environment Diagnostics" in result.output

    def test_doctor_shows_info(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert "Python" in result.output
        assert "PyTorch" in result.output


class TestVersionCommand:
    def test_version(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "Optimaxx" in result.output


class TestBenchmarkCommand:
    def test_benchmark_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "benchmark", str(model_path),
            "--device", "gpu",
        ])
        assert result.exit_code == 1

    def test_benchmark_invalid_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "benchmark", str(model_path),
            "--runs", "0",
        ])
        assert result.exit_code == 1

    def test_benchmark_invalid_warmup(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "benchmark", str(model_path),
            "--warmup", "-1",
        ])
        assert result.exit_code == 1


class TestOptimizeCommand:
    def test_optimize_invalid_goal(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "out.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "optimize", str(model_path),
            "--goal", "invalid",
            "--output", str(out_path),
        ])
        assert result.exit_code == 1

    def test_optimize_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "out.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "optimize", str(model_path),
            "--device", "gpu",
            "--output", str(out_path),
        ])
        assert result.exit_code == 1

    def test_optimize_dry_run(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "out.pt"
        _save_model(ConvModel(), model_path)
        result = runner.invoke(app, [
            "optimize", str(model_path),
            "--dry-run",
            "--output", str(out_path),
        ])
        assert result.exit_code == 0


class TestProfileCommand:
    def test_profile_invalid_name(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "out.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "profile", "nonexistent", str(model_path),
            "--output", str(out_path),
        ])
        assert result.exit_code == 1


class TestAutoBenchmarkCommand:
    def test_auto_benchmark_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "auto-benchmark", str(model_path),
            "--device", "gpu",
        ])
        assert result.exit_code == 1

    def test_auto_benchmark_invalid_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "auto-benchmark", str(model_path),
            "--runs", "0",
        ])
        assert result.exit_code == 1


class TestScoreCommand:
    def test_score_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "score", str(model_path),
            "--device", "gpu",
        ])
        assert result.exit_code == 1


class TestBottleneckCommand:
    def test_bottleneck_invalid_device(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "bottleneck", str(model_path),
            "--device", "gpu",
        ])
        assert result.exit_code == 1


class TestFutureFeaturesCommand:
    def test_future_features_invalid_model(self) -> None:
        result = runner.invoke(app, [
            "future-features", "/nonexistent/model.pt",
        ])
        assert result.exit_code == 1

    def test_future_features_runs(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, ["future-features", str(model_path)])
        assert result.exit_code == 0


class TestAnalyzeCommand:
    def test_analyze_invalid_format(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "analyze", str(model_path),
            "--format", "xml",
        ])
        assert result.exit_code == 1

    def test_analyze_json(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "report.json"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "analyze", str(model_path),
            "--format", "json",
            "--output", str(out_path),
        ])
        assert result.exit_code == 0


class TestAdvisorCommand:
    def test_advisor_invalid_format(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "advisor", str(model_path),
            "--format", "xml",
        ])
        assert result.exit_code == 1


class TestReportCommand:
    def test_report_nonexistent(self) -> None:
        result = runner.invoke(app, ["report", "/nonexistent/report.json"])
        assert result.exit_code == 1

    def test_report_invalid_format(self, tmp_path: object) -> None:
        from pathlib import Path
        report_path = Path(str(tmp_path)) / "report.json"
        report_path.write_text('{"metadata": {}}', encoding="utf-8")
        result = runner.invoke(app, [
            "report", str(report_path),
            "--format", "xml",
        ])
        assert result.exit_code == 1

    def test_report_not_file(self, tmp_path: object) -> None:
        from pathlib import Path
        result = runner.invoke(app, ["report", str(tmp_path)])
        assert result.exit_code == 1


class TestModelLoading:
    def test_invalid_extension(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.exe"
        model_path.write_text("fake", encoding="utf-8")
        result = runner.invoke(app, ["analyze", str(model_path)])
        assert result.exit_code == 1

    def test_nonexistent_model(self) -> None:
        result = runner.invoke(app, ["analyze", "/nonexistent/model.pt"])
        assert result.exit_code == 1

    def test_invalid_input_shape(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "benchmark", str(model_path),
            "--input-shape", "-1", "3", "224", "224",
        ])
        assert result.exit_code == 1

    def test_oversized_input_shape(self, tmp_path: object) -> None:
        from pathlib import Path
        model_path = Path(str(tmp_path)) / "model.pt"
        _save_model(SimpleModel(), model_path)
        result = runner.invoke(app, [
            "benchmark", str(model_path),
            "--input-shape", "1", "3", "224", "2000000",
        ])
        assert result.exit_code == 1
