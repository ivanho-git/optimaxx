"""Tests for new CLI commands: generate-config, html-report, plugins."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from optimax.cli.main import app


runner = CliRunner()


class SimpleConvModel(nn.Module):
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


class TestGenerateConfigCommand:
    def test_generate_config_help(self) -> None:
        result = runner.invoke(app, ["generate-config", "--help"])
        assert result.exit_code == 0
        assert "Generate an optimized" in result.output

    def test_generate_config_invalid_device(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "config.yaml"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "generate-config", str(model_path),
            "--device", "gpu",
            "--output", str(out_path),
        ])
        assert result.exit_code == 1

    def test_generate_config_invalid_goal(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "config.yaml"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "generate-config", str(model_path),
            "--goal", "invalid",
            "--output", str(out_path),
        ])
        assert result.exit_code == 1

    def test_generate_config_runs(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "config.yaml"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "generate-config", str(model_path),
            "--device", "cpu",
            "--goal", "latency",
            "--output", str(out_path),
        ])
        assert result.exit_code == 0
        assert out_path.exists()

    def test_generate_config_json_format(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "config.json"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "generate-config", str(model_path),
            "--device", "cpu",
            "--goal", "memory",
            "--output", str(out_path),
            "--format", "json",
        ])
        assert result.exit_code == 0
        assert out_path.exists()


class TestHTMLReportCommand:
    def test_html_report_help(self) -> None:
        result = runner.invoke(app, ["html-report", "--help"])
        assert result.exit_code == 0
        assert "interactive HTML" in result.output

    def test_html_report_invalid_device(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "report.html"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "html-report", str(model_path),
            "--device", "gpu",
            "--output", str(out_path),
        ])
        assert result.exit_code == 1

    def test_html_report_runs(self, tmp_path: object) -> None:
        model_path = Path(str(tmp_path)) / "model.pt"
        out_path = Path(str(tmp_path)) / "report.html"
        _save_model(SimpleConvModel(), model_path)
        result = runner.invoke(app, [
            "html-report", str(model_path),
            "--device", "cpu",
            "--output", str(out_path),
        ])
        assert result.exit_code == 0
        assert out_path.exists()


class TestPluginsCommand:
    def test_plugins_help(self) -> None:
        result = runner.invoke(app, ["plugins", "--help"])
        assert result.exit_code == 0
        assert "plugin marketplace" in result.output.lower() or "marketplace" in result.output

    def test_plugins_invalid_action(self) -> None:
        result = runner.invoke(app, ["plugins", "invalid"])
        assert result.exit_code == 1

    def test_plugins_install_no_name(self) -> None:
        result = runner.invoke(app, ["plugins", "install"])
        assert result.exit_code == 1

    def test_plugins_uninstall_no_name(self) -> None:
        result = runner.invoke(app, ["plugins", "uninstall"])
        assert result.exit_code == 1
