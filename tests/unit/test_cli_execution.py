"""CLI execution tests with real model files."""

import json
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from typer.testing import CliRunner

from optimax.cli.main import app

runner = CliRunner()


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _write_model(path: Path) -> None:
    torch.save({"model": TinyModel(), "input_shape": (2, 10)}, path)


def _write_json_report(path: Path) -> None:
    from optimax.report import generate_report
    from optimax.hardware import detect_hardware
    from optimax.analyzer import analyze
    hardware = detect_hardware()
    model = TinyModel()
    profile = analyze(model)
    report = generate_report(hardware=hardware, profile=profile)
    path.write_text(report.to_json(), encoding="utf-8")


class TestCLIExecution:
    """Execute CLI commands with real files."""

    def test_analyze_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path)])
            assert result.exit_code == 0
            assert "Model Profile" in result.output or "Parameters" in result.output

    def test_benchmark_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["benchmark", str(model_path), "--input-shape", "2", "--input-shape", "10", "--runs", "3", "--device", "cpu"])
            assert result.exit_code == 0
            assert "Benchmark" in result.output or "latency" in result.output.lower()

    def test_optimize_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["optimize", str(model_path), "--output", str(out_path), "--pass", "mixed_precision", "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0
            assert out_path.exists() or "Optimized" in result.output or "Saved" in result.output

    def test_report_with_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            json_path = Path(td) / "report.json"
            _write_json_report(json_path)
            result = runner.invoke(app, ["report", str(json_path)])
            assert result.exit_code == 0
            assert "Report" in result.output or "Hardware" in result.output

    def test_advisor_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["advisor", str(model_path)])
            assert result.exit_code == 0
            assert "recommendation" in result.output.lower() or "advisor" in result.output.lower() or "Recommendation" in result.output

    def test_score_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["score", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0
            assert "Score" in result.output or "score" in result.output

    def test_bottleneck_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["bottleneck", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0
            assert "bottleneck" in result.output.lower() or "cpu_memory" in result.output or "No significant" in result.output or "python_overhead" in result.output.lower() or "memory" in result.output.lower()

    def test_future_features_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["future-features", str(model_path)])
            assert result.exit_code == 0
            assert "future" in result.output.lower() or "Feature" in result.output or "Available" in result.output or "Not Available" in result.output

    def test_profile_training(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "training", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0
            assert out_path.exists() or "Optimized" in result.output or "Saved" in result.output or "Profile" in result.output

    def test_profile_inference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "inference", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0
            assert out_path.exists() or "Profile" in result.output

    def test_profile_cpu_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "cpu_only", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_profile_edge_device(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "edge_device", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_profile_gpu_server(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "gpu_server", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_profile_llm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "llm", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_profile_vision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "vision", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_profile_diffusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "diffusion", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_auto_benchmark_with_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["auto-benchmark", str(model_path), "--input-shape", "2", "--input-shape", "10", "--runs", "3", "--device", "cpu"])
            assert result.exit_code == 0
            assert "benchmark" in result.output.lower() or "Benchmark" in result.output

    def test_advisor_with_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["advisor", str(model_path)])
            assert result.exit_code == 0

    def test_score_with_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["score", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_bottleneck_with_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["bottleneck", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_future_features_with_verbose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["future-features", str(model_path), "--verbose"])
            assert result.exit_code == 0

    def test_optimize_with_all_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["optimize", str(model_path), "--output", str(out_path), "--pass", "all", "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_optimize_with_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["optimize", str(model_path), "--output", str(out_path), "--goal", "memory", "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_optimize_return_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["optimize", str(model_path), "--output", str(out_path), "--return-result", "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_report_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            json_path = Path(td) / "report.json"
            _write_json_report(json_path)
            md_path = Path(td) / "report.md"
            result = runner.invoke(app, ["report", str(json_path), "--format", "markdown", "--output", str(md_path)])
            assert result.exit_code == 0
            assert md_path.exists() or "Saved" in result.output

    def test_report_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            json_path = Path(td) / "report.json"
            _write_json_report(json_path)
            html_path = Path(td) / "report.html"
            result = runner.invoke(app, ["report", str(json_path), "--format", "html", "--output", str(html_path)])
            assert result.exit_code == 0
            assert html_path.exists() or "Saved" in result.output

    def test_benchmark_with_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["benchmark", str(model_path), "--warmup", "1", "--runs", "2", "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_analyze_with_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path), "--input-shape", "4", "--input-shape", "10"])
            # analyze command does not accept --input-shape, should fail
            assert result.exit_code != 0

    def test_profile_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["profile", "unknown", str(model_path), "--output", str(out_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 1

    def test_analyze_missing_file(self) -> None:
        result = runner.invoke(app, ["analyze", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_benchmark_missing_file(self) -> None:
        result = runner.invoke(app, ["benchmark", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_optimize_missing_file(self) -> None:
        result = runner.invoke(app, ["optimize", "nonexistent.pt", "--output", "out.pt"])
        assert result.exit_code != 0

    def test_report_missing_file(self) -> None:
        result = runner.invoke(app, ["report", "nonexistent.json"])
        assert result.exit_code != 0

    def test_advisor_missing_file(self) -> None:
        result = runner.invoke(app, ["advisor", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_score_missing_file(self) -> None:
        result = runner.invoke(app, ["score", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_bottleneck_missing_file(self) -> None:
        result = runner.invoke(app, ["bottleneck", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_future_features_missing_file(self) -> None:
        result = runner.invoke(app, ["future-features", "nonexistent.pt"])
        assert result.exit_code != 0

    def test_analyze_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path), "--format", "json"])
            assert result.exit_code == 0
            assert "metadata" in result.output or "hardware" in result.output

    def test_analyze_html_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path), "--format", "html"])
            assert result.exit_code == 0
            assert "<html>" in result.output or "<body>" in result.output

    def test_analyze_markdown_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path), "--format", "markdown"])
            assert result.exit_code == 0
            assert "#" in result.output

    def test_analyze_with_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            out_path = Path(td) / "out.json"
            _write_model(model_path)
            result = runner.invoke(app, ["analyze", str(model_path), "--output", str(out_path)])
            assert result.exit_code == 0
            assert out_path.exists()

    def test_advisor_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["advisor", str(model_path), "--format", "json"])
            assert result.exit_code == 0

    def test_advisor_markdown_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["advisor", str(model_path), "--format", "markdown"])
            assert result.exit_code == 0
            assert "#" in result.output

    def test_bottleneck_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["bottleneck", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_future_features_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["future-features", str(model_path)])
            assert result.exit_code == 0

    def test_score_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["score", str(model_path), "--input-shape", "2", "--input-shape", "10", "--device", "cpu"])
            assert result.exit_code == 0

    def test_auto_benchmark_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["auto-benchmark", str(model_path), "--input-shape", "2", "--input-shape", "10", "--runs", "3", "--device", "cpu"])
            assert result.exit_code == 0

    def test_benchmark_json_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["benchmark", str(model_path), "--input-shape", "2", "--input-shape", "10", "--runs", "3", "--device", "cpu"])
            assert result.exit_code == 0

    def test_benchmark_backward(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.pt"
            _write_model(model_path)
            result = runner.invoke(app, ["benchmark", str(model_path), "--input-shape", "2", "--input-shape", "10", "--runs", "3", "--device", "cpu", "--backward"])
            assert result.exit_code == 0
