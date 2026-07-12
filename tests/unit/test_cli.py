"""Tests for the CLI."""

from typer.testing import CliRunner

from optimax.cli.main import app

runner = CliRunner()


class TestCLI:
    """Test suite for the CLI."""

    def test_doctor(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "Optimaxx Environment Diagnostics" in result.output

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

    def test_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Optimaxx" in result.output

    def test_analyze_help(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        assert "analyze" in result.output or result.exit_code == 0

    def test_benchmark_help(self) -> None:
        result = runner.invoke(app, ["benchmark", "--help"])
        assert "benchmark" in result.output or result.exit_code == 0

    def test_optimize_help(self) -> None:
        result = runner.invoke(app, ["optimize", "--help"])
        assert "optimize" in result.output or result.exit_code == 0

    def test_report_help(self) -> None:
        result = runner.invoke(app, ["report", "--help"])
        assert "report" in result.output or result.exit_code == 0
