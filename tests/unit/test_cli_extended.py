"""Extended tests for the CLI including new commands."""

from importlib.metadata import entry_points

from typer.testing import CliRunner

from optimax.cli.main import app

runner = CliRunner()


class TestCLINewCommands:
    """Test suite for new CLI commands."""

    def test_version(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "Optimaxx version" in result.output

    def test_backward_compatible_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Optimaxx" in result.output

    def test_entry_points_registered(self) -> None:
        eps = entry_points()
        console_scripts = eps.select(group="console_scripts")
        names = {ep.name for ep in console_scripts}
        assert "optimaxx" in names
        assert "optimax" in names

    def test_doctor(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "Optimaxx Environment Diagnostics" in result.output

    def test_doctor_shows_hardware(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "CPU" in result.output
        assert "RAM" in result.output

    def test_advisor_help(self) -> None:
        result = runner.invoke(app, ["advisor", "--help"])
        assert result.exit_code == 0
        assert "advisor" in result.output.lower()

    def test_auto_benchmark_help(self) -> None:
        result = runner.invoke(app, ["auto-benchmark", "--help"])
        assert result.exit_code == 0
        assert "auto-benchmark" in result.output.lower()

    def test_score_help(self) -> None:
        result = runner.invoke(app, ["score", "--help"])
        assert result.exit_code == 0
        assert "score" in result.output.lower()

    def test_bottleneck_help(self) -> None:
        result = runner.invoke(app, ["bottleneck", "--help"])
        assert result.exit_code == 0
        assert "bottleneck" in result.output.lower()

    def test_future_features_help(self) -> None:
        result = runner.invoke(app, ["future-features", "--help"])
        assert result.exit_code == 0
        assert "future-features" in result.output.lower()

    def test_profile_help(self) -> None:
        result = runner.invoke(app, ["profile", "--help"])
        assert result.exit_code == 0
        assert "profile" in result.output.lower()

    def test_analyze_help(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        assert result.exit_code == 0

    def test_optimize_help(self) -> None:
        result = runner.invoke(app, ["optimize", "--help"])
        assert result.exit_code == 0

    def test_report_help(self) -> None:
        result = runner.invoke(app, ["report", "--help"])
        assert result.exit_code == 0

    def test_benchmark_help(self) -> None:
        result = runner.invoke(app, ["benchmark", "--help"])
        assert result.exit_code == 0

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

    def test_analyze_help_returns_ok(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        assert result.exit_code == 0

    def test_benchmark_help_returns_ok(self) -> None:
        result = runner.invoke(app, ["benchmark", "--help"])
        assert result.exit_code == 0

    def test_optimize_help_returns_ok(self) -> None:
        result = runner.invoke(app, ["optimize", "--help"])
        assert result.exit_code == 0

    def test_report_help_returns_ok(self) -> None:
        result = runner.invoke(app, ["report", "--help"])
        assert result.exit_code == 0

    def test_profile_unknown(self) -> None:
        result = runner.invoke(app, ["profile", "nonexistent", "nonexistent.pt", "--output", "out.pt"])
        assert result.exit_code == 1
        assert "Unknown profile" in result.output or "nonexistent" in result.output
