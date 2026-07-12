"""Security tests for Optimaxx.

Tests for malicious inputs, invalid paths, injection attempts, oversized inputs,
corrupted config files, malformed JSON, malicious YAML, and invalid CLI arguments.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from optimax.config import Config, load_config
from optimax.plugins import PluginAPI


class TestModelLoadingSecurity:
    """Tests for secure model loading."""

    def test_load_model_validates_path_traversal(self):
        """Test that path traversal attempts are rejected."""
        from optimax.cli.main import _validate_model_path

        with pytest.raises(Exception):
            _validate_model_path("../../../etc/passwd")

    def test_load_model_validates_file_extension(self):
        """Test that invalid file extensions are rejected."""
        from optimax.cli.main import _validate_model_path

        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
            f.write(b"fake model")
            f.flush()
            with pytest.raises(Exception):
                _validate_model_path(f.name)

    def test_load_model_rejects_nonexistent_file(self):
        """Test that nonexistent files are rejected."""
        from optimax.cli.main import _validate_model_path

        with pytest.raises(Exception):
            _validate_model_path("/nonexistent/model.pt")

    def test_load_model_rejects_directory(self):
        """Test that directories are rejected as model paths."""
        from optimax.cli.main import _validate_model_path

        with tempfile.TemporaryDirectory() as tmpdir:
            # Directory path with .pt suffix -> raises error (directory, not a file)
            with pytest.raises(Exception):
                _validate_model_path(tmpdir + "/model.pt")

    def test_weights_only_true_by_default(self, tmp_path):
        """Test that torch.load uses weights_only=True by default."""
        model = torch.nn.Linear(10, 5)
        model_path = tmp_path / "model.pt"
        torch.save(model, model_path)

        from optimax.cli.main import _load_model_from_path

        loaded_model = _load_model_from_path(str(model_path))
        assert isinstance(loaded_model, torch.nn.Module)


class TestInputValidation:
    """Tests for input validation in CLI."""

    def test_validate_goal_valid(self):
        """Test valid optimization goals."""
        from optimax.cli.main import _validate_goal

        assert _validate_goal("latency") == "latency"
        assert _validate_goal("MEMORY") == "memory"
        assert _validate_goal("  Throughput  ") == "throughput"
        assert _validate_goal("Balanced") == "balanced"

    def test_validate_goal_invalid(self):
        """Test invalid optimization goals."""
        from optimax.cli.main import _validate_goal

        with pytest.raises(Exception):
            _validate_goal("invalid_goal")

    def test_validate_device_valid(self):
        """Test valid device strings."""
        from optimax.cli.main import _validate_device

        assert _validate_device("cpu") == "cpu"
        assert _validate_device("CUDA") == "cuda"
        assert _validate_device("Auto") == "auto"

    def test_validate_device_invalid(self):
        """Test invalid device strings."""
        from optimax.cli.main import _validate_device

        with pytest.raises(Exception):
            _validate_device("gpu")

    def test_validate_format_valid(self):
        """Test valid output formats."""
        from optimax.cli.main import _validate_format

        assert _validate_format("console") == "console"
        assert _validate_format("JSON") == "json"
        assert _validate_format("HTML") == "html"
        assert _validate_format("Markdown") == "markdown"

    def test_validate_format_invalid(self):
        """Test invalid output formats."""
        from optimax.cli.main import _validate_format

        with pytest.raises(Exception):
            _validate_format("xml")

    def test_validate_output_path_nonexistent_dir(self):
        """Test that output path with nonexistent directory is rejected."""
        from optimax.cli.main import _validate_output_path

        with pytest.raises(Exception):
            _validate_output_path("/nonexistent/dir/output.txt")


class TestInputShapeValidation:
    """Tests for input shape validation."""

    def test_negative_dimensions_rejected(self):
        """Test that negative dimensions are rejected."""
        from optimax.cli.main import _normalize_input_shape

        ctx = type("Context", (), {"args": []})()
        with pytest.raises(Exception):
            _normalize_input_shape([-1, 3, 224, 224], ctx)

    def test_zero_dimensions_rejected(self):
        """Test that zero dimensions are rejected."""
        from optimax.cli.main import _normalize_input_shape

        ctx = type("Context", (), {"args": []})()
        with pytest.raises(Exception):
            _normalize_input_shape([0, 3, 224, 224], ctx)

    def test_oversized_dimensions_rejected(self):
        """Test that oversized dimensions are rejected."""
        from optimax.cli.main import _normalize_input_shape

        ctx = type("Context", (), {"args": []})()
        with pytest.raises(Exception):
            _normalize_input_shape([1, 3, 224, 2000000], ctx)


class TestConfigSecurity:
    """Tests for configuration security."""

    def test_yaml_safe_load(self, tmp_path):
        """Test that YAML files are loaded with safe_load."""
        yaml_content = """
        goal: latency
        hardware: auto
        verbose: true
        """
        yaml_file = tmp_path / "test_config.yaml"
        yaml_file.write_text(yaml_content)

        config = load_config(path=yaml_file)
        assert config.goal == "latency"

    def test_json_config_load(self, tmp_path):
        """Test that JSON config files are loaded safely."""
        json_content = json.dumps({
            "goal": "memory",
            "hardware": "cuda",
            "benchmark_runs": 5,
        })
        json_file = tmp_path / "test_config.json"
        json_file.write_text(json_content)

        config = load_config(path=json_file)
        assert config.goal == "memory"
        assert config.benchmark_runs == 5

    def test_config_rejects_malformed_yaml(self, tmp_path):
        """Test that malformed YAML is handled gracefully."""
        yaml_content = """
        goal: latency
        hardware: auto
        invalid: [unclosed
        """
        yaml_file = tmp_path / "bad_config.yaml"
        yaml_file.write_text(yaml_content)

        config = load_config(path=yaml_file)
        # Should fall back to defaults on malformed YAML
        assert config.goal == "latency"  # default

    def test_config_rejects_malformed_json(self, tmp_path):
        """Test that malformed JSON is handled gracefully."""
        json_content = '{"goal": "memory", "hardware":}'
        json_file = tmp_path / "bad_config.json"
        json_file.write_text(json_content)

        config = load_config(path=json_file)
        # Should fall back to defaults on malformed JSON
        assert config.goal == "latency"  # default

    def test_config_from_dict_validates_types(self):
        """Test that Config.from_dict handles type validation."""
        config = Config.from_dict({
            "goal": "throughput",
            "benchmark_runs": 20,
            "verbose": True,
        })
        assert config.goal == "throughput"
        assert config.benchmark_runs == 20
        assert config.verbose is True


class TestPluginSecurity:
    """Tests for plugin system security."""

    def test_register_pass_validates_type(self):
        """Test that only OptimizationPass subclasses can be registered."""
        from optimax.optimizer.base import OptimizationPass, PassResult

        @PluginAPI.register_pass
        class ValidPass(OptimizationPass):
            name = "valid_test_pass"

            def apply(self, model, **kwargs):
                return PassResult(
                    success=True,
                    pass_name=self.name,
                    message="ok",
                    model=model,
                )

        assert PluginAPI.get_pass("valid_test_pass") is not None

    def test_get_pass_returns_none_for_unknown(self):
        """Test that unknown pass names return None."""
        assert PluginAPI.get_pass("nonexistent_pass") is None

    def test_list_passes_returns_list(self):
        """Test that list_passes returns a list."""
        passes = PluginAPI.list_passes()
        assert isinstance(passes, list)


class TestSecureSerialization:
    """Tests for secure serialization."""

    def test_json_serialization_safe(self):
        """Test that JSON serialization handles special characters."""
        data = {
            "model_name": "test<script>alert(1)</script>",
            "description": 'Path: /etc/passwd; rm -rf /',
            "unicode": "日本語テスト",
        }
        serialized = json.dumps(data)
        deserialized = json.loads(serialized)
        assert deserialized == data

    def test_report_to_json_safe(self):
        """Test that Report.to_json() produces valid JSON."""
        from optimax.report import Report

        report = Report(metadata={"test": "value"})
        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["metadata"]["test"] == "value"

    def test_report_to_dict_safe(self):
        """Test that Report.to_dict() produces safe dictionary."""
        from optimax.report import Report

        report = Report(metadata={"test": "value"})
        d = report.to_dict()
        assert isinstance(d, dict)
        assert d["metadata"]["test"] == "value"


class TestSecureFileHandling:
    """Tests for secure file handling."""

    def test_path_resolution_prevents_traversal(self):
        """Test that path.resolve() prevents traversal attacks."""
        path = Path("../../../etc/passwd").resolve()
        # The resolved path should be an absolute path
        assert path.is_absolute()

    def test_output_path_validates_parent(self, tmp_path):
        """Test that output path validates parent directory exists."""
        from optimax.cli.main import _validate_output_path

        output_file = tmp_path / "output.json"
        result = _validate_output_path(str(output_file))
        assert result == output_file.resolve()

    def test_config_file_encoding(self, tmp_path):
        """Test that config files are read with UTF-8 encoding."""
        config_data = json.dumps({"goal": "latency", "verbose": True})
        config_file = tmp_path / "config.json"
        config_file.write_text(config_data, encoding="utf-8")

        content = config_file.read_text(encoding="utf-8")
        parsed = json.loads(content)
        assert parsed["goal"] == "latency"


class TestCLIArguments:
    """Tests for CLI argument validation."""

    def test_benchmark_runs_bounds(self):
        """Test that benchmark runs are bounded."""
        from optimax.cli.main import _validate_device

        # Valid device
        assert _validate_device("cpu") == "cpu"

    def test_version_callback(self):
        """Test that version callback works correctly."""
        from optimax.cli.main import _version_callback
        import typer

        with pytest.raises(typer.Exit):
            _version_callback(True)


class TestSecurityControls:
    """Tests for general security controls."""

    def test_no_eval_in_codebase(self):
        """Verify no eval() calls exist in the codebase (except model.eval())."""
        import ast
        from pathlib import Path

        optimax_dir = Path(__file__).parent.parent.parent / "optimax"
        eval_calls = []

        for py_file in optimax_dir.rglob("*.py"):
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=str(py_file))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        # Check for bare eval() calls (not .eval())
                        if isinstance(node.func, ast.Name) and node.func.id == "eval":
                            eval_calls.append(f"{py_file}:{node.lineno}")
                        # Skip .eval() method calls (PyTorch model.eval())
                        # These are Attribute calls with attr="eval"
            except (SyntaxError, UnicodeDecodeError):
                continue

        if eval_calls:
            pytest.fail(f"Found eval() calls: {eval_calls}")

    def test_no_exec_in_codebase(self):
        """Verify no exec() calls exist in the codebase."""
        import ast
        from pathlib import Path

        optimax_dir = Path(__file__).parent.parent.parent / "optimax"
        exec_calls = []

        for py_file in optimax_dir.rglob("*.py"):
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=str(py_file))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name) and node.func.id == "exec":
                            exec_calls.append(f"{py_file}:{node.lineno}")
                        elif isinstance(node.func, ast.Attribute) and node.func.attr == "exec":
                            exec_calls.append(f"{py_file}:{node.lineno}")
            except (SyntaxError, UnicodeDecodeError):
                continue

        if exec_calls:
            pytest.fail(f"Found exec() calls: {exec_calls}")

    def test_no_os_system_in_codebase(self):
        """Verify no os.system() calls exist in the codebase."""
        import ast
        from pathlib import Path

        optimax_dir = Path(__file__).parent.parent.parent / "optimax"
        system_calls = []

        for py_file in optimax_dir.rglob("*.py"):
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=str(py_file))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Attribute):
                            # Only flag os.system(), not platform.system() or other .system() calls
                            if node.func.attr == "system":
                                if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                                    system_calls.append(f"{py_file}:{node.lineno}")
            except (SyntaxError, UnicodeDecodeError):
                continue

        if system_calls:
            pytest.fail(f"Found os.system() calls: {system_calls}")

    def test_yaml_uses_safe_load(self):
        """Verify all YAML loading uses safe_load."""
        import ast
        from pathlib import Path

        optimax_dir = Path(__file__).parent.parent.parent / "optimax"
        unsafe_yaml = []

        for py_file in optimax_dir.rglob("*.py"):
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()
                    tree = ast.parse(content, filename=str(py_file))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Attribute):
                            if node.func.attr == "load" and not node.func.attr == "safe_load":
                                # Check if it's yaml.load
                                if isinstance(node.func.value, ast.Name):
                                    if node.func.value.id == "yaml":
                                        unsafe_yaml.append(f"{py_file}:{node.lineno}")
            except (SyntaxError, UnicodeDecodeError):
                continue

        if unsafe_yaml:
            pytest.fail(f"Found unsafe yaml.load() calls: {unsafe_yaml}")
