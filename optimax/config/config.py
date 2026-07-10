"""Configuration management for Optimax."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import toml
import yaml

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Config:
    """Optimax configuration container.

    Attributes:
        goal: Optimization goal (e.g., 'latency', 'memory', 'throughput').
        hardware: Hardware target ('auto' or specific identifier).
        backend: Optional backend preference (e.g., 'torch.compile', 'onnx', 'tensorrt').
        precision: Default precision mode ('fp32', 'fp16', 'bf16', 'int8').
        passes: List of optimization pass names to apply.
        verbose: Enable verbose logging.
        debug: Enable debug mode.
        report_formats: Output formats for reports.
        benchmark_runs: Number of benchmark runs.
        warmup_runs: Number of warmup runs before benchmarking.
        custom: Arbitrary custom configuration values.
    """

    goal: str = "latency"
    hardware: str = "auto"
    backend: Optional[str] = None
    precision: str = "fp32"
    passes: list[str] = field(default_factory=list)
    verbose: bool = False
    debug: bool = False
    report_formats: list[str] = field(default_factory=lambda: ["console"])
    benchmark_runs: int = 10
    warmup_runs: int = 3
    validation_tolerance: dict[str, float] = field(default_factory=lambda: {"rtol": 1e-3, "atol": 1e-4})
    custom: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Create a Config from a dictionary.

        Args:
            data: Dictionary with configuration values.

        Returns:
            A Config instance.
        """
        known = {f.name for f in cls.__dataclass_fields__.values()}
        custom = {k: v for k, v in data.items() if k not in known}
        base = {k: v for k, v in data.items() if k in known}
        if custom:
            base["custom"] = custom
        return cls(**base)

    def merge(self, other: "Config") -> "Config":
        """Merge another Config into this one, preferring other for non-defaults.

        Args:
            other: Another Config instance.

        Returns:
            A new merged Config.
        """
        merged = {}
        for f in self.__dataclass_fields__:
            self_val = getattr(self, f)
            other_val = getattr(other, f)
            if f == "custom":
                merged[f] = {**self_val, **other_val}
            elif other_val != self.__dataclass_fields__[f].default:
                merged[f] = other_val
            else:
                merged[f] = self_val
        return Config(**merged)


def _load_pyproject_toml(path: Path) -> Optional[dict[str, Any]]:
    """Load Optimax configuration from a pyproject.toml file.

    Args:
        path: Path to pyproject.toml.

    Returns:
        Dictionary of config values, or None if not present.
    """
    try:
        data = toml.load(path)
        tool = data.get("tool", {})
        return tool.get("optimax")
    except Exception as e:
        logger.debug("Failed to load pyproject.toml: %s", e)
        return None


def _load_yaml(path: Path) -> Optional[dict[str, Any]]:
    """Load a YAML configuration file.

    Args:
        path: Path to YAML file.

    Returns:
        Dictionary of config values, or None on failure.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.debug("Failed to load YAML config: %s", e)
        return None


def _load_json(path: Path) -> Optional[dict[str, Any]]:
    """Load a JSON configuration file.

    Args:
        path: Path to JSON file.

    Returns:
        Dictionary of config values, or None on failure.
    """
    import json

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.debug("Failed to load JSON config: %s", e)
        return None


def load_config(
    path: Optional[Path] = None,
    env_prefix: str = "OPTIMAX_",
) -> Config:
    """Load Optimax configuration from files, environment, and defaults.

    Resolution order (later overrides earlier):
    1. Defaults
    2. pyproject.toml in current directory
    3. optimax.yaml or optimax.json in current directory
    4. Specified path
    5. Environment variables

    Args:
        path: Optional explicit config file path.
        env_prefix: Prefix for environment variable names.

    Returns:
        A Config instance.
    """
    config = Config()

    # 1. pyproject.toml
    cwd = Path.cwd()
    pyproject = cwd / "pyproject.toml"
    if pyproject.exists():
        data = _load_pyproject_toml(pyproject)
        if data:
            config = config.merge(Config.from_dict(data))

    # 2. optimax.yaml or optimax.json
    for filename in ("optimax.yaml", "optimax.yml", "optimax.json"):
        file_path = cwd / filename
        if file_path.exists():
            if filename.endswith(".json"):
                data = _load_json(file_path)
            else:
                data = _load_yaml(file_path)
            if data:
                config = config.merge(Config.from_dict(data))
            break

    # 3. Explicit path
    if path is not None:
        if path.suffix in (".yaml", ".yml"):
            data = _load_yaml(path)
        elif path.suffix == ".json":
            data = _load_json(path)
        else:
            data = _load_json(path)
        if data:
            config = config.merge(Config.from_dict(data))

    # 4. Environment variables
    env_config: dict[str, Any] = {}
    for key, value in os.environ.items():
        if key.startswith(env_prefix):
            config_key = key[len(env_prefix) :].lower()
            # Try to parse as bool/int/float/str
            if value.lower() in ("true", "1", "yes"):
                env_config[config_key] = True
            elif value.lower() in ("false", "0", "no"):
                env_config[config_key] = False
            else:
                try:
                    env_config[config_key] = int(value)
                except ValueError:
                    try:
                        env_config[config_key] = float(value)
                    except ValueError:
                        env_config[config_key] = value
    if env_config:
        config = config.merge(Config.from_dict(env_config))

    return config
