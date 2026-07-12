"""Shared CLI runtime helpers for Optimaxx.

This module keeps CLI error formatting, path validation, model loading, and
input-shape inference in one place so every command can behave consistently.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import typer
from rich.console import Console
from rich.panel import Panel

logger = logging.getLogger(__name__)

_SUPPORTED_MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors"}
_DEFAULT_CONV_SPATIAL = {1: (1024,), 2: (224, 224), 3: (64, 64, 64)}


@dataclass
class CLIError(Exception):
    """A user-facing CLI error rendered as a Rich panel."""

    title: str
    reason: str
    hint: str = ""
    details: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    exit_code: int = 1
    internal: bool = False
    error_id: str = ""

    def __str__(self) -> str:
        return self.reason


class UnsupportedModelError(CLIError):
    """Raised when a checkpoint cannot be used directly by the CLI."""


def _console() -> Console:
    return Console(stderr=True, highlight=False)


def _bullet_lines(items: Iterable[str]) -> list[str]:
    return [f"• {item}" for item in items if item]


def render_cli_error(error: CLIError) -> None:
    """Render a user-facing CLI error as a Rich panel."""
    title = error.title
    lines: list[str] = [f"[bold red]✗ {title}[/bold red]", "", f"[bold]Reason:[/bold] {error.reason}"]

    if error.hint:
        lines.extend(["", "[bold]Hint:[/bold]", error.hint])

    if error.details:
        lines.extend(["", "[bold]Details:[/bold]"])
        lines.extend(_bullet_lines(error.details))

    if error.suggestions:
        lines.extend(["", "[bold]Suggestions:[/bold]"])
        lines.extend(_bullet_lines(error.suggestions))

    if error.internal:
        lines.extend(
            [
                "",
                f"[bold]Error ID:[/bold] {error.error_id}",
                "",
                "Please report this issue on GitHub.",
            ]
        )

    _console().print(Panel("\n".join(lines), border_style="red", expand=False))


def handle_cli_exception(exc: Exception) -> CLIError:
    """Convert an exception into a user-friendly CLIError."""
    if isinstance(exc, CLIError):
        return exc

    if isinstance(exc, FileNotFoundError):
        return CLIError(
            title="File not found",
            reason=str(exc),
            hint="Check the filename, use an absolute path, and confirm the file exists.",
        )

    if isinstance(exc, PermissionError):
        return CLIError(
            title="Permission denied",
            reason=str(exc),
            hint="Check file permissions or try running the command from a writable directory.",
        )

    message = str(exc)
    if "mat1 and mat2 shapes cannot be multiplied" in message or "size mismatch" in message:
        return CLIError(
            title="Benchmark failed",
            reason="Input shape mismatch",
            hint="Use optimaxx benchmark model.pt --input-shape 1 10",
            details=[message],
        )

    if "could not infer input shape" in message.lower():
        return CLIError(
            title="Could not infer input shape",
            reason=message,
            hint="Provide --input-shape manually for this model.",
        )

    error_id = uuid.uuid4().hex[:8]
    logger.exception("Optimaxx internal error %s", error_id, exc_info=exc)
    return CLIError(
        title="Optimaxx Internal Error",
        reason="An unexpected error occurred.",
        details=[message],
        internal=True,
        error_id=error_id,
    )


def cli_command(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a Typer command with consistent error handling."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except typer.Exit:
            raise
        except Exception as exc:  # pragma: no cover - exercised through CLI tests
            render_cli_error(handle_cli_exception(exc))
            raise typer.Exit(code=1)

    wrapper.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    return wrapper


def validate_existing_file(path: str, *, label: str = "File") -> Path:
    """Validate that a file exists and is readable."""
    candidate = Path(path).expanduser()
    if not candidate.exists() or not candidate.is_file():
        raise CLIError(
            title=f"{label} not found",
            reason=f"Looked for:\n{path}\n\nCurrent directory:\n{Path.cwd()}",
            suggestions=["check filename", "use absolute path", "run dir"],
        )
    return candidate.resolve()


def validate_model_path(path: str) -> Path:
    """Validate a model path before loading."""
    candidate = Path(path).expanduser()
    if not candidate.exists():
        raise CLIError(
            title="Model not found",
            reason=f"Looked for:\n{path}\n\nCurrent directory:\n{Path.cwd()}",
            suggestions=["check filename", "use absolute path", "run dir"],
        )
    if candidate.is_dir():
        raise CLIError(
            title="Model not found",
            reason=f"{path} is a directory, not a model file.",
            suggestions=["point to a .pt/.pth/.ckpt file instead"],
        )
    if candidate.suffix.lower() not in _SUPPORTED_MODEL_SUFFIXES:
        raise CLIError(
            title="Unsupported model extension",
            reason=f"Unsupported model file extension: {candidate.suffix or '(none)'}",
            hint="Use .pt, .pth, .ckpt, or .safetensors.",
        )
    return candidate.resolve()


def validate_output_path(path: str, *, overwrite: bool = False) -> Path:
    """Validate an output path before writing."""
    candidate = Path(path).expanduser()
    parent = candidate.parent if candidate.parent != Path("") else Path.cwd()
    if not parent.exists():
        raise CLIError(
            title="Invalid output path",
            reason=f"Parent directory does not exist: {parent}",
            hint="Create the directory first or choose an existing output folder.",
        )
    if candidate.exists() and not overwrite:
        raise CLIError(
            title="Output file already exists",
            reason=f"{candidate} already exists.",
            hint="Use --overwrite or choose a new output path.",
        )
    if not os.access(parent, os.W_OK):
        raise CLIError(
            title="Permission denied",
            reason=f"Cannot write to {parent}",
            hint="Choose a writable directory or adjust permissions.",
        )
    return candidate.resolve()


def validate_shape(values: Iterable[int]) -> tuple[int, ...]:
    """Validate that all input-shape dimensions are positive integers."""
    shape = tuple(int(v) for v in values)
    if not shape or any(dim <= 0 for dim in shape):
        raise CLIError(
            title="Invalid input shape",
            reason="Input shape dimensions must be positive integers.",
            hint="Example: --input-shape 1 3 224 224",
        )
    return shape


def _first_leaf_module(model: Any) -> Any:
    for name, module in model.named_modules():
        if name and not any(module.children()):
            return module
    return None


def describe_first_layer(module: Any) -> str:
    """Return a compact first-layer description for user-facing messages."""
    if module is None:
        return "No leaf layers detected"
    if hasattr(module, "in_features"):
        return f"{module.__class__.__name__}(in_features={getattr(module, 'in_features')})"
    if hasattr(module, "in_channels"):
        return f"{module.__class__.__name__}(in_channels={getattr(module, 'in_channels')})"
    return repr(module)


def infer_input_shape(model: Any) -> Optional[tuple[int, ...]]:
    """Infer a default input shape from the model's first layer."""
    first = _first_leaf_module(model)
    if first is None:
        return None

    if hasattr(first, "in_features"):
        return (1, int(getattr(first, "in_features")))

    if hasattr(first, "in_channels"):
        channels = int(getattr(first, "in_channels"))
        if first.__class__.__name__ == "Conv1d":
            return (1, channels, *_DEFAULT_CONV_SPATIAL[1])
        if first.__class__.__name__ == "Conv3d":
            return (1, channels, *_DEFAULT_CONV_SPATIAL[3])
        return (1, channels, *_DEFAULT_CONV_SPATIAL[2])

    return None


def make_dummy_input(model: Any, device: Any, input_shape: Optional[Iterable[int]] = None):
    """Create a dummy input tensor, inferring a shape when needed."""
    import torch

    if input_shape is not None:
        shape = validate_shape(input_shape)
        return torch.randn(*shape, device=device)

    inferred = infer_input_shape(model)
    if inferred is None:
        first = describe_first_layer(_first_leaf_module(model))
        raise CLIError(
            title="Could not infer input shape",
            reason="The model does not expose enough shape information for automatic benchmarking.",
            details=[f"First layer: {first}", "Please provide: optimaxx benchmark model.pt --input-shape 1 10"],
        )
    return torch.randn(*inferred, device=device)


def load_model(path: str) -> Any:
    """Load a model/checkpoint from disk with friendly fallbacks."""
    import torch

    candidate = validate_model_path(path)
    suffix = candidate.suffix.lower()

    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file  # type: ignore
        except Exception as exc:
            raise CLIError(
                title="Unsupported model checkpoint",
                reason="safetensors support is not installed.",
                hint="Install the optional safetensors package or export a TorchScript/.pt model.",
            ) from exc
        return load_file(str(candidate))

    loaders: list[tuple[str, Callable[[], Any]]] = [
        ("TorchScript", lambda: torch.jit.load(str(candidate), map_location="cpu")),
        (
            "PyTorch checkpoint",
            lambda: torch.load(str(candidate), map_location="cpu", weights_only=False),
        ),
    ]

    errors: list[str] = []
    loaded: Any = None
    for _, loader in loaders:
        try:
            loaded = loader()
            break
        except Exception as exc:
            errors.append(str(exc))

    if loaded is None:
        raise CLIError(
            title="Unsupported model checkpoint",
            reason="Optimaxx could not load this file as a TorchScript model or PyTorch checkpoint.",
            details=errors[:3],
            hint="Export a TorchScript model, a full nn.Module checkpoint, or provide the original model class.",
        )

    if isinstance(loaded, torch.jit.ScriptModule):
        return loaded

    if isinstance(loaded, torch.nn.Module):
        return loaded

    if isinstance(loaded, dict):
        for key in ("model", "module", "net", "model_obj"):
            value = loaded.get(key)
            if isinstance(value, torch.nn.Module):
                return value

        state_dict = loaded.get("state_dict") or loaded.get("model_state_dict")
        if isinstance(state_dict, dict):
            raise UnsupportedModelError(
                title="Unsupported model checkpoint",
                reason="This checkpoint contains only weights/state_dict, not an instantiated model.",
                hint="Load the model class in Python, then re-save the full nn.Module or export TorchScript.",
                details=[f"Detected keys: {', '.join(sorted(map(str, loaded.keys())))}"],
            )

        if all(hasattr(value, "shape") for value in loaded.values()):
            raise UnsupportedModelError(
                title="Unsupported model checkpoint",
                reason="This file appears to be a tensor-only state dictionary.",
                hint="Provide the model definition or convert the model to TorchScript before using the CLI.",
            )

    raise UnsupportedModelError(
        title="Unsupported model checkpoint",
        reason=f"Loaded object type is not supported: {type(loaded).__name__}",
        hint="Use a TorchScript model or a saved nn.Module object.",
    )



