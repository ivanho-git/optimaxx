"""Main CLI entrypoint for Optimax."""

from pathlib import Path
from typing import Optional

import torch
import typer

from optimax.analyzer import analyze
from optimax.benchmark import benchmark
from optimax.config import Config, load_config
from optimax.hardware import detect_hardware
from optimax.logging import setup_logging
from optimax.optimizer import optimize
from optimax.report import Report, generate_report

app = typer.Typer(help="Optimax: AI Model Optimization Framework")


def _load_model_from_path(path: str) -> torch.nn.Module:
    """Load a PyTorch model from a Python file or checkpoint.

    Args:
        path: Path to model file or checkpoint.

    Returns:
        A PyTorch model.
    """
    file_path = Path(path)
    if file_path.suffix in (".pt", ".pth", ".ckpt"):
        model = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(model, dict) and "model" in model:
            model = model["model"]
        if not isinstance(model, torch.nn.Module):
            raise typer.BadParameter(f"Loaded object from {path} is not a torch.nn.Module")
        return model
    # Attempt to import from a Python file
    raise typer.BadParameter(f"Unsupported model file format: {path}")


@app.command(name="analyze")
def analyze_command(
    model_path: str = typer.Argument(..., help="Path to the model file (.py, .pt, .pth)"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output report file path"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json, html, markdown"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    debug: bool = typer.Option(False, "--debug", help="Debug mode"),
) -> None:
    """Analyze a PyTorch model and print a report."""
    setup_logging(verbose=verbose, debug=debug)
    model = _load_model_from_path(model_path)
    profile = analyze(model)
    hardware = detect_hardware()
    report = generate_report(hardware=hardware, profile=profile)
    if format == "json":
        typer.echo(report.to_json())
    elif format == "html":
        typer.echo(report.to_html())
    elif format == "markdown":
        typer.echo(report.to_markdown())
    else:
        typer.echo(report.to_console())
    if output:
        Path(output).write_text(report.to_json(), encoding="utf-8")


@app.command(name="benchmark")
def benchmark_command(
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: list[int] = typer.Option([1, 3, 224, 224], "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    runs: int = typer.Option(10, "--runs", "-r", help="Number of benchmark runs"),
    warmup: int = typer.Option(3, "--warmup", "-w", help="Number of warmup runs"),
    backward: bool = typer.Option(False, "--backward", "-b", help="Include backward pass"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Benchmark a PyTorch model."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)
    input_shape_tuple = tuple(input_shape)
    input_fn = lambda: torch.randn(input_shape_tuple).to(device_obj)
    result = benchmark(
        model=model,
        input_fn=input_fn,
        device=device_obj,
        backward=backward,
        config=Config(benchmark_runs=runs, warmup_runs=warmup),
    )
    typer.echo(f"Mean forward latency: {result.profile.forward_latency.mean_ms:.3f} ms")
    typer.echo(f"Throughput: {result.profile.throughput:.2f} samples/sec")
    if result.profile.memory.peak_gpu_mb is not None:
        typer.echo(f"Peak GPU memory: {result.profile.memory.peak_gpu_mb:.2f} MB")


@app.command(name="optimize")
def optimize_command(
    model_path: str = typer.Argument(..., help="Path to the model file"),
    goal: str = typer.Option("latency", "--goal", "-g", help="Optimization goal: latency, memory, throughput, balanced"),
    output: str = typer.Option(..., "--output", "-o", help="Output optimized model path"),
    passes: Optional[list[str]] = typer.Option(None, "--pass", "-p", help="Optimization passes to apply"),
    input_shape: list[int] = typer.Option([1, 3, 224, 224], "--input-shape", "-s", help="Input shape for validation"),
    device: str = typer.Option("auto", "--device", "-d", help="Device for validation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    return_result: bool = typer.Option(False, "--return-result", help="Return full OptimizationResult as JSON"),
) -> None:
    """Optimize a PyTorch model and save the result."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)
    input_shape_tuple = tuple(input_shape)
    example_input = torch.randn(input_shape_tuple).to(device_obj)
    input_fn = lambda: torch.randn(input_shape_tuple).to(device_obj)
    result = optimize(
        model=model,
        goal=goal,
        hardware="auto",
        passes=passes,
        example_input=example_input,
        input_fn=input_fn,
        device=device_obj,
        return_full_result=return_result,
    )
    if return_result:
        import json as json_mod
        typer.echo(json_mod.dumps(result.to_dict(), indent=2, default=str))
    else:
        torch.save(result, output)
        typer.echo(f"Optimized model saved to {output}")


@app.command(name="report")
def report_command(
    input_path: str = typer.Argument(..., help="Path to a JSON report file"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json, html, markdown"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
) -> None:
    """Render a report from a JSON file."""
    import json as json_mod
    data = json_mod.loads(Path(input_path).read_text(encoding="utf-8"))
    # Reconstruct a simple report from JSON
    report = Report(metadata=data)
    if format == "json":
        text = report.to_json()
    elif format == "html":
        text = report.to_html()
    elif format == "markdown":
        text = report.to_markdown()
    else:
        text = report.to_console()
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        typer.echo(text)


@app.command(name="doctor")
def doctor_command() -> None:
    """Run diagnostics and print environment info."""
    hardware = detect_hardware()
    typer.echo("Optimax Environment Diagnostics")
    typer.echo("=" * 40)
    typer.echo(f"OS: {hardware.software.os} {hardware.software.os_version}")
    typer.echo(f"Python: {hardware.software.python_version}")
    typer.echo(f"PyTorch: {hardware.software.pytorch_version}")
    typer.echo(f"CUDA available: {hardware.has_cuda}")
    if hardware.software.cuda_version:
        typer.echo(f"CUDA version: {hardware.software.cuda_version}")
    typer.echo(f"ROCm available: {hardware.has_rocm}")
    typer.echo(f"Metal available: {hardware.has_metal}")
    typer.echo(f"TPU available: {hardware.has_tpu}")
    typer.echo(f"CPU: {hardware.cpu.brand} ({hardware.cpu.cores} cores, {hardware.cpu.threads} threads)")
    typer.echo(f"RAM: {hardware.memory.total_mb} MB total, {hardware.memory.available_mb} MB available")
    typer.echo(f"GPUs: {len(hardware.gpus)}")
    for gpu in hardware.gpus:
        typer.echo(f"  - {gpu.name} ({gpu.vram_total_mb} MB VRAM)")


if __name__ == "__main__":
    app()
