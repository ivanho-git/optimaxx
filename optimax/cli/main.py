"""Main CLI entrypoint for Optimaxx.

Provides a Typer-based command-line interface for analyzing, benchmarking,
optimizing, profiling, and advising on PyTorch models.

Commands (kept BC with the local CLI):
    analyze, benchmark, optimize, report, doctor

Commands (synced from the published wheel):
    advisor, auto-benchmark, score, bottleneck, future-features, profile

Commands (local-only features):
    autotune, simulate, search, generate-config, html-report, plugins,
    history, leaderboard
"""

from pathlib import Path
from typing import Optional

import torch
import typer

from optimax.advisor import generate_recommendations
from optimax.analyzer import analyze
from optimax.benchmark import benchmark
from optimax.benchmark.auto_benchmark import AutoBenchmark
from optimax.bottleneck import detect_bottlenecks
from optimax.config import Config, load_config
from optimax.config.generator import generate_config
from optimax.future import detect_future_features
from optimax.hardware import detect_hardware
from optimax.history import get_history
from optimax.leaderboard import get_leaderboard
from optimax.logging import setup_logging
from optimax.optimizer import optimize
from optimax.plugins.marketplace import get_marketplace
from optimax.profiles import get_profile, list_profiles
from optimax.report import Report, generate_report
from optimax.report.html_report import generate_html_report
from optimax.scoring import score_optimization
from optimax.simulate import simulate
from optimax.search import search_optimizations
from optimax.cli.runtime import (
    CLIError,
    cli_command,
    describe_first_layer,
    infer_input_shape,
    load_model,
    make_dummy_input,
    render_cli_error,
    validate_existing_file,
    validate_model_path,
    validate_output_path,
    validate_shape,
)

app = typer.Typer(help="Optimaxx: AI Model Optimization Framework")
_ALLOW_INPUT_SHAPE_EXTRAS = {"allow_extra_args": True, "ignore_unknown_options": True}


def _version_callback(value: bool) -> None:
    if value:
        from optimax.version import __version__

        typer.echo(f"Optimaxx version {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    pass


def _load_model_from_path(path: str) -> torch.nn.Module:
    """Load a PyTorch model from disk with friendly fallbacks."""
    model = load_model(path)
    if not isinstance(model, torch.nn.Module):
        raise typer.BadParameter(f"Loaded object from {path} is not a torch.nn.Module")
    return model


def _validate_model_path(path: str) -> Path:
    return validate_model_path(path)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _validate_goal(goal: str) -> str:
    valid_goals = {"latency", "memory", "throughput", "balanced"}
    normalized = goal.strip().lower()
    if normalized not in valid_goals:
        raise CLIError(
            title="Invalid goal",
            reason=f"Choose from {sorted(valid_goals)}.",
            hint="Use latency, memory, throughput, or balanced.",
        )
    return normalized


def _validate_device(device: str) -> str:
    valid_devices = {"cpu", "cuda", "auto"}
    normalized = device.strip().lower()
    if normalized not in valid_devices:
        raise CLIError(
            title="Invalid device",
            reason=f"Choose from {sorted(valid_devices)}.",
            hint="Use cpu, cuda, or auto.",
        )
    return normalized


def _validate_format(format: str) -> str:
    valid_formats = {"console", "json", "html", "markdown", "yaml"}
    normalized = format.strip().lower()
    if normalized not in valid_formats:
        raise CLIError(
            title="Invalid format",
            reason=f"Choose from {sorted(valid_formats)}.",
            hint="Use console, json, html, markdown, or yaml.",
        )
    return normalized


def _validate_output_path(path: str, overwrite: bool = False) -> Path:
    return validate_output_path(path, overwrite=overwrite)


def _normalize_input_shape(
    input_shape: Optional[list[int]], ctx: typer.Context
) -> Optional[tuple[int, ...]]:
    """Accept repeated or space-separated --input-shape values."""
    extra_args = list(ctx.args)
    if input_shape is None and not extra_args:
        return None
    combined: list[int] = list(input_shape or [])
    if extra_args:
        try:
            combined.extend(int(arg) for arg in extra_args)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Unexpected extra argument(s): {' '.join(extra_args)}"
            ) from exc
    return validate_shape(combined)


@app.command(name="analyze")
@cli_command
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
    format = _validate_format(format)
    if format == "json":
        text = report.to_json()
    elif format == "html":
        text = report.to_html()
    elif format == "markdown":
        text = report.to_markdown()
    else:
        text = report.to_console()
    typer.echo(text)
    if output:
        out_path = _validate_output_path(output)
        out_path.write_text(report.to_json(), encoding="utf-8")


@app.command(name="benchmark", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def benchmark_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    runs: int = typer.Option(10, "--runs", "-r", help="Number of benchmark runs"),
    warmup: int = typer.Option(3, "--warmup", "-w", help="Number of warmup runs"),
    backward: bool = typer.Option(False, "--backward", "-b", help="Include backward pass"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Benchmark a PyTorch model."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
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


@app.command(name="optimize", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def optimize_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    goal: str = typer.Option("latency", "--goal", "-g", help="Optimization goal: latency, memory, throughput, balanced"),
    output: str = typer.Option(..., "--output", "-o", help="Output optimized model path"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing output file"),
    passes: Optional[list[str]] = typer.Option(None, "--pass", "-p", help="Optimization passes to apply"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape for validation"),
    device: str = typer.Option("auto", "--device", "-d", help="Device for validation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    return_result: bool = typer.Option(False, "--return-result", help="Return full OptimizationResult as JSON"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what optimizations would be applied without applying them"),
) -> None:
    """Optimize a PyTorch model and save the result."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    goal = _validate_goal(goal)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    example_input = make_dummy_input(model, device_obj, input_shape_tuple)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    result = optimize(
        model=model,
        goal=goal,
        hardware="auto",
        passes=passes,
        example_input=example_input,
        input_fn=input_fn,
        device=device_obj,
        return_full_result=return_result or dry_run,
    )
    if return_result or dry_run:
        import json as json_mod
        typer.echo(json_mod.dumps(result.to_dict(), indent=2, default=str))
        if dry_run and not return_result:
            return
    out_path = _validate_output_path(output, overwrite=overwrite)
    torch.save(result, out_path)
    typer.echo(f"Optimized model saved to {out_path}")


@app.command(name="report")
@cli_command
def report_command(
    input_path: str = typer.Argument(..., help="Path to a JSON report file"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json, html, markdown"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
) -> None:
    """Render a report from a JSON file."""
    import json as json_mod
    data = json_mod.loads(validate_existing_file(input_path, label="Report file").read_text(encoding="utf-8"))
    report = Report(metadata=data)
    format = _validate_format(format)
    if format == "json":
        text = report.to_json()
    elif format == "html":
        text = report.to_html()
    elif format == "markdown":
        text = report.to_markdown()
    else:
        text = report.to_console()
    if output:
        out_path = _validate_output_path(output)
        out_path.write_text(text, encoding="utf-8")
    else:
        typer.echo(text)


@app.command(name="advisor")
@cli_command
def advisor_command(
    model_path: str = typer.Argument(..., help="Path to the model file (.pt, .pth)"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json, markdown"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Analyze a model and generate optimization recommendations."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    profile = analyze(model)
    hardware = detect_hardware()
    recommendations = generate_recommendations(model, profile, hardware)
    report = generate_report(hardware=hardware, profile=profile, recommendations=recommendations)
    format = _validate_format(format)
    if format == "json":
        typer.echo(report.to_json())
    elif format == "markdown":
        typer.echo(report.to_markdown())
    else:
        typer.echo(report.to_console())


@app.command(name="auto-benchmark", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def auto_benchmark_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    runs: int = typer.Option(10, "--runs", "-r", help="Number of runs"),
    warmup: int = typer.Option(3, "--warmup", "-w", help="Number of warmup runs"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Automatically benchmark multiple configurations and generate a ranking table."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    runner = AutoBenchmark(model=model, input_fn=input_fn, device=device_obj, warmup_runs=warmup, benchmark_runs=runs)
    results = runner.run()
    table = runner.generate_ranking_table(results)
    typer.echo(table)


@app.command(name="score", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def score_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Calculate a comprehensive optimization score (0-100) for a model."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    profile = analyze(model)
    hardware = detect_hardware()
    benchmark_result = benchmark(model, input_fn, device=device_obj)
    score = score_optimization(profile=benchmark_result.profile, hardware=hardware, benchmark=benchmark_result)
    typer.echo(str(score))


@app.command(name="bottleneck", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def bottleneck_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Detect performance bottlenecks and root causes."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    hardware = detect_hardware()
    benchmark_result = benchmark(model, input_fn, device=device_obj)
    bottlenecks = detect_bottlenecks(benchmark_result.profile, hardware)
    if not bottlenecks:
        typer.echo("No significant bottlenecks detected.")
    for b in bottlenecks:
        typer.echo(f"[{b.severity.upper()}] {b.bottleneck_type}")
        typer.echo(f"  {b.description}")
        typer.echo(f"  Root cause: {b.root_cause}")
        typer.echo(f"  Recommendation: {b.recommendation}")
        typer.echo("")


@app.command(name="future-features")
@cli_command
def future_features_command(
    model_path: str = typer.Argument(..., help="Path to the model file"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Detect future-looking feature compatibility and explain availability."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    profile = analyze(model)
    hardware = detect_hardware()
    features = detect_future_features(model, profile, hardware)
    for f in features:
        status = "[Available]" if f.available else "[Not Available]"
        typer.echo(f"{status} {f.name}")
        typer.echo(f"  {f.description}")
        if f.available:
            typer.echo(f"  Why: {f.why_enabled}")
        else:
            typer.echo(f"  Why not: {f.why_disabled}")
        typer.echo(f"  How to enable: {f.how_to_enable}")
        typer.echo("")


@app.command(name="profile", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def profile_command(
    ctx: typer.Context,
    profile_name: str = typer.Argument(..., help="Built-in profile name (training, inference, edge_device, gpu_server, cpu_only, llm, vision, diffusion)"),
    model_path: str = typer.Argument(..., help="Path to the model file"),
    output: str = typer.Option(..., "--output", "-o", help="Output optimized model path"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing output file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape for validation"),
    device: str = typer.Option("auto", "--device", "-d", help="Device for validation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Apply a built-in optimization profile to a model."""
    setup_logging(verbose=verbose)
    profile = get_profile(profile_name)
    if profile is None:
        available = ", ".join(list_profiles())
        typer.echo(f"Unknown profile: {profile_name}. Available: {available}")
        raise typer.Exit(1)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    example_input = make_dummy_input(model, device_obj, input_shape_tuple)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    result = optimize(
        model=model,
        goal=profile.goal,
        hardware="auto",
        passes=profile.passes,
        example_input=example_input,
        input_fn=input_fn,
        device=device_obj,
    )
    out_path = _validate_output_path(output, overwrite=overwrite)
    torch.save(result, out_path)
    typer.echo(f"Profile '{profile_name}' applied. Optimized model saved to {out_path}")
    typer.echo(f"Description: {profile.description}")
    typer.echo(f"Passes used: {profile.passes}")


@app.command(name="search", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def search_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    max_combinations: int = typer.Option(20, "--max-combinations", help="Maximum number of pass combinations to try"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Search across optimization pass combinations and rank them."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    from optimax.search.engine import SearchConfig

    cfg = SearchConfig(combinations=max_combinations, input_shape=input_shape_tuple)
    results = search_optimizations(model=model, input_fn=input_fn, config=cfg, device=device_obj)
    typer.echo(f"Tested {len(results)} combinations.")
    for i, r in enumerate(results[:10], 1):
        typer.echo(
            f"#{i} name={r.name} score={r.score:.3f} "
            f"speedup={r.speedup:.2f}x mem={r.memory_mb:.1f}MB latency={r.latency_ms:.2f}ms"
        )


@app.command(name="simulate", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def simulate_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    input_shape: Optional[list[int]] = typer.Option(None, "--input-shape", "-s", help="Input shape as space-separated integers"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Simulate inference across hardware configurations without running them."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    input_shape_tuple = _normalize_input_shape(input_shape, ctx)
    input_fn = lambda: make_dummy_input(model, device_obj, input_shape_tuple)
    model = model.to(device_obj).eval()
    results = simulate(model=model, input_fn=input_fn, device=device_obj)
    typer.echo(f"Simulated {len(results)} hardware configurations.")
    for r in results:
        mem = f"{r.estimated_memory_mb:.1f}MB" if r.estimated_memory_mb is not None else "n/a"
        typer.echo(
            f"- {r.name} est_speedup={r.estimated_speedup:.2f}x "
            f"est_latency={r.estimated_latency_ms:.2f}ms est_mem={mem} "
            f"risk={r.accuracy_risk}"
        )


@app.command(name="autotune", context_settings=_ALLOW_INPUT_SHAPE_EXTRAS)
@cli_command
def autotune_command(
    ctx: typer.Context,
    model_path: str = typer.Argument(..., help="Path to the model file"),
    trials: int = typer.Option(8, "--trials", help="Number of autotune trials"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: cpu, cuda, auto"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Auto-tune training: run a small sweep over batch size, workers, and dtype."""
    setup_logging(verbose=verbose)
    model = _load_model_from_path(model_path)
    device_obj = _resolve_device(device)
    from optimax.autotune import AutoTune, AutoTuneConfig

    cfg = AutoTuneConfig(max_trials=trials)
    tuner = AutoTune(model=model, config=cfg, device=device_obj)
    result = tuner.run()
    typer.echo(f"Hardware        : {result.hardware}")
    typer.echo(f"Best config     : {result.best_config}")
    typer.echo(f"Expected speedup: {result.estimated_speedup:.2f}x")
    typer.echo(f"Expected latency: {result.expected_latency_ms:.2f} ms")
    typer.echo(f"Expected memory : {result.expected_memory_mb:.1f} MB")
    typer.echo(f"Trials run      : {len(result.all_trials)}")


@app.command(name="generate-config")
@cli_command
def generate_config_command(
    model_path: str = typer.Argument(..., help="Path to the model file"),
    goal: str = typer.Option("latency", "--goal", "-g", help="Optimization goal: latency, memory, throughput, balanced"),
    device: str = typer.Option("cpu", "--device", "-d", help="Target device: cpu, cuda, auto"),
    format: str = typer.Option("yaml", "--format", "-f", help="Output format: yaml, json"),
    output: str = typer.Option(..., "--output", "-o", help="Output file path"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing output file"),
) -> None:
    """Generate an optimized configuration file based on a model and hardware."""
    goal = _validate_goal(goal)
    device = _validate_device(device)
    format = format.strip().lower()
    if format not in {"yaml", "json"}:
        raise CLIError(
            title="Invalid format",
            reason="Choose from ['json', 'yaml'].",
            hint="Use --format yaml or --format json.",
        )
    model = _load_model_from_path(model_path)
    cfg = generate_config(model=model, goal=goal, device=device)
    out_path = _validate_output_path(output, overwrite=overwrite)
    if format == "json":
        out_path.write_text(cfg.to_json(), encoding="utf-8")
    else:
        out_path.write_text(cfg.to_yaml(), encoding="utf-8")
    typer.echo(f"Generated config written to {out_path}")


@app.command(name="html-report")
@cli_command
def html_report_command(
    model_path: str = typer.Argument(..., help="Path to the model file or a JSON report"),
    output: str = typer.Option("optimax_report.html", "--output", "-o", help="Output HTML report path"),
    input: bool = typer.Option(False, "--input", help="Treat the model_path as a JSON report file"),
    device: str = typer.Option("cpu", "--device", "-d", help="Device for analysis when analyzing a model"),
    title: str = typer.Option("Optimaxx Optimization Report", "--title", help="Report title"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing output file"),
) -> None:
    """Generate an interactive HTML report from a JSON report or by analyzing a model."""
    device = _validate_device(device)
    if not title.strip():
        raise CLIError(title="Invalid title", reason="Report title cannot be empty.")
    if input:
        import json as json_mod
        data = json_mod.loads(validate_existing_file(model_path, label="Report file").read_text(encoding="utf-8"))
    else:
        model = _load_model_from_path(model_path)
        profile = analyze(model)
        hardware = detect_hardware()
        report = generate_report(hardware=hardware, profile=profile)
        data = {"hardware": hardware.to_dict(), "profile": profile.to_dict()}
    out_path = _validate_output_path(output, overwrite=overwrite)
    out = generate_html_report(data=data, output_path=str(out_path), title=title)
    typer.echo(f"HTML report written to {out}")


@app.command(name="history")
@cli_command
def history_command(
    limit: int = typer.Option(20, "--limit", "-n", help="Number of recent runs to display"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json"),
    history_dir: Optional[str] = typer.Option(None, "--dir", help="Custom history directory"),
) -> None:
    """Show recent optimization history."""
    store = get_history(history_dir)
    entries = store.list_entries(limit=limit)
    if format == "json":
        import json as json_mod
        typer.echo(json_mod.dumps([e.to_dict() for e in entries], indent=2, default=str))
        return
    if not entries:
        typer.echo("No optimization history recorded.")
        return
    for e in entries:
        goal = (e.configuration or {}).get("goal", "?")
        speedup = (e.performance or {}).get("speedup")
        typer.echo(f"- {e.timestamp}  name={e.name or '?'}  goal={goal}  speedup={speedup}")


@app.command(name="leaderboard")
@cli_command
def leaderboard_command(
    limit: int = typer.Option(20, "--limit", "-n", help="Number of leaderboard entries to display"),
    format: str = typer.Option("console", "--format", "-f", help="Output format: console, json"),
    leaderboard_dir: Optional[str] = typer.Option(None, "--dir", help="Custom leaderboard directory"),
) -> None:
    """Show the optimization leaderboard."""
    store = get_leaderboard(leaderboard_dir)
    entries = store.list_all(limit=limit)
    if format == "json":
        import json as json_mod
        typer.echo(json_mod.dumps([e.to_dict() for e in entries], indent=2, default=str))
        return
    if not entries:
        typer.echo("Leaderboard is empty.")
        return
    for e in entries:
        typer.echo(f"- {e.name}  score={getattr(e, 'score', '?')}")


@app.command(name="plugins")
@cli_command
def plugins_command(
    action: str = typer.Argument("list", help="Action: list, install, uninstall, info"),
    name: Optional[str] = typer.Argument(None, help="Plugin name (for install/uninstall/info)"),
    registry: Optional[str] = typer.Option(None, "--registry", help="Custom marketplace registry path"),
    min_rating: float = typer.Option(0.0, "--min-rating", help="Minimum plugin rating when listing"),
) -> None:
    """Discover and manage optimization plugins in the marketplace."""
    market = get_marketplace(registry)
    if action == "list":
        plugins = market.list_plugins(min_rating=min_rating)
        if not plugins:
            typer.echo("No plugins available.")
        for p in plugins:
            typer.echo(f"- {p.name}  v{p.version}  rating={p.rating:.2f}  {p.description}")
        return
    if action in ("install", "uninstall", "info") and not name:
        typer.echo(f"'{action}' requires a plugin name.")
        raise typer.Exit(code=1)
    if action == "install":
        ok = market.install(name=name)
        typer.echo(f"Installed plugin: {name}" if ok else f"Failed to install: {name}")
        return
    if action == "uninstall":
        ok = market.uninstall(name=name)
        typer.echo(f"Uninstalled plugin: {name}" if ok else f"Failed to uninstall: {name}")
        return
    if action == "info":
        info = market.get_plugin(name=name)
        if info is None:
            typer.echo(f"Plugin not found: {name}")
            raise typer.Exit(1)
        typer.echo(f"Name        : {info.name}")
        typer.echo(f"Version     : {info.version}")
        typer.echo(f"Description : {info.description}")
        typer.echo(f"Author      : {info.author}")
        typer.echo(f"URL         : {info.url}")
        typer.echo(f"Install cmd : {info.install_command}")
        typer.echo(f"Tags        : {', '.join(info.tags)}")
        return
    typer.echo(f"Unknown action: {action}. Choose from list, install, uninstall, info.")
    raise typer.Exit(code=1)


@app.command(name="doctor")
@cli_command
def doctor_command() -> None:
    """Run diagnostics and print environment info."""
    hardware = detect_hardware()
    typer.echo("Optimaxx Environment Diagnostics")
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
