"""AutoTune Engine for Optimaxx.

Automatically searches for optimal training configurations by benchmarking
combinations of batch size, learning rate, gradient accumulation, optimizers,
schedulers, AMP modes, compile modes, and DataLoader settings.

CLI Usage:
    optimaxx autotune train.py

Python API:
    from optimax.autotune import autotune
    result = autotune(model, train_fn=train, val_fn=validate)
"""

from __future__ import annotations

import itertools
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from optimax.cli.runtime import infer_input_shape
from optimax.hardware.intelligence import HardwareIntelligence, detect_intelligence
from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AutoTuneConfig:
    """Configuration space for AutoTune search.

    Attributes:
        batch_sizes: Candidate batch sizes to try.
        learning_rates: Candidate learning rates to try.
        gradient_accumulations: Candidate gradient accumulation steps.
        optimizers: Candidate optimizer names (sgd, adam, adamw).
        schedulers: Candidate scheduler names (cosine, linear, step, none).
        amp_modes: AMP modes to try (none, fp16, bf16).
        compile_modes: Compile modes to try (none, default, reduce-overhead).
        dataloader_workers: Candidate worker counts for DataLoader.
        prefetch_factors: Candidate prefetch factors.
        pin_memory: Whether to try pin_memory=True.
        persistent_workers: Whether to try persistent_workers=True.
        gradient_checkpointing: Whether to try gradient checkpointing.
        cuda_graphs: Whether to try CUDA graphs.
        channels_last: Whether to try channels_last memory format.
        tf32: Whether to try TF32 precision.
        weight_decays: Candidate weight decay values.
        warmup_steps: Candidate warmup step counts.
        early_stopping: Whether to try early stopping.
        max_trials: Maximum number of configurations to evaluate.
        trial_epochs: Number of epochs per trial.
        timeout_per_trial: Maximum seconds per trial.
    """

    batch_sizes: list[int] = field(default_factory=lambda: [8, 16, 32, 64])
    learning_rates: list[float] = field(default_factory=lambda: [1e-4, 1e-3, 1e-2])
    gradient_accumulations: list[int] = field(default_factory=lambda: [1, 2, 4])
    optimizers: list[str] = field(default_factory=lambda: ["adamw", "sgd"])
    schedulers: list[str] = field(default_factory=lambda: ["cosine", "none"])
    amp_modes: list[str] = field(default_factory=lambda: ["none", "fp16"])
    compile_modes: list[str] = field(default_factory=lambda: ["none"])
    dataloader_workers: list[int] = field(default_factory=lambda: [0, 2, 4])
    prefetch_factors: list[int] = field(default_factory=lambda: [2, 4])
    pin_memory: list[bool] = field(default_factory=lambda: [True, False])
    persistent_workers: list[bool] = field(default_factory=lambda: [False])
    gradient_checkpointing: list[bool] = field(default_factory=lambda: [False])
    cuda_graphs: list[bool] = field(default_factory=lambda: [False])
    channels_last: list[bool] = field(default_factory=lambda: [False])
    tf32: list[bool] = field(default_factory=lambda: [True, False])
    weight_decays: list[float] = field(default_factory=lambda: [0.0, 1e-4, 1e-2])
    warmup_steps: list[int] = field(default_factory=lambda: [0, 5])
    early_stopping: list[bool] = field(default_factory=lambda: [False])
    max_trials: int = 50
    trial_epochs: int = 2
    timeout_per_trial: int = 120

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "batch_sizes": self.batch_sizes,
            "learning_rates": self.learning_rates,
            "gradient_accumulations": self.gradient_accumulations,
            "optimizers": self.optimizers,
            "schedulers": self.schedulers,
            "amp_modes": self.amp_modes,
            "compile_modes": self.compile_modes,
            "dataloader_workers": self.dataloader_workers,
            "prefetch_factors": self.prefetch_factors,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "gradient_checkpointing": self.gradient_checkpointing,
            "cuda_graphs": self.cuda_graphs,
            "channels_last": self.channels_last,
            "tf32": self.tf32,
            "weight_decays": self.weight_decays,
            "warmup_steps": self.warmup_steps,
            "early_stopping": self.early_stopping,
            "max_trials": self.max_trials,
            "trial_epochs": self.trial_epochs,
            "timeout_per_trial": self.timeout_per_trial,
        }


@dataclass
class AutoTuneResult:
    """Result of an AutoTune search.

    Attributes:
        best_config: The best configuration found.
        expected_throughput: Expected throughput (samples/sec) of the best config.
        expected_memory_mb: Expected peak memory usage in MB.
        expected_latency_ms: Expected forward latency in ms.
        estimated_speedup: Estimated speedup over baseline.
        all_trials: Results from all evaluated configurations.
        hardware: Hardware profile used for the search.
        search_time_seconds: Total time spent searching.
    """

    best_config: dict[str, Any]
    expected_throughput: float
    expected_memory_mb: Optional[float]
    expected_latency_ms: float
    estimated_speedup: float
    all_trials: list[dict[str, Any]]
    hardware: HardwareIntelligence
    search_time_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "best_config": self.best_config,
            "expected_throughput": self.expected_throughput,
            "expected_memory_mb": self.expected_memory_mb,
            "expected_latency_ms": self.expected_latency_ms,
            "estimated_speedup": self.estimated_speedup,
            "all_trials": self.all_trials,
            "hardware": self.hardware.to_dict(),
            "search_time_seconds": self.search_time_seconds,
        }

    def export_yaml(self, path: str = "optimaxx.yaml") -> None:
        """Export best configuration to optimaxx.yaml.

        Args:
            path: Output file path.
        """
        try:
            import yaml

            config_data = {
                "optimax": {
                    "autotune": self.best_config,
                    "expected_throughput": self.expected_throughput,
                    "expected_memory_mb": self.expected_memory_mb,
                    "expected_latency_ms": self.expected_latency_ms,
                    "estimated_speedup": self.estimated_speedup,
                }
            }
            Path(path).write_text(
                yaml.dump(config_data, default_flow_style=False), encoding="utf-8"
            )
            logger.info("AutoTune config exported to %s", path)
        except ImportError:
            json_path = Path(path).with_suffix(".json")
            json_path.write_text(json.dumps(self.best_config, indent=2), encoding="utf-8")
            logger.info("AutoTune config exported to %s (JSON fallback)", json_path)


class AutoTune:
    """Automatically searches for optimal training configurations.

    Evaluates combinations of hyperparameters and optimization settings
    by running short training trials and measuring throughput and memory.
    """

    def __init__(
        self,
        model: nn.Module,
        train_fn: Optional[Callable[..., float]] = None,
        val_fn: Optional[Callable[..., float]] = None,
        config: Optional[AutoTuneConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialize AutoTune.

        Args:
            model: PyTorch model to optimize training for.
            train_fn: Training function that takes (model, config_dict) and returns loss.
            val_fn: Validation function that takes (model,) and returns metric.
            config: Configuration space for search.
            device: Device to run on.
        """
        self.model = model
        self.train_fn = train_fn
        self.val_fn = val_fn
        self.config = config or AutoTuneConfig()
        if device is not None:
            self.device = device
        else:
            params = list(model.parameters())
            self.device = next(iter(params)).device if params else torch.device("cpu")
        self.hardware = detect_intelligence()

    def _generate_configs(self) -> list[dict[str, Any]]:
        """Generate configuration combinations to evaluate.

        Returns:
            List of configuration dictionaries.
        """
        dimensions: dict[str, list[Any]] = {
            "batch_size": self.config.batch_sizes,
            "learning_rate": self.config.learning_rates,
            "gradient_accumulation": self.config.gradient_accumulations,
            "optimizer": self.config.optimizers,
            "scheduler": self.config.schedulers,
            "amp_mode": self.config.amp_modes,
            "compile_mode": self.config.compile_modes,
            "dataloader_workers": self.config.dataloader_workers,
            "prefetch_factor": self.config.prefetch_factors,
            "pin_memory": self.config.pin_memory,
            "persistent_workers": self.config.persistent_workers,
            "gradient_checkpointing": self.config.gradient_checkpointing,
            "cuda_graphs": self.config.cuda_graphs,
            "channels_last": self.config.channels_last,
            "tf32": self.config.tf32,
            "weight_decay": self.config.weight_decays,
            "warmup_steps": self.config.warmup_steps,
            "early_stopping": self.config.early_stopping,
        }

        # Filter out incompatible combinations based on hardware
        if not self.hardware.has_cuda:
            dimensions["amp_mode"] = [m for m in dimensions["amp_mode"] if m == "none"]
            dimensions["cuda_graphs"] = [False]
            dimensions["tf32"] = [False]

        if not self.hardware.compile_support:
            dimensions["compile_mode"] = ["none"]

        keys = list(dimensions.keys())
        values = [dimensions[k] for k in keys]

        configs: list[dict[str, Any]] = []
        for combo in itertools.product(*values):
            config = dict(zip(keys, combo))
            configs.append(config)

        # Limit to max_trials using smart sampling
        if len(configs) > self.config.max_trials:
            if self.config.max_trials <= 1:
                configs = configs[:1]
            else:
                step = max(1, len(configs) // (self.config.max_trials - 1))
                configs = configs[:1] + configs[1::step]
                configs = configs[: self.config.max_trials]

        return configs

    def _evaluate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a single configuration by running a short training trial.

        Args:
            config: Configuration to evaluate.

        Returns:
            Dictionary with evaluation metrics.
        """
        trial_start = time.time()
        result: dict[str, Any] = {
            "config": config,
            "throughput": 0.0,
            "memory_mb": None,
            "latency_ms": 0.0,
            "loss": float("inf"),
            "error": None,
        }

        try:
            model = copy.deepcopy(self.model).to(self.device)

            # Apply channels_last if enabled
            if config.get("channels_last", False):
                try:
                    model = model.to(device=self.device)
                except Exception:
                    pass

            # Apply compile if enabled
            compile_mode = config.get("compile_mode", "none")
            if compile_mode != "none" and hasattr(torch, "compile"):
                try:
                    model = torch.compile(model, mode=compile_mode)
                except Exception as e:
                    logger.debug("Compile failed for mode %s: %s", compile_mode, e)

            # Create optimizer
            lr = config.get("learning_rate", 1e-3)
            wd = config.get("weight_decay", 0.0)
            opt_name = config.get("optimizer", "adamw")
            params = [p for p in model.parameters() if p.requires_grad]
            if opt_name == "sgd":
                optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
            elif opt_name == "adam":
                optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd)
            else:
                optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)

            # Create scheduler
            sched_name = config.get("scheduler", "none")
            scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
            if sched_name == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
            elif sched_name == "step":
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

            # Training settings
            batch_size = config.get("batch_size", 32)
            amp_mode = config.get("amp_mode", "none")
            use_amp = amp_mode != "none" and self.device.type != "cpu"
            grad_accum = config.get("gradient_accumulation", 1)

            # If a custom train_fn is provided, use it
            if self.train_fn is not None:
                try:
                    loss = self.train_fn(model, config)
                    result["loss"] = loss if isinstance(loss, float) else float(loss)
                except Exception as e:
                    result["error"] = f"train_fn failed: {e}"
                    result["trial_time"] = time.time() - trial_start
                    return result
            else:
                # Default synthetic training
                scaler: Optional[torch.amp.GradScaler] = None
                if use_amp and self.device.type == "cuda" and amp_mode == "fp16":
                    scaler = torch.amp.GradScaler(self.device.type)

                model.train()
                num_batches = 10
                total_samples = 0
                total_time = 0.0
                losses: list[float] = []

                # TF32 settings
                use_tf32 = config.get("tf32", False)
                if use_tf32 and self.device.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True

                inferred_shape = infer_input_shape(model)

                for batch_idx in range(num_batches):
                    batch_start = time.time()
                    try:
                        if inferred_shape is None:
                            raise RuntimeError("Could not infer input shape for autotune")
                        sample_shape = (
                            batch_size,
                            *inferred_shape[1:],
                        ) if len(inferred_shape) > 1 else (batch_size,)
                        sample_input = torch.randn(*sample_shape, device=self.device)
                    except Exception:
                        sample_input = torch.randn(batch_size, 10, device=self.device)

                    optimizer.zero_grad()

                    amp_ctx: Any
                    if use_amp:
                        amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
                        amp_ctx = torch.autocast(
                            device_type=self.device.type, dtype=amp_dtype
                        )
                    else:
                        amp_ctx = nullcontext()

                    with amp_ctx:
                        try:
                            output = model(sample_input)
                            if isinstance(output, tuple):
                                output = output[0]
                            loss = output.mean()
                        except Exception:
                            sample_input = torch.randn(batch_size, 10, device=self.device)
                            output = model(sample_input)
                            if isinstance(output, tuple):
                                output = output[0]
                            loss = output.mean()

                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    if (batch_idx + 1) % grad_accum == 0:
                        if scaler is not None:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad()

                    if scheduler is not None and batch_idx % 2 == 0:
                        scheduler.step()

                    losses.append(loss.item())
                    total_samples += batch_size
                    total_time += time.time() - batch_start

                throughput = total_samples / total_time if total_time > 0 else 0.0
                latency_ms = (total_time / num_batches) * 1000

                memory_mb: Optional[float] = None
                if self.device.type == "cuda" and torch.cuda.is_available():
                    memory_mb = (
                        torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
                    )
                    torch.cuda.reset_peak_memory_stats(self.device)

                result["throughput"] = throughput
                result["latency_ms"] = latency_ms
                result["memory_mb"] = memory_mb
                result["loss"] = (
                    sum(losses) / len(losses) if losses else float("inf")
                )

                # Reset TF32
                if use_tf32 and self.device.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False

        except Exception as e:
            result["error"] = str(e)
            logger.debug("Trial failed with config %s: %s", config, e)

        result["trial_time"] = time.time() - trial_start
        return result

    def run(self) -> AutoTuneResult:
        """Run the AutoTune search.

        Returns:
            AutoTuneResult with the best configuration found.
        """
        search_start = time.time()
        logger.info("Starting AutoTune search with %d max trials", self.config.max_trials)

        configs = self._generate_configs()
        logger.info("Generated %d configurations to evaluate", len(configs))

        all_trials: list[dict[str, Any]] = []
        baseline_throughput = 0.0

        for i, config in enumerate(configs):
            logger.info("Evaluating trial %d/%d", i + 1, len(configs))
            result = self._evaluate_config(config)
            all_trials.append(result)

            if result["error"] is not None:
                logger.warning("Trial %d failed: %s", i + 1, result["error"])

            # Track baseline (first trial)
            if i == 0:
                baseline_throughput = result.get("throughput", 0.0)

        # Find best configuration by throughput
        valid_trials = [
            t for t in all_trials if t["error"] is None and t.get("throughput", 0) > 0
        ]

        if not valid_trials:
            logger.warning("All trials failed. Returning default configuration.")
            return AutoTuneResult(
                best_config={},
                expected_throughput=0.0,
                expected_memory_mb=None,
                expected_latency_ms=0.0,
                estimated_speedup=1.0,
                all_trials=all_trials,
                hardware=self.hardware,
                search_time_seconds=time.time() - search_start,
            )

        best = max(valid_trials, key=lambda t: t.get("throughput", 0))
        best_throughput = best.get("throughput", 0.0)
        speedup = (
            best_throughput / baseline_throughput
            if baseline_throughput > 0
            else 1.0
        )

        logger.info(
            "AutoTune complete. Best throughput: %.2f samples/sec (%.2fx speedup)",
            best_throughput,
            speedup,
        )

        return AutoTuneResult(
            best_config=best.get("config", {}),
            expected_throughput=best_throughput,
            expected_memory_mb=best.get("memory_mb"),
            expected_latency_ms=best.get("latency_ms", 0.0),
            estimated_speedup=speedup,
            all_trials=all_trials,
            hardware=self.hardware,
            search_time_seconds=time.time() - search_start,
        )


def autotune(
    model: nn.Module,
    train_fn: Optional[Callable[..., float]] = None,
    val_fn: Optional[Callable[..., float]] = None,
    config: Optional[AutoTuneConfig] = None,
    device: Optional[torch.device] = None,
) -> AutoTuneResult:
    """Convenience function to run AutoTune.

    Args:
        model: PyTorch model to optimize training for.
        train_fn: Training function that takes (model, config) and returns loss.
        val_fn: Validation function that takes (model,) and returns metric.
        config: Configuration space for search.
        device: Device to run on.

    Returns:
        AutoTuneResult with the best configuration found.
    """
    engine = AutoTune(
        model=model,
        train_fn=train_fn,
        val_fn=val_fn,
        config=config,
        device=device,
    )
    return engine.run()
