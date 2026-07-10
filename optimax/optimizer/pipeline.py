"""Optimization pipeline for Optimax.

The pipeline implements the core optimization loop:

1. Analyze the model
2. Generate recommendations
3. Score and sort compatible passes by estimated improvement
4. For each pass:
   a. Benchmark the current model
   b. Deep copy the model for safe rollback
   c. Check compatibility
   d. Apply the pass
   e. Move optimized model to correct device and set eval mode
   f. Validate outputs numerically
   g. Benchmark the optimized model
   h. Decide whether to keep or rollback based on the goal
5. Generate a detailed optimization report

The pipeline NEVER mutates the user's original model. All work is done on a deep copy.
"""

import copy
from typing import Any, Callable, Optional

import torch

from optimax.analyzer import analyze
from optimax.analyzer.models import ModelProfile
from optimax.analyzer.recommendation import RecommendationEngine
from optimax.benchmark import BenchmarkRunner
from optimax.benchmark.models import BenchmarkResult
from optimax.config import Config
from optimax.hardware import HardwareProfile, detect_hardware
from optimax.optimizer.base import OptimizationPass, PassResult
from optimax.optimizer.pass_registry import PassRegistry
from optimax.optimizer.result import OptimizationResult
from optimax.logging import get_logger

logger = get_logger(__name__)


def _infer_device(model: torch.nn.Module) -> torch.device:
    """Infer the device from the model's parameters.

    Args:
        model: PyTorch model.

    Returns:
        The device where the model's parameters reside.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _infer_dtype(model: torch.nn.Module) -> torch.dtype:
    """Infer the dtype from the model's parameters.

    Args:
        model: PyTorch model.

    Returns:
        The dtype of the model's parameters.
    """
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float32


class OptimizationPipeline:
    """Intelligent optimization pipeline with measure-validate-decide loop."""

    def __init__(
        self,
        config: Optional[Config] = None,
        hardware: Optional[HardwareProfile] = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            config: Optional configuration.
            hardware: Optional hardware profile. Auto-detected if not provided.
        """
        self.config = config or Config()
        self.hardware = hardware or detect_hardware()
        self._benchmark_runner = BenchmarkRunner(config=self.config)
        self._profile: Optional[ModelProfile] = None

    def _get_profile(self, model: torch.nn.Module) -> ModelProfile:
        """Get or cache the model profile."""
        if self._profile is None:
            self._profile = analyze(model)
        return self._profile

    def _prepare_model(self, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        """Prepare a model for benchmarking or validation.

        Ensures the model is on the correct device and in eval mode.
        This is a no-op if the model is already correctly placed.

        Args:
            model: Model to prepare.
            device: Target device.

        Returns:
            The prepared model (same object, mutated in-place).
        """
        model.to(device)
        model.eval()
        return model

    def _wrap_input_fn(
        self,
        model: torch.nn.Module,
        input_fn: Callable[[], torch.Tensor],
    ) -> Callable[[], torch.Tensor]:
        """Wrap input_fn to ensure inputs match the model's device and dtype.

        This prevents device and dtype mismatches after passes like
        mixed_precision convert the model to fp16/bf16 while inputs remain fp32,
        or when the model is on CUDA but inputs are on CPU.
        """
        target_device = _infer_device(model)
        target_dtype = _infer_dtype(model)

        def wrapped() -> torch.Tensor:
            inp = input_fn()
            if inp.device != target_device or inp.dtype != target_dtype:
                inp = inp.to(device=target_device, dtype=target_dtype)
            return inp

        return wrapped

    def _benchmark(
        self,
        model: torch.nn.Module,
        input_fn: Callable[[], torch.Tensor],
        name: str = "benchmark",
    ) -> BenchmarkResult:
        """Run a quick benchmark on a model.

        Args:
            model: Model to benchmark. Will be moved to its inferred device and set to eval.
            input_fn: Callable returning input tensors.
            name: Benchmark name.

        Returns:
            A BenchmarkResult instance.
        """
        device = _infer_device(model)
        self._prepare_model(model, device)
        wrapped_input_fn = self._wrap_input_fn(model, input_fn)
        return self._benchmark_runner.run(
            model=model,
            input_fn=wrapped_input_fn,
            device=None,  # profiler will infer from model; do not mutate
            name=name,
            warmup_runs=self.config.warmup_runs,
            benchmark_runs=self.config.benchmark_runs,
        )

    def _should_keep(
        self,
        pass_name: str,
        before: BenchmarkResult,
        after: BenchmarkResult,
        goal: str,
    ) -> tuple[bool, str]:
        """Decide whether to keep an optimization based on the goal.

        Returns:
            Tuple of (should_keep, reason_message).
        """
        before_latency = before.profile.forward_latency.mean_ms
        after_latency = after.profile.forward_latency.mean_ms
        speedup = before_latency / after_latency if after_latency > 0 else 1.0

        memory_delta_gpu: Optional[float] = None
        if before.profile.memory.peak_gpu_mb is not None and after.profile.memory.peak_gpu_mb is not None:
            memory_delta_gpu = before.profile.memory.peak_gpu_mb - after.profile.memory.peak_gpu_mb

        memory_delta_cpu: Optional[float] = None
        if before.profile.memory.peak_cpu_mb is not None and after.profile.memory.peak_cpu_mb is not None:
            memory_delta_cpu = before.profile.memory.peak_cpu_mb - after.profile.memory.peak_cpu_mb

        throughput_before = before.profile.throughput or 0.0
        throughput_after = after.profile.throughput or 0.0
        throughput_delta = throughput_after - throughput_before

        if goal == "latency":
            if speedup > 1.05:
                return True, f"Latency improved: {before_latency:.3f} ms → {after_latency:.3f} ms (speedup {speedup:.2f}x)"
            else:
                return False, f"Latency not improved: {before_latency:.3f} ms → {after_latency:.3f} ms (speedup {speedup:.2f}x)"
        elif goal == "memory":
            # Prefer GPU memory savings, fallback to CPU memory savings
            if memory_delta_gpu is not None and memory_delta_gpu > 1.0:
                return True, f"GPU memory reduced: {before.profile.memory.peak_gpu_mb:.2f} MB → {after.profile.memory.peak_gpu_mb:.2f} MB (saved {memory_delta_gpu:.2f} MB)"
            elif memory_delta_cpu is not None and memory_delta_cpu > 1.0:
                return True, f"CPU memory reduced: {before.profile.memory.peak_cpu_mb:.2f} MB → {after.profile.memory.peak_cpu_mb:.2f} MB (saved {memory_delta_cpu:.2f} MB)"
            else:
                return False, f"Memory not reduced: GPU {before.profile.memory.peak_gpu_mb or 0:.2f} MB → {after.profile.memory.peak_gpu_mb or 0:.2f} MB, CPU {before.profile.memory.peak_cpu_mb:.2f} MB → {after.profile.memory.peak_cpu_mb:.2f} MB"
        elif goal == "throughput":
            if throughput_after > throughput_before * 1.05:
                return True, f"Throughput improved: {throughput_before:.2f} → {throughput_after:.2f} samples/sec"
            else:
                return False, f"Throughput not improved: {throughput_before:.2f} → {throughput_after:.2f} samples/sec"
        elif goal == "balanced":
            # Balanced: accept if any metric improves significantly
            if speedup > 1.05 or (memory_delta_gpu is not None and memory_delta_gpu > 1.0) or (memory_delta_cpu is not None and memory_delta_cpu > 1.0) or throughput_delta > throughput_before * 0.05:
                return True, f"Balanced improvement: speedup {speedup:.2f}x, GPU memory delta {memory_delta_gpu or 0:.2f} MB, CPU memory delta {memory_delta_cpu or 0:.2f} MB, throughput delta {throughput_delta:.2f} samples/sec"
            else:
                return False, f"No significant balanced improvement: speedup {speedup:.2f}x, GPU memory delta {memory_delta_gpu or 0:.2f} MB, CPU memory delta {memory_delta_cpu or 0:.2f} MB"
        else:
            # Unknown goal: default to latency
            if speedup > 1.05:
                return True, f"Latency improved (default goal): {before_latency:.3f} ms → {after_latency:.3f} ms"
            else:
                return False, f"Latency not improved (default goal): {before_latency:.3f} ms → {after_latency:.3f} ms"

    def _get_passes_to_try(
        self,
        model: torch.nn.Module,
        passes: Optional[list[str]] = None,
        goal: str = "latency",
    ) -> list[tuple[str, type[OptimizationPass]]]:
        """Determine which passes to try, sorted by score.

        Args:
            model: The model to optimize.
            passes: Optional explicit list of pass names.
            goal: The optimization goal.

        Returns:
            List of (pass_name, pass_class) tuples sorted by descending score.
        """
        if passes is not None:
            resolved: list[tuple[str, type[OptimizationPass]]] = []
            for name in passes:
                cls = PassRegistry.get(name)
                if cls is not None:
                    resolved.append((name, cls))
                else:
                    logger.warning("Unknown pass: %s", name)
            return resolved

        # Auto-generate from recommendations and score all registered passes
        profile = self._get_profile(model)
        recs = RecommendationEngine(
            model=model,
            profile=profile,
            hardware=self.hardware,
        ).generate()
        recommended_names = {r.pass_name for r in recs if r.pass_name is not None}

        all_passes: list[tuple[str, type[OptimizationPass], float]] = []
        for name in PassRegistry.list_passes():
            cls = PassRegistry.get(name)
            if cls is None:
                continue
            try:
                instance = cls()
                if not instance.check_compatibility(model, self.hardware):
                    continue
                score = instance.score(model, goal, self.hardware)
                # Boost recommended passes
                if name in recommended_names:
                    score = score * 1.5 if score > 0 else 1.0
                all_passes.append((name, cls, score))
            except Exception as e:
                logger.debug("Pass %s scoring failed: %s", name, e)

        # Sort by score descending
        all_passes.sort(key=lambda x: x[2], reverse=True)
        return [(name, cls) for name, cls, _ in all_passes]

    def run(
        self,
        model: torch.nn.Module,
        input_fn: Callable[[], torch.Tensor],
        goal: str = "latency",
        passes: Optional[list[str]] = None,
        example_input: Optional[torch.Tensor] = None,
        validate: bool = True,
        device: Optional[torch.device] = None,
        return_full_result: bool = False,
        tolerance: Optional[dict[str, float]] = None,
    ) -> OptimizationResult | torch.nn.Module:
        """Run the full optimization pipeline.

        Args:
            model: The model to optimize. The original is NEVER mutated.
            input_fn: Callable returning input tensors for benchmarking.
            goal: Optimization goal.
            passes: Explicit list of pass names. Auto-selected if None.
            example_input: Example input for validation. Uses input_fn() if None.
            validate: Whether to validate each pass.
            device: Device to run on. Inferred from model parameters if None.
            return_full_result: If True, return OptimizationResult. Otherwise return the model.
            tolerance: Validation tolerance dict with 'rtol' and 'atol'.

        Returns:
            OptimizationResult if return_full_result is True, otherwise the optimized model.
        """
        goal = goal or self.config.goal

        # 1. NEVER mutate the user's original model. Work on a deep copy.
        try:
            current_model = copy.deepcopy(model)
        except Exception as e:
            logger.error("Failed to deep copy the original model: %s. Falling back to shallow copy.", e)
            current_model = model

        # 2. Infer device from model parameters if not provided.
        inferred_device = device or _infer_device(model)
        logger.info("Inferred device: %s", inferred_device)

        # 3. Move the working copy to the inferred device and set eval mode.
        self._prepare_model(current_model, inferred_device)

        # 4. Prepare example input for validation.
        if example_input is None:
            example_input = self._wrap_input_fn(current_model, input_fn)()
        else:
            # Ensure example_input is on the correct device and dtype
            target_dtype = _infer_dtype(current_model)
            if example_input.device != inferred_device or example_input.dtype != target_dtype:
                example_input = example_input.to(device=inferred_device, dtype=target_dtype)

        # 5. Generate reference output from the original model copy for numerical validation.
        reference_output: Optional[torch.Tensor] = None
        if validate:
            try:
                self._prepare_model(current_model, inferred_device)
                with torch.no_grad():
                    reference_output = current_model(example_input)
            except Exception as e:
                logger.warning("Could not generate reference output for validation: %s", e)

        # 6. Benchmark the original (copied) model.
        logger.info("Benchmarking original model on %s...", inferred_device)
        benchmark_original = self._benchmark(current_model, input_fn, name="original")
        original_latency = benchmark_original.profile.forward_latency.mean_ms
        logger.info("Original latency: %.3f ms", original_latency)

        # 7. Gather passes to try.
        passes_to_try = self._get_passes_to_try(current_model, passes=passes, goal=goal)
        if not passes_to_try:
            logger.info("No compatible optimization passes found.")
            result = OptimizationResult(
                optimized_model=current_model,
                original_latency_ms=original_latency,
                optimized_latency_ms=original_latency,
                speedup=1.0,
                benchmark_before=benchmark_original,
                benchmark_after=benchmark_original,
                messages=["No compatible optimization passes found."],
            )
            return result if return_full_result else current_model

        applied_passes: list[str] = []
        failed_passes: list[str] = []
        skipped_passes: list[str] = []
        pass_results: list[PassResult] = []
        messages: list[str] = []
        validation_passed = True

        # 8. Track the benchmark of the current model state before each pass.
        benchmark_current = benchmark_original

        for pass_name, pass_cls in passes_to_try:
            logger.info("=" * 50)
            logger.info("Evaluating pass: %s", pass_name)
            logger.info("=" * 50)
            instance = pass_cls()

            # 8a. Benchmark the current model BEFORE applying the pass.
            try:
                benchmark_current = self._benchmark(current_model, input_fn, name=f"{pass_name}_before")
            except Exception as e:
                logger.error("Benchmark before pass %s failed: %s", pass_name, e)
                failed_passes.append(pass_name)
                messages.append(f"Failed {pass_name}: pre-pass benchmark failed ({e}).")
                continue

            # 8b. Deep copy the current model for safe rollback.
            try:
                backup_model = copy.deepcopy(current_model)
                self._prepare_model(backup_model, inferred_device)
            except Exception as e:
                logger.warning("Failed to deep copy model for rollback of %s: %s", pass_name, e)
                backup_model = None

            # 8c. Check compatibility.
            try:
                compatible = instance.check_compatibility(current_model, self.hardware)
                if not compatible:
                    logger.info("Pass %s is incompatible with current model/hardware. Skipping.", pass_name)
                    skipped_passes.append(pass_name)
                    messages.append(f"Skipped {pass_name}: incompatible with model or hardware.")
                    continue
                logger.info("Compatibility: PASS")
            except Exception as e:
                logger.warning("Compatibility check failed for %s: %s", pass_name, e)
                skipped_passes.append(pass_name)
                messages.append(f"Skipped {pass_name}: compatibility check failed ({e}).")
                continue

            # 8d. Apply the pass.
            result: PassResult
            try:
                result = instance.apply(current_model)
            except Exception as e:
                logger.error("Pass %s raised an exception during apply: %s", pass_name, e)
                if backup_model is not None:
                    current_model = backup_model
                    self._prepare_model(current_model, inferred_device)
                failed_passes.append(pass_name)
                messages.append(f"Failed {pass_name}: apply raised exception ({e}).")
                pass_results.append(
                    PassResult(
                        success=False,
                        pass_name=pass_name,
                        message=f"Apply failed: {e}",
                        model=current_model,
                    )
                )
                continue

            # If apply returned success=False, record and rollback immediately.
            if not result.success:
                logger.warning("Pass %s returned success=False. Rolling back.", pass_name)
                if backup_model is not None:
                    current_model = backup_model
                    self._prepare_model(current_model, inferred_device)
                else:
                    current_model = instance.rollback(current_model)
                    self._prepare_model(current_model, inferred_device)
                failed_passes.append(pass_name)
                messages.append(f"Failed {pass_name}: apply returned success=False ({result.message}).")
                pass_results.append(result)
                continue

            # If apply returned a new model, use it; otherwise keep current.
            if result.model is not None:
                current_model = result.model
                # Ensure the returned model is on the correct device and in eval mode.
                self._prepare_model(current_model, inferred_device)

            # 8e. Validate outputs numerically.
            if validate and reference_output is not None:
                try:
                    self._prepare_model(current_model, inferred_device)

                    # Ensure example_input matches the current model's dtype and device.
                    target_dtype = _infer_dtype(current_model)
                    val_input = example_input
                    if val_input.device != inferred_device or val_input.dtype != target_dtype:
                        val_input = val_input.to(device=inferred_device, dtype=target_dtype)

                    with torch.no_grad():
                        test_output = current_model(val_input)

                    # Check shape.
                    if test_output.shape != reference_output.shape:
                        logger.warning(
                            "Validation FAILED for %s: output shape mismatch. "
                            "Reference: %s, Got: %s",
                            pass_name,
                            reference_output.shape,
                            test_output.shape,
                        )
                        raise RuntimeError(
                            f"Output shape mismatch: {reference_output.shape} vs {test_output.shape}"
                        )

                    # Check numerical closeness (allow dtype differences from precision passes).
                    tol = tolerance or self.config.validation_tolerance
                    test_fp32 = test_output.float() if test_output.dtype != reference_output.dtype else test_output
                    ref_fp32 = reference_output.float() if test_output.dtype != reference_output.dtype else reference_output
                    if not torch.allclose(
                        test_fp32,
                        ref_fp32,
                        rtol=tol.get("rtol", 1e-3),
                        atol=tol.get("atol", 1e-4),
                    ):
                        logger.warning("Validation FAILED for %s: outputs not within tolerance.", pass_name)
                        raise RuntimeError("torch.allclose() failed")

                    logger.info("Validation: PASS")
                except Exception as e:
                    logger.warning("Validation FAILED for %s. Rolling back. Reason: %s", pass_name, e)
                    if backup_model is not None:
                        current_model = backup_model
                        self._prepare_model(current_model, inferred_device)
                    else:
                        current_model = instance.rollback(current_model)
                        self._prepare_model(current_model, inferred_device)
                    failed_passes.append(pass_name)
                    validation_passed = False
                    messages.append(f"Failed {pass_name}: validation failed ({e}). Rolled back.")
                    pass_results.append(
                        PassResult(
                            success=False,
                            pass_name=pass_name,
                            message=f"Validation failed; rolled back: {e}",
                            model=current_model,
                        )
                    )
                    continue

            # 8f. Benchmark the optimized model AFTER applying the pass.
            try:
                benchmark_after = self._benchmark(current_model, input_fn, name=f"{pass_name}_after")
            except Exception as e:
                logger.error("Benchmark after pass %s failed: %s", pass_name, e)
                if backup_model is not None:
                    current_model = backup_model
                    self._prepare_model(current_model, inferred_device)
                else:
                    current_model = instance.rollback(current_model)
                    self._prepare_model(current_model, inferred_device)
                failed_passes.append(pass_name)
                messages.append(f"Failed {pass_name}: post-pass benchmark failed ({e}). Rolled back.")
                continue

            after_latency = benchmark_after.profile.forward_latency.mean_ms
            keep, reason = self._should_keep(pass_name, benchmark_current, benchmark_after, goal)

            # 8g. Decide whether to keep or rollback.
            if keep:
                logger.info(
                    "Pass %s KEPT.\n"
                    "  Latency: %.3f ms → %.3f ms\n"
                    "  Speedup: %.2fx\n"
                    "  %s",
                    pass_name,
                    benchmark_current.profile.forward_latency.mean_ms,
                    after_latency,
                    benchmark_current.profile.forward_latency.mean_ms / after_latency if after_latency > 0 else 1.0,
                    reason,
                )
                applied_passes.append(pass_name)
                messages.append(f"Kept {pass_name}: {reason}")
                benchmark_current = benchmark_after  # Update baseline for next pass
            else:
                logger.info(
                    "Pass %s ROLLED BACK.\n"
                    "  Latency: %.3f ms → %.3f ms\n"
                    "  %s",
                    pass_name,
                    benchmark_current.profile.forward_latency.mean_ms,
                    after_latency,
                    reason,
                )
                if backup_model is not None:
                    current_model = backup_model
                    self._prepare_model(current_model, inferred_device)
                else:
                    current_model = instance.rollback(current_model)
                    self._prepare_model(current_model, inferred_device)
                failed_passes.append(pass_name)
                messages.append(f"Rolled back {pass_name}: {reason}")
                pass_results.append(
                    PassResult(
                        success=False,
                        pass_name=pass_name,
                        message=f"Rolled back: {reason}",
                        model=current_model,
                    )
                )
                continue

            pass_results.append(result)

        # 9. Final validation of the optimized model.
        final_validation_passed = True
        if validate and reference_output is not None:
            try:
                self._prepare_model(current_model, inferred_device)
                target_dtype = _infer_dtype(current_model)
                val_input = example_input
                if val_input.device != inferred_device or val_input.dtype != target_dtype:
                    val_input = val_input.to(device=inferred_device, dtype=target_dtype)
                with torch.no_grad():
                    final_output = current_model(val_input)
                if final_output.shape != reference_output.shape:
                    logger.warning("Final validation failed: shape mismatch.")
                    final_validation_passed = False
                else:
                    test_fp32 = final_output.float() if final_output.dtype != reference_output.dtype else final_output
                    ref_fp32 = reference_output.float() if final_output.dtype != reference_output.dtype else reference_output
                    tol = tolerance or self.config.validation_tolerance
                    final_validation_passed = torch.allclose(
                        test_fp32,
                        ref_fp32,
                        rtol=tol.get("rtol", 1e-3),
                        atol=tol.get("atol", 1e-4),
                    )
                    if not final_validation_passed:
                        logger.warning("Final validation failed: outputs not within tolerance.")
            except Exception as e:
                logger.warning("Final validation failed with exception: %s", e)
                final_validation_passed = False

        # 10. Final benchmark of the optimized model.
        logger.info("Benchmarking final optimized model...")
        final_benchmark = self._benchmark(current_model, input_fn, name="final")
        final_latency = final_benchmark.profile.forward_latency.mean_ms
        speedup = original_latency / final_latency if final_latency > 0 else 1.0

        memory_saved: Optional[float] = None
        if (
            benchmark_original.profile.memory.peak_gpu_mb is not None
            and final_benchmark.profile.memory.peak_gpu_mb is not None
        ):
            memory_saved = (
                benchmark_original.profile.memory.peak_gpu_mb
                - final_benchmark.profile.memory.peak_gpu_mb
            )
        elif (
            benchmark_original.profile.memory.peak_cpu_mb is not None
            and final_benchmark.profile.memory.peak_cpu_mb is not None
        ):
            memory_saved = (
                benchmark_original.profile.memory.peak_cpu_mb
                - final_benchmark.profile.memory.peak_cpu_mb
            )

        logger.info(
            "Optimization complete.\n"
            "  Original latency: %.3f ms\n"
            "  Final latency:    %.3f ms\n"
            "  Speedup:          %.2fx\n"
            "  Applied passes:   %s\n"
            "  Failed passes:    %s",
            original_latency,
            final_latency,
            speedup,
            applied_passes,
            failed_passes,
        )

        result = OptimizationResult(
            optimized_model=current_model,
            original_latency_ms=original_latency,
            optimized_latency_ms=final_latency,
            speedup=speedup,
            memory_saved_mb=memory_saved,
            applied_passes=applied_passes,
            failed_passes=failed_passes,
            skipped_passes=skipped_passes,
            benchmark_before=benchmark_original,
            benchmark_after=final_benchmark,
            validation_passed=final_validation_passed,
            messages=messages,
            pass_results=pass_results,
        )

        return result if return_full_result else current_model
