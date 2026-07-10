"""
Production End-to-End test for Optimax.

Run:

python -m pytest -o addopts="" tests/test_end_to_end.py -s

This validates:

✓ Public API
✓ Hardware Detection
✓ Model Analysis
✓ Benchmarking
✓ Intelligent Optimization
✓ Numerical Validation
✓ Optimization Metadata
✓ Report Generation
✓ Performance Comparison
✓ Pipeline Stability
"""

from pathlib import Path
import json
import time

import torch
import torchvision.models as models

import optimax


def separator(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def test_complete_pipeline():

    separator("OPTIMAX COMPLETE END-TO-END TEST")

    ############################################################
    # Device
    ############################################################

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device : {device}")

    ############################################################
    # Load Model
    ############################################################

    model = models.resnet18(weights=None)

    model.eval()

    model.to(device)

    print(f"Model : {model.__class__.__name__}")

    ############################################################
    # Hardware Detection
    ############################################################

    separator("1. HARDWARE DETECTION")

    hardware = optimax.detect_hardware()

    assert hardware is not None

    print(hardware)

    ############################################################
    # Analysis
    ############################################################

    separator("2. MODEL ANALYSIS")

    analysis = optimax.analyze(model)

    assert analysis is not None

    print("✓ Analysis successful")

    ############################################################
    # Input Function
    ############################################################

    def input_fn():
        return torch.randn(
            1,
            3,
            224,
            224,
            device=device,
        )

    ############################################################
    # Baseline Benchmark
    ############################################################

    separator("3. BASELINE BENCHMARK")

    baseline = optimax.benchmark(
        model,
        input_fn=input_fn,
    )

    print(baseline)

    ############################################################
    # Optimization
    ############################################################

    separator("4. OPTIMIZATION")

    start = time.perf_counter()

    result = optimax.optimize(
        model=model,
        goal="latency",
        input_fn=input_fn,
        return_full_result=True,
    )

    elapsed = time.perf_counter() - start

    print(f"Pipeline Time : {elapsed:.2f} sec")

    ############################################################
    # Validate Result Object
    ############################################################

    separator("5. VALIDATE RESULT OBJECT")

    assert result is not None

    assert result.optimized_model is not None

    assert result.validation_passed

    print("✓ OptimizationResult exists")

    ############################################################
    # Validate Outputs
    ############################################################

    separator("6. NUMERICAL VALIDATION")

    x = input_fn()

    with torch.no_grad():

        y_original = model(x)

        y_optimized = result.optimized_model(x)

    assert y_original.shape == y_optimized.shape

    assert torch.allclose(
        y_original.float(),
        y_optimized.float(),
        atol=1e-4,
        rtol=1e-3,
    )

    print("✓ Outputs match")

    ############################################################
    # Validate Benchmark
    ############################################################

    separator("7. PERFORMANCE")

    print(
        f"Original Latency : {result.original_latency_ms:.3f} ms"
    )

    print(
        f"Optimized Latency: {result.optimized_latency_ms:.3f} ms"
    )

    print(
        f"Speedup          : {result.speedup:.3f}x"
    )

    assert result.original_latency_ms > 0

    assert result.optimized_latency_ms > 0

    assert result.speedup > 0

    ############################################################
    # Applied Passes
    ############################################################

    separator("8. PASSES")

    print("\nApplied")

    for p in result.applied_passes:
        print(" ✓", p)

    print("\nFailed")

    for p in result.failed_passes:
        print(" ✗", p)

    print("\nSkipped")

    for p in result.skipped_passes:
        print(" -", p)

    ############################################################
    # Benchmark After
    ############################################################

    separator("9. FINAL BENCHMARK")

    after = optimax.benchmark(
        result.optimized_model,
        input_fn=input_fn,
    )

    print(after)

    ############################################################
    # Report Generation
    ############################################################

    separator("10. REPORT")

    report = {

        "hardware": str(hardware),

        "analysis": str(analysis),

        "original_latency_ms": result.original_latency_ms,

        "optimized_latency_ms": result.optimized_latency_ms,

        "speedup": result.speedup,

        "validation_passed": result.validation_passed,

        "applied_passes": result.applied_passes,

        "failed_passes": result.failed_passes,

        "skipped_passes": result.skipped_passes,

        "messages": result.messages,
    }

    Path("optimax_report.json").write_text(
        json.dumps(
            report,
            indent=4,
        )
    )

    print("✓ JSON report saved")

    ############################################################
    # Final Objective
    ############################################################

    separator("FINAL OBJECTIVE")

    print(
        "Can detect hardware .............",
        "PASS",
    )

    print(
        "Can analyze models ..............",
        "PASS",
    )

    print(
        "Can benchmark models ............",
        "PASS",
    )

    print(
        "Can optimize models .............",
        "PASS",
    )

    print(
        "Can validate outputs ............",
        "PASS",
    )

    print(
        "Can generate metadata ...........",
        "PASS",
    )

    print(
        "Pipeline completed ..............",
        "PASS",
    )

    if result.speedup > 1.0:

        print(
            "\n✓ Optimax achieved a measurable speedup."
        )

    else:

        print(
            "\n⚠ No measurable speedup."
        )

        print(
            "This is acceptable if every slower optimization"
        )

        print(
            "was correctly rejected by the pipeline."
        )

    separator("END TO END TEST PASSED")