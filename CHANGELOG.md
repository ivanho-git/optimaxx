# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-07-10

### Added
- Initial release of Optimax.
- Hardware detection module supporting CPU, GPU, CUDA, ROCm, Apple Metal, TPU, RAM, and VRAM.
- Model analyzer for PyTorch models with parameter counts, FLOPs estimation, layer hierarchy, and memory analysis.
- Profiler with forward/backward latency, throughput, peak memory, and percentile measurements.
- Benchmark engine with statistical comparison and regression detection.
- Recommendation engine generating actionable optimization suggestions with risk assessment.
- Optimization engine with modular passes: TorchCompilePass, MixedPrecisionPass, FlashAttentionPass, QuantizationPass, OperatorFusionPass, GradientCheckpointPass, ONNXExportPass, TensorRTPass.
- Report generation in JSON, HTML, Markdown, and console formats.
- Command-line interface (`optimax`) for analyze, benchmark, optimize, report, and doctor commands.
- Structured logging with verbose and debug modes.
- Configuration support via pyproject.toml, YAML, JSON, and environment variables.
- Comprehensive test suite targeting >90% coverage.
- GitHub Actions CI/CD pipeline for testing, linting, type checking, and documentation publishing.
- MkDocs documentation with API reference, quick start, examples, and developer guide.
