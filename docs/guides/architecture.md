# Architecture Guide

Optimax is designed as a modular, scalable optimization framework.

## Module Overview

- **hardware**: Environment detection
- **analyzer**: Model introspection
- **profiler**: Performance measurement
- **benchmark**: Comparative evaluation
- **optimizer**: Pass orchestration
- **graph**: Execution graph analysis
- **memory**: Memory tracking
- **report**: Multi-format reporting
- **config**: Configuration management
- **logging**: Structured logging
- **cli**: Command-line interface

## Design Principles

1. **Modularity**: Each module is independent and testable.
2. **Extensibility**: New passes are added via the registry.
3. **Safety**: Every pass is validated and can be rolled back.
4. **Observability**: Detailed logs and reports at every step.

## Adding a New Pass

1. Create a class inheriting from `OptimizationPass`.
2. Implement `apply`, `validate`, and `rollback`.
3. Register with `@PassRegistry.register`.
4. Add tests in `tests/unit/test_optimizer.py`.
