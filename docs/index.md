# Welcome to Optimax

Optimax is an intelligent AI model optimization framework for PyTorch.

## Quick Links

- [Quick Start](quickstart.md)
- [User Guide](guides/analysis.md)
- [API Reference](api/optimax.md)
- [Developer Guide](guides/architecture.md)

## Overview

Optimax automatically analyzes hardware, profiles models, recommends optimizations, applies safe transformations, benchmarks performance, and generates rich reports.

```python
import optimax

report = optimax.analyze(model)
optimized = optimax.optimize(model, goal="latency", hardware="auto")
```
