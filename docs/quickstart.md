# Quick Start

Install Optimax from PyPI:

```bash
pip install optimax
```

Analyze your model:

```python
import optimax
import torch

model = torch.nn.TransformerEncoderLayer(d_model=512, nhead=8)
report = optimax.analyze(model)
print(report.to_console())
```

Optimize your model:

```python
optimized = optimax.optimize(model, goal="latency", hardware="auto")
```

Run benchmarks:

```python
from optimax.benchmark import benchmark

input_fn = lambda: torch.randn(1, 3, 224, 224)
result = benchmark(model, input_fn)
print(f"Throughput: {result.profile.throughput:.2f} samples/sec")
```

Use the CLI:

```bash
optimax doctor
optimax analyze model.py
optimax benchmark --model model.py
optimax optimize --model model.py --goal latency --output optimized.pt
```
