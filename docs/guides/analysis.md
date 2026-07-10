# Analysis Guide

Optimax provides deep model analysis via `optimax.analyze()`.

## What is Analyzed

- Parameter counts (total, trainable, frozen)
- Layer hierarchy and module tree
- Estimated FLOPs
- Memory usage estimates
- Tensor activation shapes

## Example

```python
import optimax
import torch

model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10),
)
profile = optimax.analyze(model)

print(f"Parameters: {profile.total_parameters}")
print(f"Model size: {profile.model_size_mb:.2f} MB")
```

## Using Example Input

Pass an example input to trace activation shapes:

```python
example = torch.randn(4, 784)
profile = optimax.analyze(model, example_input=example)
print(f"Activations: {len(profile.tensor_profiles)}")
```
