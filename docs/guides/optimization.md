# Optimization Guide

Optimax applies modular, independent optimization passes.

## Built-in Passes

- `torch_compile`: `torch.compile()` for PyTorch 2.x
- `mixed_precision`: fp16/bf16 conversion
- `flash_attention`: SDPA/FlashAttention replacement
- `quantization`: dynamic INT8 quantization
- `operator_fusion`: fuse compatible ops via torch.fx
- `gradient_checkpointing`: trade compute for memory
- `onnx_export`: export to ONNX
- `tensorrt`: compile with Torch-TensorRT

## Example

```python
import optimax

optimized = optimax.optimize(
    model,
    goal="latency",
    passes=["torch_compile", "mixed_precision"],
    example_input=torch.randn(1, 3, 224, 224),
)
```

## Validation

Each pass is validated with an example input and rolled back if it fails.

## Custom Passes

Implement `OptimizationPass` and register with `PassRegistry`:

```python
from optimax.optimizer import OptimizationPass, PassResult, PassRegistry

@PassRegistry.register
class MyPass(OptimizationPass):
    name = "my_pass"

    def apply(self, model, **kwargs):
        # ... optimize ...
        return PassResult(success=True, pass_name=self.name, message="ok", model=model)
```
