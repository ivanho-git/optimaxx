"""Model analysis for Optimax."""

from typing import Any, Optional

import torch

from optimax.analyzer.models import LayerInfo, ModelProfile, TensorProfile
from optimax.logging import get_logger

logger = get_logger(__name__)


class ModelAnalyzer:
    """Analyzes PyTorch models and collects comprehensive statistics."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Initialize the analyzer with a model.

        Args:
            model: PyTorch model to analyze.
        """
        self.model = model
        self._hooks: list[Any] = []
        self._activation_shapes: dict[str, list[tuple[int, ...]]] = {}

    def _register_forward_hooks(self) -> None:
        """Register forward hooks to capture activation shapes."""
        self._activation_shapes.clear()

        def hook(name: str) -> Any:
            def fn(_module: torch.nn.Module, input: Any, output: Any) -> None:
                shapes: list[tuple[int, ...]] = []
                if isinstance(output, torch.Tensor):
                    shapes.append(tuple(output.shape))
                elif isinstance(output, (list, tuple)):
                    for o in output:
                        if isinstance(o, torch.Tensor):
                            shapes.append(tuple(o.shape))
                self._activation_shapes[name] = shapes

            return fn

        for name, module in self.model.named_modules():
            if name:
                h = module.register_forward_hook(hook(name))
                self._hooks.append(h)

    def _remove_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @staticmethod
    def _count_flops_linear(module: torch.nn.Linear, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs for a linear layer.

        Args:
            module: Linear module.
            input_shape: Input tensor shape.

        Returns:
            Estimated FLOPs.
        """
        # FLOPs = 2 * in_features * out_features * batch_size (assuming matmul)
        in_features = module.in_features
        out_features = module.out_features
        batch_size = int(torch.prod(torch.tensor(input_shape[:-1])))
        return 2 * in_features * out_features * batch_size

    @staticmethod
    def _count_flops_conv(module: torch.nn.modules.conv._ConvNd, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs for a convolution layer.

        Args:
            module: Conv module.
            input_shape: Input tensor shape (N, C_in, ...).

        Returns:
            Estimated FLOPs.
        """
        # FLOPs = 2 * output_elements * kernel_elements * C_in / groups
        output_shape = module(output_shape=input_shape)  # type: ignore[arg-type]
        # Simpler estimation: use formula
        kernel_dims = list(module.kernel_size)
        kernel_elements = int(torch.prod(torch.tensor(kernel_dims)))
        in_channels = module.in_channels
        out_channels = module.out_channels
        groups = module.groups
        # Output spatial size
        if len(input_shape) == 4:  # 2D conv
            batch_size, _, h, w = input_shape
            out_h = (h + 2 * module.padding[0] - module.dilation[0] * (kernel_dims[0] - 1) - 1) // module.stride[0] + 1
            out_w = (w + 2 * module.padding[1] - module.dilation[1] * (kernel_dims[1] - 1) - 1) // module.stride[1] + 1
            output_elements = batch_size * out_h * out_w
        elif len(input_shape) == 5:  # 3D conv
            batch_size, _, d, h, w = input_shape
            out_d = (d + 2 * module.padding[0] - module.dilation[0] * (kernel_dims[0] - 1) - 1) // module.stride[0] + 1
            out_h = (h + 2 * module.padding[1] - module.dilation[1] * (kernel_dims[1] - 1) - 1) // module.stride[1] + 1
            out_w = (w + 2 * module.padding[2] - module.dilation[2] * (kernel_dims[2] - 1) - 1) // module.stride[2] + 1
            output_elements = batch_size * out_d * out_h * out_w
        elif len(input_shape) == 3:  # 1D conv
            batch_size, _, l = input_shape
            out_l = (l + 2 * module.padding[0] - module.dilation[0] * (kernel_dims[0] - 1) - 1) // module.stride[0] + 1
            output_elements = batch_size * out_l
        else:
            return 0
        return 2 * output_elements * kernel_elements * in_channels * out_channels // groups

    def _estimate_module_flops(
        self, module: torch.nn.Module, input_shapes: list[tuple[int, ...]]
    ) -> Optional[int]:
        """Estimate FLOPs for a single module.

        Args:
            module: A PyTorch module.
            input_shapes: List of input tensor shapes.

        Returns:
            Estimated FLOPs or None if not supported.
        """
        if not input_shapes:
            return None
        input_shape = input_shapes[0]
        if isinstance(module, torch.nn.Linear):
            return self._count_flops_linear(module, input_shape)
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            return self._count_flops_conv(module, input_shape)
        return None

    def _analyze_module(self, name: str, module: torch.nn.Module) -> LayerInfo:
        """Recursively analyze a module and its children.

        Args:
            name: Module name.
            module: PyTorch module.

        Returns:
            LayerInfo with statistics.
        """
        params = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen = params - trainable
        memory_mb = sum(p.numel() * p.element_size() for p in module.parameters()) / (1024 * 1024)
        input_shapes = self._activation_shapes.get(name, [])
        flops = self._estimate_module_flops(module, input_shapes)
        children: list[LayerInfo] = []
        for child_name, child_module in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            children.append(self._analyze_module(full_name, child_module))
        return LayerInfo(
            name=name,
            type=module.__class__.__name__,
            parameters=params,
            trainable_parameters=trainable,
            frozen_parameters=frozen,
            input_shapes=[tuple(s) for s in input_shapes],
            memory_mb=memory_mb,
            flops=flops,
            children=children,
        )

    def analyze(
        self,
        example_input: Optional[torch.Tensor] = None,
    ) -> ModelProfile:
        """Analyze the model and return a comprehensive profile.

        Args:
            example_input: Optional example input tensor for activation tracing.

        Returns:
            A ModelProfile instance.
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        model_size = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 * 1024)
        estimated_memory = model_size  # Base estimate

        if example_input is not None:
            self._register_forward_hooks()
            try:
                self.model(example_input)
            except Exception as e:
                logger.warning("Forward pass with example_input failed: %s", e)
            self._remove_hooks()

        layer_hierarchy = []
        for name, module in self.model.named_children():
            layer_hierarchy.append(self._analyze_module(name, module))

        layer_count = sum(1 for _ in self.model.modules()) - 1  # exclude root

        # Estimate total FLOPs from layer hierarchy
        estimated_flops: Optional[int] = None
        try:
            total_flops = 0
            def sum_flops(layers: list[LayerInfo]) -> None:
                nonlocal total_flops
                for layer in layers:
                    if layer.flops is not None:
                        total_flops += layer.flops
                    sum_flops(layer.children)
            sum_flops(layer_hierarchy)
            estimated_flops = total_flops
        except Exception:
            pass

        tensor_profiles: list[TensorProfile] = []
        for shapes in self._activation_shapes.values():
            for shape in shapes:
                elements = int(torch.prod(torch.tensor(shape)))
                memory_bytes = elements * 4  # assume float32
                tensor_profiles.append(
                    TensorProfile(
                        shape=shape,
                        dtype="float32",
                        elements=elements,
                        memory_bytes=memory_bytes,
                    )
                )

        # Add activation memory to estimated memory
        activation_memory = sum(t.memory_bytes for t in tensor_profiles) / (1024 * 1024)
        estimated_memory += activation_memory

        return ModelProfile(
            total_parameters=total_params,
            trainable_parameters=trainable_params,
            frozen_parameters=frozen_params,
            model_size_mb=model_size,
            estimated_memory_mb=estimated_memory,
            estimated_flops=estimated_flops,
            layer_hierarchy=layer_hierarchy,
            layer_count=layer_count,
            tensor_profiles=tensor_profiles,
        )


def analyze(
    model: torch.nn.Module,
    example_input: Optional[torch.Tensor] = None,
) -> ModelProfile:
    """Convenience function to analyze a model.

    Args:
        model: PyTorch model to analyze.
        example_input: Optional example input for activation tracing.

    Returns:
        A ModelProfile instance.
    """
    analyzer = ModelAnalyzer(model)
    return analyzer.analyze(example_input)
