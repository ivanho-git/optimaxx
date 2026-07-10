"""Execution graph for Optimax."""

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Node:
    """A node in the execution graph."""

    id: str
    op: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "id": self.id,
            "op": self.op,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "params": self.params,
        }


@dataclass
class ExecutionGraph:
    """A graph representation of model execution."""

    nodes: list[Node] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation."""
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": self.edges,
        }

    def add_node(self, node: Node) -> None:
        """Add a node to the graph.

        Args:
            node: Node to add.
        """
        self.nodes.append(node)

    def add_edge(self, src: str, dst: str) -> None:
        """Add an edge between two nodes.

        Args:
            src: Source node ID.
            dst: Destination node ID.
        """
        self.edges.append((src, dst))


def build_graph(model: torch.nn.Module, example_input: torch.Tensor) -> ExecutionGraph:
    """Build an execution graph from a PyTorch model.

    This uses torch.fx to trace the model and produce a graph representation.

    Args:
        model: PyTorch model.
        example_input: Example input tensor for tracing.

    Returns:
        An ExecutionGraph instance.
    """
    graph = ExecutionGraph()
    try:
        traced = torch.fx.symbolic_trace(model)
        for node in traced.graph.nodes:
            op_type = node.op
            node_id = node.name
            inputs = [str(arg) for arg in node.args if isinstance(arg, torch.fx.Node)]
            outputs = [str(user) for user in node.users]
            params: dict[str, Any] = {}
            if node.target is not None:
                params["target"] = str(node.target)
            graph.add_node(Node(id=node_id, op=op_type, inputs=inputs, outputs=outputs, params=params))
            for inp in inputs:
                graph.add_edge(inp, node_id)
    except Exception as e:
        logger.warning("Failed to build execution graph via torch.fx: %s", e)
    return graph
