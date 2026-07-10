"""Tests for the graph module."""

import pytest
import torch
import torch.nn as nn

from optimax.graph import build_graph, ExecutionGraph, Node


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestGraph:
    """Test suite for graph building."""

    def test_build_graph(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        graph = build_graph(model, example)
        assert isinstance(graph, ExecutionGraph)
        assert len(graph.nodes) > 0

    def test_graph_nodes(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        graph = build_graph(model, example)
        for node in graph.nodes:
            assert isinstance(node, Node)
            assert node.id

    def test_graph_to_dict(self) -> None:
        model = SimpleModel()
        example = torch.randn(2, 10)
        graph = build_graph(model, example)
        d = graph.to_dict()
        assert "nodes" in d
        assert "edges" in d

    def test_add_node_and_edge(self) -> None:
        graph = ExecutionGraph()
        node_a = Node(id="a", op="placeholder")
        node_b = Node(id="b", op="call_module", inputs=["a"])
        graph.add_node(node_a)
        graph.add_node(node_b)
        graph.add_edge("a", "b")
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1
