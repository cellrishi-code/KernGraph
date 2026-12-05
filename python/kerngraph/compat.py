"""Optional NetworkX interoperability helpers (NetworkX is not a required dependency)."""

from __future__ import annotations

from typing import Any


def _require_networkx() -> Any:
    try:
        import networkx as nx  # type: ignore

        return nx
    except ImportError as exc:
        raise ImportError(
            "NetworkX is required for kerngraph.compat conversion helpers. "
            "Install it with `pip install networkx`."
        ) from exc


def from_networkx(nx_graph: Any) -> Any:
    """Converts a NetworkX ``Graph`` or ``DiGraph`` into a KernGraph ``Graph`` or ``DiGraph``."""
    _require_networkx()
    from .graphs import DiGraph, Graph

    if nx_graph.is_multigraph():
        raise TypeError("MultiGraph / MultiDiGraph conversion is not supported yet")

    kg_graph = DiGraph() if nx_graph.is_directed() else Graph()
    for node, attrs in nx_graph.nodes(data=True):
        kg_graph.add_node(node, **attrs)

    edges = []
    for u, v, data in nx_graph.edges(data=True):
        w = data.get("weight")
        if w is not None:
            edges.append((u, v, float(w)))
        else:
            edges.append((u, v))
    kg_graph.add_edges_from(edges)

    for u, v, data in nx_graph.edges(data=True):
        extra = {k: val for k, val in data.items() if k != "weight"}
        if extra:
            kg_graph.set_edge_attrs(u, v, **extra)
    return kg_graph


def to_networkx(kg_graph: Any) -> Any:
    """Converts a KernGraph graph into a NetworkX ``Graph`` or ``DiGraph``."""
    nx = _require_networkx()
    nx_graph = nx.DiGraph() if kg_graph.directed else nx.Graph()

    for node in kg_graph.nodes():
        attrs = (
            kg_graph.node_attrs(node)
            if hasattr(kg_graph, "node_attrs")
            else {}
        )
        nx_graph.add_node(node, **attrs)

    has_weights = False
    for edge in kg_graph.edges(weights=True):
        u, v, w = edge
        if w != 1.0:
            has_weights = True
        attrs = (
            dict(kg_graph.edge_attrs(u, v))
            if hasattr(kg_graph, "edge_attrs")
            else {}
        )
        if w != 1.0 or has_weights:
            attrs["weight"] = w
        nx_graph.add_edge(u, v, **attrs)

    return nx_graph
