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
    """Converts a NetworkX ``Graph``, ``DiGraph``, ``MultiGraph``, or ``MultiDiGraph`` into KernGraph."""
    _require_networkx()
    from .graphs import DiGraph, Graph, MultiDiGraph, MultiGraph

    if nx_graph.is_multigraph():
        kg_mg = MultiDiGraph(**dict(nx_graph.graph)) if nx_graph.is_directed() else MultiGraph(**dict(nx_graph.graph))
        for node, attrs in nx_graph.nodes(data=True):
            kg_mg.add_node(node, **attrs)
        for u, v, k, data in nx_graph.edges(keys=True, data=True):
            kg_mg.add_edge(u, v, key=k, **data)
        return kg_mg

    kg_graph = DiGraph(**dict(nx_graph.graph)) if nx_graph.is_directed() else Graph(**dict(nx_graph.graph))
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
    """Converts a KernGraph graph into a NetworkX ``Graph``, ``DiGraph``, ``MultiGraph``, or ``MultiDiGraph``."""
    nx = _require_networkx()
    is_multi = bool(getattr(kg_graph, "is_multigraph", lambda: False)())
    if is_multi:
        nx_mg = nx.MultiDiGraph() if kg_graph.directed else nx.MultiGraph()
        if hasattr(kg_graph, "graph") and isinstance(kg_graph.graph, dict):
            nx_mg.graph.update(kg_graph.graph)
        for node in kg_graph.nodes():
            attrs = kg_graph.node_attrs(node) if hasattr(kg_graph, "node_attrs") else {}
            nx_mg.add_node(node, **attrs)
        for u, v, k, data in kg_graph.edges(keys=True, data=True):
            nx_mg.add_edge(u, v, key=k, **data)
        return nx_mg

    nx_graph = nx.DiGraph() if kg_graph.directed else nx.Graph()
    if hasattr(kg_graph, "graph") and isinstance(kg_graph.graph, dict):
        nx_graph.graph.update(kg_graph.graph)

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
