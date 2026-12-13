"""Lightweight NetworkX-compatible lazy graph views backed by KernGraph Rust storage."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from typing import Any, Dict, List, Optional, Tuple, Union


class _NodeAttrProxy(MutableMapping):
    """Live mutable attribute view for a single node on a labelled graph."""

    __slots__ = ("_graph", "_node")

    def __init__(self, graph: Any, node: Any) -> None:
        self._graph = graph
        self._node = node

    def _backing(self) -> Dict[str, Any]:
        return self._graph._get_node_attr_dict(self._node)

    def __getitem__(self, key: str) -> Any:
        return self._backing()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._graph.set_node_attrs(self._node, **{key: value})

    def __delitem__(self, key: str) -> None:
        self._graph._delete_node_attr(self._node, key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._backing())

    def __len__(self) -> int:
        return len(self._backing())

    def copy(self) -> Dict[str, Any]:
        return dict(self._backing())

    def __repr__(self) -> str:
        return repr(self._backing())


class _EdgeAttrProxy(MutableMapping):
    """Live mutable attribute view for a single edge ``(u, v)`` on a labelled graph."""

    __slots__ = ("_graph", "_u", "_v")

    def __init__(self, graph: Any, u: Any, v: Any) -> None:
        self._graph = graph
        self._u = u
        self._v = v

    def _snapshot(self) -> Dict[str, Any]:
        data = self._graph.get_edge_data(self._u, self._v, default=None)
        if data is None:
            raise KeyError((self._u, self._v))
        return data

    def __getitem__(self, key: str) -> Any:
        return self._snapshot()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._graph.set_edge_attrs(self._u, self._v, **{key: value})

    def __delitem__(self, key: str) -> None:
        self._graph._delete_edge_attr(self._u, self._v, key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._snapshot())

    def __len__(self) -> int:
        return len(self._snapshot())

    def copy(self) -> Dict[str, Any]:
        return dict(self._snapshot())

    def __repr__(self) -> str:
        return repr(self._snapshot())


class NeighborDict(Mapping):
    """Mapping view over neighbors of a node ``u`` (`G[u]`), resolving weights/attrs lazily."""

    __slots__ = ("_graph", "_node")

    def __init__(self, graph: Any, node: Any) -> None:
        self._graph = graph
        self._node = node

    def __getitem__(self, nbr: Any) -> MutableMapping:
        data = self._graph._get_edge_attr_proxy(self._node, nbr)
        if data is None:
            raise KeyError(nbr)
        return data

    def __iter__(self) -> Iterator[Any]:
        return iter(self._graph.neighbors(self._node))

    def __len__(self) -> int:
        return int(self._graph.out_degree(self._node))

    def __contains__(self, nbr: object) -> bool:
        try:
            return bool(self._graph.has_edge(self._node, nbr))
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"NeighborDict({dict(self.items())!r})"


class AdjacencyView(Mapping):
    """Mapping view over graph adjacency (`G.adj`)."""

    __slots__ = ("_graph",)

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def __getitem__(self, node: Any) -> NeighborDict:
        if not self._graph.has_node(node):
            raise KeyError(node)
        return NeighborDict(self._graph, node)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._graph._raw_nodes())

    def __len__(self) -> int:
        return int(self._graph.num_nodes)

    def __contains__(self, node: object) -> bool:
        return bool(self._graph.has_node(node))

    def __repr__(self) -> str:
        return f"AdjacencyView(num_nodes={self._graph.num_nodes})"


class NodeView:
    """Callable, iterable, subscriptable NetworkX-compatible node view (`G.nodes`)."""

    __slots__ = ("_graph",)

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def __call__(
        self, data: Union[bool, str] = False, default: Any = None
    ) -> List[Any]:
        nodes = self._graph._raw_nodes()
        if data is False:
            return nodes
        if data is True:
            return [(n, self._graph._get_node_attr_dict(n)) for n in nodes]
        return [
            (n, self._graph._get_node_attr_dict(n).get(data, default)) for n in nodes
        ]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._graph._raw_nodes())

    def __len__(self) -> int:
        return int(self._graph.num_nodes)

    def __contains__(self, node: object) -> bool:
        return bool(self._graph.has_node(node))

    def __getitem__(self, node: Any) -> Any:
        if not self._graph.has_node(node):
            raise KeyError(node)
        if hasattr(self._graph, "_get_node_attr_proxy"):
            return self._graph._get_node_attr_proxy(node)
        return self._graph._get_node_attr_dict(node)

    def __repr__(self) -> str:
        return f"NodeView({self._graph._raw_nodes()!r})"


class EdgeView:
    """Callable, iterable, subscriptable NetworkX-compatible edge view (`G.edges`)."""

    __slots__ = ("_graph", "_kind")

    def __init__(self, graph: Any, kind: str = "out") -> None:
        self._graph = graph
        self._kind = kind  # "out" or "in"

    def _raw_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        if self._kind == "in":
            return self._graph._raw_in_edges(weights=weights)
        return self._graph._raw_edges(weights=weights)

    def __call__(
        self,
        nbunch: Any = None,
        data: Union[bool, str] = False,
        default: Any = None,
        weights: bool = False,
    ) -> List[Tuple[Any, ...]]:
        if nbunch is None and data is False:
            return self._raw_edges(weights=weights)

        allowed: Optional[set] = None
        raw: Optional[List[Tuple[Any, ...]]] = None
        if nbunch is not None:
            if self._graph.has_node(nbunch) or not isinstance(nbunch, Iterable) or isinstance(
                nbunch, (str, bytes)
            ):
                target_nodes = [nbunch] if self._graph.has_node(nbunch) else []
            else:
                # Preserve order and deduplicate
                seen_n: set = set()
                target_nodes = []
                for n in nbunch:
                    if n not in seen_n and self._graph.has_node(n):
                        seen_n.add(n)
                        target_nodes.append(n)
            if not target_nodes:
                return []
            if hasattr(self._graph, "_raw_edges_for_nodes") and len(target_nodes) <= max(
                1, self._graph.num_nodes // 4
            ):
                raw = self._graph._raw_edges_for_nodes(
                    target_nodes, kind=self._kind, weights=True
                )
            else:
                allowed = set(target_nodes)

        directed = self._graph.directed
        if raw is None:
            raw = self._raw_edges(weights=True)
        out: List[Tuple[Any, ...]] = []
        for u, v, w in raw:
            if allowed is not None:
                if self._kind == "in":
                    if v not in allowed:
                        continue
                elif directed:
                    if u not in allowed:
                        continue
                else:
                    if u not in allowed and v not in allowed:
                        continue
            if data is False:
                if weights:
                    out.append((u, v, w))
                else:
                    out.append((u, v))
            else:
                attr_dict = self._graph._build_edge_attr_dict(u, v, w)
                if data is True:
                    out.append((u, v, attr_dict))
                else:
                    out.append((u, v, attr_dict.get(data, default)))
        return out

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        return iter(self._raw_edges(weights=False))

    def __len__(self) -> int:
        return int(self._graph.num_edges)

    def __contains__(self, edge: object) -> bool:
        if not isinstance(edge, tuple) or len(edge) < 2:
            return False
        return bool(self._graph.has_edge(edge[0], edge[1]))

    def __getitem__(self, edge: Tuple[Any, Any]) -> Any:
        u, v = edge
        data = self._graph._get_edge_attr_proxy(u, v)
        if data is None:
            raise KeyError(edge)
        return data

    def __repr__(self) -> str:
        return f"EdgeView(num_edges={self._graph.num_edges})"


class DegreeView:
    """Callable and iterable degree view preserving ``G.degree(u) -> int`` compatibility."""

    __slots__ = ("_graph", "_fn")

    def __init__(self, graph: Any, fn_name: str = "degree") -> None:
        self._graph = graph
        self._fn = fn_name

    def _single(self, node: Any) -> int:
        fn = getattr(self._graph, f"_single_{self._fn}")
        return int(fn(node))

    def __call__(self, nbunch: Any = None) -> Any:
        if nbunch is None:
            return [(u, self._single(u)) for u in self._graph._raw_nodes()]
        if self._graph.has_node(nbunch):
            return self._single(nbunch)
        if isinstance(nbunch, Iterable) and not isinstance(nbunch, (str, bytes)):
            return [(u, self._single(u)) for u in nbunch if self._graph.has_node(u)]
        # Preserve KeyError for missing single node
        return self._single(nbunch)

    def __getitem__(self, node: Any) -> int:
        return self._single(node)

    def __iter__(self) -> Iterator[Tuple[Any, int]]:
        for u in self._graph._raw_nodes():
            yield (u, self._single(u))

    def __len__(self) -> int:
        return int(self._graph.num_nodes)

    def __repr__(self) -> str:
        return f"DegreeView({dict(iter(self))!r})"


class _MultiEdgeAttrProxy(MutableMapping):
    """Live mutable attribute view for a single edge ``(u, v, key)`` on a MultiGraph."""

    __slots__ = ("_graph", "_u", "_v", "_key")

    def __init__(self, graph: Any, u: Any, v: Any, key: Any) -> None:
        self._graph = graph
        self._u = u
        self._v = v
        self._key = key

    def _snapshot(self) -> Dict[str, Any]:
        data = self._graph._get_multi_edge_data_single(self._u, self._v, self._key)
        if data is None:
            raise KeyError((self._u, self._v, self._key))
        return data

    def __getitem__(self, attr_key: str) -> Any:
        return self._snapshot()[attr_key]

    def __setitem__(self, attr_key: str, value: Any) -> None:
        self._graph.set_edge_attrs(self._u, self._v, key=self._key, **{attr_key: value})

    def __delitem__(self, attr_key: str) -> None:
        self._graph._delete_multi_edge_attr(self._u, self._v, self._key, attr_key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._snapshot())

    def __len__(self) -> int:
        return len(self._snapshot())

    def copy(self) -> Dict[str, Any]:
        return dict(self._snapshot())

    def __repr__(self) -> str:
        return repr(self._snapshot())


class MultiEdgeKeyView(Mapping):
    """Mapping view over parallel edge keys between ``u`` and ``v`` (`G[u][v]`)."""

    __slots__ = ("_graph", "_u", "_v")

    def __init__(self, graph: Any, u: Any, v: Any) -> None:
        self._graph = graph
        self._u = u
        self._v = v

    def _keys(self) -> List[Any]:
        return self._graph._edge_keys_for_pair(self._u, self._v)

    def __getitem__(self, key: Any) -> _MultiEdgeAttrProxy:
        if not self._graph.has_edge(self._u, self._v, key=key):
            raise KeyError(key)
        return _MultiEdgeAttrProxy(self._graph, self._u, self._v, key)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._keys())

    def __len__(self) -> int:
        return len(self._keys())

    def __contains__(self, key: object) -> bool:
        try:
            return bool(self._graph.has_edge(self._u, self._v, key=key))
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"MultiEdgeKeyView({{k: self[k] for k in self._keys()!r}})"


class MultiNeighborDict(Mapping):
    """Neighbor mapping for MultiGraph (`G[u] -> {v: {key: attrs}}`)."""

    __slots__ = ("_graph", "_node")

    def __init__(self, graph: Any, node: Any) -> None:
        self._graph = graph
        self._node = node

    def __getitem__(self, nbr: Any) -> MultiEdgeKeyView:
        if not self._graph.has_edge(self._node, nbr):
            raise KeyError(nbr)
        return MultiEdgeKeyView(self._graph, self._node, nbr)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._graph.neighbors(self._node))

    def __len__(self) -> int:
        return len(self._graph.neighbors(self._node))

    def __contains__(self, nbr: object) -> bool:
        try:
            return bool(self._graph.has_edge(self._node, nbr))
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"MultiNeighborDict({dict(self.items())!r})"


class MultiEdgeView:
    """NetworkX-compatible edge view for MultiGraph / MultiDiGraph."""

    __slots__ = ("_graph", "_kind")

    def __init__(self, graph: Any, kind: str = "out") -> None:
        self._graph = graph
        self._kind = kind

    def _all_entries(self) -> List[Tuple[Any, Any, Any, float]]:
        return self._graph._raw_multi_edges(kind=self._kind)

    def __call__(
        self,
        nbunch: Any = None,
        data: Union[bool, str] = False,
        keys: bool = False,
        default: Any = None,
        weights: bool = False,
    ) -> List[Tuple[Any, ...]]:
        allowed: Optional[set] = None
        if nbunch is not None:
            if self._graph.has_node(nbunch) or not isinstance(nbunch, Iterable) or isinstance(
                nbunch, (str, bytes)
            ):
                allowed = {nbunch} if self._graph.has_node(nbunch) else set()
            else:
                allowed = {n for n in nbunch if self._graph.has_node(n)}
            if not allowed:
                return []

        directed = self._graph.directed
        out: List[Tuple[Any, ...]] = []
        for u, v, k, w in self._all_entries():
            if allowed is not None:
                if self._kind == "in":
                    if v not in allowed:
                        continue
                elif directed:
                    if u not in allowed:
                        continue
                else:
                    if u not in allowed and v not in allowed:
                        continue

            item: List[Any] = [u, v]
            if keys:
                item.append(k)
            if data is not False:
                attr_dict = self._graph._build_multi_edge_attr_dict(u, v, k, w)
                if data is True:
                    item.append(attr_dict)
                else:
                    item.append(attr_dict.get(data, default))
            elif weights:
                item.append(w)
            out.append(tuple(item))
        return out

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        for u, v, _, _ in self._all_entries():
            yield (u, v)

    def __len__(self) -> int:
        return int(self._graph.num_edges)

    def __contains__(self, edge: object) -> bool:
        if not isinstance(edge, tuple):
            return False
        if len(edge) == 2:
            return bool(self._graph.has_edge(edge[0], edge[1]))
        if len(edge) == 3:
            return bool(self._graph.has_edge(edge[0], edge[1], key=edge[2]))
        return False

    def __getitem__(self, edge: Tuple[Any, ...]) -> Any:
        if len(edge) != 3:
            raise KeyError("MultiGraph edge indexing requires (u, v, key)")
        u, v, key = edge
        if not self._graph.has_edge(u, v, key=key):
            raise KeyError(edge)
        return _MultiEdgeAttrProxy(self._graph, u, v, key)

    def __repr__(self) -> str:
        return f"MultiEdgeView(num_edges={self._graph.num_edges})"


class SubgraphView:
    """Zero-copy lazy filtered graph view matching ``nx.subgraph_view``."""

    def __init__(
        self,
        graph: Any,
        filter_node: Optional[Callable[[Any], bool]] = None,
        filter_edge: Optional[Callable[..., bool]] = None,
    ) -> None:
        self._base = graph
        self._filter_node = filter_node or (lambda _n: True)
        self._filter_edge = filter_edge or (lambda *_e: True)

    @property
    def directed(self) -> bool:
        return bool(self._base.directed)

    def is_directed(self) -> bool:
        return self.directed

    def is_multigraph(self) -> bool:
        return bool(getattr(self._base, "is_multigraph", lambda: False)())

    def has_node(self, node: Any) -> bool:
        return bool(self._base.has_node(node) and self._filter_node(node))

    def __contains__(self, node: object) -> bool:
        return self.has_node(node)

    def _raw_nodes(self) -> List[Any]:
        return [n for n in self._base._raw_nodes() if self._filter_node(n)]

    def _raw_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = []
        fn = self._filter_node
        fe = self._filter_edge
        if self.is_multigraph():
            for u, v, k, w in self._base._raw_multi_edges():
                if fn(u) and fn(v) and fe(u, v, k):
                    out.append((u, v, w) if weights else (u, v))
            return out
        for u, v, w in self._base._raw_edges(weights=True):
            if fn(u) and fn(v) and fe(u, v):
                out.append((u, v, w) if weights else (u, v))
        return out

    def _raw_in_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        return self._raw_edges(weights=weights)

    @property
    def num_nodes(self) -> int:
        return len(self._raw_nodes())

    @property
    def num_edges(self) -> int:
        return len(self._raw_edges(weights=False))

    def number_of_nodes(self) -> int:
        return self.num_nodes

    def number_of_edges(self, u: Optional[Any] = None, v: Optional[Any] = None) -> int:
        if u is None and v is None:
            return self.num_edges
        if u is None or v is None:
            raise ValueError("Provide either both u and v or neither")
        return 1 if self.has_edge(u, v) else 0

    def __len__(self) -> int:
        return self.num_nodes

    def __getitem__(self, node: Any) -> Any:
        if not self.has_node(node):
            raise KeyError(node)
        if self.is_multigraph():
            return MultiNeighborDict(self, node)
        return NeighborDict(self, node)

    def has_edge(self, u: Any, v: Any, key: Any = None) -> bool:
        if not (self.has_node(u) and self.has_node(v)):
            return False
        if self.is_multigraph():
            if key is not None:
                return bool(self._base.has_edge(u, v, key=key) and self._filter_edge(u, v, key))
            return any(self._filter_edge(u, v, k) for k in self._base._edge_keys_for_pair(u, v))
        return bool(self._base.has_edge(u, v) and self._filter_edge(u, v))

    def edge_weight(self, u: Any, v: Any) -> Optional[float]:
        if not self.has_edge(u, v):
            return None
        return self._base.edge_weight(u, v)

    def neighbors(self, node: Any) -> List[Any]:
        if not self.has_node(node):
            raise KeyError(node)
        return [v for v in self._base.neighbors(node) if self.has_edge(node, v)]

    def predecessors(self, node: Any) -> List[Any]:
        if not self.has_node(node):
            raise KeyError(node)
        return [u for u in self._base.predecessors(node) if self.has_edge(u, node)]

    def successors(self, node: Any) -> List[Any]:
        return self.neighbors(node)

    def get_edge_data(self, u: Any, v: Any, default: Any = None) -> Any:
        if not self.has_edge(u, v):
            return default
        return self._base.get_edge_data(u, v, default=default)

    def _get_node_attr_dict(self, node: Any) -> Dict[str, Any]:
        return self._base._get_node_attr_dict(node)

    def _build_edge_attr_dict(self, u: Any, v: Any, weight: float) -> Dict[str, Any]:
        return self._base._build_edge_attr_dict(u, v, weight)

    def _get_edge_attr_proxy(self, u: Any, v: Any) -> Any:
        if not self.has_edge(u, v):
            return None
        return self._base._get_edge_attr_proxy(u, v)

    def _single_degree(self, node: Any) -> int:
        if self.directed:
            return len(self.neighbors(node)) + len(self.predecessors(node))
        return len(self.neighbors(node))

    def _single_out_degree(self, node: Any) -> int:
        return len(self.neighbors(node))

    def _single_in_degree(self, node: Any) -> int:
        return len(self.predecessors(node))

    @property
    def nodes(self) -> NodeView:
        return NodeView(self)

    @property
    def edges(self) -> EdgeView:
        return EdgeView(self, kind="out")

    @property
    def adj(self) -> AdjacencyView:
        return AdjacencyView(self)

    @property
    def degree(self) -> DegreeView:
        return DegreeView(self, fn_name="degree")

    def memory_usage(self) -> int:
        return 0

    def memory_report(self) -> Dict[str, Any]:
        return {
            "representation": "SubgraphView",
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "total_allocated_bytes": 0,
        }

    def copy(self) -> Any:
        from .graphs import DiGraph, Graph, MultiDiGraph, MultiGraph

        if self.is_multigraph():
            g = MultiDiGraph() if self.directed else MultiGraph()
            for n in self._raw_nodes():
                g.add_node(n, **self._get_node_attr_dict(n))
            for u, v, k, w in self._base._raw_multi_edges():
                if self.has_node(u) and self.has_node(v) and self._filter_edge(u, v, k):
                    attrs = self._base._build_multi_edge_attr_dict(u, v, k, w)
                    g.add_edge(u, v, key=k, **attrs)
            return g
        g = DiGraph() if self.directed else Graph()
        for n in self._raw_nodes():
            g.add_node(n, **self._get_node_attr_dict(n))
        for u, v, w in self._raw_edges(weights=True):
            attrs = self._build_edge_attr_dict(u, v, w)
            g.add_edge(u, v, **attrs)
        return g
