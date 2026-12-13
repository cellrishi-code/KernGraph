"""Lightweight NetworkX-compatible lazy graph views backed by KernGraph Rust storage."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, MutableMapping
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
