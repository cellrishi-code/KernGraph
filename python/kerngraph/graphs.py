"""Public Python graph classes and persistence/transaction APIs for KernGraph."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ._kerngraph import (
    NativeCsrGraph,
    NativeMmapGraph,
    NativeMultiGraph,
    NativeMutableGraph,
    import_csv_native,
    import_json_native,
    load_snapshot_native,
)


def _bytes_to_numpy(raw: Union[bytes, bytearray], dtype_name: str) -> Any:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError("NumPy is required when as_numpy=True") from exc
    return np.frombuffer(raw, dtype=dtype_name)
from .query import QueryBuilder
from .utils import estimate_dict_bytes, get_process_rss_bytes
from .views import (
    AdjacencyView,
    DegreeView,
    EdgeView,
    MultiEdgeView,
    MultiNeighborDict,
    NeighborDict,
    NodeView,
    SubgraphView,
    _EdgeAttrProxy,
    _NodeAttrProxy,
)
from .visualization import LayoutResult, compute_layout, visualize_graph


class _TransactionContext:
    """Atomic transaction context manager over a mutable KernGraph."""

    def __init__(self, graph: Any, wal_path: Optional[Union[str, Path]] = None) -> None:
        self._graph = graph
        self._wal_path = str(wal_path) if wal_path is not None else None
        self._ops: List[Tuple[Any, ...]] = []
        self._closed = False
        self._pending_labels: List[Any] = []
        self._pending_node_attrs: Dict[int, Dict[str, Any]] = {}
        self._pending_edge_attrs: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def add_node(self, node: Any, **attrs: Any) -> None:
        self._ensure_open()
        nid = self._graph._encode_for_tx(node, self._pending_labels)
        self._ops.append(("add_node", nid))
        if attrs:
            self.set_node_attrs(node, **attrs)

    def add_edge(self, u: Any, v: Any, weight: Optional[float] = None, **attrs: Any) -> None:
        self._ensure_open()
        uid = self._graph._encode_for_tx(u, self._pending_labels)
        vid = self._graph._encode_for_tx(v, self._pending_labels)
        if "weight" in attrs and weight is None:
            weight = float(attrs.pop("weight"))
        if weight is None:
            self._ops.append(("add_edge", uid, vid))
        else:
            self._ops.append(("add_edge", uid, vid, float(weight)))
        if attrs:
            key = (uid, vid) if self._graph.directed or uid <= vid else (vid, uid)
            self._pending_edge_attrs.setdefault(key, {}).update(attrs)

    def set_node_attrs(self, node: Any, **attrs: Any) -> None:
        self._ensure_open()
        if not attrs:
            return
        nid = self._graph._encode_existing_id_or_tx(node, self._pending_labels)
        self._pending_node_attrs.setdefault(nid, {}).update(attrs)
        for k, v in attrs.items():
            if isinstance(v, (int, float, bool, str)):
                self._ops.append(("set_node_property", nid, str(k), v))

    def set_edge_attrs(self, u: Any, v: Any, **attrs: Any) -> None:
        self._ensure_open()
        if not attrs:
            return
        uid = self._graph._encode_existing_id_or_tx(u, self._pending_labels)
        vid = self._graph._encode_existing_id_or_tx(v, self._pending_labels)
        if "weight" in attrs:
            w = float(attrs.pop("weight"))
            self._ops.append(("add_edge", uid, vid, w))
        if attrs:
            key = (uid, vid) if self._graph.directed or uid <= vid else (vid, uid)
            self._pending_edge_attrs.setdefault(key, {}).update(attrs)

    def remove_edge(self, u: Any, v: Any) -> None:
        self._ensure_open()
        uid = self._graph._encode_existing_id_or_tx(u, self._pending_labels)
        vid = self._graph._encode_existing_id_or_tx(v, self._pending_labels)
        self._ops.append(("remove_edge", uid, vid))

    def remove_node(self, u: Any) -> None:
        self._ensure_open()
        uid = self._graph._encode_existing_id_or_tx(u, self._pending_labels)
        self._ops.append(("remove_node", uid))

    def commit(self) -> None:
        self._ensure_open()
        try:
            self._graph._commit_tx(
                self._ops,
                self._pending_labels,
                self._wal_path,
                node_attrs=self._pending_node_attrs,
                edge_attrs=self._pending_edge_attrs,
            )
        except Exception:
            self._graph._rollback_tx(self._pending_labels)
            raise
        finally:
            self._closed = True

    def rollback(self) -> None:
        if not self._closed:
            self._ops.clear()
            self._pending_node_attrs.clear()
            self._pending_edge_attrs.clear()
            self._graph._rollback_tx(self._pending_labels)
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Transaction is already closed")

    def __enter__(self) -> _TransactionContext:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            self.rollback()
            return False
        if not self._closed:
            self.commit()
        return False


class _BaseGraphView:
    """Shared read-only analytics, query, memory, and visualization interface."""

    _native: Any

    @property
    def num_nodes(self) -> int:
        return int(self._native.num_nodes)

    @property
    def num_edges(self) -> int:
        return int(self._native.num_edges)

    @property
    def directed(self) -> bool:
        return bool(self._native.directed)

    def number_of_nodes(self) -> int:
        return self.num_nodes

    def is_directed(self) -> bool:
        return self.directed

    def is_multigraph(self) -> bool:
        return False

    def subgraph_view(
        self,
        filter_node: Optional[Any] = None,
        filter_edge: Optional[Any] = None,
    ) -> SubgraphView:
        """Returns a zero-copy lazy filtered view over this graph."""
        return SubgraphView(self, filter_node=filter_node, filter_edge=filter_edge)

    def __len__(self) -> int:
        return self.num_nodes

    @property
    def adj(self) -> AdjacencyView:
        """NetworkX-style lazy adjacency view (`G.adj[u][v]`)."""
        return AdjacencyView(self)

    @property
    def nodes(self) -> NodeView:
        """Callable, iterable, subscriptable node view (`G.nodes()` or `G.nodes[u]`)."""
        return NodeView(self)

    @property
    def edges(self) -> EdgeView:
        """Callable, iterable, subscriptable edge view (`G.edges()` or `G.edges[u, v]`)."""
        return EdgeView(self, kind="out")

    @property
    def degree(self) -> DegreeView:
        """Degree accessor supporting both `G.degree(u)` and `G.degree()` / `G.degree[u]`."""
        return DegreeView(self, fn_name="degree")

    @property
    def in_degree(self) -> DegreeView:
        """In-degree accessor supporting `G.in_degree(u)` and `G.in_degree()`."""
        return DegreeView(self, fn_name="in_degree")

    @property
    def out_degree(self) -> DegreeView:
        """Out-degree accessor supporting `G.out_degree(u)` and `G.out_degree()`."""
        return DegreeView(self, fn_name="out_degree")

    def __getitem__(self, node: Any) -> NeighborDict:
        if not self.has_node(node):
            raise KeyError(node)
        return NeighborDict(self, node)

    def number_of_edges(self, u: Optional[Any] = None, v: Optional[Any] = None) -> int:
        if u is None and v is None:
            return self.num_edges
        if u is None or v is None:
            raise ValueError("Provide either both u and v or neither to number_of_edges()")
        return 1 if self.has_edge(u, v) else 0

    def has_node(self, node: Any) -> bool:  # pragma: no cover - overridden in subclasses
        raise NotImplementedError

    def has_edge(self, u: Any, v: Any) -> bool:  # pragma: no cover - overridden
        raise NotImplementedError

    def edge_weight(self, u: Any, v: Any) -> Optional[float]:  # pragma: no cover
        raise NotImplementedError

    def neighbors(self, node: Any) -> List[Any]:  # pragma: no cover
        raise NotImplementedError

    def get_edge_data(
        self, u: Any, v: Any, default: Any = None
    ) -> Any:
        if not self.has_edge(u, v):
            return default
        w = self.edge_weight(u, v)
        return self._build_edge_attr_dict(u, v, 1.0 if w is None else w)

    def _get_node_attr_dict(self, node: Any) -> Dict[str, Any]:
        return {}

    def _get_edge_attr_proxy(self, u: Any, v: Any) -> Any:
        return self.get_edge_data(u, v, default=None)

    def _build_edge_attr_dict(self, u: Any, v: Any, weight: float) -> Dict[str, Any]:
        return {} if weight == 1.0 else {"weight": weight}

    def _raw_nodes(self) -> List[Any]:  # pragma: no cover
        raise NotImplementedError

    def _raw_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:  # pragma: no cover
        raise NotImplementedError

    def _raw_in_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:  # pragma: no cover
        raise NotImplementedError

    def memory_usage(self) -> int:
        """Returns Rust-owned allocated memory in bytes."""
        return int(self._native.memory_usage())

    def memory_report(self) -> Dict[str, Any]:
        """Returns a detailed memory report separating graph-owned memory and process RSS."""
        rep = dict(self._native.memory_report())
        rep["node_labels_bytes"] = 0
        rep["python_attributes_bytes"] = 0
        rep["process_rss_bytes"] = get_process_rss_bytes()
        return rep

    def query(self) -> QueryBuilder:
        """Starts a declarative query executed by the Rust query engine."""
        return QueryBuilder(self)

    def layout(
        self,
        algorithm: str = "force",
        iterations: int = 60,
        seed: int = 42,
        approx_threshold: int = 400,
    ) -> LayoutResult:
        """Computes 2D node layout positions in Rust."""
        return compute_layout(
            self,
            algorithm=algorithm,
            iterations=iterations,
            seed=seed,
            approx_threshold=approx_threshold,
        )

    def visualize(
        self,
        layout: str = "force",
        interactive: bool = True,
        level_of_detail: bool = True,
        sampling: bool = True,
        aggregation: Optional[str] = None,
        max_nodes: int = 1500,
        max_edges: int = 4000,
        focus_node: Any = None,
        backend: str = "auto",
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
    ) -> Any:
        """Prepares and renders the graph using Rust preprocessing and optional backends."""
        return visualize_graph(
            self,
            layout=layout,
            interactive=interactive,
            level_of_detail=level_of_detail,
            sampling=sampling,
            aggregation=aggregation,
            max_nodes=max_nodes,
            max_edges=max_edges,
            focus_node=focus_node,
            backend=backend,
            output_path=output_path,
            show=show,
        )

    def draw(self, layout: str = "force", backend: str = "auto", **kwargs: Any) -> Any:
        """Convenience alias for static/non-interactive visualization."""
        return self.visualize(layout=layout, interactive=False, backend=backend, **kwargs)

    def show(self, layout: str = "force", backend: str = "auto", **kwargs: Any) -> Any:
        """Convenience alias for interactive visualization."""
        return self.visualize(
            layout=layout, interactive=True, backend=backend, show=True, **kwargs
        )

    def to_edge_array(self) -> Any:
        """Exports edges as a NumPy 2D array (requires optional ``numpy``)."""
        try:
            import numpy as np  # type: ignore
        except ImportError as exc:
            raise ImportError("NumPy is required for to_edge_array()") from exc
        edges = self._native.edges(weights=False)
        if not edges:
            return np.empty((0, 2), dtype=np.uint32)
        return np.asarray(edges, dtype=np.uint32)


class _IndexedAlgorithmsMixin(_BaseGraphView):
    """Algorithms for unlabelled integer-indexed graphs (zero label translation overhead)."""

    def has_node(self, node: Any) -> bool:
        try:
            return bool(self._native.has_node(int(node)))
        except (TypeError, ValueError):
            return False

    def __contains__(self, node: object) -> bool:
        if not isinstance(node, int):
            return False
        return self.has_node(node)

    def has_edge(self, u: int, v: int) -> bool:
        return bool(self._native.has_edge(int(u), int(v)))

    def edge_weight(self, u: int, v: int) -> Optional[float]:
        return self._native.edge_weight(int(u), int(v))

    def _single_degree(self, node: int) -> int:
        return int(self._native.degree(int(node)))

    def _single_out_degree(self, node: int) -> int:
        return int(self._native.out_degree(int(node)))

    def _single_in_degree(self, node: int) -> int:
        return int(self._native.in_degree(int(node)))

    def neighbors(self, node: int) -> List[int]:
        return list(self._native.neighbors(int(node)))

    def predecessors(self, node: int) -> List[int]:
        return list(self._native.predecessors(int(node)))

    def successors(self, node: int) -> List[int]:
        return list(self._native.successors(int(node)))

    def _raw_nodes(self) -> List[int]:
        return list(self._native.nodes())

    def _raw_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        return list(self._native.edges(weights=weights))

    def _raw_in_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        return list(self._native.in_edges(weights=weights))

    def _raw_edges_for_nodes(
        self, nodes: Sequence[int], kind: str = "out", weights: bool = True
    ) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = []
        directed = self.directed
        if kind == "in":
            for v in nodes:
                for u in self.predecessors(v):
                    w = self.edge_weight(u, v)
                    out.append((u, v, 1.0 if w is None else w) if weights else (u, v))
            return out
        if directed:
            for u in nodes:
                for v in self.neighbors(u):
                    w = self.edge_weight(u, v)
                    out.append((u, v, 1.0 if w is None else w) if weights else (u, v))
            return out
        seen: set = set()
        for u in nodes:
            for v in self.neighbors(u):
                key = (u, v) if u <= v else (v, u)
                if key in seen:
                    continue
                seen.add(key)
                w = self.edge_weight(u, v)
                out.append((u, v, 1.0 if w is None else w) if weights else (u, v))
        return out

    @property
    def in_edges(self) -> EdgeView:
        return EdgeView(self, kind="in")

    @property
    def out_edges(self) -> EdgeView:
        return EdgeView(self, kind="out")

    def bfs(self, source: int) -> Dict[str, Any]:
        return dict(self._native.bfs(int(source)))

    def dfs(self, source: int) -> Dict[str, Any]:
        return dict(self._native.dfs(int(source)))

    def shortest_path(
        self, source: int, target: int, weighted: bool = False
    ) -> Optional[List[int]]:
        return self._native.shortest_path(int(source), int(target), weighted=weighted)

    def dijkstra(self, source: int, target: Optional[int] = None) -> Any:
        return self._native.dijkstra(
            int(source), None if target is None else int(target)
        )

    def bellman_ford(self, source: int) -> Dict[str, Any]:
        return dict(self._native.bellman_ford(int(source)))

    def connected_components(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[List[int]]:
        return list(self._native.connected_components(parallel=parallel, workers=workers))

    def weakly_connected_components(self) -> List[List[int]]:
        return list(self._native.weakly_connected_components())

    def strongly_connected_components(self) -> List[List[int]]:
        return list(self._native.strongly_connected_components())

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        weighted: bool = False,
        personalization: Optional[Sequence[float]] = None,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Dict[str, Any]:
        pers_list = None if personalization is None else [float(x) for x in personalization]
        res = dict(
            self._native.pagerank(
                alpha=alpha,
                max_iter=max_iter,
                tol=tol,
                weighted=weighted,
                personalization=pers_list,
                parallel=parallel,
                workers=workers,
                raw_bytes=as_numpy,
            )
        )
        if as_numpy:
            res["scores"] = _bytes_to_numpy(res.pop("scores_bytes"), "float64")
        return res

    def degree_centrality(self, as_numpy: bool = False) -> Any:
        out = self._native.degree_centrality(raw_bytes=as_numpy)
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def closeness_centrality(
        self,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        out = self._native.closeness_centrality(
            parallel=parallel, workers=workers, raw_bytes=as_numpy
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def betweenness_centrality(
        self,
        normalized: bool = True,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        out = self._native.betweenness_centrality(
            normalized=normalized,
            weighted=weighted,
            parallel=parallel,
            workers=workers,
            raw_bytes=as_numpy,
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def minimum_spanning_tree(self, algorithm: str = "kruskal") -> Dict[str, Any]:
        return dict(self._native.minimum_spanning_tree(algorithm=algorithm))

    def topological_sort(self) -> List[int]:
        return list(self._native.topological_sort())

    def has_cycle(self) -> bool:
        return bool(self._native.has_cycle())

    def dag_longest_path(self) -> Dict[str, Any]:
        return dict(self._native.dag_longest_path())

    def clustering_coefficients(
        self,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        out = self._native.clustering_coefficients(
            parallel=parallel, workers=workers, raw_bytes=as_numpy
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def average_clustering(self) -> float:
        return float(self._native.average_clustering())

    def triangles(self, as_numpy: bool = False) -> Any:
        out = self._native.triangles(raw_bytes=as_numpy)
        return _bytes_to_numpy(out, "uint64") if as_numpy else list(out)

    def total_triangles(self) -> int:
        return int(self._native.total_triangles())

    def transitivity(self) -> float:
        return float(self._native.transitivity())

    def density(self) -> float:
        return float(self._native.density())

    def core_number(self, as_numpy: bool = False) -> Any:
        out = self._native.core_number(raw_bytes=as_numpy)
        return _bytes_to_numpy(out, "uint32") if as_numpy else list(out)

    def is_bipartite(self) -> Optional[List[int]]:
        return self._native.is_bipartite()

    def all_pairs_shortest_path(
        self,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
    ) -> List[List[float]]:
        return self._native.all_pairs_shortest_path(
            weighted=weighted, parallel=parallel, workers=workers
        )

    def average_shortest_path_length(
        self,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
    ) -> float:
        return float(
            self._native.average_shortest_path_length(
                weighted=weighted, parallel=parallel, workers=workers
            )
        )

    def diameter(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> int:
        return int(self._native.diameter(parallel=parallel, workers=workers))

    def radius(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> int:
        return int(self._native.radius(parallel=parallel, workers=workers))

    def louvain_communities(
        self, resolution: float = 1.0, max_iter: int = 20
    ) -> Dict[str, Any]:
        return dict(
            self._native.louvain_communities(resolution=resolution, max_iter=max_iter)
        )

    def label_propagation_communities(self, max_iter: int = 15) -> List[List[int]]:
        return list(self._native.label_propagation_communities(max_iter=max_iter))

    def max_flow(self, source: int, sink: int) -> float:
        return float(self._native.max_flow(int(source), int(sink)))

    def subgraph(self, nodes: Sequence[int]) -> CsrGraph:
        sub_native, kept = self._native.induced_subgraph([int(x) for x in nodes])
        return CsrGraph._from_native(
            sub_native, id_to_label=kept, label_to_id={lbl: i for i, lbl in enumerate(kept)}
        )

    def ego_graph(self, center: int, radius: int = 1) -> CsrGraph:
        sub_native, kept = self._native.ego_graph(int(center), int(radius))
        return CsrGraph._from_native(
            sub_native, id_to_label=kept, label_to_id={lbl: i for i, lbl in enumerate(kept)}
        )

    def to_csv(self, path: Union[str, Path], header: bool = True) -> None:
        self._native.export_csv(str(path), header=header)

    def to_json(self, path: Union[str, Path]) -> None:
        self._native.export_json(str(path))

    def bridges(self) -> List[Tuple[int, int]]:
        return list(self._native.bridges())

    def articulation_points(self) -> List[int]:
        return list(self._native.articulation_points())

    def to_edgelist(self, path: Union[str, Path], weights: bool = True) -> None:
        self._native.export_edgelist(str(path), weights=weights)

    def to_graphml(self, path: Union[str, Path]) -> None:
        self._native.export_graphml(str(path), labels=None)

    def common_neighbors(self, u: int, v: int) -> List[int]:
        return list(self._native.common_neighbors(int(u), int(v)))

    def jaccard_coefficient(
        self, ebunch: Optional[Iterable[Tuple[int, int]]] = None
    ) -> List[Tuple[int, int, float]]:
        pairs = None if ebunch is None else [(int(u), int(v)) for (u, v) in ebunch]
        return list(self._native.jaccard_coefficient(pairs=pairs))

    def adamic_adar_index(
        self, ebunch: Optional[Iterable[Tuple[int, int]]] = None
    ) -> List[Tuple[int, int, float]]:
        pairs = None if ebunch is None else [(int(u), int(v)) for (u, v) in ebunch]
        return list(self._native.adamic_adar_index(pairs=pairs))

    def resource_allocation_index(
        self, ebunch: Optional[Iterable[Tuple[int, int]]] = None
    ) -> List[Tuple[int, int, float]]:
        pairs = None if ebunch is None else [(int(u), int(v)) for (u, v) in ebunch]
        return list(self._native.resource_allocation_index(pairs=pairs))

    def preferential_attachment(
        self, ebunch: Optional[Iterable[Tuple[int, int]]] = None
    ) -> List[Tuple[int, int, int]]:
        pairs = None if ebunch is None else [(int(u), int(v)) for (u, v) in ebunch]
        return list(self._native.preferential_attachment(pairs=pairs))

    def hits(
        self,
        max_iter: int = 100,
        tol: float = 1e-8,
        normalized: bool = True,
        as_numpy: bool = False,
    ) -> Dict[str, Any]:
        res = dict(
            self._native.hits(
                max_iter=max_iter, tol=tol, normalized=normalized, raw_bytes=as_numpy
            )
        )
        if as_numpy:
            res["hubs"] = _bytes_to_numpy(res.pop("hubs_bytes"), "float64")
            res["authorities"] = _bytes_to_numpy(res.pop("authorities_bytes"), "float64")
        return res

    def eigenvector_centrality(
        self,
        max_iter: int = 100,
        tol: float = 1e-6,
        weighted: bool = False,
        as_numpy: bool = False,
    ) -> Any:
        out = self._native.eigenvector_centrality(
            max_iter=max_iter, tol=tol, weighted=weighted, raw_bytes=as_numpy
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        weighted: bool = False,
        normalized: bool = True,
        as_numpy: bool = False,
    ) -> Any:
        out = self._native.katz_centrality(
            alpha=alpha,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            weighted=weighted,
            normalized=normalized,
            raw_bytes=as_numpy,
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def harmonic_centrality(
        self, parallel: bool = False, workers: Optional[int] = None, as_numpy: bool = False
    ) -> Any:
        out = self._native.harmonic_centrality(
            parallel=parallel, workers=workers, raw_bytes=as_numpy
        )
        return _bytes_to_numpy(out, "float64") if as_numpy else list(out)

    def edge_betweenness_centrality(
        self,
        normalized: bool = True,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
    ) -> List[Tuple[int, int, float]]:
        return list(
            self._native.edge_betweenness_centrality(
                normalized=normalized, weighted=weighted, parallel=parallel, workers=workers
            )
        )

    def has_path(self, source: int, target: int) -> bool:
        return bool(self._native.has_path(int(source), int(target)))

    def single_source_shortest_path_length(
        self, source: int, cutoff: Optional[int] = None
    ) -> Dict[int, int]:
        return dict(
            self._native.single_source_shortest_path_length(int(source), cutoff=cutoff)
        )

    def k_shortest_paths(
        self, source: int, target: int, k: int, weighted: bool = False
    ) -> List[Tuple[List[int], float]]:
        return list(
            self._native.k_shortest_paths(int(source), int(target), int(k), weighted=weighted)
        )

    def all_simple_paths(
        self, source: int, target: int, cutoff: Optional[int] = None
    ) -> List[List[int]]:
        return list(
            self._native.all_simple_paths(int(source), int(target), cutoff=cutoff)
        )

    def minimum_cut(self, source: int, sink: int) -> Tuple[float, Tuple[List[int], List[int]]]:
        val, reach, non_reach = self._native.minimum_cut(int(source), int(sink))
        return float(val), (list(reach), list(non_reach))

    def bipartite_maximum_matching(
        self, top_nodes: Optional[Sequence[int]] = None
    ) -> List[Tuple[int, int]]:
        tops = None if top_nodes is None else [int(x) for x in top_nodes]
        return list(self._native.bipartite_maximum_matching(top_nodes=tops))

    def dag_ancestors(self, node: int) -> List[int]:
        return list(self._native.dag_ancestors(int(node)))

    def dag_descendants(self, node: int) -> List[int]:
        return list(self._native.dag_descendants(int(node)))

    def dag_transitive_reduction(self) -> List[Tuple[int, int]]:
        return list(self._native.dag_transitive_reduction())

    def lexicographical_topological_sort(self) -> List[int]:
        return list(self._native.lexicographical_topological_sort())

    def greedy_color(self, strategy: str = "largest_first") -> Dict[int, int]:
        cols = self._native.greedy_color(strategy=strategy)
        return {i: c for i, c in enumerate(cols) if c >= 0}

    def condensation(self) -> Tuple[CsrGraph, List[int]]:
        sub, map_list = self._native.condensation()
        return CsrGraph(sub), list(map_list)

    def is_tree(self) -> bool:
        return bool(self._native.is_tree())

    def is_forest(self) -> bool:
        return bool(self._native.is_forest())

    def is_eulerian(self) -> bool:
        return bool(self._native.is_eulerian())

    def has_eulerian_path(self) -> bool:
        return bool(self._native.has_eulerian_path())

    def eulerian_circuit(self, source: Optional[int] = None) -> List[Tuple[int, int]]:
        return list(
            self._native.eulerian_circuit(None if source is None else int(source))
        )

    def complement(self) -> CsrGraph:
        return CsrGraph(self._native.complement())

    def to_undirected(self) -> CsrGraph:
        return CsrGraph(self._native.to_undirected_csr())

    def to_directed(self) -> CsrGraph:
        return CsrGraph(self._native.to_directed_csr())

    def reverse(self, copy: bool = True) -> CsrGraph:
        if not copy:
            raise TypeError("In-place reverse is not supported on immutable/indexed views")
        return CsrGraph(self._native.to_reverse_csr())

    def astar_path(
        self, source: int, target: int, heuristic: Optional[Any] = None
    ) -> Optional[Tuple[float, List[int]]]:
        res = self._native.astar_path(int(source), int(target), heuristic=heuristic)
        if res is None:
            return None
        dist, path = res
        return float(dist), list(path)

    def eccentricities(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[int]:
        return list(self._native.eccentricities(parallel=parallel, workers=workers))

    def center(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[int]:
        return list(self._native.center(parallel=parallel, workers=workers))

    def periphery(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[int]:
        return list(self._native.periphery(parallel=parallel, workers=workers))

    def negative_edge_cycle(self) -> bool:
        return bool(self._native.negative_edge_cycle())

    def floyd_warshall(self) -> List[List[float]]:
        return self._native.floyd_warshall()

    def all_shortest_paths(
        self, source: int, target: int, weighted: bool = False
    ) -> List[List[int]]:
        return [
            list(p)
            for p in self._native.all_shortest_paths(
                int(source), int(target), weighted=weighted
            )
        ]

    def modularity(
        self, communities: Sequence[Iterable[int]], resolution: float = 1.0
    ) -> float:
        comms = [[int(x) for x in c] for c in communities]
        return float(self._native.modularity(comms, resolution=resolution))

    def find_cliques(self) -> List[List[int]]:
        return [list(c) for c in self._native.find_cliques()]

    def graph_clique_number(self) -> int:
        return int(self._native.graph_clique_number())

    def maximal_independent_set(
        self, nodes: Optional[Sequence[int]] = None, seed: int = 42
    ) -> List[int]:
        ns = None if nodes is None else [int(x) for x in nodes]
        return list(self._native.maximal_independent_set(nodes=ns, seed=seed))

    def cycle_basis(self, root: Optional[int] = None) -> List[List[int]]:
        r = None if root is None else int(root)
        return [list(c) for c in self._native.cycle_basis(root=r)]

    def simple_cycles(self) -> List[List[int]]:
        return [list(c) for c in self._native.simple_cycles()]

    def find_cycle(self, source: Optional[int] = None) -> Optional[List[Tuple[int, int]]]:
        s = None if source is None else int(source)
        res = self._native.find_cycle(source=s)
        return None if res is None else list(res)

    def maximum_flow(
        self, source: int, sink: int
    ) -> Tuple[float, Dict[int, Dict[int, float]]]:
        val, flows = self._native.maximum_flow(int(source), int(sink))
        flow_dict: Dict[int, Dict[int, float]] = {
            u: {v: 0.0 for v in self.neighbors(u)} for u in self._raw_nodes()
        }
        for u, v, f in flows:
            flow_dict.setdefault(u, {})[v] = float(f)
        return float(val), flow_dict

    def stoer_wagner(self) -> Tuple[float, Tuple[List[int], List[int]]]:
        val, (p1, p2) = self._native.stoer_wagner()
        return float(val), (list(p1), list(p2))

    def node_connectivity(
        self, source: Optional[int] = None, target: Optional[int] = None
    ) -> int:
        s = None if source is None else int(source)
        t = None if target is None else int(target)
        return int(self._native.node_connectivity(source=s, target=t))

    def edge_connectivity(
        self, source: Optional[int] = None, target: Optional[int] = None
    ) -> int:
        s = None if source is None else int(source)
        t = None if target is None else int(target)
        return int(self._native.edge_connectivity(source=s, target=t))

    def biconnected_components(self) -> List[set]:
        return [set(c) for c in self._native.biconnected_components()]

    def maximal_matching(self) -> List[Tuple[int, int]]:
        return list(self._native.maximal_matching())

    def degree_assortativity_coefficient(self) -> float:
        return float(self._native.degree_assortativity_coefficient())

    def reciprocity(self) -> float:
        return float(self._native.reciprocity())

    def degree_histogram(self) -> List[int]:
        return list(self._native.degree_histogram())

    def bipartite_projected_graph(
        self, nodes: Sequence[int], weighted: bool = False
    ) -> CsrGraph:
        sub_csr, kept = self._native.bipartite_projected_graph(
            [int(x) for x in nodes], weighted=weighted
        )
        return CsrGraph._from_native(
            sub_csr, id_to_label=kept, label_to_id={lbl: i for i, lbl in enumerate(kept)}
        )

    def maximum_spanning_tree(self) -> Dict[str, Any]:
        return dict(self._native.maximum_spanning_tree())


class CsrGraph(_IndexedAlgorithmsMixin):
    """Immutable Compressed Sparse Row (CSR) graph optimized for analytics."""

    def __init__(self, native: NativeCsrGraph) -> None:
        self._native = native
        self._id_to_label: Optional[List[Any]] = None
        self._label_to_id: Optional[Dict[Any, int]] = None

    @classmethod
    def _from_native(
        cls,
        native: NativeCsrGraph,
        id_to_label: Optional[List[Any]] = None,
        label_to_id: Optional[Dict[Any, int]] = None,
    ) -> CsrGraph:
        obj = cls(native)
        obj._id_to_label = id_to_label
        obj._label_to_id = label_to_id
        return obj

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Any,
        directed: bool = False,
        weights: Any = None,
    ) -> CsrGraph:
        return cls(NativeCsrGraph.from_edges(num_nodes, directed, edges, weights=weights))

    @classmethod
    def from_csr_arrays(
        cls,
        num_nodes: int,
        offsets: Any,
        destinations: Any,
        directed: bool = False,
        weights: Any = None,
    ) -> CsrGraph:
        return cls(
            NativeCsrGraph.from_csr_arrays(
                num_nodes, directed, offsets, destinations, weights=weights
            )
        )

    def _decode_id(self, nid: int) -> Any:
        if self._id_to_label is not None and 0 <= nid < len(self._id_to_label):
            return self._id_to_label[nid]
        return nid

    def _encode_existing_id(self, node: Any) -> int:
        if self._label_to_id is not None:
            return self._label_to_id[node]
        return int(node)

    def to_csr_arrays(self) -> Tuple[Any, Any, Optional[Any]]:
        """Exports CSR offsets, destinations, and optional weights as NumPy arrays."""
        try:
            import numpy as np  # type: ignore
        except ImportError as exc:
            raise ImportError("NumPy is required for to_csr_arrays()") from exc
        offsets = np.asarray(self._native.offsets(), dtype=np.uintp)
        dests = np.asarray(self._native.destinations(), dtype=np.uint32)
        ws_raw = self._native.weights()
        ws = None if ws_raw is None else np.asarray(ws_raw, dtype=np.float64)
        return offsets, dests, ws

    def reverse(self, copy: bool = True) -> CsrGraph:
        if not copy:
            raise TypeError("In-place reverse is not supported on immutable CsrGraph")
        return CsrGraph._from_native(
            self._native.reverse_csr(), self._id_to_label, self._label_to_id
        )

    def save(self, path: Union[str, Path], label_policy: str = "strict") -> None:
        blob = _serialize_labels_blob(self._id_to_label, label_policy)
        self._native.save(str(path), labels_blob=blob, policy=label_policy)

    @property
    def labels(self) -> Optional[List[Any]]:
        """Optional node label table if converted from a labelled ``Graph`` / ``DiGraph``."""
        return None if self._id_to_label is None else list(self._id_to_label)

    def to_labelled(self) -> Union[Graph, DiGraph]:
        """Materializes this CSR graph into a mutable labelled ``Graph`` or ``DiGraph``."""
        cls = DiGraph if self.directed else Graph
        g = cls()
        for nid in self._raw_nodes():
            g.add_node(self._decode_id(nid))
        raw_edges = self._native.edges(weights=True)
        if raw_edges:
            has_non_unit = any(w != 1.0 for _, _, w in raw_edges)
            if has_non_unit:
                g.add_edges_from(
                    [(self._decode_id(u), self._decode_id(v), w) for (u, v, w) in raw_edges]
                )
            else:
                g.add_edges_from(
                    [(self._decode_id(u), self._decode_id(v)) for (u, v, _) in raw_edges]
                )
        return g

    def memory_report(self) -> Dict[str, Any]:
        rep = super().memory_report()
        rep["node_labels_bytes"] = estimate_dict_bytes(self._label_to_id) + estimate_dict_bytes(
            self._id_to_label
        )
        return rep


class MmapGraph(_IndexedAlgorithmsMixin):
    """Read-only memory-mapped CSR graph backed directly by a ``.kg`` file."""

    def __init__(self, native: NativeMmapGraph) -> None:
        self._native = native
        self._id_to_label: Optional[List[Any]] = None
        self._label_to_id: Optional[Dict[Any, int]] = None

    @classmethod
    def _from_native(
        cls,
        native: NativeMmapGraph,
        id_to_label: Optional[List[Any]] = None,
        label_to_id: Optional[Dict[Any, int]] = None,
    ) -> MmapGraph:
        obj = cls(native)
        obj._id_to_label = id_to_label
        obj._label_to_id = label_to_id
        return obj

    @property
    def labels(self) -> Optional[List[Any]]:
        """Optional node label table loaded from the ``.kg`` file."""
        return None if self._id_to_label is None else list(self._id_to_label)

    def _decode_id(self, nid: int) -> Any:
        if self._id_to_label is not None and 0 <= nid < len(self._id_to_label):
            return self._id_to_label[nid]
        return nid

    def _encode_existing_id(self, node: Any) -> int:
        if self._label_to_id is not None:
            return self._label_to_id[node]
        return int(node)

    def to_labelled(self) -> Union[Graph, DiGraph]:
        """Materializes this memory-mapped graph into a mutable labelled ``Graph`` or ``DiGraph``."""
        cls = DiGraph if self.directed else Graph
        g = cls()
        for nid in self._raw_nodes():
            g.add_node(self._decode_id(nid))
        raw_edges = self._native.edges(weights=True)
        if raw_edges:
            has_non_unit = any(w != 1.0 for _, _, w in raw_edges)
            if has_non_unit:
                g.add_edges_from(
                    [(self._decode_id(u), self._decode_id(v), w) for (u, v, w) in raw_edges]
                )
            else:
                g.add_edges_from(
                    [(self._decode_id(u), self._decode_id(v)) for (u, v, _) in raw_edges]
                )
        return g

    def memory_report(self) -> Dict[str, Any]:
        rep = super().memory_report()
        rep["node_labels_bytes"] = estimate_dict_bytes(self._label_to_id) + estimate_dict_bytes(
            self._id_to_label
        )
        return rep

    @property
    def mapped_bytes(self) -> int:
        return int(self._native.mapped_bytes)

    @property
    def is_zero_copy_aligned(self) -> bool:
        return bool(self._native.is_zero_copy_aligned)


class IndexedGraph(_IndexedAlgorithmsMixin):
    """Memory-efficient mutable graph using contiguous integer node IDs ``0..num_nodes``.

    Avoids any Python label dictionary for minimal memory footprint.
    """

    def __init__(self, num_nodes: int = 0, directed: bool = False) -> None:
        self._native = NativeMutableGraph(num_nodes=num_nodes, directed=directed)

    @classmethod
    def _from_native(cls, native: NativeMutableGraph) -> IndexedGraph:
        obj = cls.__new__(cls)
        obj._native = native
        return obj

    def add_node(self, node: Optional[int] = None) -> int:
        if node is None:
            return int(self._native.add_node())
        self._native.ensure_node(int(node))
        return int(node)

    def add_nodes_from(self, nodes: Iterable[int]) -> None:
        for n in nodes:
            self._native.ensure_node(int(n))

    def add_edge(self, u: int, v: int, weight: Optional[float] = None) -> bool:
        return bool(self._native.add_edge(int(u), int(v), weight))

    def add_edges_from(self, edges: Any, weights: Any = None) -> int:
        return int(self._native.add_edges_from(edges, weights=weights))

    def add_edges_from_arrays(
        self, srcs: Any, dsts: Any, weights: Any = None
    ) -> int:
        return int(self._native.add_edges_from_arrays(srcs, dsts, weights=weights))

    def clear(self) -> None:
        self._native.clear()

    def clear_edges(self) -> None:
        active = self._raw_nodes()
        directed = self.directed
        self._native.clear()
        for n in active:
            self._native.ensure_node(int(n))
        _ = directed

    def copy(self) -> IndexedGraph:
        g = IndexedGraph(num_nodes=0, directed=self.directed)
        for n in self._raw_nodes():
            g._native.ensure_node(int(n))
        edges = self._native.edges(weights=True)
        if edges:
            g.add_edges_from(edges)
        return g

    def remove_edge(self, u: int, v: int) -> None:
        self._native.remove_edge(int(u), int(v))

    def remove_node(self, node: int) -> None:
        self._native.remove_node(int(node))

    def set_node_property(self, node: int, key: str, value: Any) -> None:
        self._native.set_node_property(int(node), key, value)

    def get_node_property(self, node: int, key: str) -> Any:
        return self._native.get_node_property(int(node), key)

    def compact(self) -> Dict[str, int]:
        return dict(self._native.compact())

    def to_csr(self) -> CsrGraph:
        return CsrGraph(self._native.to_csr())

    def transaction(
        self, wal_path: Optional[Union[str, Path]] = None
    ) -> _TransactionContext:
        return _TransactionContext(self, wal_path=wal_path)

    def replay_wal(self, wal_path: Union[str, Path]) -> int:
        return int(self._native.replay_wal(str(wal_path)))

    def save(self, path: Union[str, Path], label_policy: str = "strict") -> None:
        self._native.save(str(path), labels_blob=None, policy=label_policy)

    # Transaction internal hooks
    def _encode_for_tx(self, node: Any, _pending: List[Any]) -> int:
        return int(node)

    def _encode_existing_id_or_tx(self, node: Any, _pending: List[Any]) -> int:
        return int(node)

    def _commit_tx(
        self,
        ops: List[Tuple[Any, ...]],
        _pending: List[Any],
        wal_path: Optional[str],
        node_attrs: Optional[Dict[int, Dict[str, Any]]] = None,
        edge_attrs: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    ) -> None:
        self._native.apply_transaction(ops, wal_path=wal_path)

    def _rollback_tx(self, _pending: List[Any]) -> None:
        pass


class _LabelledGraph(_BaseGraphView):
    """NetworkX-inspired mutable graph supporting arbitrary hashable Python node labels.

    Topology and algorithms execute in Rust; node/edge Python attributes are allocated lazily
    only when explicitly set.
    """

    def __init__(self, directed: bool = False, **attr: Any) -> None:
        self._native = NativeMutableGraph(num_nodes=0, directed=directed)
        self._label_to_id: Dict[Any, int] = {}
        self._id_to_label: List[Any] = []
        self._free_ids: List[int] = []
        # Lazy attribute stores: empty until an attribute is explicitly attached.
        self._node_attrs: Dict[int, Dict[str, Any]] = {}
        self._edge_attrs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.graph: Dict[str, Any] = dict(attr)

    def _sync_node_props(self, uid: int, attrs: Dict[str, Any]) -> None:
        for k, v in attrs.items():
            if isinstance(v, (int, float, bool, str)):
                try:
                    self._native.set_node_property(uid, str(k), v)
                except (ValueError, TypeError):
                    pass

    def _ingest_graph_data(self, incoming_graph_data: Any) -> None:
        if incoming_graph_data is None:
            return
        if hasattr(incoming_graph_data, "edges") and hasattr(incoming_graph_data, "nodes"):
            if hasattr(incoming_graph_data, "graph") and isinstance(
                incoming_graph_data.graph, dict
            ):
                self.graph.update(incoming_graph_data.graph)
            for n, attrs in incoming_graph_data.nodes(data=True):
                self.add_node(n, **(attrs or {}))
            edges_payload = []
            for u, v, data in incoming_graph_data.edges(data=True):
                edges_payload.append((u, v, dict(data)) if data else (u, v))
            if edges_payload:
                self.add_edges_from(edges_payload)
            return
        if isinstance(incoming_graph_data, dict):
            for u, nbrs in incoming_graph_data.items():
                self.add_node(u)
                if isinstance(nbrs, dict):
                    for v, data in nbrs.items():
                        if isinstance(data, dict):
                            self.add_edge(u, v, **data)
                        else:
                            self.add_edge(u, v, weight=float(data))
                else:
                    for v in nbrs:
                        self.add_edge(u, v)
            return
        if isinstance(incoming_graph_data, (str, bytes)):
            raise TypeError("incoming_graph_data cannot be str or bytes")
        if isinstance(incoming_graph_data, Iterable):
            self.add_edges_from(incoming_graph_data)
            return
        raise TypeError(
            f"Unsupported incoming_graph_data type: {type(incoming_graph_data).__name__}"
        )

    def _get_or_alloc_id(self, label: Any) -> int:
        nid = self._label_to_id.get(label)
        if nid is not None:
            return nid
        if self._free_ids:
            nid = self._free_ids.pop()
            self._id_to_label[nid] = label
            self._native.ensure_node(nid)
        else:
            nid = int(self._native.add_node())
            if nid == len(self._id_to_label):
                self._id_to_label.append(label)
            else:
                self._id_to_label[nid] = label
        self._label_to_id[label] = nid
        return nid

    def _encode_existing_id(self, label: Any) -> int:
        if label not in self._label_to_id:
            raise KeyError(f"Node {label!r} not in graph")
        return self._label_to_id[label]

    def _decode_id(self, nid: int) -> Any:
        return self._id_to_label[nid]

    def has_node(self, node: Any) -> bool:
        try:
            return node in self._label_to_id
        except TypeError:
            return False

    def __contains__(self, node: object) -> bool:
        try:
            return node in self._label_to_id
        except TypeError:
            return False

    def add_node(self, node: Any, **attrs: Any) -> None:
        nid = self._get_or_alloc_id(node)
        if attrs:
            self._node_attrs.setdefault(nid, {}).update(attrs)
            self._sync_node_props(nid, attrs)

    def add_nodes_from(self, nodes: Iterable[Any]) -> None:
        for item in nodes:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
                self.add_node(item[0], **item[1])
            else:
                self._get_or_alloc_id(item)

    def add_edge(
        self, u: Any, v: Any, weight: Optional[float] = None, **attrs: Any
    ) -> None:
        uid = self._get_or_alloc_id(u)
        vid = self._get_or_alloc_id(v)
        if "weight" in attrs and weight is None:
            weight = float(attrs.pop("weight"))
        self._native.add_edge(uid, vid, weight)
        if attrs:
            key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
            self._edge_attrs.setdefault(key, {}).update(attrs)

    def add_edges_from(self, edges: Iterable[Tuple[Any, ...]]) -> int:
        mapped: List[Tuple[Any, ...]] = []
        get_id = self._get_or_alloc_id
        for edge in edges:
            n = len(edge)
            if n == 2:
                u, v = edge
                mapped.append((get_id(u), get_id(v)))
            elif n == 3:
                u, v, third = edge
                uid, vid = get_id(u), get_id(v)
                if isinstance(third, dict):
                    attrs = dict(third)
                    w = attrs.pop("weight", None)
                    if w is not None:
                        mapped.append((uid, vid, float(w)))
                    else:
                        mapped.append((uid, vid))
                    if attrs:
                        key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
                        self._edge_attrs.setdefault(key, {}).update(attrs)
                else:
                    mapped.append((uid, vid, float(third)))
            else:
                raise ValueError("Edges must be (u, v), (u, v, weight), or (u, v, dict)")
        return int(self._native.add_edges_from(mapped))

    def remove_edge(self, u: Any, v: Any) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        self._native.remove_edge(uid, vid)
        key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
        self._edge_attrs.pop(key, None)

    def remove_node(self, node: Any) -> None:
        uid = self._encode_existing_id(node)
        self._native.remove_node(uid)
        del self._label_to_id[node]
        self._id_to_label[uid] = None
        self._free_ids.append(uid)
        self._node_attrs.pop(uid, None)
        if self._edge_attrs:
            stale = [k for k in self._edge_attrs if k[0] == uid or k[1] == uid]
            for k in stale:
                del self._edge_attrs[k]

    def set_node_attrs(self, node: Any, **attrs: Any) -> None:
        uid = self._encode_existing_id(node)
        if attrs:
            self._node_attrs.setdefault(uid, {}).update(attrs)
            self._sync_node_props(uid, attrs)

    def _delete_node_attr(self, node: Any, key: str) -> None:
        uid = self._encode_existing_id(node)
        d = self._node_attrs.get(uid)
        if d is None or key not in d:
            raise KeyError(key)
        del d[key]
        if not d:
            self._node_attrs.pop(uid, None)

    def node_attrs(self, node: Any) -> Dict[str, Any]:
        uid = self._encode_existing_id(node)
        return self._node_attrs.get(uid, {})

    def set_edge_attrs(self, u: Any, v: Any, **attrs: Any) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        if not self._native.has_edge(uid, vid):
            raise KeyError(f"Edge ({u!r}, {v!r}) not in graph")
        local_attrs = dict(attrs)
        if "weight" in local_attrs:
            w = float(local_attrs.pop("weight"))
            self._native.add_edge(uid, vid, w)
        if local_attrs:
            key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
            self._edge_attrs.setdefault(key, {}).update(local_attrs)

    def _delete_edge_attr(self, u: Any, v: Any, attr_key: str) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        if not self._native.has_edge(uid, vid):
            raise KeyError((u, v))
        if attr_key == "weight":
            self._native.add_edge(uid, vid, 1.0)
            return
        key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
        d = self._edge_attrs.get(key)
        if d is None or attr_key not in d:
            raise KeyError(attr_key)
        del d[attr_key]
        if not d:
            self._edge_attrs.pop(key, None)

    def edge_attrs(self, u: Any, v: Any) -> Dict[str, Any]:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
        return self._edge_attrs.get(key, {})

    def has_edge(self, u: Any, v: Any) -> bool:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return False
        return bool(self._native.has_edge(uid, vid))

    def edge_weight(self, u: Any, v: Any) -> Optional[float]:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return None
        return self._native.edge_weight(uid, vid)

    def _get_node_attr_dict(self, node: Any) -> Dict[str, Any]:
        uid = self._encode_existing_id(node)
        return self._node_attrs.get(uid, {})

    def _get_node_attr_proxy(self, node: Any) -> _NodeAttrProxy:
        self._encode_existing_id(node)
        return _NodeAttrProxy(self, node)

    def _get_edge_attr_proxy(self, u: Any, v: Any) -> Any:
        if not self.has_edge(u, v):
            return None
        return _EdgeAttrProxy(self, u, v)

    def _build_edge_attr_dict(self, u: Any, v: Any, weight: float) -> Dict[str, Any]:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
        d = dict(self._edge_attrs.get(key, {}))
        if weight != 1.0 or (not d and self._native.edge_weight(uid, vid) is not None and weight != 1.0):
            d.setdefault("weight", weight)
        elif weight == 1.0 and "weight" not in d and (uid, vid) in self._edge_attrs:
            pass
        return d

    def _single_degree(self, node: Any) -> int:
        return int(self._native.degree(self._encode_existing_id(node)))

    def _single_out_degree(self, node: Any) -> int:
        return int(self._native.out_degree(self._encode_existing_id(node)))

    def _single_in_degree(self, node: Any) -> int:
        return int(self._native.in_degree(self._encode_existing_id(node)))

    def neighbors(self, node: Any) -> List[Any]:
        return [
            self._id_to_label[nid]
            for nid in self._native.neighbors(self._encode_existing_id(node))
        ]

    def predecessors(self, node: Any) -> List[Any]:
        return [
            self._id_to_label[nid]
            for nid in self._native.predecessors(self._encode_existing_id(node))
        ]

    def successors(self, node: Any) -> List[Any]:
        return self.neighbors(node)

    def _raw_nodes(self) -> List[Any]:
        return [self._id_to_label[nid] for nid in self._native.nodes()]

    def _raw_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        raw = self._native.edges(weights=weights)
        if weights:
            return [(self._id_to_label[u], self._id_to_label[v], w) for (u, v, w) in raw]
        return [(self._id_to_label[u], self._id_to_label[v]) for (u, v) in raw]

    def _raw_in_edges(self, weights: bool = False) -> List[Tuple[Any, ...]]:
        raw = self._native.in_edges(weights=weights)
        if weights:
            return [(self._id_to_label[u], self._id_to_label[v], w) for (u, v, w) in raw]
        return [(self._id_to_label[u], self._id_to_label[v]) for (u, v) in raw]

    def _raw_edges_for_nodes(
        self, nodes: Sequence[Any], kind: str = "out", weights: bool = True
    ) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = []
        directed = self.directed
        if kind == "in":
            for v in nodes:
                vid = self._encode_existing_id(v)
                for uid in self._native.predecessors(vid):
                    w = self._native.edge_weight(uid, vid)
                    u_lbl = self._id_to_label[uid]
                    out.append((u_lbl, v, 1.0 if w is None else w) if weights else (u_lbl, v))
            return out
        if directed:
            for u in nodes:
                uid = self._encode_existing_id(u)
                for vid in self._native.neighbors(uid):
                    w = self._native.edge_weight(uid, vid)
                    v_lbl = self._id_to_label[vid]
                    out.append((u, v_lbl, 1.0 if w is None else w) if weights else (u, v_lbl))
            return out
        seen: set = set()
        for u in nodes:
            uid = self._encode_existing_id(u)
            for vid in self._native.neighbors(uid):
                key = (uid, vid) if uid <= vid else (vid, uid)
                if key in seen:
                    continue
                seen.add(key)
                w = self._native.edge_weight(uid, vid)
                v_lbl = self._id_to_label[vid]
                out.append((u, v_lbl, 1.0 if w is None else w) if weights else (u, v_lbl))
        return out

    @property
    def in_edges(self) -> EdgeView:
        return EdgeView(self, kind="in")

    @property
    def out_edges(self) -> EdgeView:
        return EdgeView(self, kind="out")

    def clear(self) -> None:
        self._native.clear()
        self._label_to_id.clear()
        self._id_to_label.clear()
        self._free_ids.clear()
        self._node_attrs.clear()
        self._edge_attrs.clear()

    def clear_edges(self) -> None:
        active_labels = self._raw_nodes()
        old_node_attrs = {lbl: dict(self.node_attrs(lbl)) for lbl in active_labels if self.node_attrs(lbl)}
        self.clear()
        for lbl in active_labels:
            self.add_node(lbl, **old_node_attrs.get(lbl, {}))

    def copy(self) -> _LabelledGraph:
        cls = DiGraph if self.directed else Graph
        g = cls()
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        edges_payload = []
        for u, v, data in self.edges(data=True):
            if data:
                edges_payload.append((u, v, data))
            else:
                edges_payload.append((u, v))
        if edges_payload:
            g.add_edges_from(edges_payload)
        return g

    def reverse(self, copy: bool = True) -> DiGraph:
        if not self.directed:
            raise TypeError("reverse() is only defined for directed graphs (DiGraph)")
        g = DiGraph()
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        rev_edges = []
        for u, v, data in self.edges(data=True):
            if data:
                rev_edges.append((v, u, data))
            else:
                rev_edges.append((v, u))
        if rev_edges:
            g.add_edges_from(rev_edges)
        if not copy:
            self._native = g._native
            self._label_to_id = g._label_to_id
            self._id_to_label = g._id_to_label
            self._free_ids = g._free_ids
            self._node_attrs = g._node_attrs
            self._edge_attrs = g._edge_attrs
            return self  # type: ignore[return-value]
        return g

    def to_undirected(self) -> Graph:
        g = Graph()
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        edges_payload = [
            (u, v, data) if data else (u, v) for u, v, data in self.edges(data=True)
        ]
        if edges_payload:
            g.add_edges_from(edges_payload)
        return g

    def to_directed(self) -> DiGraph:
        g = DiGraph()
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        edges_payload = []
        for u, v, data in self.edges(data=True):
            edges_payload.append((u, v, dict(data)) if data else (u, v))
            if not self.directed and u != v:
                edges_payload.append((v, u, dict(data)) if data else (v, u))
        if edges_payload:
            g.add_edges_from(edges_payload)
        return g

    def to_indexed(self) -> Tuple[IndexedGraph, List[Any]]:
        """Exports a compact integer-indexed ``IndexedGraph`` plus slot-to-label list."""
        labels = self._raw_nodes()
        idx_map = {lbl: i for i, lbl in enumerate(labels)}
        ig = IndexedGraph(num_nodes=len(labels), directed=self.directed)
        raw = self._native.edges(weights=True)
        mapped = [
            (idx_map[self._id_to_label[u]], idx_map[self._id_to_label[v]], w)
            for (u, v, w) in raw
        ]
        if mapped:
            ig.add_edges_from(mapped)
        return ig, labels

    def relabel_nodes(
        self, mapping: Dict[Any, Any], copy: bool = True
    ) -> _LabelledGraph:
        target = self.copy() if copy else self
        old_nodes = target._raw_nodes()
        old_node_attrs = {lbl: dict(target.node_attrs(lbl)) for lbl in old_nodes}
        old_edges = list(target.edges(data=True))
        target.clear()
        for lbl in old_nodes:
            new_lbl = mapping.get(lbl, lbl)
            target.add_node(new_lbl, **old_node_attrs.get(lbl, {}))
        new_edges = []
        for u, v, data in old_edges:
            nu = mapping.get(u, u)
            nv = mapping.get(v, v)
            new_edges.append((nu, nv, data) if data else (nu, nv))
        if new_edges:
            target.add_edges_from(new_edges)
        return target

    def _map_scores(self, scores: Sequence[Any]) -> Dict[Any, Any]:
        if not self._free_ids and len(scores) == len(self._id_to_label):
            return dict(zip(self._id_to_label, scores))
        return {
            self._id_to_label[i]: s
            for i, s in enumerate(scores)
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def compact(self) -> Dict[str, int]:
        return dict(self._native.compact())

    def to_csr(self) -> CsrGraph:
        return CsrGraph._from_native(
            self._native.to_csr(),
            id_to_label=list(self._id_to_label),
            label_to_id=dict(self._label_to_id),
        )

    def memory_report(self) -> Dict[str, Any]:
        rep = super().memory_report()
        rep["node_labels_bytes"] = (
            estimate_dict_bytes(self._label_to_id)
            + estimate_dict_bytes(self._id_to_label)
            + estimate_dict_bytes(self._free_ids)
        )
        rep["python_attributes_bytes"] = estimate_dict_bytes(
            self._node_attrs
        ) + estimate_dict_bytes(self._edge_attrs)
        return rep

    # Algorithms mapped cleanly back to Python node labels
    def bfs(self, source: Any) -> Dict[str, Any]:
        raw = self._native.bfs(self._encode_existing_id(source))
        return {
            "order": [self._id_to_label[i] for i in raw["order"]],
            "parents": {
                self._id_to_label[i]: (
                    None if p is None else self._id_to_label[p]
                )
                for i, p in enumerate(raw["parents"])
                if i < len(self._id_to_label) and self._id_to_label[i] is not None
            },
            "distances": {
                self._id_to_label[i]: d
                for i, d in enumerate(raw["distances"])
                if d is not None
                and i < len(self._id_to_label)
                and self._id_to_label[i] is not None
            },
        }

    def dfs(self, source: Any) -> Dict[str, Any]:
        raw = self._native.dfs(self._encode_existing_id(source))
        return {
            "order": [self._id_to_label[i] for i in raw["order"]],
            "parents": {
                self._id_to_label[i]: (
                    None if p is None else self._id_to_label[p]
                )
                for i, p in enumerate(raw["parents"])
                if i < len(self._id_to_label) and self._id_to_label[i] is not None
            },
        }

    def shortest_path(
        self, source: Any, target: Any, weighted: bool = False
    ) -> Optional[List[Any]]:
        res = self._native.shortest_path(
            self._encode_existing_id(source),
            self._encode_existing_id(target),
            weighted=weighted,
        )
        if res is None:
            return None
        return [self._id_to_label[i] for i in res]

    def dijkstra(self, source: Any, target: Optional[Any] = None) -> Any:
        sid = self._encode_existing_id(source)
        tid = None if target is None else self._encode_existing_id(target)
        res = self._native.dijkstra(sid, tid)
        if res is None:
            return None
        if tid is not None:
            return {
                "distance": res["distance"],
                "path": [self._id_to_label[i] for i in res["path"]],
            }
        return {
            self._id_to_label[i]: d
            for i, d in enumerate(res["distances"])
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def bellman_ford(self, source: Any) -> Dict[Any, float]:
        res = self._native.bellman_ford(self._encode_existing_id(source))
        return {
            self._id_to_label[i]: d
            for i, d in enumerate(res["distances"])
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def connected_components(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in comp]
            for comp in self._native.connected_components(parallel=parallel, workers=workers)
        ]

    def weakly_connected_components(self) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in comp]
            for comp in self._native.weakly_connected_components()
        ]

    def strongly_connected_components(self) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in comp]
            for comp in self._native.strongly_connected_components()
        ]

    def _active_labels_and_indices(self) -> Tuple[List[Any], List[int]]:
        pairs = [
            (i, lbl)
            for i, lbl in enumerate(self._id_to_label)
            if lbl is not None
        ]
        return [lbl for _, lbl in pairs], [i for i, _ in pairs]

    def _scores_to_numpy(
        self, raw_scores: Union[bytes, bytearray, Sequence[Any]], dtype_name: str
    ) -> Tuple[Any, List[Any]]:
        arr = _bytes_to_numpy(raw_scores, dtype_name)
        labels, indices = self._active_labels_and_indices()
        if len(indices) != len(arr):
            arr = arr[indices]
        return arr, labels

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        weighted: bool = False,
        personalization: Optional[Dict[Any, float]] = None,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Dict[Any, Any]:
        pers_vec = None
        if personalization is not None:
            pers_vec = [0.0] * len(self._id_to_label)
            for lbl, val in personalization.items():
                if lbl in self._label_to_id:
                    pers_vec[self._label_to_id[lbl]] = float(val)
        res = self._native.pagerank(
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
            weighted=weighted,
            personalization=pers_vec,
            parallel=parallel,
            workers=workers,
            raw_bytes=as_numpy,
        )
        if as_numpy:
            arr, labels = self._scores_to_numpy(res["scores_bytes"], "float64")
            return {
                "scores": arr,
                "nodes": labels,
                "iterations": res["iterations"],
                "converged": res["converged"],
            }
        return {
            self._id_to_label[i]: score
            for i, score in enumerate(res["scores"])
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def degree_centrality(self, as_numpy: bool = False) -> Any:
        raw = self._native.degree_centrality(raw_bytes=as_numpy)
        return self._scores_to_numpy(raw, "float64") if as_numpy else self._map_scores(raw)

    def closeness_centrality(
        self,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        raw = self._native.closeness_centrality(
            parallel=parallel, workers=workers, raw_bytes=as_numpy
        )
        return self._scores_to_numpy(raw, "float64") if as_numpy else self._map_scores(raw)

    def betweenness_centrality(
        self,
        normalized: bool = True,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        raw = self._native.betweenness_centrality(
            normalized=normalized,
            weighted=weighted,
            parallel=parallel,
            workers=workers,
            raw_bytes=as_numpy,
        )
        return self._scores_to_numpy(raw, "float64") if as_numpy else self._map_scores(raw)

    def minimum_spanning_tree(self, algorithm: str = "kruskal") -> Dict[str, Any]:
        raw = self._native.minimum_spanning_tree(algorithm=algorithm)
        return {
            "edges": [
                (self._id_to_label[u], self._id_to_label[v], w)
                for (u, v, w) in raw["edges"]
            ],
            "total_weight": raw["total_weight"],
        }

    def topological_sort(self) -> List[Any]:
        return [self._id_to_label[i] for i in self._native.topological_sort()]

    def has_cycle(self) -> bool:
        return bool(self._native.has_cycle())

    def clustering_coefficients(
        self,
        parallel: bool = False,
        workers: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        scores = self._native.clustering_coefficients(
            parallel=parallel, workers=workers, raw_bytes=as_numpy
        )
        if as_numpy:
            return self._scores_to_numpy(scores, "float64")
        return {
            self._id_to_label[i]: s
            for i, s in enumerate(scores)
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def average_clustering(self) -> float:
        return float(self._native.average_clustering())

    def triangles(self, as_numpy: bool = False) -> Any:
        counts = self._native.triangles(raw_bytes=as_numpy)
        if as_numpy:
            return self._scores_to_numpy(counts, "uint64")
        return {
            self._id_to_label[i]: int(c)
            for i, c in enumerate(counts)
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def total_triangles(self) -> int:
        return int(self._native.total_triangles())

    def transitivity(self) -> float:
        return float(self._native.transitivity())

    def density(self) -> float:
        return float(self._native.density())

    def core_number(self, as_numpy: bool = False) -> Any:
        cores = self._native.core_number(raw_bytes=as_numpy)
        if as_numpy:
            return self._scores_to_numpy(cores, "uint32")
        return {
            self._id_to_label[i]: int(c)
            for i, c in enumerate(cores)
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def is_bipartite(self) -> Optional[Dict[Any, int]]:
        raw = self._native.is_bipartite()
        if raw is None:
            return None
        return {
            self._id_to_label[i]: int(c)
            for i, c in enumerate(raw)
            if i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def louvain_communities(
        self, resolution: float = 1.0, max_iter: int = 20
    ) -> Dict[str, Any]:
        raw = self._native.louvain_communities(resolution=resolution, max_iter=max_iter)
        return {
            "communities": [[self._id_to_label[i] for i in c] for c in raw["communities"]],
            "modularity": float(raw["modularity"]),
        }

    def label_propagation_communities(self, max_iter: int = 15) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in c]
            for c in self._native.label_propagation_communities(max_iter=max_iter)
        ]

    def max_flow(self, source: Any, sink: Any) -> float:
        return float(
            self._native.max_flow(
                self._encode_existing_id(source), self._encode_existing_id(sink)
            )
        )

    def dag_longest_path(self) -> Dict[str, Any]:
        raw = self._native.dag_longest_path()
        return {
            "length": float(raw["length"]),
            "path": [self._id_to_label[i] for i in raw["path"]],
        }

    def subgraph(self, nodes: Sequence[Any]) -> CsrGraph:
        ids = [self._encode_existing_id(n) for n in nodes]
        sub_native, kept = self._native.induced_subgraph(ids)
        labels = [self._id_to_label[i] for i in kept]
        return CsrGraph._from_native(
            sub_native,
            id_to_label=labels,
            label_to_id={lbl: idx for idx, lbl in enumerate(labels)},
        )

    def ego_graph(self, center: Any, radius: int = 1) -> CsrGraph:
        sub_native, kept = self._native.ego_graph(
            self._encode_existing_id(center), int(radius)
        )
        labels = [self._id_to_label[i] for i in kept]
        return CsrGraph._from_native(
            sub_native,
            id_to_label=labels,
            label_to_id={lbl: idx for idx, lbl in enumerate(labels)},
        )

    def all_pairs_shortest_path(
        self,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
    ) -> Dict[Any, Dict[Any, float]]:
        matrix = self._native.all_pairs_shortest_path(
            weighted=weighted, parallel=parallel, workers=workers
        )
        active = [(i, lbl) for i, lbl in enumerate(self._id_to_label) if lbl is not None]
        out: Dict[Any, Dict[Any, float]] = {}
        for ui, ulbl in active:
            row = matrix[ui]
            out[ulbl] = {
                vlbl: float(row[vi])
                for vi, vlbl in active
                if row[vi] != float("inf")
            }
        return out

    def average_shortest_path_length(
        self, weighted: bool = False, parallel: bool = False, workers: Optional[int] = None
    ) -> float:
        return float(
            self._native.average_shortest_path_length(
                weighted=weighted, parallel=parallel, workers=workers
            )
        )

    def diameter(self, parallel: bool = False, workers: Optional[int] = None) -> int:
        return int(self._native.diameter(parallel=parallel, workers=workers))

    def radius(self, parallel: bool = False, workers: Optional[int] = None) -> int:
        return int(self._native.radius(parallel=parallel, workers=workers))

    def astar_path(
        self, source: Any, target: Any, heuristic: Optional[Any] = None
    ) -> Optional[Tuple[float, List[Any]]]:
        sid = self._encode_existing_id(source)
        tid = self._encode_existing_id(target)
        wrapped_h = None
        if heuristic is not None:
            wrapped_h = lambda uid, vid: float(heuristic(self._id_to_label[uid], self._id_to_label[vid]))
        res = self._native.astar_path(sid, tid, heuristic=wrapped_h)
        if res is None:
            return None
        dist, path = res
        return float(dist), [self._id_to_label[i] for i in path]

    def eccentricities(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> Dict[Any, int]:
        raw = self._native.eccentricities(parallel=parallel, workers=workers)
        return self._map_scores([int(x) for x in raw])

    def center(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[Any]:
        return [
            self._id_to_label[i]
            for i in self._native.center(parallel=parallel, workers=workers)
        ]

    def periphery(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> List[Any]:
        return [
            self._id_to_label[i]
            for i in self._native.periphery(parallel=parallel, workers=workers)
        ]

    def negative_edge_cycle(self) -> bool:
        return bool(self._native.negative_edge_cycle())

    def floyd_warshall(self) -> Dict[Any, Dict[Any, float]]:
        matrix = self._native.floyd_warshall()
        active = [(i, lbl) for i, lbl in enumerate(self._id_to_label) if lbl is not None]
        out: Dict[Any, Dict[Any, float]] = {}
        for ui, ulbl in active:
            row = matrix[ui]
            out[ulbl] = {
                vlbl: float(row[vi])
                for vi, vlbl in active
                if row[vi] != float("inf")
            }
        return out

    def all_shortest_paths(
        self, source: Any, target: Any, weighted: bool = False
    ) -> List[List[Any]]:
        sid = self._encode_existing_id(source)
        tid = self._encode_existing_id(target)
        return [
            [self._id_to_label[i] for i in p]
            for p in self._native.all_shortest_paths(sid, tid, weighted=weighted)
        ]

    def modularity(
        self, communities: Sequence[Iterable[Any]], resolution: float = 1.0
    ) -> float:
        encoded = [[self._encode_existing_id(n) for n in c] for c in communities]
        return float(self._native.modularity(encoded, resolution=resolution))

    def find_cliques(self) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in c]
            for c in self._native.find_cliques()
        ]

    def graph_clique_number(self) -> int:
        return int(self._native.graph_clique_number())

    def maximal_independent_set(
        self, nodes: Optional[Sequence[Any]] = None, seed: int = 42
    ) -> List[Any]:
        ns = None if nodes is None else [self._encode_existing_id(n) for n in nodes]
        return [
            self._id_to_label[i]
            for i in self._native.maximal_independent_set(nodes=ns, seed=seed)
        ]

    def cycle_basis(self, root: Optional[Any] = None) -> List[List[Any]]:
        r = None if root is None else self._encode_existing_id(root)
        return [
            [self._id_to_label[i] for i in c]
            for c in self._native.cycle_basis(root=r)
        ]

    def simple_cycles(self) -> List[List[Any]]:
        return [
            [self._id_to_label[i] for i in c]
            for c in self._native.simple_cycles()
        ]

    def find_cycle(self, source: Optional[Any] = None) -> Optional[List[Tuple[Any, Any]]]:
        s = None if source is None else self._encode_existing_id(source)
        res = self._native.find_cycle(source=s)
        if res is None:
            return None
        return [(self._id_to_label[u], self._id_to_label[v]) for (u, v) in res]

    def maximum_flow(
        self, source: Any, sink: Any
    ) -> Tuple[float, Dict[Any, Dict[Any, float]]]:
        sid = self._encode_existing_id(source)
        tid = self._encode_existing_id(sink)
        val, flows = self._native.maximum_flow(sid, tid)
        flow_dict: Dict[Any, Dict[Any, float]] = {
            u: {v: 0.0 for v in self.neighbors(u)} for u in self._raw_nodes()
        }
        for u, v, f in flows:
            ulbl = self._id_to_label[u]
            vlbl = self._id_to_label[v]
            flow_dict.setdefault(ulbl, {})[vlbl] = float(f)
        return float(val), flow_dict

    def stoer_wagner(self) -> Tuple[float, Tuple[List[Any], List[Any]]]:
        val, (p1, p2) = self._native.stoer_wagner()
        return (
            float(val),
            (
                [self._id_to_label[i] for i in p1],
                [self._id_to_label[i] for i in p2],
            ),
        )

    def node_connectivity(
        self, source: Optional[Any] = None, target: Optional[Any] = None
    ) -> int:
        s = None if source is None else self._encode_existing_id(source)
        t = None if target is None else self._encode_existing_id(target)
        return int(self._native.node_connectivity(source=s, target=t))

    def edge_connectivity(
        self, source: Optional[Any] = None, target: Optional[Any] = None
    ) -> int:
        s = None if source is None else self._encode_existing_id(source)
        t = None if target is None else self._encode_existing_id(target)
        return int(self._native.edge_connectivity(source=s, target=t))

    def biconnected_components(self) -> List[set]:
        return [
            {self._id_to_label[i] for i in c}
            for c in self._native.biconnected_components()
        ]

    def maximal_matching(self) -> List[Tuple[Any, Any]]:
        return [
            (self._id_to_label[u], self._id_to_label[v])
            for (u, v) in self._native.maximal_matching()
        ]

    def degree_assortativity_coefficient(self) -> float:
        return float(self._native.degree_assortativity_coefficient())

    def reciprocity(self) -> float:
        return float(self._native.reciprocity())

    def degree_histogram(self) -> List[int]:
        return list(self._native.degree_histogram())

    def bipartite_projected_graph(
        self, nodes: Sequence[Any], weighted: bool = False
    ) -> Graph:
        ids = [self._encode_existing_id(n) for n in nodes]
        sub_csr, kept = self._native.bipartite_projected_graph(ids, weighted=weighted)
        labels = [self._id_to_label[i] for i in kept]
        out = Graph()
        for lbl in labels:
            out.add_node(lbl)
        raw_edges = sub_csr.edges(weights=weighted)
        if weighted:
            out.add_edges_from([(labels[u], labels[v], w) for (u, v, w) in raw_edges])
        else:
            out.add_edges_from([(labels[u], labels[v]) for (u, v) in raw_edges])
        return out

    def maximum_spanning_tree(self) -> Dict[str, Any]:
        raw = self._native.maximum_spanning_tree()
        return {
            "edges": [
                (self._id_to_label[u], self._id_to_label[v], w)
                for (u, v, w) in raw["edges"]
            ],
            "total_weight": raw["total_weight"],
        }

    def _to_weighted_csr_for_attr(self, weight_attr: str) -> CsrGraph:
        n_cap = len(self._id_to_label)
        raw_edges = self._native.edges(weights=True)
        edge_list: List[Tuple[int, int]] = []
        weights: List[float] = []
        directed = self.directed
        for u, v, w in raw_edges:
            key = (u, v) if directed or u <= v else (v, u)
            attrs = self._edge_attrs.get(key)
            val = attrs.get(weight_attr, w) if attrs is not None else w
            edge_list.append((u, v))
            weights.append(float(val))
        native_csr = NativeCsrGraph.from_edges(n_cap, directed, edge_list, weights=weights)
        return CsrGraph._from_native(
            native_csr,
            id_to_label=list(self._id_to_label),
            label_to_id=dict(self._label_to_id),
        )

    def _with_weight_attr(self, weight: Optional[str]) -> _LabelledGraph:
        if weight is None or weight == "weight" or not self._edge_attrs:
            return self
        csr_view = self._to_weighted_csr_for_attr(weight)
        cls = DiGraph if self.directed else Graph
        proxy = cls.__new__(cls)
        proxy._native = csr_view._native
        proxy._id_to_label = self._id_to_label
        proxy._label_to_id = self._label_to_id
        proxy._free_ids = self._free_ids
        proxy._node_attrs = self._node_attrs
        proxy._edge_attrs = self._edge_attrs
        proxy.graph = self.graph
        return proxy

    def to_csv(self, path: Union[str, Path], header: bool = True) -> None:
        p = Path(path)
        with p.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            if header:
                writer.writerow(["source", "target", "weight"])
            for u, v, w in self._raw_edges(weights=True):
                writer.writerow([u, v, w])

    def to_json(self, path: Union[str, Path]) -> None:
        payload = {
            "directed": self.directed,
            "num_nodes": self.num_nodes,
            "nodes": [
                {"id": _encode_json_value(lbl), "attrs": _encode_json_value(self.node_attrs(lbl))}
                if self.node_attrs(lbl)
                else {"id": _encode_json_value(lbl)}
                for lbl in self._raw_nodes()
            ],
            "edges": [
                [_encode_json_value(u), _encode_json_value(v), w]
                for (u, v, w) in self._raw_edges(weights=True)
            ],
        }
        if self.graph:
            payload["graph"] = _encode_json_value(self.graph)
        if self._edge_attrs:
            payload["edge_attrs"] = [
                [_encode_json_value(self._id_to_label[u]), _encode_json_value(self._id_to_label[v]), _encode_json_value(d)]
                for (u, v), d in self._edge_attrs.items()
                if d and self._id_to_label[u] is not None and self._id_to_label[v] is not None
            ]
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    def bridges(self) -> List[Tuple[Any, Any]]:
        return [
            (self._id_to_label[u], self._id_to_label[v])
            for (u, v) in self._native.bridges()
        ]

    def articulation_points(self) -> List[Any]:
        return [self._id_to_label[i] for i in self._native.articulation_points()]

    def to_edgelist(self, path: Union[str, Path], weights: bool = True) -> None:
        p = Path(path)
        with p.open("w", encoding="utf-8") as fh:
            for u, v, w in self._raw_edges(weights=True):
                if weights:
                    fh.write(f"{u} {v} {w}\n")
                else:
                    fh.write(f"{u} {v}\n")

    def to_graphml(self, path: Union[str, Path]) -> None:
        if not self._node_attrs and not self._edge_attrs:
            labels = [str(x) if x is not None else "" for x in self._id_to_label]
            self._native.export_graphml(str(path), labels=labels)
            return
        from xml.sax.saxutils import escape as xml_escape

        node_keys: Dict[str, str] = {}
        edge_keys: Dict[str, str] = {"weight": "double"}

        def _xml_type(val: Any) -> str:
            if isinstance(val, bool):
                return "boolean"
            if isinstance(val, int):
                return "long"
            if isinstance(val, float):
                return "double"
            return "string"

        for attrs in self._node_attrs.values():
            for k, v in attrs.items():
                node_keys.setdefault(str(k), _xml_type(v))
        for attrs in self._edge_attrs.values():
            for k, v in attrs.items():
                edge_keys.setdefault(str(k), _xml_type(v))

        edge_default = "directed" if self.directed else "undirected"
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        ]
        for k, t in sorted(node_keys.items()):
            ek = xml_escape(k, {'"': "&quot;"})
            lines.append(f'  <key id="n_{ek}" for="node" attr.name="{ek}" attr.type="{t}"/>')
        for k, t in sorted(edge_keys.items()):
            ek = xml_escape(k, {'"': "&quot;"})
            kid = "d_weight" if k == "weight" else f"e_{ek}"
            lines.append(f'  <key id="{kid}" for="edge" attr.name="{ek}" attr.type="{t}"/>')
        lines.append(f'  <graph id="G" edgedefault="{edge_default}">')
        for lbl in self._raw_nodes():
            slbl = xml_escape(str(lbl), {'"': "&quot;"})
            nattrs = self.node_attrs(lbl)
            if not nattrs:
                lines.append(f'    <node id="{slbl}"/>')
            else:
                lines.append(f'    <node id="{slbl}">')
                for k, v in nattrs.items():
                    ek = xml_escape(str(k), {'"': "&quot;"})
                    ev = xml_escape(str(v).lower() if isinstance(v, bool) else str(v))
                    lines.append(f'      <data key="n_{ek}">{ev}</data>')
                lines.append("    </node>")
        for u, v, data in self.edges(data=True):
            su = xml_escape(str(u), {'"': "&quot;"})
            sv = xml_escape(str(v), {'"': "&quot;"})
            if not data:
                lines.append(f'    <edge source="{su}" target="{sv}"/>')
            else:
                lines.append(f'    <edge source="{su}" target="{sv}">')
                for k, val in data.items():
                    ek = xml_escape(str(k), {'"': "&quot;"})
                    kid = "d_weight" if k == "weight" else f"e_{ek}"
                    ev = xml_escape(str(val).lower() if isinstance(val, bool) else str(val))
                    lines.append(f'      <data key="{kid}">{ev}</data>')
                lines.append("    </edge>")
        lines.append("  </graph>")
        lines.append("</graphml>")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def common_neighbors(self, u: Any, v: Any) -> List[Any]:
        return [
            self._id_to_label[i]
            for i in self._native.common_neighbors(
                self._encode_existing_id(u), self._encode_existing_id(v)
            )
        ]

    def _encode_pairs(
        self, ebunch: Optional[Iterable[Tuple[Any, Any]]]
    ) -> Optional[List[Tuple[int, int]]]:
        if ebunch is None:
            return None
        return [
            (self._encode_existing_id(u), self._encode_existing_id(v))
            for (u, v) in ebunch
        ]

    def jaccard_coefficient(
        self, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
    ) -> List[Tuple[Any, Any, float]]:
        res = self._native.jaccard_coefficient(pairs=self._encode_pairs(ebunch))
        return [(self._id_to_label[u], self._id_to_label[v], s) for (u, v, s) in res]

    def adamic_adar_index(
        self, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
    ) -> List[Tuple[Any, Any, float]]:
        res = self._native.adamic_adar_index(pairs=self._encode_pairs(ebunch))
        return [(self._id_to_label[u], self._id_to_label[v], s) for (u, v, s) in res]

    def resource_allocation_index(
        self, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
    ) -> List[Tuple[Any, Any, float]]:
        res = self._native.resource_allocation_index(pairs=self._encode_pairs(ebunch))
        return [(self._id_to_label[u], self._id_to_label[v], s) for (u, v, s) in res]

    def preferential_attachment(
        self, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
    ) -> List[Tuple[Any, Any, int]]:
        res = self._native.preferential_attachment(pairs=self._encode_pairs(ebunch))
        return [(self._id_to_label[u], self._id_to_label[v], s) for (u, v, s) in res]

    def hits(
        self, max_iter: int = 100, tol: float = 1e-8, normalized: bool = True
    ) -> Tuple[Dict[Any, float], Dict[Any, float]]:
        raw = self._native.hits(max_iter=max_iter, tol=tol, normalized=normalized)
        return self._map_scores(raw["hubs"]), self._map_scores(raw["authorities"])

    def eigenvector_centrality(
        self, max_iter: int = 100, tol: float = 1e-6, weighted: bool = False
    ) -> Dict[Any, float]:
        return self._map_scores(
            self._native.eigenvector_centrality(
                max_iter=max_iter, tol=tol, weighted=weighted
            )
        )

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        weighted: bool = False,
        normalized: bool = True,
    ) -> Dict[Any, float]:
        return self._map_scores(
            self._native.katz_centrality(
                alpha=alpha,
                beta=beta,
                max_iter=max_iter,
                tol=tol,
                weighted=weighted,
                normalized=normalized,
            )
        )

    def harmonic_centrality(
        self, parallel: bool = False, workers: Optional[int] = None
    ) -> Dict[Any, float]:
        return self._map_scores(
            self._native.harmonic_centrality(parallel=parallel, workers=workers)
        )

    def edge_betweenness_centrality(
        self,
        normalized: bool = True,
        weighted: bool = False,
        parallel: bool = False,
        workers: Optional[int] = None,
    ) -> Dict[Tuple[Any, Any], float]:
        raw = self._native.edge_betweenness_centrality(
            normalized=normalized, weighted=weighted, parallel=parallel, workers=workers
        )
        return {(self._id_to_label[u], self._id_to_label[v]): s for (u, v, s) in raw}

    def has_path(self, source: Any, target: Any) -> bool:
        return bool(
            self._native.has_path(
                self._encode_existing_id(source), self._encode_existing_id(target)
            )
        )

    def single_source_shortest_path_length(
        self, source: Any, cutoff: Optional[int] = None
    ) -> Dict[Any, int]:
        raw = self._native.single_source_shortest_path_length(
            self._encode_existing_id(source), cutoff=cutoff
        )
        return {self._id_to_label[nid]: d for (nid, d) in raw}

    def k_shortest_paths(
        self, source: Any, target: Any, k: int, weighted: bool = False
    ) -> List[Tuple[List[Any], float]]:
        raw = self._native.k_shortest_paths(
            self._encode_existing_id(source),
            self._encode_existing_id(target),
            int(k),
            weighted=weighted,
        )
        return [([self._id_to_label[nid] for nid in path], cost) for (path, cost) in raw]

    def all_simple_paths(
        self, source: Any, target: Any, cutoff: Optional[int] = None
    ) -> List[List[Any]]:
        raw = self._native.all_simple_paths(
            self._encode_existing_id(source),
            self._encode_existing_id(target),
            cutoff=cutoff,
        )
        return [[self._id_to_label[nid] for nid in path] for path in raw]

    def minimum_cut(self, source: Any, sink: Any) -> Tuple[float, Tuple[set, set]]:
        val, reach, non_reach = self._native.minimum_cut(
            self._encode_existing_id(source), self._encode_existing_id(sink)
        )
        return float(val), (
            {self._id_to_label[i] for i in reach},
            {self._id_to_label[i] for i in non_reach},
        )

    def bipartite_maximum_matching(
        self, top_nodes: Optional[Iterable[Any]] = None
    ) -> Dict[Any, Any]:
        tops = None if top_nodes is None else [self._encode_existing_id(n) for n in top_nodes]
        pairs = self._native.bipartite_maximum_matching(top_nodes=tops)
        matching: Dict[Any, Any] = {}
        for u, v in pairs:
            lu = self._id_to_label[u]
            lv = self._id_to_label[v]
            matching[lu] = lv
            matching[lv] = lu
        return matching

    def dag_ancestors(self, node: Any) -> set:
        return {
            self._id_to_label[i]
            for i in self._native.dag_ancestors(self._encode_existing_id(node))
        }

    def dag_descendants(self, node: Any) -> set:
        return {
            self._id_to_label[i]
            for i in self._native.dag_descendants(self._encode_existing_id(node))
        }

    def dag_transitive_reduction(self) -> DiGraph:
        edges = self._native.dag_transitive_reduction()
        g = DiGraph()
        for lbl in self._raw_nodes():
            g.add_node(lbl)
        if edges:
            g.add_edges_from([(self._id_to_label[u], self._id_to_label[v]) for (u, v) in edges])
        return g

    def lexicographical_topological_sort(self) -> List[Any]:
        return [
            self._id_to_label[i] for i in self._native.lexicographical_topological_sort()
        ]

    def greedy_color(self, strategy: str = "largest_first") -> Dict[Any, int]:
        cols = self._native.greedy_color(strategy=strategy)
        return {
            self._id_to_label[i]: c
            for i, c in enumerate(cols)
            if c >= 0 and i < len(self._id_to_label) and self._id_to_label[i] is not None
        }

    def condensation(self) -> DiGraph:
        cond_csr, node_to_scc = self._native.condensation()
        g = DiGraph()
        for cid in range(cond_csr.num_nodes):
            g.add_node(cid)
        edges = cond_csr.edges(weights=False)
        if edges:
            g.add_edges_from(edges)
        mapping = {
            self._id_to_label[i]: cid
            for i, cid in enumerate(node_to_scc)
            if cid >= 0 and i < len(self._id_to_label) and self._id_to_label[i] is not None
        }
        g._condensation_mapping = mapping  # type: ignore[attr-defined]
        return g

    def is_tree(self) -> bool:
        return bool(self._native.is_tree())

    def is_forest(self) -> bool:
        return bool(self._native.is_forest())

    def is_eulerian(self) -> bool:
        return bool(self._native.is_eulerian())

    def has_eulerian_path(self) -> bool:
        return bool(self._native.has_eulerian_path())

    def eulerian_circuit(self, source: Optional[Any] = None) -> List[Tuple[Any, Any]]:
        sid = None if source is None else self._encode_existing_id(source)
        return [
            (self._id_to_label[u], self._id_to_label[v])
            for (u, v) in self._native.eulerian_circuit(sid)
        ]

    def complement(self) -> _LabelledGraph:
        comp_csr = self._native.complement()
        dense_labels = self._raw_nodes()
        cls = DiGraph if self.directed else Graph
        g = cls()
        for lbl in dense_labels:
            g.add_node(lbl)
        edges = comp_csr.edges(weights=False)
        if edges:
            g.add_edges_from([(dense_labels[u], dense_labels[v]) for (u, v) in edges])
        return g

    def save(self, path: Union[str, Path], label_policy: str = "strict") -> None:
        blob = _serialize_labels_blob(
            self._id_to_label,
            label_policy,
            node_attrs=self._node_attrs,
            edge_attrs=self._edge_attrs,
            graph_attrs=self.graph,
        )
        self._native.save(str(path), labels_blob=blob, policy=label_policy)

    def transaction(
        self, wal_path: Optional[Union[str, Path]] = None
    ) -> _TransactionContext:
        return _TransactionContext(self, wal_path=wal_path)

    # Transaction hooks for labelled graph
    def _encode_for_tx(self, label: Any, pending: List[Any]) -> int:
        if label in self._label_to_id:
            return self._label_to_id[label]
        for pid, plabel in pending:
            if plabel == label:
                return pid
        nid = len(self._id_to_label) + len(pending)
        pending.append((nid, label))
        return nid

    def _encode_existing_id_or_tx(self, label: Any, pending: List[Any]) -> int:
        if label in self._label_to_id:
            return self._label_to_id[label]
        for pid, plabel in pending:
            if plabel == label:
                return pid
        raise KeyError(f"Node {label!r} not in graph")

    def _commit_tx(
        self,
        ops: List[Tuple[Any, ...]],
        pending: List[Tuple[int, Any]],
        wal_path: Optional[str],
        node_attrs: Optional[Dict[int, Dict[str, Any]]] = None,
        edge_attrs: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    ) -> None:
        # Apply to Rust atomically first; only update Python label table if Rust succeeds.
        self._native.apply_transaction(ops, wal_path=wal_path)
        for nid, label in pending:
            while len(self._id_to_label) <= nid:
                self._id_to_label.append(None)
            self._id_to_label[nid] = label
            self._label_to_id[label] = nid
        if node_attrs:
            for nid, attrs in node_attrs.items():
                self._node_attrs.setdefault(nid, {}).update(attrs)
        if edge_attrs:
            for key, attrs in edge_attrs.items():
                self._edge_attrs.setdefault(key, {}).update(attrs)
        # Reflect node and edge deletions in label and attribute tables
        for op in ops:
            if op[0] == "remove_edge":
                uid, vid = op[1], op[2]
                key = (uid, vid) if self.directed or uid <= vid else (vid, uid)
                self._edge_attrs.pop(key, None)
            elif op[0] == "remove_node":
                uid = op[1]
                lbl = self._id_to_label[uid] if uid < len(self._id_to_label) else None
                if lbl is not None:
                    self._label_to_id.pop(lbl, None)
                    self._id_to_label[uid] = None
                    self._free_ids.append(uid)
                self._node_attrs.pop(uid, None)
                if self._edge_attrs:
                    stale = [k for k in self._edge_attrs if k[0] == uid or k[1] == uid]
                    for k in stale:
                        del self._edge_attrs[k]

    def _rollback_tx(self, pending: List[Any]) -> None:
        pending.clear()


class Graph(_LabelledGraph):
    """Undirected graph supporting arbitrary hashable Python node labels."""

    def __init__(self, incoming_graph_data: Any = None, **attr: Any) -> None:
        super().__init__(directed=False, **attr)
        self._ingest_graph_data(incoming_graph_data)


class DiGraph(_LabelledGraph):
    """Directed graph supporting arbitrary hashable Python node labels."""

    def __init__(self, incoming_graph_data: Any = None, **attr: Any) -> None:
        super().__init__(directed=True, **attr)
        self._ingest_graph_data(incoming_graph_data)


class _LabelledMultiGraph(_LabelledGraph):
    """Mutable multigraph supporting parallel edges with arbitrary hashable keys."""

    def __init__(self, directed: bool = False, **attr: Any) -> None:
        self._native = NativeMultiGraph(num_nodes=0, directed=directed)
        self._label_to_id: Dict[Any, int] = {}
        self._id_to_label: List[Any] = []
        self._free_ids: List[int] = []
        self._node_attrs: Dict[int, Dict[str, Any]] = {}
        self._multi_edge_attrs: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self._edge_attrs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._pair_py_to_id: Dict[Tuple[int, int], Dict[Any, int]] = {}
        self._pair_id_to_py: Dict[Tuple[int, int, int], Any] = {}
        self.graph: Dict[str, Any] = dict(attr)

    def is_multigraph(self) -> bool:
        return True

    def _pair(self, uid: int, vid: int) -> Tuple[int, int]:
        return (uid, vid) if self.directed or uid <= vid else (vid, uid)

    def _decode_edge_key(self, uid: int, vid: int, kid: int) -> Any:
        pu, pv = self._pair(uid, vid)
        return self._pair_id_to_py.get((pu, pv, kid), kid)

    def _resolve_existing_key_id(self, uid: int, vid: int, key: Any) -> Optional[int]:
        pu, pv = self._pair(uid, vid)
        py_map = self._pair_py_to_id.get((pu, pv))
        if py_map is not None and key in py_map:
            return py_map[key]
        if isinstance(key, int) and not isinstance(key, bool) and 0 <= key < (1 << 32):
            if self._native.has_edge_key(uid, vid, key) and (pu, pv, key) not in self._pair_id_to_py:
                return key
        return None

    def _alloc_key_id(self, uid: int, vid: int, key: Any) -> Optional[int]:
        if key is None:
            return None
        pu, pv = self._pair(uid, vid)
        existing = self._resolve_existing_key_id(uid, vid, key)
        if existing is not None:
            return existing
        if (
            isinstance(key, int)
            and not isinstance(key, bool)
            and 0 <= key < (1 << 32)
            and (pu, pv, key) not in self._pair_id_to_py
        ):
            return int(key)
        used = set(self._native.edge_keys(uid, vid))
        kid = 0
        while kid in used:
            kid += 1
        self._pair_py_to_id.setdefault((pu, pv), {})[key] = kid
        self._pair_id_to_py[(pu, pv, kid)] = key
        return kid

    def _ingest_graph_data(self, incoming_graph_data: Any) -> None:
        if incoming_graph_data is None:
            return
        if hasattr(incoming_graph_data, "is_multigraph") and incoming_graph_data.is_multigraph():
            if hasattr(incoming_graph_data, "graph") and isinstance(incoming_graph_data.graph, dict):
                self.graph.update(incoming_graph_data.graph)
            for n, attrs in incoming_graph_data.nodes(data=True):
                self.add_node(n, **(attrs or {}))
            for u, v, k, data in incoming_graph_data.edges(keys=True, data=True):
                self.add_edge(u, v, key=k, **(data or {}))
            return
        if hasattr(incoming_graph_data, "edges") and hasattr(incoming_graph_data, "nodes"):
            if hasattr(incoming_graph_data, "graph") and isinstance(incoming_graph_data.graph, dict):
                self.graph.update(incoming_graph_data.graph)
            for n, attrs in incoming_graph_data.nodes(data=True):
                self.add_node(n, **(attrs or {}))
            for u, v, data in incoming_graph_data.edges(data=True):
                self.add_edge(u, v, **(data or {}))
            return
        if isinstance(incoming_graph_data, dict):
            for u, nbrs in incoming_graph_data.items():
                self.add_node(u)
                if isinstance(nbrs, dict):
                    for v, kd in nbrs.items():
                        if isinstance(kd, dict):
                            for k, data in kd.items():
                                if isinstance(data, dict):
                                    self.add_edge(u, v, key=k, **data)
                                else:
                                    self.add_edge(u, v, key=k, weight=float(data))
                        else:
                            self.add_edge(u, v, weight=float(kd))
                else:
                    for v in nbrs:
                        self.add_edge(u, v)
            return
        if isinstance(incoming_graph_data, Iterable) and not isinstance(incoming_graph_data, (str, bytes)):
            self.add_edges_from(incoming_graph_data)
            return
        raise TypeError(
            f"Unsupported incoming_graph_data type: {type(incoming_graph_data).__name__}"
        )

    def add_edge(
        self,
        u: Any,
        v: Any,
        key: Any = None,
        weight: Optional[float] = None,
        **attrs: Any,
    ) -> Any:
        uid = self._get_or_alloc_id(u)
        vid = self._get_or_alloc_id(v)
        if "weight" in attrs and weight is None:
            weight = float(attrs.pop("weight"))
        req_kid = self._alloc_key_id(uid, vid, key)
        if key is None:
            # Ensure auto-allocated Rust key does not collide with custom Python keys
            used_py = {k for (pu, pv, k) in self._pair_id_to_py if (pu, pv) == self._pair(uid, vid)}
            if used_py:
                used = set(self._native.edge_keys(uid, vid)) | used_py
                cand = 0
                while cand in used:
                    cand += 1
                req_kid = cand
        kid = int(self._native.add_edge_key(uid, vid, req_kid, weight))
        if attrs:
            pu, pv = self._pair(uid, vid)
            self._multi_edge_attrs.setdefault((pu, pv, kid), {}).update(attrs)
        return self._decode_edge_key(uid, vid, kid)

    def add_edges_from(self, edges: Iterable[Tuple[Any, ...]]) -> int:
        count = 0
        for edge in edges:
            n = len(edge)
            if n == 2:
                self.add_edge(edge[0], edge[1])
            elif n == 3:
                u, v, third = edge
                if isinstance(third, dict):
                    self.add_edge(u, v, **third)
                else:
                    self.add_edge(u, v, weight=float(third))
            elif n == 4:
                u, v, key, fourth = edge
                if isinstance(fourth, dict):
                    self.add_edge(u, v, key=key, **fourth)
                else:
                    self.add_edge(u, v, key=key, weight=float(fourth))
            else:
                raise ValueError(
                    "MultiGraph edges must be (u, v), (u, v, weight/dict), or (u, v, key, weight/dict)"
                )
            count += 1
        return count

    def remove_edge(self, u: Any, v: Any, key: Any = None) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        pu, pv = self._pair(uid, vid)
        if key is not None:
            kid = self._resolve_existing_key_id(uid, vid, key)
            if kid is None:
                raise KeyError((u, v, key))
            self._native.remove_edge_key(uid, vid, kid)
            self._multi_edge_attrs.pop((pu, pv, kid), None)
            py_k = self._pair_id_to_py.pop((pu, pv, kid), None)
            if py_k is not None and (pu, pv) in self._pair_py_to_id:
                self._pair_py_to_id[(pu, pv)].pop(py_k, None)
        else:
            keys = self._native.edge_keys(uid, vid)
            if not keys:
                raise KeyError((u, v))
            kid = keys[-1]
            self._native.remove_edge_key(uid, vid, kid)
            self._multi_edge_attrs.pop((pu, pv, kid), None)
            py_k = self._pair_id_to_py.pop((pu, pv, kid), None)
            if py_k is not None and (pu, pv) in self._pair_py_to_id:
                self._pair_py_to_id[(pu, pv)].pop(py_k, None)

    def remove_node(self, node: Any) -> None:
        uid = self._encode_existing_id(node)
        self._native.remove_node(uid)
        del self._label_to_id[node]
        self._id_to_label[uid] = None
        self._free_ids.append(uid)
        self._node_attrs.pop(uid, None)
        for k in [k for k in self._multi_edge_attrs if k[0] == uid or k[1] == uid]:
            del self._multi_edge_attrs[k]
        for k in [k for k in self._pair_id_to_py if k[0] == uid or k[1] == uid]:
            del self._pair_id_to_py[k]
        for k in [k for k in self._pair_py_to_id if k[0] == uid or k[1] == uid]:
            del self._pair_py_to_id[k]

    def clear(self) -> None:
        super().clear()
        self._multi_edge_attrs.clear()
        self._pair_py_to_id.clear()
        self._pair_id_to_py.clear()

    def has_edge(self, u: Any, v: Any, key: Any = None) -> bool:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return False
        if key is None:
            return bool(self._native.has_edge(uid, vid))
        return self._resolve_existing_key_id(uid, vid, key) is not None

    def number_of_edges(self, u: Optional[Any] = None, v: Optional[Any] = None) -> int:
        if u is None and v is None:
            return self.num_edges
        if u is None or v is None:
            raise ValueError("Provide either both u and v or neither to number_of_edges()")
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return 0
        return len(self._native.edge_keys(uid, vid))

    def edge_weight(self, u: Any, v: Any, key: Any = None) -> Optional[float]:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return None
        if key is None:
            return self._native.edge_weight(uid, vid)
        kid = self._resolve_existing_key_id(uid, vid, key)
        if kid is None:
            return None
        return self._native.edge_weight_key(uid, vid, kid)

    def _edge_keys_for_pair(self, u: Any, v: Any) -> List[Any]:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return []
        return [self._decode_edge_key(uid, vid, kid) for kid in self._native.edge_keys(uid, vid)]

    def _build_multi_edge_attr_dict(self, u: Any, v: Any, key: Any, weight: float) -> Dict[str, Any]:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        pu, pv = self._pair(uid, vid)
        kid = self._resolve_existing_key_id(uid, vid, key)
        d = dict(self._multi_edge_attrs.get((pu, pv, kid), {})) if kid is not None else {}
        if weight != 1.0:
            d.setdefault("weight", weight)
        return d

    def _get_multi_edge_data_single(self, u: Any, v: Any, key: Any) -> Optional[Dict[str, Any]]:
        uid = self._label_to_id.get(u)
        vid = self._label_to_id.get(v)
        if uid is None or vid is None:
            return None
        kid = self._resolve_existing_key_id(uid, vid, key)
        if kid is None:
            return None
        w = self._native.edge_weight_key(uid, vid, kid)
        return self._build_multi_edge_attr_dict(u, v, key, 1.0 if w is None else w)

    def get_edge_data(
        self, u: Any, v: Any, key: Any = None, default: Any = None
    ) -> Any:
        if key is not None:
            d = self._get_multi_edge_data_single(u, v, key)
            return default if d is None else d
        if not self.has_edge(u, v):
            return default
        return {
            k: self._get_multi_edge_data_single(u, v, k)
            for k in self._edge_keys_for_pair(u, v)
        }

    def set_edge_attrs(self, u: Any, v: Any, key: Any = None, **attrs: Any) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        if key is None:
            keys = self._native.edge_keys(uid, vid)
            if not keys:
                raise KeyError((u, v))
            kid = keys[0]
        else:
            kid = self._resolve_existing_key_id(uid, vid, key)
            if kid is None:
                raise KeyError((u, v, key))
        local = dict(attrs)
        if "weight" in local:
            w = float(local.pop("weight"))
            self._native.add_edge_key(uid, vid, kid, w)
        if local:
            pu, pv = self._pair(uid, vid)
            self._multi_edge_attrs.setdefault((pu, pv, kid), {}).update(local)

    def _delete_multi_edge_attr(self, u: Any, v: Any, key: Any, attr_key: str) -> None:
        uid = self._encode_existing_id(u)
        vid = self._encode_existing_id(v)
        kid = self._resolve_existing_key_id(uid, vid, key)
        if kid is None:
            raise KeyError((u, v, key))
        if attr_key == "weight":
            self._native.add_edge_key(uid, vid, kid, 1.0)
            return
        pu, pv = self._pair(uid, vid)
        d = self._multi_edge_attrs.get((pu, pv, kid))
        if d is None or attr_key not in d:
            raise KeyError(attr_key)
        del d[attr_key]
        if not d:
            self._multi_edge_attrs.pop((pu, pv, kid), None)

    def __getitem__(self, node: Any) -> MultiNeighborDict:  # type: ignore[override]
        if not self.has_node(node):
            raise KeyError(node)
        return MultiNeighborDict(self, node)

    def neighbors(self, node: Any) -> List[Any]:
        seen = set()
        out = []
        for nid in self._native.neighbors(self._encode_existing_id(node)):
            if nid not in seen:
                seen.add(nid)
                out.append(self._id_to_label[nid])
        return out

    def predecessors(self, node: Any) -> List[Any]:
        seen = set()
        out = []
        for nid in self._native.predecessors(self._encode_existing_id(node)):
            if nid not in seen:
                seen.add(nid)
                out.append(self._id_to_label[nid])
        return out

    def _raw_multi_edges(self, kind: str = "out") -> List[Tuple[Any, Any, Any, float]]:
        entries = self._native.edges_with_keys()
        if kind == "in" and self.directed:
            return [
                (
                    self._id_to_label[u],
                    self._id_to_label[v],
                    self._decode_edge_key(u, v, k),
                    w,
                )
                for (u, v, k, w) in entries
            ]
        return [
            (
                self._id_to_label[u],
                self._id_to_label[v],
                self._decode_edge_key(u, v, k),
                w,
            )
            for (u, v, k, w) in entries
        ]

    @property
    def edges(self) -> MultiEdgeView:  # type: ignore[override]
        return MultiEdgeView(self, kind="out")

    @property
    def in_edges(self) -> MultiEdgeView:  # type: ignore[override]
        return MultiEdgeView(self, kind="in")

    @property
    def out_edges(self) -> MultiEdgeView:  # type: ignore[override]
        return MultiEdgeView(self, kind="out")

    def to_csr(self) -> CsrGraph:
        return CsrGraph._from_native(
            self._native.to_simple_csr(),
            id_to_label=list(self._id_to_label),
            label_to_id=dict(self._label_to_id),
        )

    def copy(self) -> _LabelledMultiGraph:
        cls = MultiDiGraph if self.directed else MultiGraph
        g = cls(**self.graph)
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        for u, v, k, d in self.edges(keys=True, data=True):
            g.add_edge(u, v, key=k, **d)
        return g

    def to_undirected(self) -> MultiGraph:  # type: ignore[override]
        g = MultiGraph(**self.graph)
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        for u, v, k, d in self.edges(keys=True, data=True):
            g.add_edge(u, v, key=k, **d)
        return g

    def to_directed(self) -> MultiDiGraph:  # type: ignore[override]
        g = MultiDiGraph(**self.graph)
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        for u, v, k, d in self.edges(keys=True, data=True):
            g.add_edge(u, v, key=k, **d)
            if not self.directed and u != v:
                g.add_edge(v, u, key=k, **d)
        return g

    def reverse(self, copy: bool = True) -> MultiDiGraph:  # type: ignore[override]
        if not self.directed:
            raise TypeError("reverse() is only defined for directed graphs (MultiDiGraph)")
        g = MultiDiGraph(**self.graph)
        for lbl in self._raw_nodes():
            g.add_node(lbl, **self.node_attrs(lbl))
        for u, v, k, d in self.edges(keys=True, data=True):
            g.add_edge(v, u, key=k, **d)
        if not copy:
            self._native = g._native
            self._label_to_id = g._label_to_id
            self._id_to_label = g._id_to_label
            self._free_ids = g._free_ids
            self._node_attrs = g._node_attrs
            self._multi_edge_attrs = g._multi_edge_attrs
            self._pair_py_to_id = g._pair_py_to_id
            self._pair_id_to_py = g._pair_id_to_py
            return self  # type: ignore[return-value]
        return g

    def save(self, path: Union[str, Path], label_policy: str = "strict") -> None:
        blob = _serialize_labels_blob(
            self._id_to_label,
            label_policy,
            node_attrs=self._node_attrs,
            graph_attrs=self.graph,
            multi_edge_attrs=self._multi_edge_attrs,
            multi_key_map=self._pair_id_to_py,
        )
        self._native.save(str(path), labels_blob=blob, policy=label_policy)


class MultiGraph(_LabelledMultiGraph):
    """Undirected multigraph supporting parallel edges with arbitrary hashable keys."""

    def __init__(self, incoming_graph_data: Any = None, **attr: Any) -> None:
        super().__init__(directed=False, **attr)
        self._ingest_graph_data(incoming_graph_data)


class MultiDiGraph(_LabelledMultiGraph):
    """Directed multigraph supporting parallel edges with arbitrary hashable keys."""

    def __init__(self, incoming_graph_data: Any = None, **attr: Any) -> None:
        super().__init__(directed=True, **attr)
        self._ingest_graph_data(incoming_graph_data)


def _encode_json_value(val: Any) -> Any:
    if isinstance(val, tuple):
        return {"__kg_tuple__": [_encode_json_value(x) for x in val]}
    if isinstance(val, list):
        return [_encode_json_value(x) for x in val]
    if isinstance(val, dict):
        return {k: _encode_json_value(v) for k, v in val.items()}
    return val


def _decode_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        if len(val) == 1 and "__kg_tuple__" in val:
            return tuple(_decode_json_value(x) for x in val["__kg_tuple__"])
        return {k: _decode_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_json_value(x) for x in val]
    return val


def _serialize_labels_blob(
    id_to_label: Optional[List[Any]],
    policy: str,
    node_attrs: Optional[Dict[int, Dict[str, Any]]] = None,
    edge_attrs: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    graph_attrs: Optional[Dict[str, Any]] = None,
    multi_edge_attrs: Optional[Dict[Tuple[int, int, int], Dict[str, Any]]] = None,
    multi_key_map: Optional[Dict[Tuple[int, int, int], Any]] = None,
) -> Optional[bytes]:
    if id_to_label is None or policy == "omit":
        return None
    if policy != "strict":
        raise ValueError(
            f"Unsupported label_policy '{policy}'. Expected 'strict' or 'omit'."
        )
    has_extra = (
        bool(node_attrs)
        or bool(edge_attrs)
        or bool(graph_attrs)
        or bool(multi_edge_attrs)
        or bool(multi_key_map)
    )
    try:
        encoded_labels = [_encode_json_value(x) for x in id_to_label]
        if not has_extra:
            return json.dumps(encoded_labels).encode("utf-8")
        envelope = {
            "__kg_meta_v2__": True,
            "labels": encoded_labels,
            "graph_attrs": _encode_json_value(graph_attrs or {}),
            "node_attrs": [
                [uid, _encode_json_value(d)]
                for uid, d in (node_attrs or {}).items()
                if d
            ],
            "edge_attrs": [
                [u, v, _encode_json_value(d)]
                for (u, v), d in (edge_attrs or {}).items()
                if d
            ],
            "multi_edge_attrs": [
                [u, v, k, _encode_json_value(d)]
                for (u, v, k), d in (multi_edge_attrs or {}).items()
                if d
            ],
            "multi_key_map": [
                [u, v, k, _encode_json_value(py_k)]
                for (u, v, k), py_k in (multi_key_map or {}).items()
            ],
        }
        return json.dumps(envelope).encode("utf-8")
    except TypeError as exc:
        raise TypeError(
            "Node labels and attributes must be JSON-serializable under label_policy='strict'. "
            "Pass label_policy='omit' to save topology without Python labels."
        ) from exc


def _decode_labels_blob(
    raw_blob: bytes,
) -> Tuple[
    List[Any],
    Dict[str, Any],
    Dict[int, Dict[str, Any]],
    Dict[Tuple[int, int], Dict[str, Any]],
    Dict[Tuple[int, int, int], Dict[str, Any]],
    Dict[Tuple[int, int, int], Any],
]:
    parsed = json.loads(bytes(raw_blob).decode("utf-8"))
    if isinstance(parsed, dict) and parsed.get("__kg_meta_v2__"):
        labels = [_decode_json_value(x) for x in parsed["labels"]]
        graph_attrs = _decode_json_value(parsed.get("graph_attrs", {}))
        node_attrs = {
            int(uid): _decode_json_value(d)
            for uid, d in parsed.get("node_attrs", [])
        }
        edge_attrs = {
            (int(u), int(v)): _decode_json_value(d)
            for u, v, d in parsed.get("edge_attrs", [])
        }
        multi_edge_attrs = {
            (int(u), int(v), int(k)): _decode_json_value(d)
            for u, v, k, d in parsed.get("multi_edge_attrs", [])
        }
        multi_key_map = {
            (int(u), int(v), int(k)): _decode_json_value(py_k)
            for u, v, k, py_k in parsed.get("multi_key_map", [])
        }
        return labels, graph_attrs, node_attrs, edge_attrs, multi_edge_attrs, multi_key_map
    labels = [_decode_json_value(x) for x in parsed]
    return labels, {}, {}, {}, {}, {}


def load(
    path: Union[str, Path],
    mmap: bool = False,
    verify_checksum: bool = True,
    label_policy: str = "strict",
) -> Union[IndexedGraph, CsrGraph, MmapGraph, Graph, DiGraph, MultiGraph, MultiDiGraph]:
    """Loads a graph snapshot from a ``.kg`` file.

    Args:
        path: File path to ``.kg`` snapshot.
        mmap: If True, opens as read-only memory-mapped ``MmapGraph``.
        verify_checksum: Validates full payload CRC32 on load.
        label_policy: ``'strict'`` restores JSON labels if present; ``'omit'`` ignores labels.
    """
    res = load_snapshot_native(
        str(path), mmap=mmap, verify_checksum=verify_checksum
    )
    kind = res["kind"]
    native = res["graph"]
    labels_blob = res.get("labels_blob")
    labels: Optional[List[Any]] = None
    graph_attrs: Dict[str, Any] = {}
    node_attrs: Dict[int, Dict[str, Any]] = {}
    edge_attrs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    multi_edge_attrs: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    multi_key_map: Dict[Tuple[int, int, int], Any] = {}
    if labels_blob is not None and label_policy != "omit":
        (
            labels,
            graph_attrs,
            node_attrs,
            edge_attrs,
            multi_edge_attrs,
            multi_key_map,
        ) = _decode_labels_blob(labels_blob)

    if kind == "mmap":
        if labels is not None:
            label_to_id = {lbl: idx for idx, lbl in enumerate(labels) if lbl is not None}
            return MmapGraph._from_native(
                native, id_to_label=labels, label_to_id=label_to_id
            )
        return MmapGraph(native)

    if kind == "multi":
        mcls = MultiDiGraph if native.directed else MultiGraph
        mg = mcls()
        mg._native = native
        if labels is not None:
            mg._id_to_label = labels
            mg._label_to_id = {lbl: idx for idx, lbl in enumerate(labels) if lbl is not None}
            mg._free_ids = [idx for idx, lbl in enumerate(labels) if lbl is None]
        else:
            n = int(native.num_nodes)
            mg._id_to_label = list(range(n))
            mg._label_to_id = {i: i for i in range(n)}
            mg._free_ids = []
        mg.graph = graph_attrs
        mg._node_attrs = node_attrs
        mg._multi_edge_attrs = multi_edge_attrs
        mg._pair_id_to_py = multi_key_map
        for (u, v, kid), py_k in multi_key_map.items():
            mg._pair_py_to_id.setdefault((u, v), {})[py_k] = kid
        return mg

    if labels is not None:
        label_to_id = {lbl: idx for idx, lbl in enumerate(labels) if lbl is not None}
        if kind == "csr":
            return CsrGraph._from_native(
                native, id_to_label=labels, label_to_id=label_to_id
            )
        cls = DiGraph if native.directed else Graph
        g = cls()
        g._native = native
        g._id_to_label = labels
        g._label_to_id = label_to_id
        g._free_ids = [idx for idx, lbl in enumerate(labels) if lbl is None]
        g.graph = graph_attrs
        g._node_attrs = node_attrs
        g._edge_attrs = edge_attrs
        return g

    if kind == "csr":
        return CsrGraph(native)
    return IndexedGraph._from_native(native)


def from_csv(
    path: Union[str, Path],
    directed: bool = False,
    has_header: bool = True,
    as_labelled: Optional[bool] = None,
) -> Union[IndexedGraph, Graph, DiGraph]:
    """Loads a CSV edge list (`source,target[,weight]`) via Rust or labelled Python fallback."""
    if as_labelled is not True:
        try:
            native = import_csv_native(str(path), directed=directed, has_header=has_header)
            ig = IndexedGraph._from_native(native)
            if as_labelled is False or as_labelled is None:
                return ig
        except ValueError:
            if as_labelled is False:
                raise

    cls = DiGraph if directed else Graph
    g = cls()
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        first_row = True
        edges: List[Tuple[Any, ...]] = []
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if row[0].lstrip().startswith("#"):
                continue
            if first_row and has_header:
                first_row = False
                if row[0].strip().lower() in {"source", "src", "u", "from"}:
                    continue
            first_row = False
            u_raw = row[0].strip()
            v_raw = row[1].strip()
            if len(row) >= 3 and row[2].strip():
                edges.append((u_raw, v_raw, float(row[2].strip())))
            else:
                edges.append((u_raw, v_raw))
        if edges:
            g.add_edges_from(edges)
    return g


def from_json(path: Union[str, Path]) -> Union[CsrGraph, Graph, DiGraph]:
    """Loads a KernGraph JSON file (numeric CSR fast path or labelled node-link JSON)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = json.loads(text)
    if "nodes" in data or "edge_attrs" in data or "graph" in data:
        cls = DiGraph if data.get("directed", False) else Graph
        g = cls(**_decode_json_value(data.get("graph", {})))
        for item in data.get("nodes", []):
            if isinstance(item, dict):
                nid = _decode_json_value(item["id"])
                attrs = _decode_json_value(item.get("attrs", {}))
                g.add_node(nid, **attrs)
            else:
                g.add_node(_decode_json_value(item))
        edges_payload = []
        for edge in data.get("edges", []):
            u = _decode_json_value(edge[0])
            v = _decode_json_value(edge[1])
            if len(edge) >= 3:
                edges_payload.append((u, v, float(edge[2])))
            else:
                edges_payload.append((u, v))
        if edges_payload:
            g.add_edges_from(edges_payload)
        for u_raw, v_raw, attrs_raw in data.get("edge_attrs", []):
            g.set_edge_attrs(_decode_json_value(u_raw), _decode_json_value(v_raw), **_decode_json_value(attrs_raw))
        return g
    return CsrGraph(import_json_native(str(path)))
