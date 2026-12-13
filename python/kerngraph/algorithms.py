"""NetworkX-compatible functional API for KernGraph (`kg.algo(G, ...)`)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ._kerngraph import compose_native, disjoint_union_native, intersection_native
from .exceptions import NetworkXError, NetworkXNoPath, NetworkXUnfeasible
from .graphs import CsrGraph, DiGraph, Graph, IndexedGraph, _LabelledGraph
from .interop import (
    adjacency_matrix,
    algebraic_connectivity,
    laplacian_matrix,
    normalized_laplacian_matrix,
)
from .types import GraphProtocol


def _is_labelled(G: Any) -> bool:
    return isinstance(G, _LabelledGraph)


def _resolve_weighted_graph(G: Any, weight: Optional[str]) -> Any:
    if weight is not None and isinstance(G, _LabelledGraph):
        return G._with_weight_attr(weight)
    return G


def _norm_score_dict(G: GraphProtocol, raw: Union[Dict[Any, Any], Sequence[Any]]) -> Dict[Any, Any]:
    if isinstance(raw, dict):
        return raw
    return {n: raw[n] for n in G._raw_nodes()}


def _call_as_numpy(fn: Any, *args: Any, as_numpy: bool = False, **kwargs: Any) -> Any:
    if as_numpy:
        return fn(*args, as_numpy=True, **kwargs)
    return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Traversal & Shortest Paths
# ---------------------------------------------------------------------------


def bfs_edges(G: Any, source: Any) -> List[Tuple[Any, Any]]:
    res = G.bfs(source)
    parents = res["parents"]
    if isinstance(parents, dict):
        return [(p, u) for u, p in parents.items() if p is not None]
    order = res["order"]
    return [(parents[u], u) for u in order if parents[u] is not None]


def dfs_edges(G: Any, source: Any) -> List[Tuple[Any, Any]]:
    res = G.dfs(source)
    if isinstance(res.get("parents"), dict):
        return [(p, u) for u, p in res["parents"].items() if p is not None]
    order = res["order"]
    if len(order) <= 1:
        return []
    # Fallback parent inference when native dfs dict lacks parents
    parents = res.get("parents")
    if isinstance(parents, list):
        return [(parents[u], u) for u in order if parents[u] is not None]
    return list(zip(order[:-1], order[1:]))


def has_path(G: Any, source: Any, target: Any) -> bool:
    return bool(G.has_path(source, target))


def shortest_path(
    G: Any, source: Any, target: Any, weight: Optional[str] = None
) -> List[Any]:
    G_w = _resolve_weighted_graph(G, weight)
    weighted = weight is not None
    path = G_w.shortest_path(source, target, weighted=weighted)
    if path is None:
        raise NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return path


def shortest_path_length(
    G: Any,
    source: Any,
    target: Optional[Any] = None,
    weight: Optional[str] = None,
    cutoff: Optional[int] = None,
) -> Union[int, float, Dict[Any, Union[int, float]]]:
    G_w = _resolve_weighted_graph(G, weight)
    if target is None and weight is None:
        return G_w.single_source_shortest_path_length(source, cutoff=cutoff)
    if weight is not None:
        res = G_w.dijkstra(source, target=target)
        if target is not None:
            if res is None:
                raise NetworkXNoPath(f"No path between {source!r} and {target!r}.")
            return float(res["distance"])
        if isinstance(res, dict) and "distances" in res:
            return {n: res["distances"][n] for n in G_w._raw_nodes() if res["distances"][n] != float("inf")}
        return {k: v for k, v in res.items() if v != float("inf")}
    path = shortest_path(G_w, source, target, weight=None)
    return len(path) - 1


def dijkstra_path(G: Any, source: Any, target: Any, weight: Optional[str] = "weight") -> List[Any]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.dijkstra(source, target=target)
    if res is None:
        raise NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return list(res["path"])


def astar_path(
    G: Any,
    source: Any,
    target: Any,
    heuristic: Optional[Any] = None,
    weight: Optional[str] = "weight",
) -> List[Any]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.astar_path(source, target, heuristic=heuristic)
    if res is None:
        raise NetworkXNoPath(f"Node {target!r} not reachable from {source!r}.")
    return list(res[1])


def astar_path_length(
    G: Any,
    source: Any,
    target: Any,
    heuristic: Optional[Any] = None,
    weight: Optional[str] = "weight",
) -> float:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.astar_path(source, target, heuristic=heuristic)
    if res is None:
        raise NetworkXNoPath(f"Node {target!r} not reachable from {source!r}.")
    return float(res[0])


def bellman_ford(G: Any, source: Any, weight: Optional[str] = "weight") -> Dict[Any, float]:
    """Computes single-source shortest path distances allowing negative edge weights."""
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.bellman_ford(source)
    if _is_labelled(G_w):
        return {k: float(v) for k, v in res.items() if v != float("inf")}
    dists = res["distances"]
    return {n: float(dists[n]) for n in G_w._raw_nodes() if dists[n] != float("inf")}


def negative_edge_cycle(G: Any, weight: Optional[str] = "weight") -> bool:
    G_w = _resolve_weighted_graph(G, weight)
    return bool(G_w.negative_edge_cycle())


def floyd_warshall(G: Any, weight: Optional[str] = "weight") -> Dict[Any, Dict[Any, float]]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.floyd_warshall()
    if isinstance(res, dict):
        return res
    nodes = G_w._raw_nodes()
    return {
        u: {v: float(res[u][v]) for v in nodes if res[u][v] != float("inf")}
        for u in nodes
    }


def all_shortest_paths(
    G: Any,
    source: Any,
    target: Any,
    weight: Optional[str] = None,
) -> List[List[Any]]:
    G_w = _resolve_weighted_graph(G, weight)
    paths = G_w.all_shortest_paths(source, target, weighted=weight is not None)
    if not paths:
        raise NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return paths


def all_pairs_shortest_path_length(
    G: Any,
    weight: Optional[str] = None,
    parallel: bool = False,
    workers: Optional[int] = None,
) -> Dict[Any, Dict[Any, float]]:
    """Computes all-pairs shortest path lengths as ``{source: {target: distance}}``."""
    G_w = _resolve_weighted_graph(G, weight)
    weighted = weight is not None
    res = G_w.all_pairs_shortest_path(weighted=weighted, parallel=parallel, workers=workers)
    if isinstance(res, dict):
        return res
    nodes = G_w._raw_nodes()
    out: Dict[Any, Dict[Any, float]] = {}
    for u in nodes:
        row = res[u]
        out[u] = {v: float(row[v]) for v in nodes if row[v] != float("inf")}
    return out


def k_shortest_paths(
    G: Any, source: Any, target: Any, k: int, weight: Optional[str] = None
) -> List[Tuple[List[Any], float]]:
    G_w = _resolve_weighted_graph(G, weight)
    return list(G_w.k_shortest_paths(source, target, k, weighted=weight is not None))


def all_simple_paths(
    G: Any, source: Any, target: Any, cutoff: Optional[int] = None
) -> List[List[Any]]:
    return list(G.all_simple_paths(source, target, cutoff=cutoff))


def eccentricity(
    G: Any, v: Optional[Any] = None, parallel: bool = False, workers: Optional[int] = None
) -> Union[int, Dict[Any, int]]:
    raw = G.eccentricities(parallel=parallel, workers=workers)
    ecc_map = _norm_score_dict(G, raw)
    if v is not None:
        return int(ecc_map[v])
    return ecc_map


def center(G: Any, parallel: bool = False, workers: Optional[int] = None) -> List[Any]:
    return list(G.center(parallel=parallel, workers=workers))


def periphery(G: Any, parallel: bool = False, workers: Optional[int] = None) -> List[Any]:
    return list(G.periphery(parallel=parallel, workers=workers))


def diameter(G: Any, parallel: bool = False, workers: Optional[int] = None) -> int:
    return int(G.diameter(parallel=parallel, workers=workers))


def radius(G: Any, parallel: bool = False, workers: Optional[int] = None) -> int:
    return int(G.radius(parallel=parallel, workers=workers))


def average_shortest_path_length(
    G: Any, weight: Optional[str] = None, parallel: bool = False, workers: Optional[int] = None
) -> float:
    G_w = _resolve_weighted_graph(G, weight)
    return float(
        G_w.average_shortest_path_length(
            weighted=weight is not None, parallel=parallel, workers=workers
        )
    )


# ---------------------------------------------------------------------------
# Centrality & Link Analysis
# ---------------------------------------------------------------------------


def pagerank(
    G: Any,
    alpha: float = 0.85,
    personalization: Optional[Any] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    weight: Optional[str] = "weight",
    parallel: bool = False,
    workers: Optional[int] = None,
    as_numpy: bool = False,
) -> Any:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.pagerank(
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        weighted=weight is not None,
        personalization=personalization,
        parallel=parallel,
        workers=workers,
        as_numpy=as_numpy,
    )
    if as_numpy:
        return res
    if isinstance(res, dict) and "scores" in res:
        scores = res["scores"]
        return {n: scores[n] for n in G_w._raw_nodes()}
    return res


def hits(
    G: Any, max_iter: int = 100, tol: float = 1e-8, normalized: bool = True
) -> Tuple[Dict[Any, float], Dict[Any, float]]:
    res = G.hits(max_iter=max_iter, tol=tol, normalized=normalized)
    if isinstance(res, tuple):
        return res
    hubs = {n: res["hubs"][n] for n in G._raw_nodes()}
    auth = {n: res["authorities"][n] for n in G._raw_nodes()}
    return hubs, auth


def eigenvector_centrality(
    G: Any, max_iter: int = 100, tol: float = 1e-6, weight: Optional[str] = None
) -> Dict[Any, float]:
    G_w = _resolve_weighted_graph(G, weight)
    return _norm_score_dict(
        G_w, G_w.eigenvector_centrality(max_iter=max_iter, tol=tol, weighted=weight is not None)
    )


def katz_centrality(
    G: Any,
    alpha: float = 0.1,
    beta: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-6,
    normalized: bool = True,
    weight: Optional[str] = None,
) -> Dict[Any, float]:
    G_w = _resolve_weighted_graph(G, weight)
    return _norm_score_dict(
        G_w,
        G_w.katz_centrality(
            alpha=alpha,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            weighted=weight is not None,
            normalized=normalized,
        ),
    )


def degree_centrality(G: Any, as_numpy: bool = False) -> Any:
    raw = _call_as_numpy(G.degree_centrality, as_numpy=as_numpy)
    return raw if as_numpy else _norm_score_dict(G, raw)


def closeness_centrality(
    G: Any, parallel: bool = False, workers: Optional[int] = None, as_numpy: bool = False
) -> Any:
    raw = _call_as_numpy(
        G.closeness_centrality, parallel=parallel, workers=workers, as_numpy=as_numpy
    )
    return raw if as_numpy else _norm_score_dict(G, raw)


def harmonic_centrality(
    G: Any, parallel: bool = False, workers: Optional[int] = None
) -> Dict[Any, float]:
    return _norm_score_dict(G, G.harmonic_centrality(parallel=parallel, workers=workers))


def betweenness_centrality(
    G: Any,
    normalized: bool = True,
    weight: Optional[str] = None,
    parallel: bool = False,
    workers: Optional[int] = None,
    as_numpy: bool = False,
) -> Any:
    G_w = _resolve_weighted_graph(G, weight)
    raw = _call_as_numpy(
        G_w.betweenness_centrality,
        normalized=normalized,
        weighted=weight is not None,
        parallel=parallel,
        workers=workers,
        as_numpy=as_numpy,
    )
    return raw if as_numpy else _norm_score_dict(G_w, raw)


def edge_betweenness_centrality(
    G: Any,
    normalized: bool = True,
    weight: Optional[str] = None,
    parallel: bool = False,
    workers: Optional[int] = None,
) -> Dict[Tuple[Any, Any], float]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.edge_betweenness_centrality(
        normalized=normalized,
        weighted=weight is not None,
        parallel=parallel,
        workers=workers,
    )
    if isinstance(res, dict):
        return res
    return {(u, v): s for (u, v, s) in res}


# ---------------------------------------------------------------------------
# Connectivity, Communities, Flows, Matching & DAGs
# ---------------------------------------------------------------------------


def connected_components(
    G: Any, parallel: bool = False, workers: Optional[int] = None
) -> List[List[Any]]:
    return list(G.connected_components(parallel=parallel, workers=workers))


def number_connected_components(G: Any) -> int:
    return len(G.connected_components())


def strongly_connected_components(G: Any) -> List[List[Any]]:
    return list(G.strongly_connected_components())


def weakly_connected_components(G: Any) -> List[List[Any]]:
    return list(G.weakly_connected_components())


def louvain_communities(
    G: Any, resolution: float = 1.0, max_iter: int = 20, weight: Optional[str] = "weight"
) -> List[Set[Any]]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.louvain_communities(resolution=resolution, max_iter=max_iter)
    return [set(c) for c in res["communities"]]


def modularity(
    G: Any,
    communities: Sequence[Iterable[Any]],
    weight: Optional[str] = "weight",
    resolution: float = 1.0,
) -> float:
    G_w = _resolve_weighted_graph(G, weight)
    return float(G_w.modularity(communities, resolution=resolution))


def label_propagation_communities(G: Any, max_iter: int = 15) -> List[Set[Any]]:
    return [set(c) for c in G.label_propagation_communities(max_iter=max_iter)]


def minimum_spanning_tree(
    G: Any, weight: Optional[str] = "weight", algorithm: str = "kruskal"
) -> Union[Graph, IndexedGraph]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.minimum_spanning_tree(algorithm=algorithm)
    if _is_labelled(G_w):
        out = Graph()
        for n in G_w.nodes():
            out.add_node(n)
        out.add_edges_from(res["edges"])
        return out
    out_idx = IndexedGraph(num_nodes=G_w.num_nodes, directed=False)
    out_idx.add_edges_from(res["edges"])
    return out_idx


def topological_sort(G: Any) -> List[Any]:
    try:
        return list(G.topological_sort())
    except ValueError as exc:
        raise NetworkXUnfeasible(str(exc)) from exc


def lexicographical_topological_sort(G: Any) -> List[Any]:
    try:
        return list(G.lexicographical_topological_sort())
    except ValueError as exc:
        raise NetworkXUnfeasible(str(exc)) from exc


def is_directed_acyclic_graph(G: Any) -> bool:
    if not G.directed:
        return False
    return not bool(G.has_cycle())


def ancestors(G: Any, source: Any) -> Set[Any]:
    return set(G.dag_ancestors(source))


def descendants(G: Any, source: Any) -> Set[Any]:
    return set(G.dag_descendants(source))


def transitive_reduction(G: Any) -> Any:
    res = G.dag_transitive_reduction()
    if isinstance(res, list):
        return CsrGraph.from_edges(G.num_nodes, res, directed=True)
    return res


def dag_longest_path(G: Any) -> List[Any]:
    return list(G.dag_longest_path()["path"])


def maximum_flow_value(G: Any, s: Any, t: Any) -> float:
    return float(G.max_flow(s, t))


def minimum_cut(G: Any, s: Any, t: Any) -> Tuple[float, Tuple[Set[Any], Set[Any]]]:
    val, (r, nr) = G.minimum_cut(s, t)
    return float(val), (set(r), set(nr))


def bipartite_maximum_matching(
    G: Any, top_nodes: Optional[Iterable[Any]] = None
) -> Dict[Any, Any]:
    res = G.bipartite_maximum_matching(top_nodes=top_nodes)
    if isinstance(res, dict):
        return res
    matching: Dict[Any, Any] = {}
    for u, v in res:
        matching[u] = v
        matching[v] = u
    return matching


# ---------------------------------------------------------------------------
# Link Prediction, Structure & Coloring
# ---------------------------------------------------------------------------


def common_neighbors(G: Any, u: Any, v: Any) -> List[Any]:
    return list(G.common_neighbors(u, v))


def jaccard_coefficient(
    G: Any, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
) -> List[Tuple[Any, Any, float]]:
    return list(G.jaccard_coefficient(ebunch=ebunch))


def adamic_adar_index(
    G: Any, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
) -> List[Tuple[Any, Any, float]]:
    return list(G.adamic_adar_index(ebunch=ebunch))


def resource_allocation_index(
    G: Any, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
) -> List[Tuple[Any, Any, float]]:
    return list(G.resource_allocation_index(ebunch=ebunch))


def preferential_attachment(
    G: Any, ebunch: Optional[Iterable[Tuple[Any, Any]]] = None
) -> List[Tuple[Any, Any, int]]:
    return list(G.preferential_attachment(ebunch=ebunch))


def greedy_color(G: Any, strategy: str = "largest_first") -> Dict[Any, int]:
    return dict(G.greedy_color(strategy=strategy))


def clustering(
    G: Any, parallel: bool = False, workers: Optional[int] = None
) -> Dict[Any, float]:
    return _norm_score_dict(G, G.clustering_coefficients(parallel=parallel, workers=workers))


def average_clustering(G: Any) -> float:
    return float(G.average_clustering())


def triangles(G: Any) -> Dict[Any, int]:
    return _norm_score_dict(G, G.triangles())


def transitivity(G: Any) -> float:
    return float(G.transitivity())


def density(G: Any) -> float:
    return float(G.density())


def core_number(G: Any) -> Dict[Any, int]:
    return _norm_score_dict(G, G.core_number())


def is_bipartite(G: Any) -> bool:
    return G.is_bipartite() is not None


def bridges(G: Any) -> List[Tuple[Any, Any]]:
    return list(G.bridges())


def articulation_points(G: Any) -> List[Any]:
    return list(G.articulation_points())


def condensation(G: Any) -> Any:
    res = G.condensation()
    if isinstance(res, tuple) and len(res) == 2:
        cond_csr, map_list = res
        cond_csr._condensation_mapping = dict(enumerate(map_list))  # type: ignore[attr-defined]
        return cond_csr
    return res


def is_tree(G: Any) -> bool:
    return bool(G.is_tree())


def is_forest(G: Any) -> bool:
    return bool(G.is_forest())


def is_eulerian(G: Any) -> bool:
    return bool(G.is_eulerian())


def has_eulerian_path(G: Any) -> bool:
    return bool(G.has_eulerian_path())


def eulerian_circuit(G: Any, source: Optional[Any] = None) -> List[Tuple[Any, Any]]:
    return list(G.eulerian_circuit(source=source))


def subgraph(G: Any, nodes: Sequence[Any]) -> CsrGraph:
    return G.subgraph(nodes)


def ego_graph(G: Any, center: Any, radius: int = 1) -> CsrGraph:
    return G.ego_graph(center, radius=radius)


# ---------------------------------------------------------------------------
# Graph Operators
# ---------------------------------------------------------------------------


def compose(G: Any, H: Any) -> Any:
    if G.directed != H.directed:
        raise ValueError("compose requires graphs with matching directedness")
    if not _is_labelled(G) and not _is_labelled(H):
        return CsrGraph(compose_native(G._native, H._native))
    out = DiGraph() if G.directed else Graph()
    for grp in (G, H):
        for n, attrs in grp.nodes(data=True):
            out.add_node(n, **attrs)
        for u, v, data in grp.edges(data=True):
            out.add_edge(u, v, **data)
    return out


def union(G: Any, H: Any, rename: Tuple[str, str] = ("", "")) -> Any:
    if G.directed != H.directed:
        raise ValueError("union requires graphs with matching directedness")
    p1, p2 = rename
    out = DiGraph() if G.directed else Graph()
    if p1 or p2:
        g_nodes = {n: f"{p1}{n}" for n in G._raw_nodes()}
        h_nodes = {n: f"{p2}{n}" for n in H._raw_nodes()}
        overlap = set(g_nodes.values()) & set(h_nodes.values())
        if overlap:
            raise ValueError(f"union node overlap after rename: {overlap}")
        for n, attrs in G.nodes(data=True):
            out.add_node(g_nodes[n], **attrs)
        for u, v, data in G.edges(data=True):
            out.add_edge(g_nodes[u], g_nodes[v], **data)
        for n, attrs in H.nodes(data=True):
            out.add_node(h_nodes[n], **attrs)
        for u, v, data in H.edges(data=True):
            out.add_edge(h_nodes[u], h_nodes[v], **data)
        return out
    return compose(G, H)


def intersection(G: Any, H: Any) -> Any:
    if G.directed != H.directed:
        raise ValueError("intersection requires graphs with matching directedness")
    if not _is_labelled(G) and not _is_labelled(H):
        return CsrGraph(intersection_native(G._native, H._native))
    out = DiGraph() if G.directed else Graph()
    shared_nodes = [n for n in G._raw_nodes() if H.has_node(n)]
    for n in shared_nodes:
        out.add_node(n, **G.node_attrs(n))
    for u, v, data in G.edges(data=True):
        if H.has_edge(u, v):
            out.add_edge(u, v, **data)
    return out


def disjoint_union(G: Any, H: Any) -> Any:
    if G.directed != H.directed:
        raise ValueError("disjoint_union requires graphs with matching directedness")
    if not _is_labelled(G) and not _is_labelled(H):
        return CsrGraph(disjoint_union_native(G._native, H._native))
    out = DiGraph() if G.directed else Graph()
    idx = 0
    for grp in (G, H):
        remap: Dict[Any, int] = {}
        for n, attrs in grp.nodes(data=True):
            remap[n] = idx
            out.add_node(idx, **attrs)
            idx += 1
        for u, v, data in grp.edges(data=True):
            out.add_edge(remap[u], remap[v], **data)
    return out


def complement(G: Any) -> Any:
    return G.complement()


def reverse(G: Any, copy: bool = True) -> Any:
    return G.reverse(copy=copy)


def relabel_nodes(G: _LabelledGraph, mapping: Dict[Any, Any], copy: bool = True) -> _LabelledGraph:
    return G.relabel_nodes(mapping, copy=copy)


# ---------------------------------------------------------------------------
# Phase 2: Cliques, Cycles, Flows, Connectivity, Matching, Trees & Structure
# ---------------------------------------------------------------------------


def find_cliques(G: Any) -> List[List[Any]]:
    return list(G.find_cliques())


def graph_clique_number(G: Any) -> int:
    return int(G.graph_clique_number())


def maximal_independent_set(
    G: Any, nodes: Optional[Sequence[Any]] = None, seed: int = 42
) -> List[Any]:
    return list(G.maximal_independent_set(nodes=nodes, seed=seed))


def cycle_basis(G: Any, root: Optional[Any] = None) -> List[List[Any]]:
    return list(G.cycle_basis(root=root))


def simple_cycles(G: Any) -> List[List[Any]]:
    return list(G.simple_cycles())


def find_cycle(G: Any, source: Optional[Any] = None) -> List[Tuple[Any, Any]]:
    res = G.find_cycle(source=source)
    if res is None:
        raise NetworkXNoPath("No cycle found.")
    return list(res)


def maximum_flow(
    G: Any, s: Any, t: Any, capacity: str = "weight"
) -> Tuple[float, Dict[Any, Dict[Any, float]]]:
    G_w = _resolve_weighted_graph(G, capacity)
    return G_w.maximum_flow(s, t)


def stoer_wagner(
    G: Any, weight: str = "weight"
) -> Tuple[float, Tuple[List[Any], List[Any]]]:
    G_w = _resolve_weighted_graph(G, weight)
    return G_w.stoer_wagner()


def node_connectivity(G: Any, s: Optional[Any] = None, t: Optional[Any] = None) -> int:
    return int(G.node_connectivity(source=s, target=t))


def edge_connectivity(G: Any, s: Optional[Any] = None, t: Optional[Any] = None) -> int:
    return int(G.edge_connectivity(source=s, target=t))


def biconnected_components(G: Any) -> List[Set[Any]]:
    return list(G.biconnected_components())


def maximal_matching(G: Any) -> Set[Tuple[Any, Any]]:
    return set(G.maximal_matching())


def degree_assortativity_coefficient(G: Any) -> float:
    return float(G.degree_assortativity_coefficient())


def reciprocity(G: Any) -> float:
    return float(G.reciprocity())


def degree_histogram(G: Any) -> List[int]:
    return list(G.degree_histogram())


def bipartite_sets(G: Any) -> Tuple[Set[Any], Set[Any]]:
    col = G.is_bipartite()
    if col is None:
        raise NetworkXError("Graph is not bipartite.")
    if isinstance(col, dict):
        s0 = {n for n, side in col.items() if side == 0}
        s1 = {n for n, side in col.items() if side == 1}
        return s0, s1
    nodes = G._raw_nodes()
    s0 = {n for n in nodes if col[n] == 0}
    s1 = {n for n in nodes if col[n] == 1}
    return s0, s1


def bipartite_projected_graph(
    G: Any, nodes: Sequence[Any], multigraph: bool = False
) -> Any:
    _ = multigraph
    return G.bipartite_projected_graph(nodes, weighted=False)


def bipartite_weighted_projected_graph(G: Any, nodes: Sequence[Any]) -> Any:
    return G.bipartite_projected_graph(nodes, weighted=True)


def maximum_spanning_tree(
    G: Any, weight: Optional[str] = "weight"
) -> Union[Graph, IndexedGraph]:
    G_w = _resolve_weighted_graph(G, weight)
    res = G_w.maximum_spanning_tree()
    if _is_labelled(G_w):
        out = Graph()
        for n in G_w.nodes():
            out.add_node(n)
        out.add_edges_from(res["edges"])
        return out
    out_idx = IndexedGraph(num_nodes=G_w.num_nodes, directed=False)
    out_idx.add_edges_from(res["edges"])
    return out_idx


def bfs_tree(G: Any, source: Any) -> DiGraph:
    t = DiGraph()
    t.add_node(source)
    t.add_edges_from(bfs_edges(G, source))
    return t


def dfs_tree(G: Any, source: Any) -> DiGraph:
    t = DiGraph()
    t.add_node(source)
    t.add_edges_from(dfs_edges(G, source))
    return t


def _induced_labelled_subgraph(G: Any, keep_nodes: Sequence[Any]) -> Any:
    keep_set = set(keep_nodes)
    out = DiGraph() if G.directed else Graph()
    for n in keep_nodes:
        attrs = G.node_attrs(n) if hasattr(G, "node_attrs") else {}
        out.add_node(n, **attrs)
    edges_payload = []
    for u, v, w in G._raw_edges(weights=True):
        if u in keep_set and v in keep_set:
            if hasattr(G, "_build_edge_attr_dict"):
                d = G._build_edge_attr_dict(u, v, w)
                edges_payload.append((u, v, d) if d else (u, v))
            else:
                edges_payload.append((u, v, w) if w != 1.0 else (u, v))
    if edges_payload:
        out.add_edges_from(edges_payload)
    return out


def k_core(G: Any, k: Optional[int] = None) -> Any:
    cores = core_number(G)
    if not cores:
        return DiGraph() if G.directed else Graph()
    target_k = max(cores.values()) if k is None else int(k)
    keep = [n for n, c in cores.items() if c >= target_k]
    return _induced_labelled_subgraph(G, keep)


def k_shell(G: Any, k: Optional[int] = None) -> Any:
    cores = core_number(G)
    if not cores:
        return DiGraph() if G.directed else Graph()
    target_k = max(cores.values()) if k is None else int(k)
    keep = [n for n, c in cores.items() if c == target_k]
    return _induced_labelled_subgraph(G, keep)
