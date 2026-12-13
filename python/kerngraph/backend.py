"""NetworkX backend dispatch interface (`nx.<algo>(G, backend="kerngraph")`)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional, Tuple


def _to_kg(G: Any) -> Any:
    from .compat import from_networkx
    from .types import GraphProtocol

    if isinstance(G, GraphProtocol):
        return G
    return from_networkx(G)


def _to_nx(G: Any) -> Any:
    from .compat import to_networkx

    return to_networkx(G)


class BackendInterface:
    """NetworkX backend implementation delegating graph analytics to KernGraph's Rust engine."""

    @staticmethod
    def convert_from_nx(
        G: Any,
        edge_attrs: Optional[Dict[str, Any]] = None,
        node_attrs: Optional[Dict[str, Any]] = None,
        preserve_edge_attrs: Optional[bool] = None,
        preserve_node_attrs: Optional[bool] = None,
        preserve_graph_attrs: Optional[bool] = None,
        name: Optional[str] = None,
        graph_name: Optional[str] = None,
    ) -> Any:
        _ = (
            edge_attrs,
            node_attrs,
            preserve_edge_attrs,
            preserve_node_attrs,
            preserve_graph_attrs,
            name,
            graph_name,
        )
        return _to_kg(G)

    @staticmethod
    def convert_to_nx(result: Any, *, name: Optional[str] = None) -> Any:
        _ = name
        from .types import GraphProtocol

        if isinstance(result, GraphProtocol):
            return _to_nx(result)
        return result

    @staticmethod
    def can_run(name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
        _ = (args, kwargs)
        return hasattr(BackendInterface, name)

    @staticmethod
    def should_run(name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
        _ = (args, kwargs)
        return hasattr(BackendInterface, name)

    # Centrality
    @staticmethod
    def pagerank(
        G: Any,
        alpha: float = 0.85,
        personalization: Any = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        nstart: Any = None,
        weight: Optional[str] = "weight",
        dangling: Any = None,
    ) -> Dict[Any, float]:
        _ = (nstart, dangling)
        from .algorithms import pagerank as _pr

        return _pr(_to_kg(G), alpha=alpha, personalization=personalization, max_iter=max_iter, tol=tol, weight=weight)

    @staticmethod
    def hits(
        G: Any,
        max_iter: int = 100,
        tol: float = 1e-8,
        nstart: Any = None,
        normalized: bool = True,
    ) -> Tuple[Dict[Any, float], Dict[Any, float]]:
        _ = nstart
        from .algorithms import hits as _hits

        return _hits(_to_kg(G), max_iter=max_iter, tol=tol, normalized=normalized)

    @staticmethod
    def eigenvector_centrality(
        G: Any,
        max_iter: int = 100,
        tol: float = 1e-6,
        nstart: Any = None,
        weight: Optional[str] = None,
    ) -> Dict[Any, float]:
        _ = nstart
        from .algorithms import eigenvector_centrality as _ev

        return _ev(_to_kg(G), max_iter=max_iter, tol=tol, weight=weight)

    @staticmethod
    def katz_centrality(
        G: Any,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        nstart: Any = None,
        normalized: bool = True,
        weight: Optional[str] = None,
    ) -> Dict[Any, float]:
        _ = nstart
        from .algorithms import katz_centrality as _kz

        return _kz(_to_kg(G), alpha=alpha, beta=beta, max_iter=max_iter, tol=tol, normalized=normalized, weight=weight)

    @staticmethod
    def degree_centrality(G: Any) -> Dict[Any, float]:
        from .algorithms import degree_centrality as _dc

        return _dc(_to_kg(G))

    @staticmethod
    def closeness_centrality(G: Any, u: Any = None, distance: Any = None, wf_improved: bool = True) -> Any:
        _ = (distance, wf_improved)
        from .algorithms import closeness_centrality as _cc

        res = _cc(_to_kg(G))
        return res[u] if u is not None else res

    @staticmethod
    def harmonic_centrality(G: Any, nbunch: Any = None, distance: Any = None, sources: Any = None) -> Dict[Any, float]:
        _ = (distance, sources)
        from .algorithms import harmonic_centrality as _hc

        res = _hc(_to_kg(G))
        if nbunch is not None:
            return {n: res[n] for n in nbunch}
        return res

    @staticmethod
    def betweenness_centrality(
        G: Any,
        k: Any = None,
        normalized: bool = True,
        weight: Optional[str] = None,
        endpoints: bool = False,
        seed: Any = None,
    ) -> Dict[Any, float]:
        _ = (k, endpoints, seed)
        from .algorithms import betweenness_centrality as _bc

        return _bc(_to_kg(G), normalized=normalized, weight=weight)

    @staticmethod
    def edge_betweenness_centrality(
        G: Any,
        k: Any = None,
        normalized: bool = True,
        weight: Optional[str] = None,
        seed: Any = None,
    ) -> Dict[Tuple[Any, Any], float]:
        _ = (k, seed)
        from .algorithms import edge_betweenness_centrality as _ebc

        return _ebc(_to_kg(G), normalized=normalized, weight=weight)

    # Shortest paths
    @staticmethod
    def shortest_path(G: Any, source: Any = None, target: Any = None, weight: Optional[str] = None, method: str = "dijkstra") -> Any:
        _ = method
        from .algorithms import shortest_path as _sp

        return _sp(_to_kg(G), source, target, weight=weight)

    @staticmethod
    def shortest_path_length(G: Any, source: Any = None, target: Any = None, weight: Optional[str] = None, method: str = "dijkstra") -> Any:
        _ = method
        from .algorithms import shortest_path_length as _spl

        return _spl(_to_kg(G), source, target=target, weight=weight)

    @staticmethod
    def dijkstra_path(G: Any, source: Any, target: Any, weight: str = "weight") -> Any:
        from .algorithms import dijkstra_path as _dp

        return _dp(_to_kg(G), source, target, weight=weight)

    @staticmethod
    def astar_path(G: Any, source: Any, target: Any, heuristic: Optional[Callable[[Any, Any], float]] = None, weight: str = "weight") -> Any:
        from .algorithms import astar_path as _ap

        return _ap(_to_kg(G), source, target, heuristic=heuristic, weight=weight)

    @staticmethod
    def astar_path_length(G: Any, source: Any, target: Any, heuristic: Optional[Callable[[Any, Any], float]] = None, weight: str = "weight") -> float:
        from .algorithms import astar_path_length as _apl

        return _apl(_to_kg(G), source, target, heuristic=heuristic, weight=weight)

    @staticmethod
    def bellman_ford_path_length(G: Any, source: Any, target: Any, weight: str = "weight") -> float:
        from .algorithms import bellman_ford as _bf

        dists = _bf(_to_kg(G), source, weight=weight)
        return float(dists[target])

    @staticmethod
    def all_shortest_paths(G: Any, source: Any, target: Any, weight: Optional[str] = None, method: str = "dijkstra") -> Any:
        _ = method
        from .algorithms import all_shortest_paths as _asp

        return _asp(_to_kg(G), source, target, weight=weight)

    @staticmethod
    def floyd_warshall(G: Any, weight: str = "weight") -> Dict[Any, Dict[Any, float]]:
        from .algorithms import floyd_warshall as _fw

        return _fw(_to_kg(G), weight=weight)

    @staticmethod
    def negative_edge_cycle(G: Any, weight: str = "weight", heuristic: bool = True) -> bool:
        _ = heuristic
        from .algorithms import negative_edge_cycle as _nec

        return _nec(_to_kg(G), weight=weight)

    @staticmethod
    def has_path(G: Any, source: Any, target: Any) -> bool:
        from .algorithms import has_path as _hp

        return _hp(_to_kg(G), source, target)

    # Components, communities, flows, structure
    @staticmethod
    def connected_components(G: Any) -> Any:
        from .algorithms import connected_components as _cc

        return [set(c) for c in _cc(_to_kg(G))]

    @staticmethod
    def number_connected_components(G: Any) -> int:
        from .algorithms import number_connected_components as _ncc

        return _ncc(_to_kg(G))

    @staticmethod
    def strongly_connected_components(G: Any) -> Any:
        from .algorithms import strongly_connected_components as _scc

        return [set(c) for c in _scc(_to_kg(G))]

    @staticmethod
    def weakly_connected_components(G: Any) -> Any:
        from .algorithms import weakly_connected_components as _wcc

        return [set(c) for c in _wcc(_to_kg(G))]

    @staticmethod
    def bridges(G: Any, root: Any = None) -> Any:
        _ = root
        from .algorithms import bridges as _br

        return _br(_to_kg(G))

    @staticmethod
    def articulation_points(G: Any) -> Any:
        from .algorithms import articulation_points as _ap

        return _ap(_to_kg(G))

    @staticmethod
    def biconnected_components(G: Any) -> Any:
        from .algorithms import biconnected_components as _bcc

        return _bcc(_to_kg(G))

    @staticmethod
    def louvain_communities(G: Any, weight: str = "weight", resolution: float = 1.0, threshold: float = 1e-7, max_level: Any = None, seed: Any = None) -> Any:
        _ = (threshold, max_level, seed)
        from .algorithms import louvain_communities as _lc

        return _lc(_to_kg(G), resolution=resolution, weight=weight)

    @staticmethod
    def label_propagation_communities(G: Any) -> Any:
        from .algorithms import label_propagation_communities as _lpa

        return _lpa(_to_kg(G))

    @staticmethod
    def minimum_spanning_tree(G: Any, weight: str = "weight", algorithm: str = "kruskal", ignore_nan: bool = False) -> Any:
        _ = ignore_nan
        from .algorithms import minimum_spanning_tree as _mst

        return _to_nx(_mst(_to_kg(G), weight=weight, algorithm=algorithm))

    @staticmethod
    def maximum_spanning_tree(G: Any, weight: str = "weight", algorithm: str = "kruskal", ignore_nan: bool = False) -> Any:
        _ = (algorithm, ignore_nan)
        from .algorithms import maximum_spanning_tree as _maxst

        return _to_nx(_maxst(_to_kg(G), weight=weight))

    @staticmethod
    def topological_sort(G: Any) -> Any:
        from .algorithms import topological_sort as _ts

        return _ts(_to_kg(G))

    @staticmethod
    def lexicographical_topological_sort(G: Any, key: Any = None) -> Any:
        _ = key
        from .algorithms import lexicographical_topological_sort as _lts

        return _lts(_to_kg(G))

    @staticmethod
    def is_directed_acyclic_graph(G: Any) -> bool:
        from .algorithms import is_directed_acyclic_graph as _dag

        return _dag(_to_kg(G))

    @staticmethod
    def ancestors(G: Any, source: Any) -> Any:
        from .algorithms import ancestors as _anc

        return _anc(_to_kg(G), source)

    @staticmethod
    def descendants(G: Any, source: Any) -> Any:
        from .algorithms import descendants as _desc

        return _desc(_to_kg(G), source)

    @staticmethod
    def dag_longest_path(G: Any, weight: str = "weight", default_weight: int = 1, topo_order: Any = None) -> Any:
        _ = (weight, default_weight, topo_order)
        from .algorithms import dag_longest_path as _dlp

        return _dlp(_to_kg(G))

    @staticmethod
    def maximum_flow(G: Any, _s: Any, _t: Any, capacity: str = "weight", flow_func: Any = None, **kwargs: Any) -> Any:
        _ = (flow_func, kwargs)
        from .algorithms import maximum_flow as _mf

        return _mf(_to_kg(G), _s, _t, capacity=capacity)

    @staticmethod
    def maximum_flow_value(G: Any, _s: Any, _t: Any, capacity: str = "weight", flow_func: Any = None, **kwargs: Any) -> float:
        _ = (capacity, flow_func, kwargs)
        from .algorithms import maximum_flow_value as _mfv

        return _mfv(_to_kg(G), _s, _t)

    @staticmethod
    def minimum_cut(G: Any, _s: Any, _t: Any, capacity: str = "weight", flow_func: Any = None, **kwargs: Any) -> Any:
        _ = (capacity, flow_func, kwargs)
        from .algorithms import minimum_cut as _mc

        return _mc(_to_kg(G), _s, _t)

    @staticmethod
    def stoer_wagner(G: Any, weight: str = "weight", heap: Any = None) -> Any:
        _ = heap
        from .algorithms import stoer_wagner as _sw

        return _sw(_to_kg(G), weight=weight)

    @staticmethod
    def node_connectivity(G: Any, s: Any = None, t: Any = None, flow_func: Any = None) -> int:
        _ = flow_func
        from .algorithms import node_connectivity as _nc

        return _nc(_to_kg(G), s=s, t=t)

    @staticmethod
    def edge_connectivity(G: Any, s: Any = None, t: Any = None, flow_func: Any = None, cutoff: Any = None) -> int:
        _ = (flow_func, cutoff)
        from .algorithms import edge_connectivity as _ec

        return _ec(_to_kg(G), s=s, t=t)

    @staticmethod
    def find_cliques(G: Any, nodes: Any = None) -> Any:
        _ = nodes
        from .algorithms import find_cliques as _fc

        return _fc(_to_kg(G))

    @staticmethod
    def cycle_basis(G: Any, root: Any = None) -> Any:
        from .algorithms import cycle_basis as _cb

        return _cb(_to_kg(G), root=root)

    @staticmethod
    def simple_cycles(G: Any, length_bound: Any = None) -> Any:
        _ = length_bound
        from .algorithms import simple_cycles as _sc

        return _sc(_to_kg(G))

    @staticmethod
    def clustering(G: Any, nodes: Any = None, weight: Any = None) -> Any:
        _ = weight
        from .algorithms import clustering as _cl

        res = _cl(_to_kg(G))
        if nodes is not None:
            if isinstance(nodes, Iterable) and not isinstance(nodes, (str, bytes)):
                return {n: res[n] for n in nodes}
            return res[nodes]
        return res

    @staticmethod
    def average_clustering(G: Any, nodes: Any = None, weight: Any = None, count_zeros: bool = True) -> float:
        _ = (nodes, weight, count_zeros)
        from .algorithms import average_clustering as _ac

        return _ac(_to_kg(G))

    @staticmethod
    def triangles(G: Any, nodes: Any = None) -> Any:
        from .algorithms import triangles as _tr

        res = _tr(_to_kg(G))
        if nodes is not None:
            if isinstance(nodes, Iterable) and not isinstance(nodes, (str, bytes)):
                return {n: res[n] for n in nodes}
            return res[nodes]
        return res

    @staticmethod
    def transitivity(G: Any) -> float:
        from .algorithms import transitivity as _tr

        return _tr(_to_kg(G))

    @staticmethod
    def core_number(G: Any) -> Dict[Any, int]:
        from .algorithms import core_number as _cn

        return _cn(_to_kg(G))

    @staticmethod
    def is_bipartite(G: Any) -> bool:
        from .algorithms import is_bipartite as _ib

        return _ib(_to_kg(G))

    @staticmethod
    def is_tree(G: Any) -> bool:
        from .algorithms import is_tree as _it

        return _it(_to_kg(G))

    @staticmethod
    def is_forest(G: Any) -> bool:
        from .algorithms import is_forest as _if

        return _if(_to_kg(G))

    @staticmethod
    def is_eulerian(G: Any) -> bool:
        from .algorithms import is_eulerian as _ie

        return _ie(_to_kg(G))

    @staticmethod
    def has_eulerian_path(G: Any) -> bool:
        from .algorithms import has_eulerian_path as _hep

        return _hep(_to_kg(G))

    @staticmethod
    def greedy_color(G: Any, strategy: str = "largest_first", interchange: bool = False) -> Dict[Any, int]:
        _ = interchange
        from .algorithms import greedy_color as _gc

        return _gc(_to_kg(G), strategy=strategy)

    @staticmethod
    def diameter(G: Any, e: Any = None, usebounds: bool = False, weight: Any = None) -> int:
        _ = (e, usebounds, weight)
        from .algorithms import diameter as _d

        return _d(_to_kg(G))

    @staticmethod
    def radius(G: Any, e: Any = None, usebounds: bool = False, weight: Any = None) -> int:
        _ = (e, usebounds, weight)
        from .algorithms import radius as _r

        return _r(_to_kg(G))

    @staticmethod
    def eccentricity(G: Any, v: Any = None, sp: Any = None, weight: Any = None) -> Any:
        _ = (sp, weight)
        from .algorithms import eccentricity as _ecc

        return _ecc(_to_kg(G), v=v)

    @staticmethod
    def center(G: Any, e: Any = None, usebounds: bool = False, weight: Any = None) -> Any:
        _ = (e, usebounds, weight)
        from .algorithms import center as _ctr

        return _ctr(_to_kg(G))

    @staticmethod
    def periphery(G: Any, e: Any = None, usebounds: bool = False, weight: Any = None) -> Any:
        _ = (e, usebounds, weight)
        from .algorithms import periphery as _per

        return _per(_to_kg(G))

    @staticmethod
    def average_shortest_path_length(G: Any, weight: Optional[str] = None, method: Any = None) -> float:
        _ = method
        from .algorithms import average_shortest_path_length as _aspl

        return _aspl(_to_kg(G), weight=weight)

    @staticmethod
    def degree_assortativity_coefficient(G: Any, x: str = "out", y: str = "in", weight: Any = None, nodes: Any = None) -> float:
        _ = (x, y, weight, nodes)
        from .algorithms import degree_assortativity_coefficient as _dac

        return _dac(_to_kg(G))

    @staticmethod
    def reciprocity(G: Any, nodes: Any = None) -> Any:
        _ = nodes
        from .algorithms import reciprocity as _rec

        return _rec(_to_kg(G))

    @staticmethod
    def degree_histogram(G: Any) -> Any:
        from .algorithms import degree_histogram as _dh

        return _dh(_to_kg(G))

    @staticmethod
    def jaccard_coefficient(G: Any, ebunch: Any = None) -> Any:
        from .algorithms import jaccard_coefficient as _jc

        return _jc(_to_kg(G), ebunch=ebunch)

    @staticmethod
    def adamic_adar_index(G: Any, ebunch: Any = None) -> Any:
        from .algorithms import adamic_adar_index as _aa

        return _aa(_to_kg(G), ebunch=ebunch)

    @staticmethod
    def resource_allocation_index(G: Any, ebunch: Any = None) -> Any:
        from .algorithms import resource_allocation_index as _ra

        return _ra(_to_kg(G), ebunch=ebunch)

    @staticmethod
    def preferential_attachment(G: Any, ebunch: Any = None) -> Any:
        from .algorithms import preferential_attachment as _pa

        return _pa(_to_kg(G), ebunch=ebunch)
