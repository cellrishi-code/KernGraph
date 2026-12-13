"""Fast Rust-backed synthetic and classic graph generators."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Type, Union

from ._kerngraph import (
    gen_balanced_tree,
    gen_barabasi_albert_graph,
    gen_barbell_graph,
    gen_complete_graph,
    gen_configuration_model,
    gen_cycle_graph,
    gen_erdos_renyi_graph,
    gen_expected_degree_graph,
    gen_gnm_random_graph,
    gen_grid_2d_graph,
    gen_hypercube_graph,
    gen_karate_club_graph,
    gen_ladder_graph,
    gen_lollipop_graph,
    gen_path_graph,
    gen_petersen_graph,
    gen_powerlaw_cluster_graph,
    gen_random_regular_graph,
    gen_star_graph,
    gen_stochastic_block_model,
    gen_watts_strogatz_graph,
    gen_wheel_graph,
)
from .graphs import CsrGraph, DiGraph, Graph, IndexedGraph, MultiGraph


def _wrap_generated(
    native_mutable: Any,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    if create_using is not None:
        if issubclass(create_using, CsrGraph):
            return IndexedGraph._from_native(native_mutable).to_csr()
        if issubclass(create_using, IndexedGraph):
            return IndexedGraph._from_native(native_mutable)
        if issubclass(create_using, DiGraph) and not native_mutable.directed:
            return _native_to_labelled(native_mutable, force_directed=True)
        if create_using in (Graph, DiGraph):
            return _native_to_labelled(native_mutable)
    if not as_labelled:
        return IndexedGraph._from_native(native_mutable)
    return _native_to_labelled(native_mutable)


def _native_to_labelled(native_mutable: Any, force_directed: Optional[bool] = None) -> Union[Graph, DiGraph]:
    directed = native_mutable.directed if force_directed is None else force_directed
    if force_directed is True and not native_mutable.directed:
        g = DiGraph()
        edges = native_mutable.edges(weights=False)
        for i in native_mutable.nodes():
            g.add_node(int(i))
        for u, v in edges:
            g.add_edge(int(u), int(v))
            g.add_edge(int(v), int(u))
        return g
    cls = DiGraph if directed else Graph
    g = cls()
    n = int(native_mutable.num_nodes)
    labels = list(range(n))
    g._native = native_mutable
    g._id_to_label = labels
    g._label_to_id = {i: i for i in labels}
    g._free_ids = []
    return g


def complete_graph(
    n: int, directed: bool = False, as_labelled: bool = True, create_using: Optional[Type[Any]] = None
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates complete graph ``K_n`` in Rust."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(gen_complete_graph(n, directed=directed), as_labelled, create_using)


def cycle_graph(
    n: int, directed: bool = False, as_labelled: bool = True, create_using: Optional[Type[Any]] = None
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates cycle graph ``C_n`` in Rust."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(gen_cycle_graph(n, directed=directed), as_labelled, create_using)


def path_graph(
    n: int, directed: bool = False, as_labelled: bool = True, create_using: Optional[Type[Any]] = None
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates path graph ``P_n`` in Rust."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(gen_path_graph(n, directed=directed), as_labelled, create_using)


def star_graph(
    n: int, as_labelled: bool = True, create_using: Optional[Type[Any]] = None
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates star graph with ``n + 1`` nodes (center ``0``)."""
    return _wrap_generated(gen_star_graph(n), as_labelled, create_using)


def grid_2d_graph(
    m: int,
    n: int,
    periodic: bool = False,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates an ``m x n`` 2D grid graph with row-major node IDs ``r * n + c``."""
    return _wrap_generated(gen_grid_2d_graph(m, n, periodic=periodic), as_labelled, create_using)


def erdos_renyi_graph(
    n: int,
    p: float,
    seed: int = 42,
    directed: bool = False,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates an Erdos-Renyi ``G(n, p)`` random graph in O(n + m) expected Rust time."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(
        gen_erdos_renyi_graph(n, p, seed=seed, directed=directed), as_labelled, create_using
    )


fast_gnp_random_graph = erdos_renyi_graph
gnp_random_graph = erdos_renyi_graph


def gnm_random_graph(
    n: int,
    m: int,
    seed: int = 42,
    directed: bool = False,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Generates a ``G(n, m)`` random graph with ``m`` distinct edges in Rust."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(
        gen_gnm_random_graph(n, m, seed=seed, directed=directed), as_labelled, create_using
    )


def barabasi_albert_graph(
    n: int,
    m: int,
    seed: int = 42,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a Barabasi-Albert preferential attachment graph in Rust."""
    return _wrap_generated(
        gen_barabasi_albert_graph(n, m, seed=seed), as_labelled, create_using
    )


def watts_strogatz_graph(
    n: int,
    k: int,
    p: float,
    seed: int = 42,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a Watts-Strogatz small-world graph in Rust."""
    return _wrap_generated(
        gen_watts_strogatz_graph(n, k, p, seed=seed), as_labelled, create_using
    )


def stochastic_block_model(
    sizes: Sequence[int],
    p: Sequence[Sequence[float]],
    seed: int = 42,
    directed: bool = False,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a stochastic block model graph in Rust."""
    if create_using is DiGraph:
        directed = True
    return _wrap_generated(
        gen_stochastic_block_model(
            [int(s) for s in sizes],
            [[float(v) for v in row] for row in p],
            seed=seed,
            directed=directed,
        ),
        as_labelled,
        create_using,
    )


def karate_club_graph(
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Returns Zachary's Karate Club graph (34 nodes, 78 edges)."""
    return _wrap_generated(gen_karate_club_graph(), as_labelled, create_using)


def hypercube_graph(
    n: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates an ``n``-dimensional hypercube graph (``2**n`` nodes)."""
    return _wrap_generated(gen_hypercube_graph(int(n)), as_labelled, create_using)


def ladder_graph(
    n: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a ladder graph of length ``n`` (``2*n`` nodes)."""
    return _wrap_generated(gen_ladder_graph(int(n)), as_labelled, create_using)


def wheel_graph(
    n: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a wheel graph with ``n`` nodes."""
    return _wrap_generated(gen_wheel_graph(int(n)), as_labelled, create_using)


def barbell_graph(
    m1: int,
    m2: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a barbell graph (two ``K_{m1}`` bells connected by a path of ``m2`` nodes)."""
    return _wrap_generated(gen_barbell_graph(int(m1), int(m2)), as_labelled, create_using)


def lollipop_graph(
    m: int,
    n: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a lollipop graph (``K_m`` attached to a path of ``n`` nodes)."""
    return _wrap_generated(gen_lollipop_graph(int(m), int(n)), as_labelled, create_using)


def balanced_tree(
    r: int,
    h: int,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a perfectly balanced ``r``-ary tree of height ``h``."""
    return _wrap_generated(gen_balanced_tree(int(r), int(h)), as_labelled, create_using)


def petersen_graph(
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates the Petersen graph (10 nodes, 15 edges)."""
    return _wrap_generated(gen_petersen_graph(), as_labelled, create_using)


def configuration_model(
    deg_sequence: Sequence[int],
    seed: int = 42,
    create_using: Optional[Type[Any]] = None,
) -> Any:
    """Generates a random multigraph matching ``deg_sequence``."""
    native = gen_configuration_model([int(d) for d in deg_sequence], seed=seed)
    cls = create_using if create_using is not None else MultiGraph
    g = cls()
    n = int(native.num_nodes)
    labels = list(range(n))
    if isinstance(g, MultiGraph):
        g._native = native
        g._id_to_label = labels
        g._label_to_id = {i: i for i in labels}
        g._free_ids = []
        return g
    for i in labels:
        g.add_node(i)
    for u, v, k, w in native.edges_with_keys():
        if g.is_multigraph() if hasattr(g, "is_multigraph") else False:
            g.add_edge(int(u), int(v), key=int(k), weight=w)
        else:
            g.add_edge(int(u), int(v), weight=w)
    return g


def expected_degree_graph(
    w: Sequence[float],
    seed: int = 42,
    selfloops: bool = False,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a Chung-Lu random graph with expected degrees ``w``."""
    return _wrap_generated(
        gen_expected_degree_graph([float(x) for x in w], seed=seed, selfloops=selfloops),
        as_labelled,
        create_using,
    )


def random_regular_graph(
    d: int,
    n: int,
    seed: int = 42,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a random ``d``-regular graph on ``n`` nodes."""
    return _wrap_generated(
        gen_random_regular_graph(int(d), int(n), seed=seed),
        as_labelled,
        create_using,
    )


def powerlaw_cluster_graph(
    n: int,
    m: int,
    p: float,
    seed: int = 42,
    as_labelled: bool = True,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph, CsrGraph]:
    """Generates a Holme-Kim powerlaw cluster graph."""
    return _wrap_generated(
        gen_powerlaw_cluster_graph(int(n), int(m), float(p), seed=seed),
        as_labelled,
        create_using,
    )
