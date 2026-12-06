from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp

import kerngraph as kg


def test_networkx_style_views_and_directed_ergonomics() -> None:
    g = kg.Graph()
    g.add_node("a", role="hub")
    g.add_edge("a", "b", weight=2.5, label="ab")
    g.add_edge("b", "c")

    # Callable views preserve backward compatibility and support NX view semantics
    assert set(g.nodes()) == {"a", "b", "c"}
    assert len(g.nodes) == 3
    assert "a" in g.nodes
    assert g.nodes["a"]["role"] == "hub"
    assert dict(g.nodes(data=True))["a"]["role"] == "hub"

    assert len(g.edges) == 2
    assert ("a", "b") in g.edges
    assert g.edges["a", "b"]["weight"] == 2.5
    assert g.edges["a", "b"]["label"] == "ab"
    assert g["a"]["b"]["weight"] == 2.5
    assert "b" in g["a"]
    assert "b" in g.adj["a"]
    assert g.number_of_edges("a", "b") == 1
    assert g.number_of_edges("a", "c") == 0

    # DegreeView preserves G.degree(u) -> int while supporting dict/iter/no-args
    assert g.degree("b") == 2
    assert g.degree["b"] == 2
    assert dict(g.degree()) == {"a": 1, "b": 2, "c": 1}

    # Directed ergonomics
    dg = kg.DiGraph()
    dg.add_edges_from([("x", "y", 3.0), ("y", "z"), ("w", "y")])
    assert set(dg.predecessors("y")) == {"x", "w"}
    assert dg.successors("y") == ["z"]
    assert set(dg.in_edges("y")) == {("x", "y"), ("w", "y")}
    assert dg.out_edges("x", data=True) == [("x", "y", {"weight": 3.0})]

    rev = dg.reverse()
    assert rev.has_edge("y", "x")
    assert not rev.has_edge("x", "y")
    assert rev.edge_weight("y", "x") == 3.0

    # Lifecycle & relabeling
    copied = dg.copy()
    copied.relabel_nodes({"x": "X0"}, copy=False)
    assert "X0" in copied and "x" not in copied
    assert "x" in dg

    ig, labels = dg.to_indexed()
    assert ig.num_nodes == dg.num_nodes
    assert len(labels) == dg.num_nodes


def test_similarity_and_link_prediction_parity() -> None:
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5)]
    kg_g = kg.Graph()
    kg_g.add_edges_from(edges)
    nx_g = nx.Graph()
    nx_g.add_edges_from(edges)

    assert set(kg.common_neighbors(kg_g, 0, 3)) == set(nx.common_neighbors(nx_g, 0, 3))

    pairs = [(0, 3), (0, 4), (1, 5)]
    for (u1, v1, s1), (u2, v2, s2) in zip(
        kg.jaccard_coefficient(kg_g, pairs), nx.jaccard_coefficient(nx_g, pairs)
    ):
        assert (u1, v1) == (u2, v2)
        assert math.isclose(s1, s2, rel_tol=1e-9, abs_tol=1e-9)

    for (u1, v1, s1), (u2, v2, s2) in zip(
        kg.adamic_adar_index(kg_g, pairs), nx.adamic_adar_index(nx_g, pairs)
    ):
        assert (u1, v1) == (u2, v2)
        assert math.isclose(s1, s2, rel_tol=1e-9, abs_tol=1e-9)

    for (u1, v1, s1), (u2, v2, s2) in zip(
        kg.resource_allocation_index(kg_g, pairs),
        nx.resource_allocation_index(nx_g, pairs),
    ):
        assert (u1, v1) == (u2, v2)
        assert math.isclose(s1, s2, rel_tol=1e-9, abs_tol=1e-9)

    for (u1, v1, s1), (u2, v2, s2) in zip(
        kg.preferential_attachment(kg_g, pairs),
        nx.preferential_attachment(nx_g, pairs),
    ):
        assert (u1, v1) == (u2, v2)
        assert s1 == s2


def test_centrality_parity_against_networkx() -> None:
    kg_g = kg.karate_club_graph()
    nx_g = kg.compat.to_networkx(kg_g)

    # HITS
    kg_h, kg_a = kg.hits(kg_g, max_iter=300, tol=1e-10)
    nx_h, nx_a = nx.hits(nx_g, max_iter=300, tol=1e-10)
    for n in nx_g.nodes():
        assert math.isclose(kg_h[n], nx_h[n], abs_tol=1e-5)
        assert math.isclose(kg_a[n], nx_a[n], abs_tol=1e-5)

    # Eigenvector centrality
    kg_ev = kg.eigenvector_centrality(kg_g, max_iter=500, tol=1e-9)
    nx_ev = nx.eigenvector_centrality(nx_g, max_iter=500, tol=1e-9)
    for n in nx_g.nodes():
        assert math.isclose(kg_ev[n], nx_ev[n], abs_tol=1e-5)

    # Katz centrality
    kg_kz = kg.katz_centrality(kg_g, alpha=0.05, beta=1.0, max_iter=500, tol=1e-9)
    nx_kz = nx.katz_centrality(nx_g, alpha=0.05, beta=1.0, max_iter=500, tol=1e-9)
    for n in nx_g.nodes():
        assert math.isclose(kg_kz[n], nx_kz[n], abs_tol=1e-5)

    # Harmonic centrality
    kg_hm = kg.harmonic_centrality(kg_g, parallel=True, workers=2)
    nx_hm = nx.harmonic_centrality(nx_g)
    for n in nx_g.nodes():
        assert math.isclose(kg_hm[n], nx_hm[n], abs_tol=1e-6)

    # Edge betweenness centrality
    kg_eb = kg.edge_betweenness_centrality(kg_g, normalized=True, parallel=True, workers=2)
    nx_eb = nx.edge_betweenness_centrality(nx_g, normalized=True)
    for (u, v), val in nx_eb.items():
        kg_val = kg_eb.get((u, v), kg_eb.get((v, u)))
        assert kg_val is not None
        assert math.isclose(kg_val, val, abs_tol=1e-6)


def test_paths_cuts_matching_dags_coloring_and_operators() -> None:
    # Paths
    g = kg.Graph()
    g.add_edges_from(
        [("s", "a", 1.0), ("a", "t", 2.0), ("s", "b", 2.0), ("b", "t", 2.0), ("a", "b", 1.0)]
    )
    assert kg.has_path(g, "s", "t")
    assert kg.shortest_path_length(g, "s", "t", weight="weight") == 3.0
    ksp = kg.k_shortest_paths(g, "s", "t", k=3, weight="weight")
    assert [c for _, c in ksp] == [3.0, 4.0, 4.0]
    simple = kg.all_simple_paths(g, "s", "t")
    assert len(simple) == 4

    # Min-cut
    dg = kg.DiGraph()
    dg.add_edges_from(
        [("s", "a", 10.0), ("s", "b", 5.0), ("a", "b", 15.0), ("a", "t", 10.0), ("b", "t", 10.0)]
    )
    cut_val, (reach, non_reach) = kg.minimum_cut(dg, "s", "t")
    assert math.isclose(cut_val, 15.0, abs_tol=1e-9)
    assert "s" in reach and "t" in non_reach

    # DAG helpers
    assert kg.is_directed_acyclic_graph(dg)
    assert kg.ancestors(dg, "b") == {"s", "a"}
    assert kg.descendants(dg, "s") == {"a", "b", "t"}
    tr = kg.transitive_reduction(dg)
    assert tr.num_edges < dg.num_edges
    assert len(kg.lexicographical_topological_sort(dg)) == 4

    # Bipartite Hopcroft-Karp matching
    bp = kg.Graph()
    bp.add_edges_from([("u1", "v1"), ("u1", "v2"), ("u2", "v2"), ("u3", "v3")])
    matching = kg.bipartite_maximum_matching(bp)
    assert len(matching) == 6  # 3 matched edges -> 6 dict entries

    # Greedy coloring, tree/forest/eulerian, condensation
    colors = kg.greedy_color(g, strategy="largest_first")
    for u, v in g.edges():
        assert colors[u] != colors[v]

    tree = kg.path_graph(5)
    assert kg.is_tree(tree)
    assert kg.is_forest(tree)
    assert not kg.is_eulerian(tree)
    assert kg.has_eulerian_path(tree)

    cyc = kg.cycle_graph(5)
    assert kg.is_eulerian(cyc)
    assert len(kg.eulerian_circuit(cyc)) == 5

    scc_dg = kg.DiGraph()
    scc_dg.add_edges_from([(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)])
    cond = kg.condensation(scc_dg)
    assert cond.num_nodes == 2
    assert cond.num_edges == 1

    # Graph operators
    k3 = kg.complete_graph(3)
    assert kg.complement(k3).num_edges == 0
    assert kg.disjoint_union(k3, k3).num_nodes == 6
    h1 = kg.path_graph(4)
    h2 = kg.cycle_graph(4)
    assert kg.intersection(h1, h2).num_edges == 3
    assert kg.compose(h1, h2).num_edges == 4
    un = kg.union(k3, k3, rename=("L_", "R_"))
    assert un.num_nodes == 6 and "L_0" in un and "R_2" in un


def test_generators_and_edgelist_graphml_scipy_interop(tmp_path: Path) -> None:
    # Rust generators
    er = kg.erdos_renyi_graph(40, 0.25, seed=7)
    assert er.num_nodes == 40
    ba = kg.barabasi_albert_graph(30, 2, seed=7)
    assert ba.num_nodes == 30 and ba.num_edges == 28 * 2
    ws = kg.watts_strogatz_graph(24, 4, 0.2, seed=7)
    assert ws.num_nodes == 24 and ws.num_edges == 48
    sbm = kg.stochastic_block_model([10, 10], [[0.9, 0.0], [0.0, 0.9]], seed=7)
    assert kg.number_connected_components(sbm) == 2
    assert kg.grid_2d_graph(3, 3).num_edges == 12
    assert kg.star_graph(5).num_nodes == 6

    # EdgeList & GraphML roundtrip
    el_path = tmp_path / "sample.edgelist"
    dg = kg.DiGraph()
    dg.add_edges_from([("alice", "bob", 2.5), ("bob", "carol")])
    kg.write_edgelist(dg, el_path, data=True)
    dg_el = kg.read_edgelist(el_path, directed=True)
    assert dg_el.num_edges == 2
    assert dg_el.edge_weight("alice", "bob") == 2.5

    xml_path = tmp_path / "sample.graphml"
    kg.write_graphml(dg, xml_path)
    dg_xml = kg.read_graphml(xml_path)
    assert dg_xml.directed
    assert dg_xml.edge_weight("alice", "bob") == 2.5
    # Verify NetworkX can also read KernGraph's GraphML output!
    nx_from_xml = nx.read_graphml(xml_path)
    assert nx_from_xml["alice"]["bob"]["weight"] == 2.5

    # SciPy sparse roundtrip
    csr = er.to_csr()
    sp_mat = kg.to_scipy_sparse_array(csr)
    assert sp_mat.shape == (40, 40)
    ig_from_sp = kg.from_scipy_sparse_array(sp_mat)
    assert ig_from_sp.num_nodes == 40
    assert ig_from_sp.num_edges == er.num_edges

    # IndexedGraph array ingestion
    ig = kg.IndexedGraph(4, directed=True)
    ig.add_edges_from_arrays(
        np.array([0, 1, 2], dtype=np.int64),
        np.array([1, 2, 3], dtype=np.int64),
        weights=np.array([1.5, 2.5, 3.5], dtype=np.float64),
    )
    assert ig.num_edges == 3
    assert ig.edge_weight(1, 2) == 2.5


def test_pandas_edgelist_ingestion() -> None:
    class _Col:
        def __init__(self, vals):
            self._arr = np.asarray(vals)

        def to_numpy(self, dtype=None):
            return self._arr if dtype is None else self._arr.astype(dtype)

        def tolist(self):
            return self._arr.tolist()

    class _MiniDF:
        def __init__(self, data):
            self._data = {k: _Col(v) for k, v in data.items()}
            self.columns = list(data.keys())

        def __getitem__(self, key):
            return self._data[key]

    df_int = _MiniDF({"source": [10, 20], "target": [20, 30], "weight": [2.0, 4.0]})
    g_int = kg.from_pandas_edgelist(df_int, edge_attr="weight", create_using=kg.DiGraph)
    assert g_int.edge_weight(10, 20) == 2.0
    assert g_int.edge_weight(20, 30) == 4.0

    df_str = _MiniDF({"source": ["a", "b"], "target": ["b", "c"], "kind": ["x", "y"]})
    g_str = kg.from_pandas_edgelist(df_str, edge_attr="kind", create_using=kg.DiGraph)
    assert g_str.edges["a", "b"]["kind"] == "x"


def test_package_metadata_and_show_versions() -> None:
    versions = kg.show_versions()
    assert versions["kerngraph"] == kg.__version__ == "0.2.0"
    assert versions["numpy"] is not None
    assert (Path(kg.__file__).parent / "py.typed").is_file()
