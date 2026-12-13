from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

import kerngraph as kg


def test_cliques_cycles_and_biconnected() -> None:
    g = kg.Graph()
    g.add_edges_from(
        [
            ("a", "b"),
            ("b", "c"),
            ("a", "c"),
            ("c", "d"),
            ("d", "e"),
            ("e", "f"),
            ("d", "f"),
        ]
    )
    nx_g = kg.compat.to_networkx(g)

    kg_cliques = {frozenset(c) for c in kg.find_cliques(g)}
    nx_cliques = {frozenset(c) for c in nx.find_cliques(nx_g)}
    assert kg_cliques == nx_cliques
    assert kg.graph_clique_number(g) == 3

    mis = set(kg.maximal_independent_set(g, nodes=["a"]))
    assert "a" in mis
    for u in mis:
        for v in mis:
            assert not g.has_edge(u, v)

    cb = kg.cycle_basis(g)
    assert len(cb) == len(nx.cycle_basis(nx_g))
    cyc = kg.find_cycle(g)
    assert len(cyc) >= 3

    bcc = {frozenset(c) for c in kg.biconnected_components(g)}
    nx_bcc = {frozenset(c) for c in nx.biconnected_components(nx_g)}
    assert bcc == nx_bcc


def test_directed_simple_cycles_and_reciprocity() -> None:
    dg = kg.DiGraph()
    dg.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "b")])
    nx_dg = kg.compat.to_networkx(dg)

    kg_sc = {frozenset(c) for c in kg.simple_cycles(dg)}
    nx_sc = {frozenset(c) for c in nx.simple_cycles(nx_dg)}
    assert kg_sc == nx_sc
    assert kg.reciprocity(dg) == pytest.approx(nx.reciprocity(nx_dg))


def test_flows_cuts_connectivity_and_matching() -> None:
    dg = kg.DiGraph()
    dg.add_edges_from(
        [("s", "a", 10.0), ("s", "b", 5.0), ("a", "b", 15.0), ("a", "t", 10.0), ("b", "t", 10.0)]
    )
    val, flow_dict = kg.maximum_flow(dg, "s", "t")
    assert val == pytest.approx(15.0)
    assert sum(flow_dict["s"].values()) == pytest.approx(15.0)

    k = kg.karate_club_graph()
    nx_k = kg.compat.to_networkx(k)
    sw_val, (p1, p2) = kg.stoer_wagner(k)
    nx_sw_val, (np1, np2) = nx.stoer_wagner(nx_k)
    assert sw_val == pytest.approx(nx_sw_val)
    assert len(p1) + len(p2) == k.num_nodes

    assert kg.node_connectivity(k) == nx.node_connectivity(nx_k)
    assert kg.edge_connectivity(k) == nx.edge_connectivity(nx_k)
    assert kg.node_connectivity(k, 0, 33) == nx.node_connectivity(nx_k, 0, 33)
    assert kg.edge_connectivity(k, 0, 33) == nx.edge_connectivity(nx_k, 0, 33)

    mm = kg.maximal_matching(k)
    seen = set()
    for u, v in mm:
        assert u not in seen and v not in seen
        seen.add(u)
        seen.add(v)


def test_structure_assortativity_bipartite_mst_spectral() -> None:
    k = kg.karate_club_graph()
    nx_k = kg.compat.to_networkx(k)

    assert kg.degree_assortativity_coefficient(k) == pytest.approx(
        nx.degree_assortativity_coefficient(nx_k), abs=1e-9
    )
    assert kg.degree_histogram(k) == nx.degree_histogram(nx_k)

    dsatur_cols = kg.greedy_color(k, strategy="dsatur")
    for u, v in k.edges():
        assert dsatur_cols[u] != dsatur_cols[v]

    # Maximum spanning tree
    g = kg.Graph([("a", "b", 1.0), ("b", "c", 5.0), ("a", "c", 3.0)])
    max_st = kg.maximum_spanning_tree(g)
    assert sum(w for _, _, w in max_st.edges(weights=True)) == pytest.approx(8.0)

    # Bipartite sets & projections
    bp = kg.Graph([("u1", "v1"), ("u1", "v2"), ("u2", "v1"), ("u2", "v3")])
    s0, s1 = kg.bipartite_sets(bp)
    assert s0 == {"u1", "u2"} or s1 == {"u1", "u2"}
    proj = kg.bipartite_weighted_projected_graph(bp, ["u1", "u2"])
    assert proj.edge_weight("u1", "u2") == pytest.approx(1.0)

    # Trees & k-core / k-shell
    bt = kg.bfs_tree(k, 0)
    dt = kg.dfs_tree(k, 0)
    assert bt.num_nodes == k.num_nodes and bt.num_edges == k.num_nodes - 1
    assert dt.num_nodes == k.num_nodes and dt.num_edges == k.num_nodes - 1
    kc = kg.k_core(k, k=4)
    nx_kc = nx.k_core(nx_k, k=4)
    assert set(kc.nodes()) == set(nx_kc.nodes())
    ks = kg.k_shell(k, k=4)
    assert set(ks.nodes()) == set(nx.k_shell(nx_k, k=4).nodes())

    # Spectral matrices
    A = kg.adjacency_matrix(k)
    L = kg.laplacian_matrix(k)
    Ln = kg.normalized_laplacian_matrix(k)
    assert A.shape == (34, 34) and L.shape == (34, 34) and Ln.shape == (34, 34)
    assert kg.algebraic_connectivity(k) == pytest.approx(
        nx.algebraic_connectivity(nx_k), abs=1e-5
    )
