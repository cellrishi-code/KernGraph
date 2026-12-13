from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import kerngraph as kg


def test_dfs_edges_branching_tree() -> None:
    dg = kg.DiGraph()
    dg.add_edges_from([("root", "a"), ("a", "b"), ("root", "c")])
    edges = kg.dfs_edges(dg, "root")
    assert set(edges) == {("root", "a"), ("a", "b"), ("root", "c")}
    assert ("b", "c") not in edges


def test_live_node_and_edge_attr_proxies_and_nbunch() -> None:
    g = kg.Graph()
    g.add_edges_from([("a", "b", 1.5), ("b", "c", 2.0), ("c", "d", 3.0)])
    g.add_node("a", role="engineer")

    # Live node attr mutation + Rust query visibility
    g.nodes["a"]["role"] = "lead"
    g.nodes["a"]["level"] = 4
    assert g.node_attrs("a") == {"role": "lead", "level": 4}
    qres = g.query().nodes().where(role="lead", level__gte=3).select("id", "role").execute()
    assert qres.to_dicts() == [{"id": "a", "role": "lead"}]

    del g.nodes["a"]["level"]
    assert "level" not in g.nodes["a"]

    # Live edge attr mutation via both G.edges[u, v] and G[u][v]
    g.edges["a", "b"]["color"] = "blue"
    g["a"]["b"]["weight"] = 9.5
    assert g.edges["a", "b"]["color"] == "blue"
    assert g.edge_weight("a", "b") == pytest.approx(9.5)
    del g.edges["a", "b"]["color"]
    assert "color" not in g.edges["a", "b"]

    # Fast nbunch edge lookup
    assert set(g.edges("a")) == {("a", "b")}
    assert {frozenset(e) for e in g.edges(["a", "d"])} == {frozenset(("a", "b")), frozenset(("c", "d"))}

    dg = kg.DiGraph([("x", "y"), ("z", "y"), ("y", "w")])
    assert set(dg.in_edges("y")) == {("x", "y"), ("z", "y")}
    assert set(dg.out_edges("y")) == {("y", "w")}


def test_graph_constructors_and_graph_metadata() -> None:
    g_edges = kg.Graph([(1, 2), (2, 3)], name="line")
    assert g_edges.graph["name"] == "line"
    assert g_edges.num_edges == 2

    g_adj = kg.DiGraph({"s": {"t": {"weight": 4.0, "kind": "flow"}}})
    assert g_adj.directed
    assert g_adj.edge_weight("s", "t") == pytest.approx(4.0)
    assert g_adj.edges["s", "t"]["kind"] == "flow"

    g_copy = kg.Graph(g_edges)
    assert g_copy.graph["name"] == "line"
    assert set(g_copy.edges()) == set(g_edges.edges())


def test_persistence_tuples_attrs_mmap_and_text_io(tmp_path: Path) -> None:
    g = kg.DiGraph(project="kerngraph")
    g.add_node((0, 0), kind="origin")
    g.add_node((0, 1), kind="sink")
    g.add_edge((0, 0), (0, 1), weight=2.5, label="step")

    snap = tmp_path / "labelled.kg"
    g.save(snap)

    loaded = kg.load(snap)
    assert isinstance(loaded, kg.DiGraph)
    assert loaded.graph["project"] == "kerngraph"
    assert loaded.nodes[(0, 0)]["kind"] == "origin"
    assert loaded.edges[(0, 0), (0, 1)]["label"] == "step"
    assert loaded.edge_weight((0, 0), (0, 1)) == pytest.approx(2.5)

    mm = kg.load(snap, mmap=True)
    assert isinstance(mm, kg.MmapGraph)
    assert mm.labels == [(0, 0), (0, 1)]
    mat_g = mm.to_labelled()
    assert isinstance(mat_g, kg.DiGraph)
    assert mat_g.has_edge((0, 0), (0, 1))
    del mm

    # Labelled CSV, JSON, and GraphML with attrs
    g_str = kg.DiGraph(env="prod")
    g_str.add_node("alice", age=31, active=True)
    g_str.add_node("bob", age=28, active=False)
    g_str.add_edge("alice", "bob", weight=3.5, rel="mentor")

    csv_p = tmp_path / "labelled.csv"
    g_str.to_csv(csv_p)
    g_csv = kg.from_csv(csv_p, directed=True)
    assert isinstance(g_csv, kg.DiGraph)
    assert g_csv.edge_weight("alice", "bob") == pytest.approx(3.5)

    json_p = tmp_path / "labelled.json"
    g_str.to_json(json_p)
    g_json = kg.from_json(json_p)
    assert isinstance(g_json, kg.DiGraph)
    assert g_json.nodes["alice"]["age"] == 31
    assert g_json.edges["alice", "bob"]["rel"] == "mentor"

    xml_p = tmp_path / "attrs.graphml"
    kg.write_graphml(g_str, xml_p)
    g_xml = kg.read_graphml(xml_p)
    assert g_xml.nodes["alice"]["age"] == 31
    assert g_xml.nodes["alice"]["active"] is True
    assert g_xml.edges["alice", "bob"]["rel"] == "mentor"
    assert g_xml.edge_weight("alice", "bob") == pytest.approx(3.5)


def test_algorithms_parity_and_numpy_paths() -> None:
    dg = kg.DiGraph()
    dg.add_edges_from([("s", "a", 4.0), ("s", "b", 5.0), ("b", "a", -2.0), ("a", "c", 1.0)])
    bf = kg.bellman_ford(dg, "s")
    assert bf["a"] == pytest.approx(3.0)
    assert bf["c"] == pytest.approx(4.0)

    pos_dg = kg.DiGraph([("s", "a", 2.0), ("a", "c", 4.0), ("s", "c", 10.0)])
    apsp = kg.all_pairs_shortest_path_length(pos_dg, weight="weight")
    assert apsp["s"]["c"] == pytest.approx(6.0)
    apsp_unw = kg.all_pairs_shortest_path_length(pos_dg)
    assert apsp_unw["s"]["c"] == pytest.approx(1.0)

    # IndexedGraph condensation & transitive_reduction normalized to graph objects
    idx_scc = kg.IndexedGraph(num_nodes=4, directed=True)
    idx_scc.add_edges_from([(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)])
    cond = kg.condensation(idx_scc)
    assert cond.num_nodes == 2
    assert cond.num_edges == 1

    idx_dag = kg.IndexedGraph(num_nodes=3, directed=True)
    idx_dag.add_edges_from([(0, 1), (1, 2), (0, 2)])
    tr = kg.transitive_reduction(idx_dag)
    assert tr.num_edges == 2

    # as_numpy on labelled graph + writable zero-copy ndarray
    k = kg.karate_club_graph()
    pr_np = k.pagerank(as_numpy=True)
    assert isinstance(pr_np["scores"], np.ndarray)
    assert pr_np["scores"].flags.writeable
    assert len(pr_np["nodes"]) == k.num_nodes
    pr_np["scores"][0] += 0.0  # verify writable buffer

    dc_arr, dc_nodes = k.degree_centrality(as_numpy=True)
    assert dc_arr.shape == (k.num_nodes,)
    assert len(dc_nodes) == k.num_nodes

    # Generators create_using
    ba_csr = kg.barabasi_albert_graph(20, 2, seed=1, create_using=kg.CsrGraph)
    assert isinstance(ba_csr, kg.CsrGraph)
    ws_idx = kg.watts_strogatz_graph(16, 4, 0.2, seed=1, create_using=kg.IndexedGraph)
    assert isinstance(ws_idx, kg.IndexedGraph)
    kc_di = kg.karate_club_graph(create_using=kg.DiGraph)
    assert isinstance(kc_di, kg.DiGraph)


def test_query_immutability_transactions_and_pydata_interop() -> None:
    g = kg.Graph()
    g.add_edges_from([("n0", "n1"), ("n0", "n2"), ("n1", "n2"), ("n3", "n4")])
    base = g.query().nodes().where(degree__gte=1).order_by("id")
    r2 = base.limit(2).execute()
    r4 = base.limit(4).execute()
    assert len(r2) == 2
    assert len(r4) == 4
    df_q = r2.to_pandas()
    assert list(df_q.columns) == r2.columns
    assert len(df_q) == 2

    # Transaction attributes + deletion cleanup
    with g.transaction() as tx:
        tx.add_node("n5", role="leaf")
        tx.add_edge("n4", "n5", weight=2.5, kind="bridge")
        tx.remove_node("n3")
    assert not g.has_node("n3")
    assert g.nodes["n5"]["role"] == "leaf"
    assert g.edges["n4", "n5"]["kind"] == "bridge"
    assert g.edge_weight("n4", "n5") == pytest.approx(2.5)

    # Vectorized Pandas & fast SciPy sparse export
    df_edges = kg.to_pandas_edgelist(g)
    assert len(df_edges) == g.num_edges
    sp_arr = kg.to_scipy_sparse_array(g)
    assert sp_arr.shape == (g.num_nodes, g.num_nodes)

    idx = kg.IndexedGraph(num_nodes=4, directed=False)
    idx.add_edges_from([(0, 1, 2.0), (1, 2, 3.0)])
    sp_idx = kg.to_scipy_sparse_array(idx)
    assert sp_idx.nnz == 4


def test_visualization_and_typing_artifacts(tmp_path: Path) -> None:
    dg = kg.DiGraph([("a", "b"), ("b", "c"), ("c", "a")])
    html_doc = dg.visualize(backend="html", output_path=tmp_path / "dg.html")
    assert "KernGraph Explorer" in html_doc
    assert '"directed": true' in html_doc
    assert 'id="search"' in html_doc
    assert 'id="tooltip"' in html_doc

    assert isinstance(dg, kg.GraphProtocol)
    assert isinstance(dg.to_csr(), kg.GraphProtocol)
    stub = Path(kg.__file__).parent / "_kerngraph.pyi"
    assert stub.is_file()
