import numpy as np
import pytest

import kerngraph as kg


def test_mvp_100k_indexed_to_csr_and_memory_report():
    n = 100_000
    g = kg.IndexedGraph(num_nodes=n, directed=False)
    edges = np.column_stack(
        [np.arange(0, n - 1, dtype=np.int64), np.arange(1, n, dtype=np.int64)]
    )
    inserted = g.add_edges_from(edges)
    assert inserted == n - 1

    c = g.to_csr()
    comps = c.connected_components()
    assert len(comps) == 1
    assert len(comps[0]) == n

    rep = c.memory_report()
    assert rep["representation"] == "CsrGraph"
    assert rep["num_nodes"] == n
    assert rep["num_edges"] == n - 1
    assert rep["edge_properties_bytes"] == 0
    assert rep["node_labels_bytes"] == 0
    assert rep["total_allocated_bytes"] > 0
    assert rep["process_rss_bytes"] is None or rep["process_rss_bytes"] >= rep["total_allocated_bytes"]


def test_indexed_graph_algorithms_and_compaction():
    g = kg.IndexedGraph(num_nodes=6, directed=False)
    g.add_edges_from([(0, 1, 2.0), (1, 2, 3.0), (0, 2, 10.0), (2, 3, 1.0), (4, 5, 4.0)])

    assert g.num_nodes == 6
    assert g.num_edges == 5
    assert g.shortest_path(0, 3, weighted=True) == [0, 1, 2, 3]
    dijk = g.dijkstra(0, 3)
    assert dijk["distance"] == pytest.approx(6.0)
    assert dijk["path"] == [0, 1, 2, 3]

    mst = g.minimum_spanning_tree("kruskal")
    assert mst["total_weight"] == pytest.approx(10.0)
    mst_prim = g.minimum_spanning_tree("prim")
    assert mst_prim["total_weight"] == pytest.approx(10.0)

    pr_seq = g.pagerank(parallel=False)
    pr_par = g.pagerank(parallel=True, workers=2)
    assert pr_seq["converged"] and pr_par["converged"]
    assert pr_seq["scores"] == pytest.approx(pr_par["scores"], abs=1e-5)

    assert g.bridges() == [(2, 3), (4, 5)]
    assert g.articulation_points() == [2]
    assert g.average_clustering() > 0.0

    stats = g.compact()
    assert "bytes_after" in stats


def test_labelled_graph_and_digraph():
    g = kg.Graph()
    g.add_edge("alice", "bob", weight=1.5)
    g.add_edges_from([("bob", "carol"), ("carol", "dave")])
    assert "alice" in g
    assert g.degree("bob") == 2
    assert g.shortest_path("alice", "dave") == ["alice", "bob", "carol", "dave"]

    pr = g.pagerank()
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-4)

    d = kg.DiGraph()
    d.add_edges_from([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    assert d.has_cycle() is True
    assert len(d.strongly_connected_components()) == 2
    assert len(d.weakly_connected_components()) == 1

    dag = kg.DiGraph()
    dag.add_edges_from([("step1", "step2"), ("step2", "step3")])
    assert dag.has_cycle() is False
    assert dag.topological_sort() == ["step1", "step2", "step3"]


def test_declarative_query_builder():
    g = kg.Graph()
    g.add_edges_from([("n0", "n1"), ("n0", "n2"), ("n0", "n3"), ("n1", "n2"), ("n4", "n5")])

    res = (
        g.query()
        .nodes()
        .where(degree__gte=2)
        .select("id", "degree")
        .order_by("degree", descending=True)
        .execute()
    )
    dicts = res.to_dicts()
    assert dicts[0] == {"id": "n0", "degree": 3}
    assert len(dicts) == 3

    nbr_res = g.query().neighbors("n0", hops=1).select("id", "hop").subgraph().execute()
    assert len(nbr_res) == 3
    assert nbr_res.subgraph is not None

    agg_res = g.query().edges().aggregate(edge_count="count", total_w=("sum", "weight")).execute()
    assert agg_res.aggregates["edge_count"] == pytest.approx(5.0)
    assert agg_res.aggregates["total_w"] == pytest.approx(5.0)


def test_numpy_csr_arrays():
    g = kg.IndexedGraph(num_nodes=4, directed=False)
    g.add_edges_from([(0, 1), (1, 2), (2, 3)])
    c = g.to_csr()
    offsets, dests, weights = c.to_csr_arrays()
    assert len(offsets) == 5
    assert len(dests) == 6
    assert weights is None
    edge_arr = c.to_edge_array()
    assert edge_arr.shape == (3, 2)
