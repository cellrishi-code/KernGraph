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


def test_new_algorithms_and_numpy_fast_paths(tmp_path):
    # Fast weighted NumPy bulk insertion
    edges = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [3, 4]], dtype=np.int64)
    weights = np.array([1.0, 2.0, 1.5, 1.0, 2.0, 1.0, 3.0], dtype=np.float64)
    g = kg.IndexedGraph(num_nodes=5, directed=False)
    g.add_edges_from(edges, weights=weights)
    c = g.to_csr()

    # Triangles, transitivity, density, core_number, bipartite
    tris = c.triangles(as_numpy=True)
    assert tris.tolist() == [3, 3, 3, 3, 0]
    assert c.total_triangles() == 4
    assert c.transitivity() > 0.7
    assert c.density() == pytest.approx(0.7)
    cores = c.core_number(as_numpy=True)
    assert cores.tolist() == [3, 3, 3, 3, 1]
    assert c.is_bipartite() is None

    # Parallel connected components & clustering
    assert len(c.connected_components(parallel=True, workers=2)) == 1
    clust_np = c.clustering_coefficients(parallel=True, workers=2, as_numpy=True)
    assert clust_np[0] == pytest.approx(1.0)

    # APSP, diameter, radius, average_shortest_path_length
    apsp = c.all_pairs_shortest_path(weighted=False, parallel=True, workers=2)
    assert apsp[0][4] == pytest.approx(2.0)
    assert c.diameter() == 2
    assert c.radius() == 1
    assert c.average_shortest_path_length() > 1.0

    # Fast NumPy return on PageRank & centrality
    pr = c.pagerank(weighted=True, parallel=True, as_numpy=True)
    assert isinstance(pr["scores"], np.ndarray)
    assert pr["scores"].sum() == pytest.approx(1.0, abs=1e-4)
    dc = c.degree_centrality(as_numpy=True)
    assert dc.shape == (5,)

    # Communities, subgraph, ego_graph
    louvain = c.louvain_communities()
    assert len(louvain["communities"]) >= 1
    lpa = c.label_propagation_communities()
    assert len(lpa) >= 1
    sub = c.subgraph([0, 1, 2])
    assert sub.num_edges == 3
    ego = c.ego_graph(4, radius=1)
    assert ego.num_nodes == 2

    # Native CSV & JSON export/import
    csv_p = tmp_path / "net.csv"
    json_p = tmp_path / "net.json"
    c.to_csv(csv_p)
    c.to_json(json_p)
    g_csv = kg.from_csv(csv_p, directed=False)
    g_json = kg.from_json(json_p)
    assert g_csv.num_edges == 7
    assert g_json.edge_weight(3, 4) == pytest.approx(3.0)

    # Directed max-flow & DAG longest path
    dg = kg.DiGraph()
    dg.add_edges_from(
        [("s", "a", 10.0), ("s", "b", 5.0), ("a", "b", 15.0), ("a", "t", 10.0), ("b", "t", 10.0)]
    )
    assert dg.max_flow("s", "t") == pytest.approx(15.0)
    lp = dg.dag_longest_path()
    assert lp["length"] == pytest.approx(35.0)
    assert lp["path"] == ["s", "a", "b", "t"]
