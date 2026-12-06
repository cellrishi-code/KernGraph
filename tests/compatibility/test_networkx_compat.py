import networkx as nx
import pytest

import kerngraph as kg


def test_networkx_roundtrip_and_algorithm_parity():
    nxg = nx.karate_club_graph()
    kgg = kg.compat.from_networkx(nxg)

    assert kgg.num_nodes == nxg.number_of_nodes()
    assert kgg.num_edges == nxg.number_of_edges()

    back = kg.compat.to_networkx(kgg)
    assert back.number_of_nodes() == nxg.number_of_nodes()
    assert back.number_of_edges() == nxg.number_of_edges()

    # Shortest path parity
    nx_len = nx.shortest_path_length(nxg, 0, 33)
    kg_path = kgg.shortest_path(0, 33)
    assert kg_path is not None
    assert len(kg_path) - 1 == nx_len

    # PageRank parity (unweighted)
    nx_pr = nx.pagerank(nxg, alpha=0.85, tol=1e-7, weight=None)
    kg_pr = kgg.pagerank(alpha=0.85, max_iter=200, tol=1e-8)
    for node, score in nx_pr.items():
        assert kg_pr[node] == pytest.approx(score, abs=1e-4)

    # Clustering parity
    nx_avg = nx.average_clustering(nxg)
    kg_avg = kgg.average_clustering()
    assert kg_avg == pytest.approx(nx_avg, abs=1e-6)

    # Connected components parity
    assert len(kgg.connected_components()) == nx.number_connected_components(nxg)

    # Bridges parity
    nx_bridges = {tuple(sorted(e)) for e in nx.bridges(nxg)}
    kg_bridges = {tuple(sorted(e)) for e in kgg.bridges()}
    assert kg_bridges == nx_bridges

    # Weighted PageRank parity
    nx_wpr = nx.pagerank(nxg, alpha=0.85, tol=1e-7, weight="weight")
    kg_wpr = kgg.pagerank(alpha=0.85, max_iter=200, tol=1e-8, weighted=True)
    for node, score in nx_wpr.items():
        assert kg_wpr[node] == pytest.approx(score, abs=1e-4)

    # Triangles, transitivity, density, k-core, diameter, avg shortest path parity
    assert kgg.triangles() == nx.triangles(nxg)
    assert kgg.transitivity() == pytest.approx(nx.transitivity(nxg), abs=1e-6)
    assert kgg.density() == pytest.approx(nx.density(nxg), abs=1e-9)
    assert kgg.core_number() == nx.core_number(nxg)
    assert kgg.diameter() == nx.diameter(nxg)
    assert kgg.radius() == nx.radius(nxg)
    assert kgg.average_shortest_path_length() == pytest.approx(
        nx.average_shortest_path_length(nxg), abs=1e-6
    )
