from __future__ import annotations

import math

import networkx as nx
import pytest

import kerngraph as kg


def test_astar_eccentricity_center_periphery() -> None:
    g = kg.Graph()
    coords = {
        "a": (0.0, 0.0),
        "b": (1.0, 0.0),
        "c": (2.0, 0.0),
        "d": (1.0, 1.0),
    }
    g.add_edges_from([("a", "b", 1.0), ("b", "c", 1.0), ("b", "d", 1.0), ("d", "c", 1.5)])

    def euclid(u: str, v: str) -> float:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        return math.hypot(x1 - x2, y1 - y2)

    nx_g = kg.compat.to_networkx(g)
    assert kg.astar_path(g, "a", "c", heuristic=euclid) == nx.astar_path(
        nx_g, "a", "c", heuristic=euclid
    )
    assert kg.astar_path_length(g, "a", "c", heuristic=euclid) == pytest.approx(
        nx.astar_path_length(nx_g, "a", "c", heuristic=euclid)
    )

    assert kg.eccentricity(g) == nx.eccentricity(nx_g)
    assert set(kg.center(g)) == set(nx.center(nx_g))
    assert set(kg.periphery(g)) == set(nx.periphery(nx_g))


def test_negative_edge_cycle_floyd_warshall_and_all_shortest_paths() -> None:
    dg = kg.DiGraph()
    dg.add_edges_from(
        [("a", "b", 1.0), ("a", "c", 1.0), ("b", "d", 1.0), ("c", "d", 1.0), ("b", "c", 0.5)]
    )
    nx_dg = kg.compat.to_networkx(dg)

    assert not kg.negative_edge_cycle(dg)
    fw = kg.floyd_warshall(dg)
    nx_fw = dict(nx.floyd_warshall(nx_dg))
    for u in nx_dg.nodes():
        for v in nx_dg.nodes():
            if math.isfinite(nx_fw[u][v]):
                assert fw[u][v] == pytest.approx(nx_fw[u][v])

    all_sp = kg.all_shortest_paths(dg, "a", "d")
    nx_sp = list(nx.all_shortest_paths(nx_dg, "a", "d"))
    assert {tuple(p) for p in all_sp} == {tuple(p) for p in nx_sp}

    cyc = kg.DiGraph()
    cyc.add_edges_from([("x", "y", 1.0), ("y", "z", -3.0), ("z", "x", 1.0)])
    assert kg.negative_edge_cycle(cyc)
    with pytest.raises(ValueError):
        kg.floyd_warshall(cyc)


def test_multilevel_louvain_and_modularity() -> None:
    sbm = kg.stochastic_block_model(
        [12, 12, 12],
        [[0.8, 0.02, 0.02], [0.02, 0.8, 0.02], [0.02, 0.02, 0.8]],
        seed=123,
    )
    comms = kg.louvain_communities(sbm)
    q = kg.modularity(sbm, comms)
    nx_sbm = kg.compat.to_networkx(sbm)
    nx_q = nx.community.modularity(nx_sbm, comms)
    assert q == pytest.approx(nx_q, abs=1e-6)
    assert q > 0.45


def test_custom_weight_attribute_and_exceptions() -> None:
    g = kg.Graph()
    g.add_edge("s", "a", cost=1.0, weight=100.0)
    g.add_edge("a", "t", cost=1.0, weight=100.0)
    g.add_edge("s", "t", cost=10.0, weight=1.0)
    g.add_node("isolated")

    assert kg.shortest_path(g, "s", "t", weight="cost") == ["s", "a", "t"]
    assert kg.shortest_path_length(g, "s", "t", weight="cost") == pytest.approx(2.0)
    assert kg.shortest_path(g, "s", "t", weight="weight") == ["s", "t"]

    with pytest.raises(nx.NetworkXNoPath):
        kg.shortest_path(g, "s", "isolated")

    cyc = kg.DiGraph([("a", "b"), ("b", "a")])
    with pytest.raises(nx.NetworkXUnfeasible):
        kg.topological_sort(cyc)
