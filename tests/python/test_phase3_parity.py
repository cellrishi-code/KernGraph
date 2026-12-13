from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

import kerngraph as kg


def test_multigraph_and_multidigraph_lifecycle_and_persistence(tmp_path: Path) -> None:
    mg = kg.MultiGraph(name="routes")
    k0 = mg.add_edge("a", "b", weight=2.0, mode="rail")
    k1 = mg.add_edge("a", "b", key="air", weight=5.0, carrier="k9")
    assert k0 == 0 and k1 == "air"
    assert mg.is_multigraph()
    assert mg.number_of_edges("a", "b") == 2
    assert mg.number_of_edges() == 2
    assert mg.has_edge("a", "b", key="air")
    assert not mg.has_edge("a", "b", key="sea")
    assert mg["a"]["b"]["air"]["carrier"] == "k9"
    assert mg.edges["a", "b", 0]["mode"] == "rail"
    assert mg.neighbors("a") == ["b"]

    # Live attr proxy mutation on MultiGraph
    mg["a"]["b"]["air"]["delay"] = 15
    assert mg.get_edge_data("a", "b", key="air")["delay"] == 15
    assert len(mg.get_edge_data("a", "b")) == 2

    # Persistence round-trip preserving labels, string edge keys, and attrs
    snap = tmp_path / "multi.kg"
    mg.save(snap)
    loaded = kg.load(snap)
    assert isinstance(loaded, kg.MultiGraph)
    assert loaded.graph["name"] == "routes"
    assert loaded.number_of_edges("a", "b") == 2
    assert loaded.edges["a", "b", "air"]["carrier"] == "k9"
    assert loaded.edges["a", "b", 0]["mode"] == "rail"
    assert loaded.edge_weight("a", "b", key="air") == pytest.approx(5.0)

    # MultiDiGraph reverse & NetworkX conversion
    mdg = kg.MultiDiGraph()
    mdg.add_edge("x", "y", key="k1", weight=3.0)
    mdg.add_edge("x", "y", key="k2", weight=7.0)
    assert mdg.in_edges("y", keys=True) == [("x", "y", "k1"), ("x", "y", "k2")]
    rev = mdg.reverse()
    assert rev.has_edge("y", "x", key="k2")

    nx_mdg = kg.compat.to_networkx(mdg)
    assert isinstance(nx_mdg, nx.MultiDiGraph)
    assert nx_mdg.number_of_edges("x", "y") == 2
    back = kg.compat.from_networkx(nx_mdg)
    assert isinstance(back, kg.MultiDiGraph)
    assert back.edge_weight("x", "y", key="k2") == pytest.approx(7.0)

    # Remove single key
    mg.remove_edge("a", "b", key="air")
    assert mg.number_of_edges("a", "b") == 1
    assert not mg.has_edge("a", "b", key="air")


def test_subgraph_view_zero_copy() -> None:
    g = kg.Graph()
    g.add_node("a", active=True)
    g.add_node("b", active=True)
    g.add_node("c", active=False)
    g.add_edges_from([("a", "b", 2.0), ("b", "c", 3.0), ("a", "c", 4.0)])

    view = g.subgraph_view(filter_node=lambda n: g.nodes[n].get("active", False))
    assert set(view.nodes()) == {"a", "b"}
    assert view.num_edges == 1
    assert view.has_edge("a", "b")
    assert not view.has_edge("b", "c")
    assert view["a"]["b"]["weight"] == pytest.approx(2.0)

    mat = view.copy()
    assert isinstance(mat, kg.Graph)
    assert mat.num_nodes == 2 and mat.num_edges == 1


def test_networkx_backend_dispatch() -> None:
    nx_k = nx.karate_club_graph()
    nx_pr = nx.pagerank(nx_k)
    kg_pr = nx.pagerank(nx_k, backend="kerngraph")
    for n in nx_k.nodes():
        assert kg_pr[n] == pytest.approx(nx_pr[n], abs=1e-5)

    assert nx.node_connectivity(nx_k, backend="kerngraph") == nx.node_connectivity(nx_k)
    assert len(nx.find_cliques(nx_k, backend="kerngraph")) == len(list(nx.find_cliques(nx_k)))
