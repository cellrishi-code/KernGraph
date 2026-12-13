from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

import kerngraph as kg


def test_phase4_generators_parity() -> None:
    # Deterministic classic generators
    hc = kg.hypercube_graph(4)
    nx_hc = nx.hypercube_graph(4)
    assert hc.num_nodes == nx_hc.number_of_nodes() == 16
    assert hc.num_edges == nx_hc.number_of_edges() == 32

    lad = kg.ladder_graph(5)
    assert lad.num_nodes == 10 and lad.num_edges == 13

    wh = kg.wheel_graph(7)
    assert wh.num_nodes == 7 and wh.num_edges == 12

    bb = kg.barbell_graph(4, 3)
    nx_bb = nx.barbell_graph(4, 3)
    assert bb.num_nodes == nx_bb.number_of_nodes() == 11
    assert bb.num_edges == nx_bb.number_of_edges()

    lol = kg.lollipop_graph(4, 3)
    nx_lol = nx.lollipop_graph(4, 3)
    assert lol.num_nodes == nx_lol.number_of_nodes() == 7
    assert lol.num_edges == nx_lol.number_of_edges()

    bt = kg.balanced_tree(2, 3)
    nx_bt = nx.balanced_tree(2, 3)
    assert bt.num_nodes == nx_bt.number_of_nodes() == 15
    assert bt.num_edges == nx_bt.number_of_edges() == 14

    pet = kg.petersen_graph()
    assert pet.num_nodes == 10 and pet.num_edges == 15
    assert set(dict(pet.degree()).values()) == {3}

    # Random generators
    cm = kg.configuration_model([3, 3, 2, 2], seed=7)
    assert isinstance(cm, kg.MultiGraph)
    assert [cm.degree(i) for i in range(4)] == [3, 3, 2, 2]

    ed = kg.expected_degree_graph([3.0, 3.0, 2.0, 2.0, 2.0], seed=7)
    assert ed.num_nodes == 5

    rr = kg.random_regular_graph(3, 10, seed=7)
    assert rr.num_nodes == 10 and rr.num_edges == 15
    assert all(d == 3 for _, d in rr.degree())

    plc = kg.powerlaw_cluster_graph(25, 3, 0.5, seed=7)
    assert plc.num_nodes == 25 and plc.num_edges == (25 - 3) * 3


def test_node_link_gexf_gml_and_pajek_roundtrips(tmp_path: Path) -> None:
    dg = kg.DiGraph(project="kerngraph")
    dg.add_node("alice", role="lead")
    dg.add_node("bob", role="dev")
    dg.add_edge("alice", "bob", weight=2.5, rel="mentor")

    # node_link_data / node_link_graph + NetworkX interop
    nl = kg.node_link_data(dg)
    nx_from_nl = nx.node_link_graph(nl, edges="links")
    assert nx_from_nl["alice"]["bob"]["weight"] == pytest.approx(2.5)
    assert nx_from_nl.nodes["alice"]["role"] == "lead"

    dg_back = kg.node_link_graph(nl)
    assert isinstance(dg_back, kg.DiGraph)
    assert dg_back.nodes["alice"]["role"] == "lead"
    assert dg_back.edges["alice", "bob"]["rel"] == "mentor"

    # MultiGraph node_link roundtrip
    mg = kg.MultiGraph()
    mg.add_edge("a", "b", key="k1", weight=1.5)
    mg.add_edge("a", "b", key="k2", weight=3.5)
    mg_nl = kg.node_link_data(mg)
    mg_back = kg.node_link_graph(mg_nl)
    assert isinstance(mg_back, kg.MultiGraph)
    assert mg_back.number_of_edges("a", "b") == 2

    # GEXF roundtrip + NetworkX read_gexf
    gexf_p = tmp_path / "net.gexf"
    kg.write_gexf(dg, gexf_p)
    dg_gexf = kg.read_gexf(gexf_p)
    assert dg_gexf.directed
    assert dg_gexf.nodes["alice"]["role"] == "lead"
    assert dg_gexf.edges["alice", "bob"]["rel"] == "mentor"
    nx_gexf = nx.read_gexf(gexf_p)
    assert nx_gexf.has_edge("alice", "bob")

    # GML roundtrip + NetworkX read_gml
    gml_p = tmp_path / "net.gml"
    kg.write_gml(dg, gml_p)
    dg_gml = kg.read_gml(gml_p)
    assert dg_gml.directed
    assert dg_gml.nodes["alice"]["role"] == "lead"
    assert dg_gml.edge_weight("alice", "bob") == pytest.approx(2.5)
    nx_gml = nx.read_gml(gml_p)
    assert nx_gml.has_edge("alice", "bob")

    # Pajek roundtrip + NetworkX read_pajek
    net_p = tmp_path / "net.net"
    kg.write_pajek(dg, net_p)
    dg_pajek = kg.read_pajek(net_p)
    assert dg_pajek.directed
    assert dg_pajek.edge_weight("alice", "bob") == pytest.approx(2.5)
    nx_pajek = nx.read_pajek(net_p)
    assert nx_pajek.has_edge("alice", "bob")
