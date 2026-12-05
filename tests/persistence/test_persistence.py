import pytest

import kerngraph as kg


def test_save_load_and_mmap(tmp_path):
    g = kg.Graph()
    g.add_edges_from([("u0", "u1", 2.5), ("u1", "u2", 1.5), ("u3", "u4", 3.0)])
    path = tmp_path / "net.kg"
    g.save(path)

    loaded = kg.load(path)
    assert isinstance(loaded, kg.Graph)
    assert loaded.num_nodes == 5
    assert loaded.num_edges == 3
    assert loaded.edge_weight("u0", "u1") == pytest.approx(2.5)

    # CSR + mmap=True
    csr_path = tmp_path / "net_csr.kg"
    g.to_csr().save(csr_path)
    mm = kg.load(csr_path, mmap=True)
    assert isinstance(mm, kg.MmapGraph)
    assert mm.num_nodes == 5
    assert mm.num_edges == 3
    assert len(mm.connected_components()) == 2
    assert mm.memory_report()["edge_topology_bytes"] == 0
    del mm


def test_corruption_detected_and_strict_label_policy(tmp_path):
    g = kg.Graph()
    g.add_edge((1, 2), (3, 4))  # tuple keys aren't JSON object keys;Wait: JSON array handles tuples as lists!
    # Custom non-JSON-serializable object
    class CustomNode:
        pass

    g2 = kg.Graph()
    g2.add_edge(CustomNode(), CustomNode())
    with pytest.raises(TypeError):
        g2.save(tmp_path / "bad.kg", label_policy="strict")

    # Omit policy succeeds
    omit_path = tmp_path / "omit.kg"
    g2.save(omit_path, label_policy="omit")
    loaded_idx = kg.load(omit_path)
    assert isinstance(loaded_idx, kg.IndexedGraph)
    assert loaded_idx.num_edges == 1

    # Corrupt file bytes
    data = bytearray(omit_path.read_bytes())
    data[-1] ^= 0xFF
    omit_path.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        kg.load(omit_path)


def test_transaction_atomicity_and_wal(tmp_path):
    g = kg.Graph()
    g.add_edge("a", "b")

    # Exception inside transaction rolls back everything
    with pytest.raises(RuntimeError):
        with g.transaction() as tx:
            tx.add_edge("b", "c")
            raise RuntimeError("abort")
    assert g.num_edges == 1
    assert not g.has_node("c")

    # Valid WAL-backed transaction commits cleanly
    wal = tmp_path / "graph.wal"
    with g.transaction(wal_path=wal) as tx:
        tx.add_edge("b", "c")
        tx.add_edge("c", "d")
    assert g.num_edges == 3
    assert wal.exists()

    # Replay WAL on a fresh IndexedGraph containing ("a", "b") -> (0, 1)
    idx = kg.IndexedGraph(num_nodes=2, directed=False)
    idx.add_edge(0, 1)
    frames = idx.replay_wal(wal)
    assert frames == 1
    assert idx.num_edges == 3
