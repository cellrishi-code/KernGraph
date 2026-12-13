use std::fs::OpenOptions;
use std::io::Write;

use kerngraph_core::algorithms::{bfs, connected_components};
use kerngraph_core::{GraphView, MutableGraph, MutableMultiGraph, NodeId, PropertyValue};
use kerngraph_storage::{
    decode_snapshot, encode_csr_snapshot, export_csv, export_edgelist, export_gexf, export_gml,
    export_graphml, export_json, export_pajek, import_csv, import_edgelist,
    import_edgelist_labelled, import_graphml, import_json, import_pajek, load_snapshot,
    replay_wal, save_csr, save_multigraph, save_mutable, GraphTransaction, LoadedGraph,
    MmapCsrGraph, StorageError,
};

fn tmp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("kerngraph_test_{}_{name}", std::process::id()))
}

#[test]
fn roundtrip_csr_and_mutable_snapshots() {
    let mut g = MutableGraph::new(5, false).unwrap();
    g.add_weighted_edges_from([
        (NodeId(0), NodeId(1), 2.5),
        (NodeId(1), NodeId(2), 3.0),
        (NodeId(3), NodeId(4), 1.5),
    ])
    .unwrap();
    g.set_node_property(NodeId(0), "name", PropertyValue::Str("root".into()))
        .unwrap();

    let p_csr = tmp_path("csr.kg");
    let p_mut = tmp_path("mut.kg");
    let csr = g.to_csr();
    save_csr(&p_csr, &csr, "{\"tag\":\"csr\"}", Some(b"[\"a\",\"b\"]")).unwrap();
    save_mutable(&p_mut, &g, "{\"tag\":\"mut\"}", None).unwrap();

    match load_snapshot(&p_csr).unwrap() {
        LoadedGraph::Csr {
            graph,
            metadata,
            labels_blob,
        } => {
            assert_eq!(graph.node_count(), 5);
            assert_eq!(graph.edge_count(), 3);
            assert_eq!(graph.edge_weight(NodeId(0), NodeId(1)), Some(2.5));
            assert_eq!(metadata, "{\"tag\":\"csr\"}");
            assert_eq!(labels_blob.as_deref(), Some(b"[\"a\",\"b\"]".as_slice()));
        }
        _ => panic!("expected Csr snapshot"),
    }

    match load_snapshot(&p_mut).unwrap() {
        LoadedGraph::Mutable { graph, .. } => {
            assert_eq!(graph.node_count(), 5);
            assert_eq!(graph.edge_count(), 3);
            assert_eq!(
                graph.node_property(NodeId(0), "name"),
                Some(PropertyValue::Str("root".into()))
            );
        }
        _ => panic!("expected Mutable snapshot"),
    }

    let _ = std::fs::remove_file(&p_csr);
    let _ = std::fs::remove_file(&p_mut);
}

#[test]
fn corruption_and_version_validation() {
    let mut g = MutableGraph::new(3, false).unwrap();
    g.add_edge(NodeId(0), NodeId(1), None).unwrap();
    let csr = g.to_csr();
    let mut bytes = encode_csr_snapshot(&csr, "{}", None);

    // Corrupt payload byte
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(matches!(
        decode_snapshot(&bytes),
        Err(StorageError::ChecksumMismatch { .. })
    ));

    // Corrupt magic
    bytes[0] = b'X';
    assert!(matches!(
        decode_snapshot(&bytes),
        Err(StorageError::InvalidMagic)
    ));
}

#[test]
fn mmap_csr_reads_and_runs_algorithms() {
    let mut g = MutableGraph::new(6, false).unwrap();
    g.add_edges_from([
        (NodeId(0), NodeId(1)),
        (NodeId(1), NodeId(2)),
        (NodeId(2), NodeId(3)),
        (NodeId(4), NodeId(5)),
    ])
    .unwrap();
    let csr = g.to_csr();
    let p = tmp_path("mmap.kg");
    save_csr(&p, &csr, "{}", None).unwrap();

    let mmap_g = MmapCsrGraph::open(&p, true).unwrap();
    assert_eq!(mmap_g.node_count(), 6);
    assert_eq!(mmap_g.edge_count(), 4);
    assert!(mmap_g.is_zero_copy_aligned());

    let comps = connected_components(&mmap_g);
    assert_eq!(comps.len(), 2);
    let b = bfs(&mmap_g, NodeId(0)).unwrap();
    assert_eq!(b.distances[3], 3);

    drop(mmap_g);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn transaction_atomicity_and_wal_recovery() {
    let mut g = MutableGraph::new(4, false).unwrap();
    g.add_edge(NodeId(0), NodeId(1), None).unwrap();

    // Failing transaction must roll back completely
    {
        let mut tx = GraphTransaction::begin(&mut g);
        tx.add_edge(NodeId(1), NodeId(2), None);
        tx.remove_edge(NodeId(2), NodeId(3)); // does not exist -> fails commit
        assert!(tx.commit().is_err());
    }
    assert_eq!(g.edge_count(), 1);
    assert!(!g.has_edge(NodeId(1), NodeId(2)));

    // WAL-backed commit + interrupted tail recovery
    let wal = tmp_path("tx.wal");
    let _ = std::fs::remove_file(&wal);
    {
        let mut tx = GraphTransaction::with_wal(&mut g, &wal);
        tx.add_edge(NodeId(1), NodeId(2), Some(4.0));
        tx.set_node_property(NodeId(2), "score", PropertyValue::Int(42));
        tx.commit().unwrap();
    }
    // Append partial/interrupted frame to simulate crash mid-write
    {
        let mut f = OpenOptions::new().append(true).open(&wal).unwrap();
        f.write_all(b"KGWL\x20\x00\x00\x00\x11\x22\x33\x44partial")
            .unwrap();
    }

    let mut recovered = MutableGraph::new(4, false).unwrap();
    recovered.add_edge(NodeId(0), NodeId(1), None).unwrap();
    let frames = replay_wal(&wal, &mut recovered).unwrap();
    assert_eq!(frames, 1);
    assert_eq!(recovered.edge_count(), 2);
    assert_eq!(recovered.edge_weight(NodeId(1), NodeId(2)), Some(4.0));
    assert_eq!(
        recovered.node_property(NodeId(2), "score"),
        Some(PropertyValue::Int(42))
    );

    let _ = std::fs::remove_file(&wal);
}

#[test]
fn native_csv_and_json_roundtrip() {
    let mut g = MutableGraph::new(4, false).unwrap();
    g.add_weighted_edges_from([
        (NodeId(0), NodeId(1), 2.5),
        (NodeId(1), NodeId(2), 1.0),
        (NodeId(2), NodeId(3), 4.0),
    ])
    .unwrap();

    let csv_p = tmp_path("edges.csv");
    export_csv(&g, &csv_p, true).unwrap();
    let g_csv = import_csv(&csv_p, false, true).unwrap();
    assert_eq!(g_csv.node_count(), 4);
    assert_eq!(g_csv.edge_count(), 3);
    assert_eq!(g_csv.edge_weight(NodeId(0), NodeId(1)), Some(2.5));

    let json_p = tmp_path("graph.json");
    export_json(&g, &json_p).unwrap();
    let g_json = import_json(&json_p).unwrap();
    assert_eq!(g_json.node_count(), 4);
    assert_eq!(g_json.edge_count(), 3);
    assert_eq!(g_json.edge_weight(NodeId(2), NodeId(3)), Some(4.0));

    let _ = std::fs::remove_file(&csv_p);
    let _ = std::fs::remove_file(&json_p);
}

#[test]
fn native_edgelist_and_graphml_roundtrip() {
    let mut g = MutableGraph::new(4, true).unwrap();
    g.add_weighted_edges_from([
        (NodeId(0), NodeId(1), 3.5),
        (NodeId(1), NodeId(2), 1.0),
        (NodeId(2), NodeId(3), 2.25),
    ])
    .unwrap();

    let el_p = tmp_path("graph.edgelist");
    export_edgelist(&g, &el_p, true).unwrap();
    let g_el = import_edgelist(&el_p, true).unwrap();
    assert_eq!(g_el.edge_count(), 3);
    assert_eq!(g_el.edge_weight(NodeId(0), NodeId(1)), Some(3.5));

    std::fs::write(&el_p, "# comment\nalice bob 2.0\nbob carol\n").unwrap();
    let (g_lbl, labels) = import_edgelist_labelled(&el_p, false).unwrap();
    assert_eq!(labels, vec!["alice", "bob", "carol"]);
    assert_eq!(g_lbl.edge_count(), 2);

    let xml_p = tmp_path("graph.graphml");
    let node_labels = vec!["n0".into(), "n1".into(), "n2".into(), "n3".into()];
    export_graphml(&g, &xml_p, Some(&node_labels)).unwrap();
    let (g_xml, parsed_labels) = import_graphml(&xml_p).unwrap();
    assert!(g_xml.is_directed());
    assert_eq!(g_xml.node_count(), 4);
    assert_eq!(g_xml.edge_count(), 3);
    assert_eq!(parsed_labels, node_labels);
    assert_eq!(g_xml.edge_weight(NodeId(0), NodeId(1)), Some(3.5));

    let _ = std::fs::remove_file(&el_p);
    let _ = std::fs::remove_file(&xml_p);
}

#[test]
fn multigraph_and_ext_formats_roundtrip() {
    let mut mg = MutableMultiGraph::new(3, true).unwrap();
    let k0 = mg.add_edge_with_key(NodeId(0), NodeId(1), None, Some(2.5)).unwrap();
    let k1 = mg.add_edge_with_key(NodeId(0), NodeId(1), Some(5), Some(4.0)).unwrap();
    assert_eq!(k0, 0);
    assert_eq!(k1, 5);
    assert_eq!(mg.edge_count(), 2);

    let p_mg = tmp_path("multi.kg");
    save_multigraph(&p_mg, &mg, "{\"multi\":true}", Some(b"[\"a\",\"b\",\"c\"]")).unwrap();
    match load_snapshot(&p_mg).unwrap() {
        LoadedGraph::Multi { graph, labels_blob, .. } => {
            assert_eq!(graph.node_count(), 3);
            assert_eq!(graph.edge_count(), 2);
            assert_eq!(graph.edge_weight_key(NodeId(0), NodeId(1), 0), Some(2.5));
            assert_eq!(graph.edge_weight_key(NodeId(0), NodeId(1), 5), Some(4.0));
            assert!(labels_blob.is_some());
        }
        _ => panic!("expected Multi snapshot"),
    }

    let mut simple_g = MutableGraph::new(3, true).unwrap();
    simple_g.add_edge(NodeId(0), NodeId(1), Some(2.5)).unwrap();
    simple_g.add_edge(NodeId(1), NodeId(2), Some(4.0)).unwrap();
    let gexf_p = tmp_path("out.gexf");
    let gml_p = tmp_path("out.gml");
    let net_p = tmp_path("out.net");
    let lbls = vec!["a".into(), "b".into(), "c".into()];
    export_gexf(&simple_g, &gexf_p, Some(&lbls)).unwrap();
    export_gml(&simple_g, &gml_p, Some(&lbls)).unwrap();
    export_pajek(&simple_g, &net_p, Some(&lbls)).unwrap();
    let (pajek_g, pajek_lbls) = import_pajek(&net_p).unwrap();
    assert_eq!(pajek_g.node_count(), 3);
    assert_eq!(pajek_g.edge_count(), 2);
    assert_eq!(pajek_lbls, lbls);

    let _ = std::fs::remove_file(&p_mg);
    let _ = std::fs::remove_file(&gexf_p);
    let _ = std::fs::remove_file(&gml_p);
    let _ = std::fs::remove_file(&net_p);
}
