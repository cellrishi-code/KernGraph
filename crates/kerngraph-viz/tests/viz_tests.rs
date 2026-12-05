use kerngraph_core::{MutableGraph, NodeId};
use kerngraph_viz::{
    aggregate_by_community, compute_layout, lod_select, sample_graph, LayoutConfig, LayoutKind,
    SamplingStrategy,
};

#[test]
fn all_layouts_produce_finite_coordinates() {
    let mut g = MutableGraph::new(12, false).unwrap();
    for i in 0..11 {
        g.add_edge(NodeId(i), NodeId(i + 1), None).unwrap();
    }
    g.add_edge(NodeId(0), NodeId(5), None).unwrap();

    let kinds = [
        LayoutKind::ForceDirected,
        LayoutKind::FruchtermanReingold,
        LayoutKind::Spring,
        LayoutKind::Circular,
        LayoutKind::Spectral,
        LayoutKind::Hierarchical,
        LayoutKind::Community,
    ];
    for kind in kinds {
        let res = compute_layout(
            &g,
            LayoutConfig {
                kind,
                iterations: 30,
                seed: 7,
                approx_threshold: 400,
            },
        )
        .unwrap();
        assert_eq!(res.node_ids.len(), 12);
        assert_eq!(res.positions.len(), 12);
        for [x, y] in res.positions {
            assert!(x.is_finite() && y.is_finite());
        }
    }
}

#[test]
fn large_graph_approx_flag_sampling_and_aggregation() {
    let mut g = MutableGraph::new(500, false).unwrap();
    let mut edges = Vec::new();
    for i in 0..499 {
        edges.push((NodeId(i), NodeId(i + 1)));
    }
    // Create two dense clusters
    for i in 0..20 {
        for j in (i + 1)..20 {
            edges.push((NodeId(i), NodeId(j)));
        }
    }
    g.add_edges_from(edges).unwrap();

    let res = compute_layout(
        &g,
        LayoutConfig {
            kind: LayoutKind::ForceDirected,
            iterations: 15,
            seed: 1,
            approx_threshold: 100,
        },
    )
    .unwrap();
    assert!(res.metadata.is_approximate);

    let sampled = sample_graph(&g, 50, 100, SamplingStrategy::DegreeWeighted);
    assert_eq!(sampled.nodes.len(), 50);
    assert!(sampled.is_sampled);

    let agg = aggregate_by_community(&g, 10);
    assert!(!agg.supernodes.is_empty());
    assert!(agg.supernodes.len() < 500);

    let lod = lod_select(&g, 30, 60, Some(NodeId(0)));
    assert_eq!(lod.nodes.len(), 30);
    assert!(lod.nodes.contains(&NodeId(0)));
}
