use kerngraph_core::algorithms::{
    all_pairs_shortest_path, articulation_points, astar_path, average_clustering,
    average_shortest_path_length, bellman_ford, betweenness_centrality, bfs, bridges,
    closeness_centrality, connected_components, connected_components_parallel, core_number,
    dag_longest_path, degree_centrality, density, dfs, diameter, dijkstra_path, dinic_max_flow,
    ego_graph, has_cycle, induced_subgraph, is_bipartite, kruskal_mst,
    label_propagation_communities, local_clustering_coefficients,
    local_clustering_coefficients_parallel, louvain_communities, pagerank, pagerank_ex,
    pagerank_parallel, pagerank_parallel_ex, prim_mst, radius, strongly_connected_components,
    topological_sort, total_triangles, transitivity, triangles, unweighted_shortest_path,
    weakly_connected_components,
};
use kerngraph_core::{
    CompactBitset, GraphError, GraphView, MutableGraph, NodeId, PartitionMetadata, PropertyValue,
    TraversalWorkspace,
};
use proptest::prelude::*;

fn n(id: u32) -> NodeId {
    NodeId(id)
}

#[test]
fn mutable_and_csr_basic_ops() {
    let mut g = MutableGraph::new(5, false).unwrap();
    g.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(2), n(3)), (n(0), n(0))])
        .unwrap();
    assert_eq!(g.node_count(), 5);
    assert_eq!(g.edge_count(), 4);
    assert!(g.has_edge(n(0), n(1)));
    assert!(g.has_edge(n(1), n(0)));
    assert!(g.has_edge(n(0), n(0)));

    let csr = g.to_csr();
    assert_eq!(csr.node_count(), 5);
    assert_eq!(csr.edge_count(), 4);
    assert_eq!(csr.out_degree(n(1)), 2);

    let report_m = g.memory_report();
    let report_c = csr.memory_report();
    assert!(report_c.total_allocated_bytes > 0);
    assert!(report_c.edge_properties_bytes == 0);
    assert!(report_m.total_allocated_bytes >= report_c.total_allocated_bytes);
}

#[test]
fn tombstones_and_compaction() {
    let mut g = MutableGraph::new(100, false).unwrap();
    let edges: Vec<(NodeId, NodeId)> = (1..90).map(|i| (n(0), n(i))).collect();
    g.add_edges_from(edges).unwrap();
    assert_eq!(g.edge_count(), 89);

    for i in 1..40 {
        g.remove_edge(n(0), n(i)).unwrap();
    }
    assert_eq!(g.edge_count(), 50);
    assert!(g.tombstone_count() > 0);

    let stats = g.compact();
    assert!(stats.tombstones_removed > 0);
    assert_eq!(g.tombstone_count(), 0);
    assert_eq!(g.out_degree(n(0)), 50);
}

#[test]
fn traversal_and_shortest_paths() {
    let mut g = MutableGraph::new(6, true).unwrap();
    g.add_weighted_edges_from([
        (n(0), n(1), 2.0),
        (n(0), n(2), 5.0),
        (n(1), n(2), 1.0),
        (n(1), n(3), 4.0),
        (n(2), n(3), 1.0),
        (n(3), n(4), 3.0),
    ])
    .unwrap();
    let csr = g.to_csr();

    let bfs_res = bfs(&csr, n(0)).unwrap();
    assert_eq!(bfs_res.order[0], n(0));
    assert_eq!(bfs_res.distances[3], 2);
    assert_eq!(bfs_res.distances[5], u32::MAX);

    let dfs_res = dfs(&csr, n(0)).unwrap();
    assert_eq!(dfs_res.order.len(), 5);

    let mut ws = TraversalWorkspace::new();
    let upath = unweighted_shortest_path(&csr, n(0), n(4), &mut ws)
        .unwrap()
        .unwrap();
    assert_eq!(upath.len(), 4);

    let (dist, path) = dijkstra_path(&csr, n(0), n(4)).unwrap().unwrap();
    assert!((dist - 7.0).abs() < 1e-9);
    assert_eq!(path, vec![n(0), n(1), n(2), n(3), n(4)]);

    let bf = bellman_ford(&csr, n(0)).unwrap();
    assert!((bf.distances[4] - 7.0).abs() < 1e-9);
}

#[test]
fn bellman_ford_detects_negative_cycle() {
    let mut g = MutableGraph::new(3, true).unwrap();
    g.add_weighted_edges_from([
        (n(0), n(1), 1.0),
        (n(1), n(2), -3.0),
        (n(2), n(0), 1.0),
    ])
    .unwrap();
    assert_eq!(bellman_ford(&g, n(0)), Err(GraphError::NegativeCycle));
}

#[test]
fn connectivity_and_scc() {
    let mut u = MutableGraph::new(6, false).unwrap();
    u.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(3), n(4))])
        .unwrap();
    let comps = connected_components(&u);
    assert_eq!(comps.len(), 3);

    let mut d = MutableGraph::new(5, true).unwrap();
    d.add_edges_from([
        (n(0), n(1)),
        (n(1), n(2)),
        (n(2), n(0)),
        (n(2), n(3)),
        (n(3), n(4)),
    ])
    .unwrap();
    let wcc = weakly_connected_components(&d);
    assert_eq!(wcc.len(), 1);
    let scc = strongly_connected_components(&d);
    assert_eq!(scc.len(), 3);
}

#[test]
fn centrality_algorithms_consistency() {
    let mut g = MutableGraph::new(5, false).unwrap();
    // Star graph centered at 0
    g.add_edges_from([(n(0), n(1)), (n(0), n(2)), (n(0), n(3)), (n(0), n(4))])
        .unwrap();
    let csr = g.to_csr();

    let pr_seq = pagerank(&csr, 0.85, 200, 1e-8);
    let pr_par = pagerank_parallel(&csr, 0.85, 200, 1e-8, Some(2));
    assert!(pr_seq.converged);
    assert!(pr_par.converged);
    for i in 0..5 {
        assert!((pr_seq.scores[i] - pr_par.scores[i]).abs() < 1e-7);
    }
    assert!(pr_seq.scores[0] > pr_seq.scores[1]);

    let dc = degree_centrality(&csr);
    assert!((dc[0] - 1.0).abs() < 1e-9);

    let cc_seq = closeness_centrality(&csr, false, None);
    let cc_par = closeness_centrality(&csr, true, Some(2));
    assert!((cc_seq[0] - 1.0).abs() < 1e-9);
    assert!((cc_seq[0] - cc_par[0]).abs() < 1e-9);

    let bc_seq = betweenness_centrality(&csr, true, false, false, None);
    let bc_par = betweenness_centrality(&csr, true, false, true, Some(2));
    assert!((bc_seq[0] - 1.0).abs() < 1e-9);
    assert!((bc_seq[0] - bc_par[0]).abs() < 1e-9);
    assert!((bc_seq[1]).abs() < 1e-9);
}

#[test]
fn mst_dag_and_structure() {
    let mut g = MutableGraph::new(4, false).unwrap();
    g.add_weighted_edges_from([
        (n(0), n(1), 1.0),
        (n(1), n(2), 2.0),
        (n(0), n(2), 10.0),
        (n(2), n(3), 3.0),
    ])
    .unwrap();
    let kruskal = kruskal_mst(&g).unwrap();
    let prim = prim_mst(&g).unwrap();
    assert!((kruskal.total_weight - 6.0).abs() < 1e-9);
    assert!((prim.total_weight - 6.0).abs() < 1e-9);

    // Triangle + bridge to node 3
    let mut g2 = MutableGraph::new(4, false).unwrap();
    g2.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(0), n(2)), (n(2), n(3))])
        .unwrap();
    let b = bridges(&g2).unwrap();
    assert_eq!(b, vec![(n(2), n(3))]);
    let arts = articulation_points(&g2).unwrap();
    assert_eq!(arts, vec![n(2)]);
    let clust = local_clustering_coefficients(&g2);
    assert!((clust[0] - 1.0).abs() < 1e-9);
    assert!(average_clustering(&g2) > 0.5);

    let mut dag = MutableGraph::new(4, true).unwrap();
    dag.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(0), n(3))])
        .unwrap();
    assert!(!has_cycle(&dag));
    let topo = topological_sort(&dag).unwrap();
    assert_eq!(topo[0], n(0));
    dag.add_edge(n(2), n(0), None).unwrap();
    assert!(has_cycle(&dag));
    assert_eq!(topological_sort(&dag), Err(GraphError::CycleDetected));
}

#[test]
fn properties_bitset_and_partition_metadata() {
    let mut bs = CompactBitset::new(130);
    bs.set(5);
    bs.set(129);
    assert_eq!(bs.count_ones(), 2);
    let ones: Vec<usize> = bs.iter_ones().collect();
    assert_eq!(ones, vec![5, 129]);

    let mut g = MutableGraph::new(4, false).unwrap();
    g.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(2), n(3))])
        .unwrap();
    g.set_node_property(n(0), "label", PropertyValue::Str("alpha".into()))
        .unwrap();
    assert_eq!(
        g.node_property(n(0), "label"),
        Some(PropertyValue::Str("alpha".into()))
    );

    let pm = PartitionMetadata::range_partition(4, 2);
    assert_eq!(pm.count_cut_edges(&g), 1);
}

proptest! {
    #[test]
    fn prop_mutable_matches_csr_components_and_bfs(
        num_nodes in 1usize..30,
        edges in prop::collection::vec((0u32..30, 0u32..30), 0..60)
    ) {
        let mut g = MutableGraph::new(num_nodes, false).unwrap();
        let valid_edges: Vec<(NodeId, NodeId)> = edges
            .into_iter()
            .map(|(u, v)| (n(u % num_nodes as u32), n(v % num_nodes as u32)))
            .collect();
        g.add_edges_from(valid_edges).unwrap();
        let csr = g.to_csr();

        let comps_m = connected_components(&g);
        let comps_c = connected_components(&csr);
        prop_assert_eq!(comps_m.len(), comps_c.len());

        let bfs_m = bfs(&g, n(0)).unwrap();
        let bfs_c = bfs(&csr, n(0)).unwrap();
        prop_assert_eq!(bfs_m.distances, bfs_c.distances);
    }
}

#[test]
fn triangles_kcore_density_bipartite_and_subgraphs() {
    // 4-clique + tail edge (3-4)
    let mut g = MutableGraph::new(5, false).unwrap();
    g.add_edges_from([
        (n(0), n(1)),
        (n(0), n(2)),
        (n(0), n(3)),
        (n(1), n(2)),
        (n(1), n(3)),
        (n(2), n(3)),
        (n(3), n(4)),
    ])
    .unwrap();
    let csr = g.to_csr();
    assert!(csr.is_sorted());

    let tris = triangles(&csr).unwrap();
    assert_eq!(tris, vec![3, 3, 3, 3, 0]);
    assert_eq!(total_triangles(&csr).unwrap(), 4);
    assert!(transitivity(&csr).unwrap() > 0.7);
    assert!((density(&csr) - 0.7).abs() < 1e-9);

    let cores = core_number(&csr);
    assert_eq!(cores, vec![3, 3, 3, 3, 1]);

    // Not bipartite (has triangle)
    assert!(is_bipartite(&csr).is_none());

    // Bipartite C4 cycle
    let mut c4 = MutableGraph::new(4, false).unwrap();
    c4.add_edges_from([(n(0), n(1)), (n(1), n(2)), (n(2), n(3)), (n(3), n(0))])
        .unwrap();
    let colors = is_bipartite(&c4).unwrap();
    assert_ne!(colors[0], colors[1]);
    assert_eq!(colors[0], colors[2]);

    // Subgraph & ego graph
    let (sub, kept) = induced_subgraph(&csr, &[n(0), n(1), n(2)]).unwrap();
    assert_eq!(kept.len(), 3);
    assert_eq!(sub.edge_count(), 3);
    let (ego, ego_nodes) = ego_graph(&csr, n(4), 1).unwrap();
    assert_eq!(ego_nodes.len(), 2);
    assert_eq!(ego.edge_count(), 1);
}

#[test]
fn apsp_astar_flow_communities_dag_and_parallel() {
    let mut g = MutableGraph::new(6, false).unwrap();
    g.add_edges_from([
        (n(0), n(1)),
        (n(1), n(2)),
        (n(0), n(2)),
        (n(2), n(3)),
        (n(3), n(4)),
        (n(4), n(5)),
        (n(3), n(5)),
    ])
    .unwrap();
    let csr = g.to_csr();

    let apsp = all_pairs_shortest_path(&csr, false, true, Some(2));
    assert_eq!(apsp[0][5], 3.0);
    assert_eq!(diameter(&csr, false, None), 3);
    assert_eq!(radius(&csr, false, None), 2);
    assert!(average_shortest_path_length(&csr, false, true, Some(2)) > 1.5);

    let (a_dist, a_path) = astar_path(&csr, n(0), n(5), |_| 0.0).unwrap().unwrap();
    assert!((a_dist - 3.0).abs() < 1e-9);
    assert_eq!(a_path.len(), 4);

    let par_cc = connected_components_parallel(&csr, Some(2));
    assert_eq!(par_cc.len(), 1);
    assert_eq!(par_cc[0].len(), 6);

    let par_clust = local_clustering_coefficients_parallel(&csr, Some(2));
    let seq_clust = local_clustering_coefficients(&csr);
    for (a, b) in par_clust.iter().zip(seq_clust.iter()) {
        assert!((a - b).abs() < 1e-9);
    }

    let (comms, q) = louvain_communities(&csr, 1.0, 20);
    assert!(!comms.is_empty());
    assert!(q > 0.0);
    let lpa = label_propagation_communities(&csr, 10);
    assert!(!lpa.is_empty());

    // Directed flow & DAG longest path
    let mut flow_g = MutableGraph::new(4, true).unwrap();
    flow_g
        .add_weighted_edges_from([
            (n(0), n(1), 10.0),
            (n(0), n(2), 5.0),
            (n(1), n(2), 15.0),
            (n(1), n(3), 10.0),
            (n(2), n(3), 10.0),
        ])
        .unwrap();
    let mf = dinic_max_flow(&flow_g, n(0), n(3)).unwrap();
    assert!((mf - 15.0).abs() < 1e-9);

    let (lp_w, lp_path) = dag_longest_path(&flow_g).unwrap();
    assert!((lp_w - 35.0).abs() < 1e-9);
    assert_eq!(lp_path, vec![n(0), n(1), n(2), n(3)]);

    // Weighted & personalized PageRank parity (seq vs parallel)
    let pers = vec![1.0, 0.0, 0.0, 0.0];
    let pr_s = pagerank_ex(&flow_g, 0.85, 100, 1e-8, true, Some(&pers));
    let pr_p = pagerank_parallel_ex(&flow_g, 0.85, 100, 1e-8, true, Some(&pers), Some(2));
    for i in 0..4 {
        assert!((pr_s.scores[i] - pr_p.scores[i]).abs() < 1e-6);
    }
}
