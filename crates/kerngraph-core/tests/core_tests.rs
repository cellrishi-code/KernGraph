use kerngraph_core::algorithms::{
    adamic_adar_index, all_pairs_shortest_path, all_simple_paths, articulation_points, astar_path,
    average_clustering, average_shortest_path_length, bellman_ford, betweenness_centrality, bfs,
    bipartite_maximum_matching, bridges, closeness_centrality, common_neighbors, complement_graph,
    compose_graphs, condensation, connected_components, connected_components_parallel, core_number,
    dag_ancestors, dag_descendants, dag_longest_path, dag_transitive_reduction, degree_centrality,
    density, dfs, diameter, dijkstra_path, dinic_max_flow, disjoint_union_graphs,
    edge_betweenness_centrality, ego_graph, eigenvector_centrality, eulerian_circuit, greedy_color,
    harmonic_centrality, has_cycle, has_eulerian_path, has_path, hits, induced_subgraph,
    intersection_graphs, is_bipartite, is_eulerian, is_forest, is_tree, jaccard_coefficient,
    k_shortest_paths, katz_centrality, kruskal_mst, label_propagation_communities,
    lexicographical_topological_sort, local_clustering_coefficients,
    local_clustering_coefficients_parallel, louvain_communities, minimum_cut, pagerank, pagerank_ex,
    pagerank_parallel, pagerank_parallel_ex, preferential_attachment, prim_mst, radius,
    resource_allocation_index, reverse_graph, single_source_shortest_path_lengths,
    strongly_connected_components, to_directed_graph, to_undirected_graph, topological_sort,
    total_triangles, transitivity, triangles, unweighted_shortest_path,
    weakly_connected_components,
};
use kerngraph_core::generators::{
    barabasi_albert_graph, complete_graph, cycle_graph, erdos_renyi_graph, gnm_random_graph,
    grid_2d_graph, karate_club_graph, path_graph, star_graph, stochastic_block_model,
    watts_strogatz_graph,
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

#[test]
fn similarity_hits_centrality_and_paths() {
    let mut g = MutableGraph::new(5, false).unwrap();
    g.add_edges_from([
        (n(0), n(1)),
        (n(0), n(2)),
        (n(1), n(2)),
        (n(1), n(3)),
        (n(2), n(3)),
        (n(3), n(4)),
    ])
    .unwrap();
    let csr = g.to_csr();

    // Common neighbors & link prediction
    assert_eq!(common_neighbors(&csr, n(0), n(3)).unwrap(), vec![n(1), n(2)]);
    let jc = jaccard_coefficient(&csr, Some(&[(n(0), n(3))])).unwrap();
    assert!((jc[0].2 - 2.0 / 3.0).abs() < 1e-9);
    let aa = adamic_adar_index(&csr, Some(&[(n(0), n(3))])).unwrap();
    assert!(aa[0].2 > 1.0);
    let ra = resource_allocation_index(&csr, Some(&[(n(0), n(3))])).unwrap();
    assert!((ra[0].2 - (1.0 / 3.0 + 1.0 / 3.0)).abs() < 1e-9);
    let pa = preferential_attachment(&csr, Some(&[(n(0), n(3))])).unwrap();
    assert_eq!(pa[0].2, 6);

    // Centralities
    let h = hits(&csr, 200, 1e-8, true).unwrap();
    assert!(h.converged);
    let hub_sum: f64 = h.hubs.iter().sum();
    assert!((hub_sum - 1.0).abs() < 1e-6);

    let eig = eigenvector_centrality(&csr, 200, 1e-8, false).unwrap();
    assert!(eig[1] > eig[4] && eig[3] > eig[4]);

    let katz = katz_centrality(&csr, 0.1, 1.0, 200, 1e-8, false, true).unwrap();
    assert!((katz.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-6);

    let harm = harmonic_centrality(&csr, true, Some(2));
    assert!(harm[3] > harm[4]);

    let eb = edge_betweenness_centrality(&csr, true, false, true, Some(2));
    assert_eq!(eb.len(), 6);
    assert!(eb.iter().any(|&(_, _, s)| s > 0.0));

    // Paths
    assert!(has_path(&csr, n(0), n(4)).unwrap());
    let ssl = single_source_shortest_path_lengths(&csr, n(0), Some(2)).unwrap();
    assert!(ssl.iter().all(|&(_, d)| d <= 2));

    let ksp = k_shortest_paths(&csr, n(0), n(4), 3, false).unwrap();
    assert_eq!(ksp.len(), 3);
    assert!((ksp[0].1 - 3.0).abs() < 1e-9);

    let simple = all_simple_paths(&csr, n(0), n(4), Some(4)).unwrap();
    assert!(simple.len() >= 3);
}

#[test]
fn cut_matching_dag_structure_operators_and_generators() {
    // Min-cut == Max-flow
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
    let (cut_val, part_s, part_t) = minimum_cut(&flow_g, n(0), n(3)).unwrap();
    assert!((cut_val - 15.0).abs() < 1e-9);
    assert!(part_s.contains(&n(0)));
    assert!(part_t.contains(&n(3)));

    // DAG helpers
    assert_eq!(dag_ancestors(&flow_g, n(2)).unwrap().len(), 2);
    assert_eq!(dag_descendants(&flow_g, n(0)).unwrap().len(), 3);
    let red = dag_transitive_reduction(&flow_g).unwrap();
    assert!(red.len() < 5);
    let lex = lexicographical_topological_sort(&flow_g).unwrap();
    assert_eq!(lex, vec![n(0), n(1), n(2), n(3)]);

    // Hopcroft-Karp bipartite matching on K_{2,2}
    let mut bp = MutableGraph::new(4, false).unwrap();
    bp.add_edges_from([(n(0), n(2)), (n(0), n(3)), (n(1), n(2)), (n(1), n(3))])
        .unwrap();
    let m = bipartite_maximum_matching(&bp, None).unwrap();
    assert_eq!(m.len(), 2);

    // Greedy color, tree/forest, Eulerian, condensation
    let col = greedy_color(&bp, "largest_first").unwrap();
    assert_ne!(col[0], col[2]);

    let tree = path_graph(5, false).unwrap();
    assert!(is_tree(&tree));
    assert!(is_forest(&tree));
    assert!(!is_eulerian(&tree));
    assert!(has_eulerian_path(&tree));

    let cyc = cycle_graph(5, false).unwrap();
    assert!(!is_tree(&cyc));
    assert!(is_eulerian(&cyc));
    let circ = eulerian_circuit(&cyc, None).unwrap();
    assert_eq!(circ.len(), 5);

    let mut dg = MutableGraph::new(4, true).unwrap();
    dg.add_edges_from([(n(0), n(1)), (n(1), n(0)), (n(1), n(2)), (n(2), n(3))])
        .unwrap();
    let (cond, n2s) = condensation(&dg).unwrap();
    assert_eq!(cond.node_count(), 3);
    assert_eq!(n2s[0], n2s[1]);

    // Operators
    let k3 = complete_graph(3, false).unwrap();
    let comp = complement_graph(&k3).unwrap();
    assert_eq!(comp.edge_count(), 0);
    let composed = compose_graphs(&tree, &cyc).unwrap();
    assert!(composed.edge_count() >= 5);
    let inter = intersection_graphs(&tree, &cyc).unwrap();
    assert_eq!(inter.edge_count(), 4);
    let dj = disjoint_union_graphs(&k3, &k3).unwrap();
    assert_eq!(dj.node_count(), 6);
    let rev = reverse_graph(&dg).unwrap();
    assert!(rev.has_edge(n(2), n(1)));
    let undir = to_undirected_graph(&dg).unwrap();
    assert!(!undir.is_directed());
    let dir = to_directed_graph(&k3).unwrap();
    assert!(dir.is_directed());
    assert_eq!(dir.edge_count(), 6);

    // Generators
    let er1 = erdos_renyi_graph(50, 0.2, 123, false).unwrap();
    let er2 = erdos_renyi_graph(50, 0.2, 123, false).unwrap();
    assert_eq!(er1.edge_count(), er2.edge_count());
    let gnm = gnm_random_graph(20, 30, 7, false).unwrap();
    assert_eq!(gnm.edge_count(), 30);
    let ba = barabasi_albert_graph(30, 3, 99).unwrap();
    assert_eq!(ba.node_count(), 30);
    let ws = watts_strogatz_graph(20, 4, 0.25, 11).unwrap();
    assert_eq!(ws.node_count(), 20);
    let sbm = stochastic_block_model(
        &[10, 10],
        &[vec![0.8, 0.05], vec![0.05, 0.8]],
        5,
        false,
    )
    .unwrap();
    assert_eq!(sbm.node_count(), 20);
    let star = star_graph(5).unwrap();
    assert_eq!(star.node_count(), 6);
    let grid = grid_2d_graph(3, 4, false).unwrap();
    assert_eq!(grid.node_count(), 12);
    assert_eq!(grid.edge_count(), 17);
    let kc = karate_club_graph().unwrap();
    assert_eq!(kc.node_count(), 34);
    assert_eq!(kc.edge_count(), 78);
}
