use std::collections::{HashMap, VecDeque};

use kerngraph_core::{GraphView, NodeId};

/// Sampling strategy for large-graph visualization preprocessing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplingStrategy {
    DegreeWeighted,
    SnowballBfs,
    Uniform,
}

/// Render-ready graph summary produced by sampling, filtering, or aggregation in Rust.
///
/// Preserves original `NodeId` identity (or community supernode IDs when aggregated).
#[derive(Clone, Debug)]
pub struct PreparedGraph {
    pub nodes: Vec<NodeId>,
    pub edges: Vec<(NodeId, NodeId, f64)>,
    pub node_weights: Vec<f64>,
    pub communities: Option<Vec<u32>>,
    pub is_sampled: bool,
    pub is_aggregated: bool,
    pub original_node_count: usize,
    pub original_edge_count: usize,
}

/// Community supernode summary for progressive drill-down.
#[derive(Clone, Debug)]
pub struct CommunityAggregate {
    pub supernodes: Vec<u32>,
    pub supernode_sizes: Vec<usize>,
    pub superedges: Vec<(u32, u32, f64)>,
    pub node_to_community: Vec<u32>,
}

/// Fast deterministic label-propagation community detection on any `GraphView`.
pub fn detect_communities<G: GraphView>(graph: &G, max_iter: usize) -> Vec<u32> {
    let n = graph.node_capacity();
    let mut labels: Vec<u32> = (0..n as u32).collect();
    let mut freq: HashMap<u32, f64> = HashMap::new();

    for _ in 0..max_iter {
        let mut changed = false;
        for u_idx in 0..n {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            freq.clear();
            graph.visit_out_neighbors(u, |v, w| {
                let lbl = labels[v.as_usize()];
                *freq.entry(lbl).or_insert(0.0) += w.abs().max(1.0);
            });
            if let Some((&best_lbl, _)) = freq
                .iter()
                .max_by(|(la, ca), (lb, cb)| ca.total_cmp(cb).then_with(|| lb.cmp(la)))
            {
                if best_lbl != labels[u_idx] {
                    labels[u_idx] = best_lbl;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    labels
}

/// Samples up to `max_nodes` and `max_edges` while preserving original `NodeId` identity.
pub fn sample_graph<G: GraphView>(
    graph: &G,
    max_nodes: usize,
    max_edges: usize,
    strategy: SamplingStrategy,
) -> PreparedGraph {
    let n_cap = graph.node_capacity();
    let active_nodes: Vec<NodeId> = (0..n_cap)
        .filter_map(|i| {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                Some(u)
            } else {
                None
            }
        })
        .collect();

    let orig_n = active_nodes.len();
    let orig_e = graph.edge_count();
    let target_n = max_nodes.min(orig_n);

    let selected_nodes: Vec<NodeId> = if orig_n <= target_n {
        active_nodes
    } else {
        match strategy {
            SamplingStrategy::DegreeWeighted => {
                let mut scored: Vec<(usize, NodeId)> = active_nodes
                    .into_iter()
                    .map(|u| (graph.out_degree(u) + graph.in_degree(u), u))
                    .collect();
                scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                scored.into_iter().take(target_n).map(|(_, u)| u).collect()
            }
            SamplingStrategy::SnowballBfs => {
                let mut visited = vec![false; n_cap];
                let mut selected = Vec::with_capacity(target_n);
                let mut queue = VecDeque::new();
                // Pick highest-degree seed
                let seed = active_nodes
                    .iter()
                    .copied()
                    .max_by_key(|&u| graph.out_degree(u))
                    .unwrap();
                visited[seed.as_usize()] = true;
                queue.push_back(seed);
                while selected.len() < target_n {
                    if let Some(u) = queue.pop_front() {
                        selected.push(u);
                        graph.visit_out_neighbors(u, |v, _| {
                            let vi = v.as_usize();
                            if !visited[vi] {
                                visited[vi] = true;
                                queue.push_back(v);
                            }
                        });
                    } else if let Some(&next_seed) = active_nodes
                        .iter()
                        .find(|&&u| !visited[u.as_usize()])
                    {
                        visited[next_seed.as_usize()] = true;
                        queue.push_back(next_seed);
                    } else {
                        break;
                    }
                }
                selected
            }
            SamplingStrategy::Uniform => {
                let step = (orig_n as f64) / (target_n.max(1) as f64);
                (0..target_n)
                    .map(|i| active_nodes[((i as f64) * step) as usize])
                    .collect()
            }
        }
    };

    let mut in_sample = vec![false; n_cap];
    for &u in &selected_nodes {
        in_sample[u.as_usize()] = true;
    }

    let mut edges = Vec::new();
    for &u in &selected_nodes {
        graph.visit_out_neighbors(u, |v, w| {
            if in_sample[v.as_usize()] && (graph.is_directed() || u.0 <= v.0) {
                edges.push((u, v, w));
            }
        });
    }
    if edges.len() > max_edges {
        edges.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        edges.truncate(max_edges);
    }

    let node_weights: Vec<f64> = selected_nodes
        .iter()
        .map(|&u| (graph.out_degree(u) as f64).max(1.0))
        .collect();

    PreparedGraph {
        is_sampled: selected_nodes.len() < orig_n || edges.len() < orig_e,
        is_aggregated: false,
        nodes: selected_nodes,
        edges,
        node_weights,
        communities: None,
        original_node_count: orig_n,
        original_edge_count: orig_e,
    }
}

/// Aggregates a graph by detected communities into supernodes and weighted super-edges.
pub fn aggregate_by_community<G: GraphView>(graph: &G, max_iter: usize) -> CommunityAggregate {
    let raw_labels = detect_communities(graph, max_iter);
    let n = graph.node_capacity();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut supernodes = Vec::new();
    let mut supernode_sizes = Vec::new();
    let mut node_to_community = vec![u32::MAX; n];

    for i in 0..n {
        let u = NodeId(i as u32);
        if !graph.has_node(u) {
            continue;
        }
        let raw = raw_labels[i];
        let cid = if let Some(&existing) = remap.get(&raw) {
            existing
        } else {
            let next_id = supernodes.len() as u32;
            remap.insert(raw, next_id);
            supernodes.push(next_id);
            supernode_sizes.push(0);
            next_id
        };
        node_to_community[i] = cid;
        supernode_sizes[cid as usize] += 1;
    }

    let mut edge_weights: HashMap<(u32, u32), f64> = HashMap::new();
    for i in 0..n {
        let u = NodeId(i as u32);
        if !graph.has_node(u) {
            continue;
        }
        let cu = node_to_community[i];
        graph.visit_out_neighbors(u, |v, w| {
            let cv = node_to_community[v.as_usize()];
            if cu == cv || (!graph.is_directed() && cu > cv) {
                return;
            }
            *edge_weights.entry((cu, cv)).or_insert(0.0) += w;
        });
    }

    let mut superedges: Vec<(u32, u32, f64)> = edge_weights
        .into_iter()
        .map(|((a, b), w)| (a, b, w))
        .collect();
    superedges.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));

    CommunityAggregate {
        supernodes,
        supernode_sizes,
        superedges,
        node_to_community,
    }
}

/// Level-of-detail selection: selects high-degree overview nodes plus optional local focus neighborhood.
pub fn lod_select<G: GraphView>(
    graph: &G,
    max_nodes: usize,
    max_edges: usize,
    focus_node: Option<NodeId>,
) -> PreparedGraph {
    if let Some(focus) = focus_node {
        if graph.has_node(focus) {
            let n_cap = graph.node_capacity();
            let mut selected = Vec::new();
            let mut seen = vec![false; n_cap];
            let mut queue = VecDeque::new();
            seen[focus.as_usize()] = true;
            queue.push_back(focus);
            while selected.len() < max_nodes {
                if let Some(u) = queue.pop_front() {
                    selected.push(u);
                    graph.visit_out_neighbors(u, |v, _| {
                        let vi = v.as_usize();
                        if !seen[vi] {
                            seen[vi] = true;
                            queue.push_back(v);
                        }
                    });
                } else {
                    break;
                }
            }
            let mut edges = Vec::new();
            for &u in &selected {
                graph.visit_out_neighbors(u, |v, w| {
                    if seen[v.as_usize()] && (graph.is_directed() || u.0 <= v.0) {
                        edges.push((u, v, w));
                    }
                });
            }
            edges.truncate(max_edges);
            let node_weights = selected
                .iter()
                .map(|&u| (graph.out_degree(u) as f64).max(1.0))
                .collect();
            return PreparedGraph {
                is_sampled: selected.len() < graph.node_count() || edges.len() < graph.edge_count(),
                is_aggregated: false,
                nodes: selected,
                edges,
                node_weights,
                communities: None,
                original_node_count: graph.node_count(),
                original_edge_count: graph.edge_count(),
            };
        }
    }
    sample_graph(graph, max_nodes, max_edges, SamplingStrategy::DegreeWeighted)
}

/// Computes quadratic Bezier midpoint offsets for lightweight edge bundling.
pub fn edge_bundle_controls(
    positions: &[[f64; 2]],
    edges: &[(usize, usize)],
    strength: f64,
) -> Vec<[f64; 2]> {
    if positions.is_empty() {
        return Vec::new();
    }
    let cx = positions.iter().map(|p| p[0]).sum::<f64>() / (positions.len() as f64);
    let cy = positions.iter().map(|p| p[1]).sum::<f64>() / (positions.len() as f64);
    let s = strength.clamp(0.0, 1.0);
    edges
        .iter()
        .map(|&(u, v)| {
            let mx = 0.5 * (positions[u][0] + positions[v][0]);
            let my = 0.5 * (positions[u][1] + positions[v][1]);
            [mx + s * (cx - mx), my + s * (cy - my)]
        })
        .collect()
}
