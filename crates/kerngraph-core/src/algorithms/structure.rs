use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

/// Computes local clustering coefficient for every node slot (`0.0` for degree < 2 or inactive).
///
/// For undirected graphs: `2 * triangles(u) / (deg(u) * (deg(u) - 1))`.
/// For directed graphs: `triangles(u) / (deg_total(u) * (deg_total(u) - 1))` over out-neighbors.
pub fn local_clustering_coefficients<G: GraphView>(graph: &G) -> Vec<f64> {
    let n = graph.node_capacity();
    let mut coeffs = vec![0.0; n];
    let mut mark = vec![u32::MAX; n];

    let mut nbrs: Vec<NodeId> = Vec::new();
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        nbrs.clear();
        graph.visit_out_neighbors(u, |v, _| {
            if v != u {
                nbrs.push(v);
            }
        });
        nbrs.sort_unstable();
        nbrs.dedup();

        let k = nbrs.len();
        if k < 2 {
            continue;
        }
        let tag = u_idx as u32;
        for &v in &nbrs {
            mark[v.as_usize()] = tag;
        }

        let mut links = 0usize;
        for &v in &nbrs {
            graph.visit_out_neighbors(v, |w, _| {
                if w != v && mark[w.as_usize()] == tag {
                    links += 1;
                }
            });
        }

        // For undirected graphs each triangle edge (v, w) was counted twice (from v and from w)
        let denom = (k * (k - 1)) as f64;
        coeffs[u_idx] = (links as f64) / denom;
    }
    coeffs
}

/// Computes the average clustering coefficient across all active nodes.
pub fn average_clustering<G: GraphView>(graph: &G) -> f64 {
    let active = graph.node_count();
    if active == 0 {
        return 0.0;
    }
    let coeffs = local_clustering_coefficients(graph);
    let mut sum = 0.0;
    for i in 0..graph.node_capacity() {
        if graph.has_node(NodeId(i as u32)) {
            sum += coeffs[i];
        }
    }
    sum / (active as f64)
}

/// Finds all bridges in an undirected graph using iterative Tarjan's algorithm.
pub fn bridges<G: GraphView>(graph: &G) -> Result<Vec<(NodeId, NodeId)>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let (bridges, _) = tarjan_undirected(graph);
    Ok(bridges)
}

/// Finds all articulation points (cut vertices) in an undirected graph using iterative Tarjan's algorithm.
pub fn articulation_points<G: GraphView>(graph: &G) -> Result<Vec<NodeId>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let (_, arts) = tarjan_undirected(graph);
    Ok(arts)
}

fn tarjan_undirected<G: GraphView>(graph: &G) -> (Vec<(NodeId, NodeId)>, Vec<NodeId>) {
    let n = graph.node_capacity();
    let mut disc = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut is_art = vec![false; n];
    let mut root_children = vec![0usize; n];
    let mut bridges = Vec::new();
    let mut timer = 0u32;

    // Cache neighbor slices when GraphView doesn't return slices directly
    let mut adj_buf: Vec<Vec<NodeId>> = Vec::new();
    let uses_slice = (0..n)
        .find(|&i| graph.has_node(NodeId(i as u32)))
        .and_then(|i| graph.out_neighbors_slice(NodeId(i as u32)))
        .is_some();

    if !uses_slice {
        adj_buf.resize(n, Vec::new());
        for i in 0..n {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                graph.visit_out_neighbors(u, |v, _| adj_buf[i].push(v));
            }
        }
    }

    // Frame: (node, parent, next_neighbor_idx)
    let mut stack: Vec<(NodeId, u32, usize)> = Vec::new();

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || disc[start_idx] != u32::MAX {
            continue;
        }
        disc[start_idx] = timer;
        low[start_idx] = timer;
        timer += 1;
        stack.push((start, u32::MAX, 0));

        while let Some((u, parent, next_pos)) = stack.last_mut() {
            let u_node = *u;
            let ui = u_node.as_usize();
            let par = *parent;
            let nbrs: &[NodeId] = if uses_slice {
                graph.out_neighbors_slice(u_node).unwrap_or(&[])
            } else {
                &adj_buf[ui]
            };

            if *next_pos < nbrs.len() {
                let v = nbrs[*next_pos];
                let vi = v.as_usize();
                *next_pos += 1;
                if v == u_node || v.as_u32() == par {
                    continue;
                }
                if disc[vi] == u32::MAX {
                    if par == u32::MAX {
                        root_children[ui] += 1;
                    }
                    disc[vi] = timer;
                    low[vi] = timer;
                    timer += 1;
                    stack.push((v, u_node.as_u32(), 0));
                } else {
                    low[ui] = low[ui].min(disc[vi]);
                }
            } else {
                stack.pop();
                if par != u32::MAX {
                    let pi = par as usize;
                    low[pi] = low[pi].min(low[ui]);
                    if low[ui] > disc[pi] {
                        let p_node = NodeId(par);
                        let edge = if p_node.0 < u_node.0 {
                            (p_node, u_node)
                        } else {
                            (u_node, p_node)
                        };
                        bridges.push(edge);
                    }
                    if stack.len() > 1 && low[ui] >= disc[pi] {
                        is_art[pi] = true;
                    }
                } else if root_children[ui] > 1 {
                    is_art[ui] = true;
                }
            }
        }
    }

    let art_points: Vec<NodeId> = is_art
        .iter()
        .enumerate()
        .filter_map(|(i, &flag)| if flag { Some(NodeId(i as u32)) } else { None })
        .collect();

    (bridges, art_points)
}
