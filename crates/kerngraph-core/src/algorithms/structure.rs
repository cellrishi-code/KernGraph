use std::collections::VecDeque;

use rayon::prelude::*;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{CsrGraph, GraphView};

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

/// Computes local clustering coefficients in parallel across active nodes using Rayon.
pub fn local_clustering_coefficients_parallel<G: GraphView>(
    graph: &G,
    workers: Option<usize>,
) -> Vec<f64> {
    let n = graph.node_capacity();
    let run = || {
        (0..n)
            .into_par_iter()
            .map(|u_idx| {
                let u = NodeId(u_idx as u32);
                if !graph.has_node(u) {
                    return 0.0;
                }
                let mut nbrs = Vec::new();
                graph.visit_out_neighbors(u, |v, _| {
                    if v != u {
                        nbrs.push(v);
                    }
                });
                nbrs.sort_unstable();
                nbrs.dedup();
                let k = nbrs.len();
                if k < 2 {
                    return 0.0;
                }
                let mut links = 0usize;
                for &v in &nbrs {
                    graph.visit_out_neighbors(v, |w, _| {
                        if w != v && nbrs.binary_search(&w).is_ok() {
                            links += 1;
                        }
                    });
                }
                (links as f64) / ((k * (k - 1)) as f64)
            })
            .collect()
    };

    if let Some(w) = workers {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(w.max(1)).build() {
            return pool.install(run);
        }
    }
    run()
}

/// Counts triangles incident to each node on an undirected graph using the O(E^{3/2})
/// degree-oriented forward algorithm (Chiba-Nishizeki).
pub fn triangles<G: GraphView>(graph: &G) -> Result<Vec<u64>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let n = graph.node_capacity();
    let deg: Vec<usize> = (0..n)
        .map(|i| {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                graph.out_degree(u)
            } else {
                0
            }
        })
        .collect();

    // Build forward-oriented neighbor lists: orient edge u -> v iff (deg[u], u) < (deg[v], v)
    let mut forward: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let du = deg[u_idx];
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if u != v && (du, u_idx) < (deg[vi], vi) {
                forward[u_idx].push(v);
            }
        });
        forward[u_idx].sort_unstable();
        forward[u_idx].dedup();
    }

    let mut counts = vec![0u64; n];
    let mut mark = vec![u32::MAX; n];
    for u_idx in 0..n {
        if forward[u_idx].len() < 2 {
            continue;
        }
        let tag = u_idx as u32;
        for &v in &forward[u_idx] {
            mark[v.as_usize()] = tag;
        }
        for &v in &forward[u_idx] {
            let vi = v.as_usize();
            for &w in &forward[vi] {
                let wi = w.as_usize();
                if mark[wi] == tag {
                    counts[u_idx] += 1;
                    counts[vi] += 1;
                    counts[wi] += 1;
                }
            }
        }
    }
    Ok(counts)
}

/// Returns total unique triangles in an undirected graph.
pub fn total_triangles<G: GraphView>(graph: &G) -> Result<u64> {
    let counts = triangles(graph)?;
    Ok(counts.iter().sum::<u64>() / 3)
}

/// Computes global transitivity (`3 * triangles / triads`) on an undirected graph.
pub fn transitivity<G: GraphView>(graph: &G) -> Result<f64> {
    let tris = total_triangles(graph)?;
    let n = graph.node_capacity();
    let mut triads = 0u64;
    let mut nbrs: Vec<NodeId> = Vec::new();
    for i in 0..n {
        let u = NodeId(i as u32);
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
        let d = nbrs.len() as u64;
        if d >= 2 {
            triads += d * (d - 1) / 2;
        }
    }
    if triads == 0 {
        Ok(0.0)
    } else {
        Ok((3 * tris) as f64 / (triads as f64))
    }
}

/// Computes graph density (`m / (n*(n-1))` for directed, `2*m / (n*(n-1))` for undirected).
pub fn density<G: GraphView>(graph: &G) -> f64 {
    let n = graph.node_count();
    let m = graph.edge_count();
    if n <= 1 || m == 0 {
        return 0.0;
    }
    let possible = (n as f64) * ((n - 1) as f64);
    if graph.is_directed() {
        (m as f64) / possible
    } else {
        (2.0 * (m as f64)) / possible
    }
}

/// Computes k-core number for each node using Batagelj-Zaversnik O(V + E) bucket-queue algorithm.
pub fn core_number<G: GraphView>(graph: &G) -> Vec<u32> {
    let n = graph.node_capacity();
    let mut deg = vec![0usize; n];
    let mut max_deg = 0usize;
    let mut active_count = 0usize;

    // Build simple undirected neighbor view (or total degree) without self-loops
    let mut adj: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        active_count += 1;
        graph.visit_out_neighbors(u, |v, _| {
            if v != u {
                adj[u_idx].push(v);
                if graph.is_directed() {
                    adj[v.as_usize()].push(u);
                }
            }
        });
    }
    for u_idx in 0..n {
        if !adj[u_idx].is_empty() {
            adj[u_idx].sort_unstable();
            adj[u_idx].dedup();
            deg[u_idx] = adj[u_idx].len();
            max_deg = max_deg.max(deg[u_idx]);
        }
    }

    if active_count == 0 {
        return vec![0; n];
    }

    let mut bin = vec![0usize; max_deg + 1];
    for u_idx in 0..n {
        if graph.has_node(NodeId(u_idx as u32)) {
            bin[deg[u_idx]] += 1;
        }
    }
    let mut start = 0usize;
    for b in &mut bin {
        let num = *b;
        *b = start;
        start += num;
    }

    let mut pos = vec![0usize; n];
    let mut vert = vec![0usize; active_count];
    for u_idx in 0..n {
        if graph.has_node(NodeId(u_idx as u32)) {
            let p = bin[deg[u_idx]];
            pos[u_idx] = p;
            vert[p] = u_idx;
            bin[deg[u_idx]] += 1;
        }
    }
    for d in (1..=max_deg).rev() {
        bin[d] = bin[d - 1];
    }
    bin[0] = 0;

    for i in 0..active_count {
        let v = vert[i];
        for &u_node in &adj[v] {
            let u = u_node.as_usize();
            if deg[u] > deg[v] {
                let du = deg[u];
                let pu = pos[u];
                let pw = bin[du];
                let w = vert[pw];
                if u != w {
                    pos[u] = pw;
                    vert[pu] = w;
                    pos[w] = pu;
                    vert[pw] = u;
                }
                bin[du] += 1;
                deg[u] -= 1;
            }
        }
    }

    deg.into_iter().map(|d| d as u32).collect()
}

/// Checks if the graph is bipartite via BFS 2-coloring.
///
/// Returns `Some(colors)` (0 or 1 per slot) if bipartite, or `None` if an odd cycle exists.
pub fn is_bipartite<G: GraphView>(graph: &G) -> Option<Vec<u8>> {
    let n = graph.node_capacity();
    let mut color = vec![u8::MAX; n];
    let mut queue = VecDeque::new();

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || color[start_idx] != u8::MAX {
            continue;
        }
        color[start_idx] = 0;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            let cu = color[u.as_usize()];
            let mut conflict = false;
            graph.visit_out_neighbors(u, |v, _| {
                if conflict {
                    return;
                }
                let vi = v.as_usize();
                if color[vi] == u8::MAX {
                    color[vi] = 1 - cu;
                    queue.push_back(v);
                } else if color[vi] == cu {
                    conflict = true;
                }
            });
            if conflict {
                return None;
            }
        }
    }
    Some(color)
}

/// Extracts an induced `CsrGraph` over `nodes`, returning `(subgraph, dense_to_orig_nodes)`.
pub fn induced_subgraph<G: GraphView>(
    graph: &G,
    nodes: &[NodeId],
) -> Result<(CsrGraph, Vec<NodeId>)> {
    let n = graph.node_capacity();
    let mut orig_to_dense = vec![u32::MAX; n];
    let mut kept: Vec<NodeId> = Vec::with_capacity(nodes.len());

    for &u in nodes {
        let ui = u.as_usize();
        if !graph.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        if orig_to_dense[ui] == u32::MAX {
            orig_to_dense[ui] = kept.len() as u32;
            kept.push(u);
        }
    }

    let mut edges: Vec<(NodeId, NodeId)> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut has_non_unit_weight = false;

    for (du, &u) in kept.iter().enumerate() {
        graph.visit_out_neighbors(u, |v, w| {
            let dv = orig_to_dense[v.as_usize()];
            if dv != u32::MAX {
                if graph.is_directed() || du <= dv as usize {
                    edges.push((NodeId(du as u32), NodeId(dv)));
                    weights.push(w);
                    if (w - 1.0).abs() > f64::EPSILON {
                        has_non_unit_weight = true;
                    }
                }
            }
        });
    }

    let csr = CsrGraph::from_edges(
        kept.len(),
        graph.is_directed(),
        &edges,
        if has_non_unit_weight {
            Some(&weights)
        } else {
            None
        },
    )?;
    Ok((csr, kept))
}

/// Extracts the induced ego graph within `radius` hops of `center`.
pub fn ego_graph<G: GraphView>(
    graph: &G,
    center: NodeId,
    radius: usize,
) -> Result<(CsrGraph, Vec<NodeId>)> {
    if !graph.has_node(center) {
        return Err(GraphError::NodeNotFound(center));
    }
    let n = graph.node_capacity();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut nodes = Vec::new();

    visited[center.as_usize()] = true;
    queue.push_back((center, 0usize));

    while let Some((u, dist)) = queue.pop_front() {
        nodes.push(u);
        if dist >= radius {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if !visited[vi] {
                visited[vi] = true;
                queue.push_back((v, dist + 1));
            }
        });
    }

    induced_subgraph(graph, &nodes)
}
