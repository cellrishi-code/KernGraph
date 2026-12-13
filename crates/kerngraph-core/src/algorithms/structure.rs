use std::collections::{HashSet, VecDeque};

use rayon::prelude::*;

use crate::algorithms::connectivity::{
    connected_components, strongly_connected_components, weakly_connected_components,
};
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

/// Colors vertices greedily using `"largest_first"`, `"smallest_last"`, or `"random_sequential"`.
///
/// Returns `colors` indexed by node slot (`usize::MAX` for inactive slots).
pub fn greedy_color<G: GraphView>(graph: &G, strategy: &str) -> Result<Vec<usize>> {
    let n = graph.node_capacity();
    let mut colors = vec![usize::MAX; n];
    if graph.node_count() == 0 {
        return Ok(colors);
    }

    // Collect undirected neighbor lists so directed graphs also respect both directions
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut active: Vec<usize> = Vec::with_capacity(graph.node_count());
    for i in 0..n {
        let u = NodeId(i as u32);
        if !graph.has_node(u) {
            continue;
        }
        active.push(i);
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if vi != i {
                adj[i].push(vi);
                if graph.is_directed() {
                    adj[vi].push(i);
                }
            }
        });
    }
    for &i in &active {
        adj[i].sort_unstable();
        adj[i].dedup();
    }

    let order: Vec<usize> = match strategy {
        "largest_first" => {
            let mut o = active.clone();
            o.sort_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));
            o
        }
        "smallest_last" => {
            let mut deg: Vec<usize> = (0..n).map(|i| adj[i].len()).collect();
            let mut removed = vec![false; n];
            let mut rev_order = Vec::with_capacity(active.len());
            for _ in 0..active.len() {
                let mut best = None;
                let mut best_d = usize::MAX;
                for &u in &active {
                    if !removed[u] && deg[u] < best_d {
                        best_d = deg[u];
                        best = Some(u);
                    }
                }
                if let Some(u) = best {
                    removed[u] = true;
                    rev_order.push(u);
                    for &v in &adj[u] {
                        if !removed[v] {
                            deg[v] = deg[v].saturating_sub(1);
                        }
                    }
                }
            }
            rev_order.reverse();
            rev_order
        }
        "sequential" | "random_sequential" => active.clone(),
        "dsatur" => {
            // DSATUR coloring: iteratively color node with largest saturation degree
            let mut sat_colors: Vec<HashSet<usize>> = vec![HashSet::new(); n];
            let mut colored = vec![false; n];
            let mut seen_stamp = 0usize;
            let mut color_stamp = vec![0usize; n + 1];

            for _ in 0..active.len() {
                let mut best_u = active[0];
                let mut best_sat = 0usize;
                let mut best_deg = 0usize;
                let mut found = false;
                for &u in &active {
                    if colored[u] {
                        continue;
                    }
                    let sat = sat_colors[u].len();
                    let deg = adj[u].len();
                    if !found
                        || sat > best_sat
                        || (sat == best_sat && (deg > best_deg || (deg == best_deg && u < best_u)))
                    {
                        found = true;
                        best_u = u;
                        best_sat = sat;
                        best_deg = deg;
                    }
                }
                seen_stamp += 1;
                for &v in &adj[best_u] {
                    let c = colors[v];
                    if c != usize::MAX && c < color_stamp.len() {
                        color_stamp[c] = seen_stamp;
                    }
                }
                let mut chosen = 0usize;
                while chosen < color_stamp.len() && color_stamp[chosen] == seen_stamp {
                    chosen += 1;
                }
                if chosen >= color_stamp.len() {
                    color_stamp.resize(chosen + 1, 0);
                }
                colors[best_u] = chosen;
                colored[best_u] = true;
                for &v in &adj[best_u] {
                    if !colored[v] {
                        sat_colors[v].insert(chosen);
                    }
                }
            }
            return Ok(colors);
        }
        other => {
            return Err(GraphError::PropertyError(format!(
                "Unsupported greedy_color strategy '{other}'. Expected 'largest_first', 'smallest_last', 'dsatur', or 'sequential'."
            )));
        }
    };

    let mut seen_stamp = 0usize;
    let mut color_stamp = vec![0usize; n + 1];

    for u in order {
        seen_stamp += 1;
        for &v in &adj[u] {
            let c = colors[v];
            if c != usize::MAX && c < color_stamp.len() {
                color_stamp[c] = seen_stamp;
            }
        }
        let mut chosen = 0usize;
        while chosen < color_stamp.len() && color_stamp[chosen] == seen_stamp {
            chosen += 1;
        }
        if chosen >= color_stamp.len() {
            color_stamp.resize(chosen + 1, 0);
        }
        colors[u] = chosen;
    }

    Ok(colors)
}

/// Computes the SCC condensation DAG of a directed graph.
///
/// Returns `(condensation_csr, node_to_scc_id)` where `node_to_scc_id[slot]` is `usize::MAX` for inactive slots.
pub fn condensation<G: GraphView>(graph: &G) -> Result<(CsrGraph, Vec<usize>)> {
    if !graph.is_directed() {
        return Err(GraphError::RequiresDirected);
    }
    let sccs = strongly_connected_components(graph);
    let n_cap = graph.node_capacity();
    let mut node_to_scc = vec![usize::MAX; n_cap];
    for (cid, comp) in sccs.iter().enumerate() {
        for &u in comp {
            node_to_scc[u.as_usize()] = cid;
        }
    }

    let mut seen_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut edges: Vec<(NodeId, NodeId)> = Vec::new();
    for u_idx in 0..n_cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let cu = node_to_scc[u_idx] as u32;
        graph.visit_out_neighbors(u, |v, _| {
            let cv = node_to_scc[v.as_usize()] as u32;
            if cu != cv && seen_edges.insert((cu, cv)) {
                edges.push((NodeId(cu), NodeId(cv)));
            }
        });
    }

    let csr = CsrGraph::from_edges(sccs.len(), true, &edges, None)?;
    Ok((csr, node_to_scc))
}

fn weak_component_count<G: GraphView>(graph: &G) -> usize {
    if graph.is_directed() {
        weakly_connected_components(graph).len()
    } else {
        connected_components(graph).len()
    }
}

/// Returns `true` if `graph` is a forest (acyclic with at least one node).
pub fn is_forest<G: GraphView>(graph: &G) -> bool {
    let n = graph.node_count();
    if n == 0 {
        return false;
    }
    let m = graph.edge_count();
    let c = weak_component_count(graph);
    m + c == n
}

/// Returns `true` if `graph` is a tree (connected forest with at least one node).
pub fn is_tree<G: GraphView>(graph: &G) -> bool {
    let n = graph.node_count();
    if n == 0 {
        return false;
    }
    graph.edge_count() + 1 == n && weak_component_count(graph) == 1
}

/// Returns `true` if `graph` has an Eulerian circuit.
pub fn is_eulerian<G: GraphView>(graph: &G) -> bool {
    let n = graph.node_capacity();
    if graph.node_count() == 0 {
        return false;
    }
    if graph.is_directed() {
        for i in 0..n {
            let u = NodeId(i as u32);
            if graph.has_node(u) && graph.in_degree(u) != graph.out_degree(u) {
                return false;
            }
        }
        let sccs = strongly_connected_components(graph);
        let non_trivial_sccs = sccs
            .iter()
            .filter(|comp| comp.iter().any(|&u| graph.out_degree(u) > 0 || graph.in_degree(u) > 0))
            .count();
        non_trivial_sccs <= 1 && (graph.edge_count() > 0 || graph.node_count() == 1)
    } else {
        for i in 0..n {
            let u = NodeId(i as u32);
            if graph.has_node(u) && graph.out_degree(u) % 2 != 0 {
                return false;
            }
        }
        let comps = connected_components(graph);
        let non_trivial = comps
            .iter()
            .filter(|comp| comp.iter().any(|&u| graph.out_degree(u) > 0))
            .count();
        non_trivial <= 1 && (graph.edge_count() > 0 || graph.node_count() == 1)
    }
}

/// Returns `true` if `graph` contains an Eulerian trail/path.
pub fn has_eulerian_path<G: GraphView>(graph: &G) -> bool {
    if graph.node_count() == 0 {
        return false;
    }
    if is_eulerian(graph) {
        return true;
    }
    let n = graph.node_capacity();
    if graph.is_directed() {
        if weak_component_count(graph) > 1
            && weakly_connected_components(graph)
                .iter()
                .filter(|c| c.iter().any(|&u| graph.out_degree(u) + graph.in_degree(u) > 0))
                .count()
                > 1
        {
            return false;
        }
        let mut plus_one = 0usize;
        let mut minus_one = 0usize;
        for i in 0..n {
            let u = NodeId(i as u32);
            if !graph.has_node(u) {
                continue;
            }
            let out_d = graph.out_degree(u) as isize;
            let in_d = graph.in_degree(u) as isize;
            match out_d - in_d {
                0 => {}
                1 => plus_one += 1,
                -1 => minus_one += 1,
                _ => return false,
            }
        }
        (plus_one == 1 && minus_one == 1) || (plus_one == 0 && minus_one == 0)
    } else {
        let non_trivial = connected_components(graph)
            .iter()
            .filter(|c| c.iter().any(|&u| graph.out_degree(u) > 0))
            .count();
        if non_trivial > 1 {
            return false;
        }
        let odd = (0..n)
            .filter(|&i| {
                let u = NodeId(i as u32);
                graph.has_node(u) && graph.out_degree(u) % 2 == 1
            })
            .count();
        odd == 0 || odd == 2
    }
}

/// Computes an Eulerian circuit via Hierholzer's algorithm.
pub fn eulerian_circuit<G: GraphView>(
    graph: &G,
    source: Option<NodeId>,
) -> Result<Vec<(NodeId, NodeId)>> {
    if !is_eulerian(graph) {
        return Err(GraphError::PropertyError("Graph is not Eulerian".into()));
    }
    if graph.edge_count() == 0 {
        return Ok(Vec::new());
    }
    let n = graph.node_capacity();
    let start = if let Some(s) = source {
        if !graph.has_node(s) {
            return Err(GraphError::NodeNotFound(s));
        }
        s.as_usize()
    } else {
        (0..n)
            .find(|&i| {
                let u = NodeId(i as u32);
                graph.has_node(u) && graph.out_degree(u) > 0
            })
            .unwrap_or(0)
    };

    // Build indexed edge pool for Hierholzer traversal
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut edge_count = 0usize;
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if graph.is_directed() {
                let eid = edge_count;
                edge_count += 1;
                adj[u_idx].push((vi, eid));
            } else if u_idx <= vi {
                let eid = edge_count;
                edge_count += 1;
                adj[u_idx].push((vi, eid));
                if u_idx != vi {
                    adj[vi].push((u_idx, eid));
                }
            }
        });
    }

    let mut used = vec![false; edge_count];
    let mut ptr = vec![0usize; n];
    let mut stack = vec![start];
    let mut circuit_nodes: Vec<usize> = Vec::with_capacity(edge_count + 1);

    while let Some(&u) = stack.last() {
        while ptr[u] < adj[u].len() && used[adj[u][ptr[u]].1] {
            ptr[u] += 1;
        }
        if ptr[u] < adj[u].len() {
            let (v, eid) = adj[u][ptr[u]];
            ptr[u] += 1;
            used[eid] = true;
            stack.push(v);
        } else {
            circuit_nodes.push(stack.pop().unwrap());
        }
    }

    circuit_nodes.reverse();
    let mut edges = Vec::with_capacity(circuit_nodes.len().saturating_sub(1));
    for w in circuit_nodes.windows(2) {
        edges.push((NodeId(w[0] as u32), NodeId(w[1] as u32)));
    }
    Ok(edges)
}

/// Computes biconnected components (sets of nodes) on an undirected graph.
pub fn biconnected_components<G: GraphView>(graph: &G) -> Result<Vec<Vec<NodeId>>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let n = graph.node_capacity();
    let mut disc = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;
    let mut edge_stack: Vec<(usize, usize)> = Vec::new();
    let mut bccs: Vec<Vec<NodeId>> = Vec::new();

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            graph.visit_out_neighbors(u, |v, _| {
                if v.as_usize() != i {
                    adj[i].push(v.as_usize());
                }
            });
        }
    }

    for root in 0..n {
        if !graph.has_node(NodeId(root as u32)) || disc[root] != u32::MAX {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        let mut stack: Vec<(usize, usize, usize)> = vec![(root, usize::MAX, 0)];

        while let Some((u, parent, cursor)) = stack.last_mut() {
            let u_val = *u;
            let p_val = *parent;
            if *cursor < adj[u_val].len() {
                let v = adj[u_val][*cursor];
                *cursor += 1;
                if v == p_val {
                    continue;
                }
                if disc[v] == u32::MAX {
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    edge_stack.push((u_val, v));
                    stack.push((v, u_val, 0));
                } else if disc[v] < disc[u_val] {
                    edge_stack.push((u_val, v));
                    low[u_val] = low[u_val].min(disc[v]);
                }
            } else {
                stack.pop();
                if p_val != usize::MAX {
                    low[p_val] = low[p_val].min(low[u_val]);
                    if low[u_val] >= disc[p_val] {
                        let mut comp_set = HashSet::new();
                        while let Some((eu, ev)) = edge_stack.pop() {
                            comp_set.insert(eu);
                            comp_set.insert(ev);
                            if (eu == p_val && ev == u_val) || (eu == u_val && ev == p_val) {
                                break;
                            }
                        }
                        let mut comp: Vec<NodeId> =
                            comp_set.into_iter().map(|i| NodeId(i as u32)).collect();
                        comp.sort_unstable();
                        bccs.push(comp);
                    }
                }
            }
        }
    }
    Ok(bccs)
}

/// Computes the degree assortativity coefficient (Pearson correlation of endpoint degrees).
pub fn degree_assortativity_coefficient<G: GraphView>(graph: &G) -> f64 {
    let cap = graph.node_capacity();
    let mut deg = vec![0.0f64; cap];
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            deg[i] = if graph.is_directed() {
                (graph.in_degree(u) + graph.out_degree(u)) as f64
            } else {
                graph.out_degree(u) as f64
            };
        }
    }

    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for u_idx in 0..cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let du = if graph.is_directed() {
            graph.out_degree(u) as f64
        } else {
            deg[u_idx]
        };
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            let dv = if graph.is_directed() {
                graph.in_degree(v) as f64
            } else {
                deg[vi]
            };
            xs.push(du);
            ys.push(dv);
        });
    }

    if xs.is_empty() {
        return f64::NAN;
    }
    let m = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / m;
    let my = ys.iter().sum::<f64>() / m;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom <= 1e-15 {
        f64::NAN
    } else {
        num / denom
    }
}

/// Computes overall reciprocity of a directed graph (`2 * |mutual_edges| / |edges|`, or `0.0`).
pub fn reciprocity<G: GraphView>(graph: &G) -> Result<f64> {
    if !graph.is_directed() {
        return Err(GraphError::RequiresDirected);
    }
    let cap = graph.node_capacity();
    let mut total = 0usize;
    let mut mutual = 0usize;
    for u_idx in 0..cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            if v != u {
                total += 1;
                if graph.has_edge(v, u) {
                    mutual += 1;
                }
            }
        });
    }
    if total == 0 {
        Ok(0.0)
    } else {
        Ok((mutual as f64) / (total as f64))
    }
}

/// Returns a frequency list where index `d` is the count of nodes with degree `d`.
pub fn degree_histogram<G: GraphView>(graph: &G) -> Vec<usize> {
    let cap = graph.node_capacity();
    let mut max_d = 0usize;
    let mut degs = Vec::with_capacity(graph.node_count());
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let d = if graph.is_directed() {
                graph.in_degree(u) + graph.out_degree(u)
            } else {
                graph.out_degree(u)
            };
            max_d = max_d.max(d);
            degs.push(d);
        }
    }
    if degs.is_empty() {
        return Vec::new();
    }
    let mut hist = vec![0usize; max_d + 1];
    for d in degs {
        hist[d] += 1;
    }
    hist
}

/// Projects a bipartite graph onto `nodes`, creating edges between pairs sharing a neighbor.
pub fn bipartite_projected_graph<G: GraphView>(
    graph: &G,
    nodes: &[NodeId],
    weighted: bool,
) -> Result<(CsrGraph, Vec<NodeId>)> {
    let cap = graph.node_capacity();
    let mut in_subset = vec![usize::MAX; cap];
    let mut kept = Vec::with_capacity(nodes.len());
    for &u in nodes {
        if !graph.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        if in_subset[u.as_usize()] == usize::MAX {
            in_subset[u.as_usize()] = kept.len();
            kept.push(u);
        }
    }

    // Group subset nodes by shared opposite-side neighbors
    let mut opp_to_sub: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (si, &u) in kept.iter().enumerate() {
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if in_subset[vi] == usize::MAX {
                opp_to_sub.entry(vi).or_default().push(si);
            }
        });
    }

    let mut pair_counts: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    for mut group in opp_to_sub.into_values() {
        group.sort_unstable();
        group.dedup();
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                *pair_counts.entry((group[i], group[j])).or_insert(0) += 1;
            }
        }
    }

    let mut edges = Vec::with_capacity(pair_counts.len());
    let mut weights = Vec::with_capacity(pair_counts.len());
    let mut items: Vec<_> = pair_counts.into_iter().collect();
    items.sort_unstable_by_key(|&(k, _)| k);
    for ((u, v), cnt) in items {
        edges.push((NodeId(u as u32), NodeId(v as u32)));
        weights.push(cnt as f64);
    }

    let csr = CsrGraph::from_edges(
        kept.len(),
        false,
        &edges,
        if weighted { Some(&weights) } else { None },
    )?;
    Ok((csr, kept))
}
