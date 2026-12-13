use std::collections::{BinaryHeap, VecDeque};

use crate::algorithms::connectivity::connected_components;
use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

#[derive(Clone, Debug)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
    orig_cap: f64,
}

fn solve_dinic<G: GraphView>(
    graph: &G,
    source: NodeId,
    sink: NodeId,
) -> Result<(f64, Vec<Vec<FlowEdge>>)> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    if !graph.has_node(sink) {
        return Err(GraphError::NodeNotFound(sink));
    }
    if source == sink {
        return Ok((0.0, Vec::new()));
    }

    let n = graph.node_capacity();
    let mut adj: Vec<Vec<FlowEdge>> = vec![Vec::new(); n];
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, w| {
            let vi = v.as_usize();
            if u_idx == vi {
                return;
            }
            if !graph.is_directed() && u_idx > vi {
                return;
            }
            let cap = w.max(0.0);
            if cap <= 0.0 {
                return;
            }
            let fwd_idx = adj[u_idx].len();
            let rev_idx = adj[vi].len();
            adj[u_idx].push(FlowEdge {
                to: vi,
                rev: rev_idx,
                cap,
                orig_cap: cap,
            });
            adj[vi].push(FlowEdge {
                to: u_idx,
                rev: fwd_idx,
                cap: if graph.is_directed() { 0.0 } else { cap },
                orig_cap: if graph.is_directed() { 0.0 } else { cap },
            });
        });
    }

    let s = source.as_usize();
    let t = sink.as_usize();
    let mut level = vec![-1i32; n];
    let mut ptr = vec![0usize; n];
    let mut queue = VecDeque::new();
    let mut flow = 0.0f64;

    loop {
        level.fill(-1);
        level[s] = 0;
        queue.clear();
        queue.push_back(s);
        while let Some(u) = queue.pop_front() {
            for e in &adj[u] {
                if e.cap > 1e-12 && level[e.to] < 0 {
                    level[e.to] = level[u] + 1;
                    queue.push_back(e.to);
                }
            }
        }
        if level[t] < 0 {
            break;
        }
        ptr.fill(0);

        loop {
            let pushed = dfs_flow(&mut adj, &level, &mut ptr, s, t, f64::INFINITY);
            if pushed <= 1e-12 {
                break;
            }
            flow += pushed;
        }
    }

    Ok((flow, adj))
}

/// Computes maximum flow from `source` to `sink` using Dinic's algorithm.
///
/// Uses edge weights as capacities (defaulting to `1.0` for unweighted graphs).
pub fn dinic_max_flow<G: GraphView>(graph: &G, source: NodeId, sink: NodeId) -> Result<f64> {
    let (flow, _) = solve_dinic(graph, source, sink)?;
    Ok(flow)
}

/// Computes maximum flow value and per-edge positive flows `(u, v, flow)`.
pub fn dinic_max_flow_edges<G: GraphView>(
    graph: &G,
    source: NodeId,
    sink: NodeId,
) -> Result<(f64, Vec<(NodeId, NodeId, f64)>)> {
    let (flow, adj) = solve_dinic(graph, source, sink)?;
    let mut flows = Vec::new();
    for (u_idx, list) in adj.iter().enumerate() {
        for e in list {
            if e.orig_cap > 0.0 && e.orig_cap > e.cap + 1e-12 {
                flows.push((
                    NodeId(u_idx as u32),
                    NodeId(e.to as u32),
                    e.orig_cap - e.cap,
                ));
            }
        }
    }
    Ok((flow, flows))
}

/// Computes the global minimum cut of an undirected weighted graph via Stoer-Wagner.
pub fn stoer_wagner_min_cut<G: GraphView>(graph: &G) -> Result<(f64, (Vec<NodeId>, Vec<NodeId>))> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let cap = graph.node_capacity();
    let active: Vec<usize> = (0..cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    if active.len() < 2 {
        return Err(GraphError::PropertyError(
            "Stoer-Wagner requires at least 2 nodes".into(),
        ));
    }

    let comps = connected_components(graph);
    if comps.len() > 1 {
        let p1 = comps[0].clone();
        let p2: Vec<NodeId> = comps[1..].iter().flatten().copied().collect();
        return Ok((0.0, (p1, p2)));
    }

    let n = active.len();
    let mut orig_to_dense = vec![usize::MAX; cap];
    for (di, &oi) in active.iter().enumerate() {
        orig_to_dense[oi] = di;
    }

    let mut adj_w = vec![vec![0.0f64; n]; n];
    for (ui, &oi) in active.iter().enumerate() {
        let u = NodeId(oi as u32);
        graph.visit_out_neighbors(u, |v, w| {
            let vi = orig_to_dense[v.as_usize()];
            if vi != usize::MAX && vi != ui {
                let weight = w.max(0.0);
                adj_w[ui][vi] = weight;
            }
        });
    }

    let mut alive = vec![true; n];
    let mut groups: Vec<Vec<NodeId>> = active.iter().map(|&i| vec![NodeId(i as u32)]).collect();
    let mut best_cut = f64::INFINITY;
    let mut best_part: Vec<NodeId> = Vec::new();

    #[derive(Copy, Clone, Debug)]
    struct KeyNode(f64, usize);
    impl PartialEq for KeyNode {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits() && self.1 == other.1
        }
    }
    impl Eq for KeyNode {}
    impl Ord for KeyNode {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0).then_with(|| other.1.cmp(&self.1))
        }
    }
    impl PartialOrd for KeyNode {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    for phase in 0..(n - 1) {
        let rem = n - phase;
        let mut added = vec![false; n];
        let mut weights = vec![0.0f64; n];
        let mut heap = BinaryHeap::new();

        let start = (0..n).find(|&i| alive[i]).unwrap();
        added[start] = true;
        for j in 0..n {
            if alive[j] && !added[j] && adj_w[start][j] > 0.0 {
                weights[j] = adj_w[start][j];
                heap.push(KeyNode(weights[j], j));
            }
        }

        let mut prev = start;
        let mut last = start;
        for _step in 1..rem {
            // Find max-weight unadded alive vertex (fallback scan if disconnected zero-weight)
            let mut next = usize::MAX;
            while let Some(KeyNode(w, idx)) = heap.pop() {
                if alive[idx] && !added[idx] && (w - weights[idx]).abs() <= 1e-12 {
                    next = idx;
                    break;
                }
            }
            if next == usize::MAX {
                next = (0..n)
                    .filter(|&i| alive[i] && !added[i])
                    .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
                    .unwrap();
            }
            added[next] = true;
            prev = last;
            last = next;
            for j in 0..n {
                if alive[j] && !added[j] && adj_w[next][j] > 0.0 {
                    weights[j] += adj_w[next][j];
                    heap.push(KeyNode(weights[j], j));
                }
            }
        }

        let cut_of_phase = weights[last];
        if cut_of_phase < best_cut {
            best_cut = cut_of_phase;
            best_part = groups[last].clone();
        }

        // Merge `last` into `prev`
        alive[last] = false;
        let last_nodes = std::mem::take(&mut groups[last]);
        groups[prev].extend(last_nodes);
        for j in 0..n {
            if alive[j] && j != prev {
                adj_w[prev][j] += adj_w[last][j];
                adj_w[j][prev] = adj_w[prev][j];
            }
        }
    }

    let in_part: std::collections::HashSet<u32> = best_part.iter().map(|n| n.0).collect();
    let other_part: Vec<NodeId> = active
        .iter()
        .map(|&i| NodeId(i as u32))
        .filter(|n| !in_part.contains(&n.0))
        .collect();

    Ok((best_cut, (best_part, other_part)))
}

/// Computes a greedy maximal matching (not necessarily maximum) in `O(E)`.
pub fn maximal_matching<G: GraphView>(graph: &G) -> Vec<(NodeId, NodeId)> {
    let cap = graph.node_capacity();
    let mut matched = vec![false; cap];
    let mut edges = Vec::new();
    for u_idx in 0..cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) || matched[u_idx] {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if !matched[u_idx] && !matched[vi] && u_idx != vi {
                matched[u_idx] = true;
                matched[vi] = true;
                edges.push((u, v));
            }
        });
    }
    edges
}

/// Computes minimum s-t cut `(cut_value, reachable, non_reachable)` via Dinic residual graph.
pub fn minimum_cut<G: GraphView>(
    graph: &G,
    source: NodeId,
    sink: NodeId,
) -> Result<(f64, Vec<NodeId>, Vec<NodeId>)> {
    if source == sink {
        return Err(GraphError::PropertyError(
            "source and sink must be distinct for minimum_cut".into(),
        ));
    }
    let (flow, adj) = solve_dinic(graph, source, sink)?;
    let n = graph.node_capacity();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[source.as_usize()] = true;
    queue.push_back(source.as_usize());

    while let Some(u) = queue.pop_front() {
        for e in &adj[u] {
            if e.cap > 1e-12 && !visited[e.to] {
                visited[e.to] = true;
                queue.push_back(e.to);
            }
        }
    }

    let mut reachable = Vec::new();
    let mut non_reachable = Vec::new();
    for i in 0..n {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            if visited[i] {
                reachable.push(u);
            } else {
                non_reachable.push(u);
            }
        }
    }
    Ok((flow, reachable, non_reachable))
}

/// Computes a maximum cardinality matching in a bipartite graph using Hopcroft-Karp `O(E * sqrt(V))`.
///
/// If `top_nodes` is `None`, discovers a valid 2-coloring across components automatically.
pub fn bipartite_maximum_matching<G: GraphView>(
    graph: &G,
    top_nodes: Option<&[NodeId]>,
) -> Result<Vec<(NodeId, NodeId)>> {
    let n = graph.node_capacity();
    if graph.node_count() == 0 {
        return Ok(Vec::new());
    }

    let mut side = vec![u8::MAX; n];
    if let Some(tops) = top_nodes {
        for &u in tops {
            if !graph.has_node(u) {
                return Err(GraphError::NodeNotFound(u));
            }
            side[u.as_usize()] = 0;
        }
        for i in 0..n {
            let u = NodeId(i as u32);
            if graph.has_node(u) && side[i] == u8::MAX {
                side[i] = 1;
            }
        }
        // Validate edges cross between opposite sides
        for i in 0..n {
            let u = NodeId(i as u32);
            if !graph.has_node(u) {
                continue;
            }
            let su = side[i];
            let mut same_side = false;
            graph.visit_out_neighbors(u, |v, _| {
                if side[v.as_usize()] == su {
                    same_side = true;
                }
            });
            if same_side {
                return Err(GraphError::PropertyError(
                    "Graph is not bipartite with respect to provided top_nodes".into(),
                ));
            }
        }
    } else {
        side = crate::algorithms::structure::is_bipartite(graph).ok_or_else(|| {
            GraphError::PropertyError("Graph is not bipartite".into())
        })?;
    }

    let left: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)) && side[i] == 0)
        .collect();

    // Build undirected neighbor lists from left -> right
    let mut right_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &left {
        let un = NodeId(u as u32);
        graph.visit_out_neighbors(un, |v, _| {
            let vi = v.as_usize();
            if side[vi] == 1 {
                right_nbrs[u].push(vi);
            }
        });
    }
    if graph.is_directed() {
        // Also collect edges going right -> left
        for v_idx in 0..n {
            let vn = NodeId(v_idx as u32);
            if graph.has_node(vn) && side[v_idx] == 1 {
                graph.visit_out_neighbors(vn, |u, _| {
                    let ui = u.as_usize();
                    if side[ui] == 0 {
                        right_nbrs[ui].push(v_idx);
                    }
                });
            }
        }
        for &u in &left {
            right_nbrs[u].sort_unstable();
            right_nbrs[u].dedup();
        }
    }

    let mut pair_u = vec![usize::MAX; n];
    let mut pair_v = vec![usize::MAX; n];
    let mut dist = vec![usize::MAX; n];
    let mut queue = VecDeque::new();

    let bfs_hk = |pair_u: &[usize],
                  pair_v: &[usize],
                  dist: &mut [usize],
                  queue: &mut VecDeque<usize>|
     -> bool {
        queue.clear();
        let mut found_free = false;
        for &u in &left {
            if pair_u[u] == usize::MAX {
                dist[u] = 0;
                queue.push_back(u);
            } else {
                dist[u] = usize::MAX;
            }
        }
        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            for &v in &right_nbrs[u] {
                let next_u = pair_v[v];
                if next_u == usize::MAX {
                    found_free = true;
                } else if dist[next_u] == usize::MAX {
                    dist[next_u] = du + 1;
                    queue.push_back(next_u);
                }
            }
        }
        found_free
    };

    fn dfs_hk(
        u: usize,
        right_nbrs: &[Vec<usize>],
        pair_u: &mut [usize],
        pair_v: &mut [usize],
        dist: &mut [usize],
    ) -> bool {
        for &v in &right_nbrs[u] {
            let next_u = pair_v[v];
            if next_u == usize::MAX
                || (dist[next_u] == dist[u] + 1 && dfs_hk(next_u, right_nbrs, pair_u, pair_v, dist))
            {
                pair_v[v] = u;
                pair_u[u] = v;
                return true;
            }
        }
        dist[u] = usize::MAX;
        false
    }

    while bfs_hk(&pair_u, &pair_v, &mut dist, &mut queue) {
        for &u in &left {
            if pair_u[u] == usize::MAX {
                dfs_hk(u, &right_nbrs, &mut pair_u, &mut pair_v, &mut dist);
            }
        }
    }

    let mut matching = Vec::new();
    for &u in &left {
        if pair_u[u] != usize::MAX {
            matching.push((NodeId(u as u32), NodeId(pair_u[u] as u32)));
        }
    }
    Ok(matching)
}

fn dfs_flow(
    adj: &mut [Vec<FlowEdge>],
    level: &[i32],
    ptr: &mut [usize],
    u: usize,
    t: usize,
    pushed: f64,
) -> f64 {
    if pushed <= 1e-12 || u == t {
        return pushed;
    }
    while ptr[u] < adj[u].len() {
        let idx = ptr[u];
        let to = adj[u][idx].to;
        let cap = adj[u][idx].cap;
        if level[to] == level[u] + 1 && cap > 1e-12 {
            let tr = dfs_flow(adj, level, ptr, to, t, pushed.min(cap));
            if tr > 1e-12 {
                let rev = adj[u][idx].rev;
                adj[u][idx].cap -= tr;
                adj[to][rev].cap += tr;
                return tr;
            }
        }
        ptr[u] += 1;
    }
    0.0
}
