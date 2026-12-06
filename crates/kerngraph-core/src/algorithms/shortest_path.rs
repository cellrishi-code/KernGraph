use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use rayon::prelude::*;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;
use crate::workspace::{ShortestPathWorkspace, TraversalWorkspace};

/// Result of single-source shortest path computation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortestPathResult {
    pub distances: Vec<f64>,
    pub parents: Vec<u32>,
}

impl ShortestPathResult {
    /// Reconstructs the path from `source` to `target` if reachable.
    pub fn reconstruct_path(&self, source: NodeId, target: NodeId) -> Option<Vec<NodeId>> {
        let ti = target.as_usize();
        if ti >= self.distances.len() || self.distances[ti].is_infinite() {
            return None;
        }
        let mut path = Vec::new();
        let mut cur = target;
        loop {
            path.push(cur);
            if cur == source {
                break;
            }
            let p = self.parents[cur.as_usize()];
            if p == u32::MAX {
                return None;
            }
            cur = NodeId(p);
        }
        path.reverse();
        Some(path)
    }
}

#[derive(Copy, Clone, Debug)]
struct HeapState {
    dist: f64,
    node: NodeId,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: reverse ordering on distance, tie-break by NodeId
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Finds an unweighted shortest path between `source` and `target`.
///
/// Uses Bidirectional BFS on undirected graphs (exploring only the smaller frontier)
/// and early-exit BFS on directed graphs.
pub fn unweighted_shortest_path<G: GraphView>(
    graph: &G,
    source: NodeId,
    target: NodeId,
    ws: &mut TraversalWorkspace,
) -> Result<Option<Vec<NodeId>>> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    if !graph.has_node(target) {
        return Err(GraphError::NodeNotFound(target));
    }
    if source == target {
        return Ok(Some(vec![source]));
    }
    if !graph.is_directed() {
        return bidirectional_bfs_undirected(graph, source, target);
    }

    let n = graph.node_capacity();
    ws.prepare(n);
    ws.visited.set(source.as_usize());
    ws.distances[source.as_usize()] = 0;
    ws.queue.push_back(source);

    let mut found = false;
    while let Some(u) = ws.queue.pop_front() {
        let next_dist = ws.distances[u.as_usize()] + 1;
        if let Some(slice) = graph.out_neighbors_slice(u) {
            for &v in slice {
                let vi = v.as_usize();
                if ws.visited.test_and_set(vi) {
                    ws.parents[vi] = u.as_u32();
                    ws.distances[vi] = next_dist;
                    if v == target {
                        found = true;
                        break;
                    }
                    ws.queue.push_back(v);
                }
            }
        } else {
            graph.visit_out_neighbors(u, |v, _| {
                if found {
                    return;
                }
                let vi = v.as_usize();
                if ws.visited.test_and_set(vi) {
                    ws.parents[vi] = u.as_u32();
                    ws.distances[vi] = next_dist;
                    if v == target {
                        found = true;
                    } else {
                        ws.queue.push_back(v);
                    }
                }
            });
        }
        if found {
            break;
        }
    }

    if !found {
        return Ok(None);
    }

    let mut path = Vec::new();
    let mut cur = target;
    loop {
        path.push(cur);
        if cur == source {
            break;
        }
        cur = NodeId(ws.parents[cur.as_usize()]);
    }
    path.reverse();
    Ok(Some(path))
}

fn bidirectional_bfs_undirected<G: GraphView>(
    graph: &G,
    source: NodeId,
    target: NodeId,
) -> Result<Option<Vec<NodeId>>> {
    use std::collections::HashMap;
    // HashMaps avoid O(V) allocation for point-to-point queries on massive graphs!
    let mut parent_f: HashMap<u32, u32> = HashMap::with_capacity(64);
    let mut parent_b: HashMap<u32, u32> = HashMap::with_capacity(64);
    parent_f.insert(source.as_u32(), u32::MAX);
    parent_b.insert(target.as_u32(), u32::MAX);

    let mut frontier_f = vec![source];
    let mut frontier_b = vec![target];
    let mut next_frontier: Vec<NodeId> = Vec::new();
    let mut meeting: Option<NodeId> = None;

    while !frontier_f.is_empty() && !frontier_b.is_empty() {
        if frontier_f.len() <= frontier_b.len() {
            next_frontier.clear();
            for &u in &frontier_f {
                if let Some(slice) = graph.out_neighbors_slice(u) {
                    for &v in slice {
                        let vu = v.as_u32();
                        if !parent_f.contains_key(&vu) {
                            parent_f.insert(vu, u.as_u32());
                            if parent_b.contains_key(&vu) {
                                meeting = Some(v);
                                break;
                            }
                            next_frontier.push(v);
                        }
                    }
                } else {
                    graph.visit_out_neighbors(u, |v, _| {
                        if meeting.is_some() {
                            return;
                        }
                        let vu = v.as_u32();
                        if !parent_f.contains_key(&vu) {
                            parent_f.insert(vu, u.as_u32());
                            if parent_b.contains_key(&vu) {
                                meeting = Some(v);
                            } else {
                                next_frontier.push(v);
                            }
                        }
                    });
                }
                if meeting.is_some() {
                    break;
                }
            }
            std::mem::swap(&mut frontier_f, &mut next_frontier);
        } else {
            next_frontier.clear();
            for &u in &frontier_b {
                if let Some(slice) = graph.out_neighbors_slice(u) {
                    for &v in slice {
                        let vu = v.as_u32();
                        if !parent_b.contains_key(&vu) {
                            parent_b.insert(vu, u.as_u32());
                            if parent_f.contains_key(&vu) {
                                meeting = Some(v);
                                break;
                            }
                            next_frontier.push(v);
                        }
                    }
                } else {
                    graph.visit_out_neighbors(u, |v, _| {
                        if meeting.is_some() {
                            return;
                        }
                        let vu = v.as_u32();
                        if !parent_b.contains_key(&vu) {
                            parent_b.insert(vu, u.as_u32());
                            if parent_f.contains_key(&vu) {
                                meeting = Some(v);
                            } else {
                                next_frontier.push(v);
                            }
                        }
                    });
                }
                if meeting.is_some() {
                    break;
                }
            }
            std::mem::swap(&mut frontier_b, &mut next_frontier);
        }
        if meeting.is_some() {
            break;
        }
    }

    let meet = match meeting {
        Some(m) => m,
        None => return Ok(None),
    };

    let mut path = Vec::new();
    let mut cur = meet.as_u32();
    while cur != u32::MAX {
        path.push(NodeId(cur));
        cur = *parent_f.get(&cur).unwrap_or(&u32::MAX);
    }
    path.reverse();

    let mut cur_b = *parent_b.get(&meet.as_u32()).unwrap_or(&u32::MAX);
    while cur_b != u32::MAX {
        path.push(NodeId(cur_b));
        cur_b = *parent_b.get(&cur_b).unwrap_or(&u32::MAX);
    }
    Ok(Some(path))
}

/// Runs Dijkstra's shortest path algorithm from `source` (with optional early exit at `target`).
pub fn dijkstra_with_workspace<G: GraphView>(
    graph: &G,
    source: NodeId,
    target: Option<NodeId>,
    ws: &mut ShortestPathWorkspace,
) -> Result<ShortestPathResult> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    if let Some(t) = target {
        if !graph.has_node(t) {
            return Err(GraphError::NodeNotFound(t));
        }
    }

    let n = graph.node_capacity();
    ws.prepare(n);
    ws.distances[source.as_usize()] = 0.0;

    let mut heap = BinaryHeap::new();
    heap.push(HeapState {
        dist: 0.0,
        node: source,
    });

    while let Some(HeapState { dist, node: u }) = heap.pop() {
        let ui = u.as_usize();
        if !ws.settled.test_and_set(ui) {
            continue;
        }
        if Some(u) == target {
            break;
        }
        if dist > ws.distances[ui] {
            continue;
        }
        graph.visit_out_neighbors(u, |v, w| {
            let vi = v.as_usize();
            if ws.settled.get(vi) {
                return;
            }
            let alt = dist + w.max(0.0);
            if alt < ws.distances[vi] {
                ws.distances[vi] = alt;
                ws.parents[vi] = u.as_u32();
                heap.push(HeapState { dist: alt, node: v });
            }
        });
    }

    Ok(ShortestPathResult {
        distances: ws.distances.clone(),
        parents: ws.parents.clone(),
    })
}

/// Runs Dijkstra from `source` to `target`, returning `(distance, path)` if reachable.
pub fn dijkstra_path<G: GraphView>(
    graph: &G,
    source: NodeId,
    target: NodeId,
) -> Result<Option<(f64, Vec<NodeId>)>> {
    let mut ws = ShortestPathWorkspace::new();
    let res = dijkstra_with_workspace(graph, source, Some(target), &mut ws)?;
    let d = res.distances[target.as_usize()];
    if d.is_infinite() {
        Ok(None)
    } else {
        Ok(res.reconstruct_path(source, target).map(|p| (d, p)))
    }
}

/// Runs Bellman-Ford single-source shortest paths supporting negative edge weights.
///
/// Returns `Err(GraphError::NegativeCycle)` if a negative-weight cycle is reachable.
pub fn bellman_ford<G: GraphView>(graph: &G, source: NodeId) -> Result<ShortestPathResult> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    let n = graph.node_capacity();
    let active = graph.node_count();
    let mut distances = vec![f64::INFINITY; n];
    let mut parents = vec![u32::MAX; n];
    distances[source.as_usize()] = 0.0;

    if active == 0 {
        return Ok(ShortestPathResult { distances, parents });
    }

    for _ in 0..active.saturating_sub(1) {
        let mut changed = false;
        for u_idx in 0..n {
            let d_u = distances[u_idx];
            if d_u.is_infinite() {
                continue;
            }
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            graph.visit_out_neighbors(u, |v, w| {
                let vi = v.as_usize();
                let alt = d_u + w;
                if alt < distances[vi] {
                    distances[vi] = alt;
                    parents[vi] = u_idx as u32;
                    changed = true;
                }
            });
        }
        if !changed {
            return Ok(ShortestPathResult { distances, parents });
        }
    }

    // Check for negative-weight cycles
    for u_idx in 0..n {
        let d_u = distances[u_idx];
        if d_u.is_infinite() {
            continue;
        }
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut neg_cycle = false;
        graph.visit_out_neighbors(u, |v, w| {
            if d_u + w < distances[v.as_usize()] {
                neg_cycle = true;
            }
        });
        if neg_cycle {
            return Err(GraphError::NegativeCycle);
        }
    }

    Ok(ShortestPathResult { distances, parents })
}

/// Computes all-pairs shortest path distances (unweighted BFS or weighted Dijkstra per active node).
///
/// Returns a `node_capacity x node_capacity` distance matrix (`f64::INFINITY` where unreachable).
pub fn all_pairs_shortest_path<G: GraphView>(
    graph: &G,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<Vec<f64>> {
    let n = graph.node_capacity();
    let active: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();

    let single_source = |s_idx: usize| -> Vec<f64> {
        let s = NodeId(s_idx as u32);
        if weighted {
            let mut ws = ShortestPathWorkspace::new();
            dijkstra_with_workspace(graph, s, None, &mut ws)
                .map(|r| r.distances)
                .unwrap_or_else(|_| vec![f64::INFINITY; n])
        } else {
            let mut dist = vec![f64::INFINITY; n];
            let mut q = VecDeque::new();
            dist[s_idx] = 0.0;
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                let d = dist[u.as_usize()] + 1.0;
                graph.visit_out_neighbors(u, |v, _| {
                    let vi = v.as_usize();
                    if dist[vi].is_infinite() {
                        dist[vi] = d;
                        q.push_back(v);
                    }
                });
            }
            dist
        }
    };

    let mut matrix = vec![vec![f64::INFINITY; n]; n];
    if parallel {
        let run = || {
            active
                .par_iter()
                .map(|&s| (s, single_source(s)))
                .collect::<Vec<_>>()
        };
        let rows = if let Some(w) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(w.max(1))
                .build()
                .map(|p| p.install(run))
                .unwrap_or_else(|_| run())
        } else {
            run()
        };
        for (s, dists) in rows {
            matrix[s] = dists;
        }
    } else {
        for &s in &active {
            matrix[s] = single_source(s);
        }
    }
    matrix
}

/// Computes the average shortest path length over all reachable ordered pairs `(u, v)` with `u != v`.
pub fn average_shortest_path_length<G: GraphView>(
    graph: &G,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> f64 {
    let n = graph.node_capacity();
    let active: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    if active.len() <= 1 {
        return 0.0;
    }

    let source_sum = |s_idx: usize| -> (f64, u64) {
        let s = NodeId(s_idx as u32);
        let mut sum = 0.0;
        let mut count = 0u64;
        if weighted {
            let mut ws = ShortestPathWorkspace::new();
            if let Ok(res) = dijkstra_with_workspace(graph, s, None, &mut ws) {
                for (i, &d) in res.distances.iter().enumerate() {
                    if i != s_idx && d.is_finite() && graph.has_node(NodeId(i as u32)) {
                        sum += d;
                        count += 1;
                    }
                }
            }
        } else {
            let mut dist = vec![u32::MAX; n];
            let mut q = VecDeque::new();
            dist[s_idx] = 0;
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                let d = dist[u.as_usize()] + 1;
                graph.visit_out_neighbors(u, |v, _| {
                    let vi = v.as_usize();
                    if dist[vi] == u32::MAX {
                        dist[vi] = d;
                        sum += d as f64;
                        count += 1;
                        q.push_back(v);
                    }
                });
            }
        }
        (sum, count)
    };

    let (total_sum, total_count) = if parallel {
        let run = || {
            active
                .par_iter()
                .map(|&s| source_sum(s))
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        if let Some(w) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(w.max(1))
                .build()
                .map(|p| p.install(run))
                .unwrap_or_else(|_| run())
        } else {
            run()
        }
    } else {
        let mut s_acc = 0.0;
        let mut c_acc = 0u64;
        for &s in &active {
            let (ds, dc) = source_sum(s);
            s_acc += ds;
            c_acc += dc;
        }
        (s_acc, c_acc)
    };

    if total_count == 0 {
        0.0
    } else {
        total_sum / (total_count as f64)
    }
}

/// Computes unweighted eccentricity for each node (`0` for inactive/isolated).
pub fn eccentricities<G: GraphView>(
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<usize> {
    let n = graph.node_capacity();
    let active: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    let compute_one = |s_idx: usize| -> usize {
        let mut dist = vec![u32::MAX; n];
        let mut q = VecDeque::new();
        dist[s_idx] = 0;
        q.push_back(NodeId(s_idx as u32));
        let mut max_d = 0usize;
        while let Some(u) = q.pop_front() {
            let d = dist[u.as_usize()];
            max_d = max_d.max(d as usize);
            graph.visit_out_neighbors(u, |v, _| {
                let vi = v.as_usize();
                if dist[vi] == u32::MAX {
                    dist[vi] = d + 1;
                    q.push_back(v);
                }
            });
        }
        max_d
    };

    let mut ecc = vec![0usize; n];
    if parallel {
        let run = || {
            active
                .par_iter()
                .map(|&s| (s, compute_one(s)))
                .collect::<Vec<_>>()
        };
        let pairs = if let Some(w) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(w.max(1))
                .build()
                .map(|p| p.install(run))
                .unwrap_or_else(|_| run())
        } else {
            run()
        };
        for (s, e) in pairs {
            ecc[s] = e;
        }
    } else {
        for &s in &active {
            ecc[s] = compute_one(s);
        }
    }
    ecc
}

/// Computes the graph diameter (maximum node eccentricity).
pub fn diameter<G: GraphView>(graph: &G, parallel: bool, workers: Option<usize>) -> usize {
    eccentricities(graph, parallel, workers)
        .into_iter()
        .max()
        .unwrap_or(0)
}

/// Computes the graph radius (minimum non-zero eccentricity among active nodes, or 0).
pub fn radius<G: GraphView>(graph: &G, parallel: bool, workers: Option<usize>) -> usize {
    let ecc = eccentricities(graph, parallel, workers);
    (0..graph.node_capacity())
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .map(|i| ecc[i])
        .min()
        .unwrap_or(0)
}

/// Runs A* shortest path from `source` to `target` using a caller-supplied admissible heuristic.
pub fn astar_path<G: GraphView, H: Fn(NodeId) -> f64>(
    graph: &G,
    source: NodeId,
    target: NodeId,
    heuristic: H,
) -> Result<Option<(f64, Vec<NodeId>)>> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    if !graph.has_node(target) {
        return Err(GraphError::NodeNotFound(target));
    }
    if source == target {
        return Ok(Some((0.0, vec![source])));
    }
    let n = graph.node_capacity();
    let mut g_score = vec![f64::INFINITY; n];
    let mut parents = vec![u32::MAX; n];
    let mut closed = vec![false; n];
    g_score[source.as_usize()] = 0.0;

    let mut heap = BinaryHeap::new();
    heap.push(HeapState {
        dist: heuristic(source).max(0.0),
        node: source,
    });

    while let Some(HeapState { node: u, .. }) = heap.pop() {
        if u == target {
            let mut path = Vec::new();
            let mut cur = target;
            loop {
                path.push(cur);
                if cur == source {
                    break;
                }
                let p = parents[cur.as_usize()];
                if p == u32::MAX {
                    return Ok(None);
                }
                cur = NodeId(p);
            }
            path.reverse();
            return Ok(Some((g_score[target.as_usize()], path)));
        }
        let ui = u.as_usize();
        if closed[ui] {
            continue;
        }
        closed[ui] = true;
        let g_u = g_score[ui];
        graph.visit_out_neighbors(u, |v, w| {
            let vi = v.as_usize();
            if closed[vi] {
                return;
            }
            let alt = g_u + w.max(0.0);
            if alt < g_score[vi] {
                g_score[vi] = alt;
                parents[vi] = u.as_u32();
                let f = alt + heuristic(v).max(0.0);
                heap.push(HeapState { dist: f, node: v });
            }
        });
    }
    Ok(None)
}
