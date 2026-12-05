use std::cmp::Ordering;
use std::collections::BinaryHeap;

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

/// Finds an unweighted shortest path between `source` and `target` using BFS with early exit.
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
