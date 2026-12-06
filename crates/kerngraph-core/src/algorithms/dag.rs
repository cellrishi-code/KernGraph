use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{GraphView, ReverseIndex};

/// Computes a topological ordering of a directed acyclic graph (DAG) using Kahn's algorithm.
///
/// Returns `Err(GraphError::RequiresDirected)` for undirected graphs or
/// `Err(GraphError::CycleDetected)` if a cycle is present.
pub fn topological_sort<G: GraphView>(graph: &G) -> Result<Vec<NodeId>> {
    if !graph.is_directed() {
        return Err(GraphError::RequiresDirected);
    }
    let n = graph.node_capacity();
    let active = graph.node_count();
    let mut in_deg = vec![0usize; n];
    let mut queue = VecDeque::new();

    for i in 0..n {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let d = graph.in_degree(u);
            in_deg[i] = d;
            if d == 0 {
                queue.push_back(u);
            }
        }
    }

    let mut order = Vec::with_capacity(active);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            in_deg[vi] = in_deg[vi].saturating_sub(1);
            if in_deg[vi] == 0 {
                queue.push_back(v);
            }
        });
    }

    if order.len() != active {
        Err(GraphError::CycleDetected)
    } else {
        Ok(order)
    }
}

/// Checks whether the graph contains at least one cycle (supports directed and undirected).
pub fn has_cycle<G: GraphView>(graph: &G) -> bool {
    if graph.is_directed() {
        topological_sort(graph).is_err()
    } else {
        has_undirected_cycle(graph)
    }
}

fn has_undirected_cycle<G: GraphView>(graph: &G) -> bool {
    let n = graph.node_capacity();
    let mut visited = vec![false; n];
    let mut stack: Vec<(NodeId, u32)> = Vec::new();

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        stack.push((start, u32::MAX));

        while let Some((u, parent)) = stack.pop() {
            let mut found_cycle = false;
            graph.visit_out_neighbors(u, |v, _| {
                if found_cycle {
                    return;
                }
                let vi = v.as_usize();
                if v == u {
                    // Self-loop is a cycle
                    found_cycle = true;
                } else if !visited[vi] {
                    visited[vi] = true;
                    stack.push((v, u.as_u32()));
                } else if v.as_u32() != parent {
                    found_cycle = true;
                }
            });
            if found_cycle {
                return true;
            }
        }
    }
    false
}

/// Computes the longest path in a Directed Acyclic Graph (DAG) using edge weights (default 1.0).
///
/// Returns `(total_weight, path_nodes)`. Returns `Err(CycleDetected)` if cyclic.
pub fn dag_longest_path<G: GraphView>(graph: &G) -> Result<(f64, Vec<NodeId>)> {
    let order = topological_sort(graph)?;
    if order.is_empty() {
        return Ok((0.0, Vec::new()));
    }
    let n = graph.node_capacity();
    let mut dist = vec![0.0f64; n];
    let mut prev = vec![u32::MAX; n];

    for &u in &order {
        let du = dist[u.as_usize()];
        graph.visit_out_neighbors(u, |v, w| {
            let vi = v.as_usize();
            let cand = du + w;
            if cand > dist[vi] {
                dist[vi] = cand;
                prev[vi] = u.as_u32();
            }
        });
    }

    let mut best_node = order[0];
    let mut best_dist = dist[best_node.as_usize()];
    for &u in &order {
        let d = dist[u.as_usize()];
        if d > best_dist {
            best_dist = d;
            best_node = u;
        }
    }

    let mut path = Vec::new();
    let mut cur = best_node.as_u32();
    while cur != u32::MAX {
        path.push(NodeId(cur));
        cur = prev[cur as usize];
    }
    path.reverse();
    Ok((best_dist, path))
}

/// Computes lexicographically smallest topological sort order by NodeId.
pub fn lexicographical_topological_sort<G: GraphView>(graph: &G) -> Result<Vec<NodeId>> {
    if !graph.is_directed() {
        return Err(GraphError::RequiresDirected);
    }
    let n = graph.node_capacity();
    let active = graph.node_count();
    let mut in_deg = vec![0usize; n];
    let mut heap: BinaryHeap<Reverse<NodeId>> = BinaryHeap::new();

    for i in 0..n {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let d = graph.in_degree(u);
            in_deg[i] = d;
            if d == 0 {
                heap.push(Reverse(u));
            }
        }
    }

    let mut order = Vec::with_capacity(active);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            in_deg[vi] = in_deg[vi].saturating_sub(1);
            if in_deg[vi] == 0 {
                heap.push(Reverse(v));
            }
        });
    }

    if order.len() != active {
        Err(GraphError::CycleDetected)
    } else {
        Ok(order)
    }
}

/// Returns all ancestors of `node` (nodes that can reach `node`), excluding `node`.
pub fn dag_ancestors<G: GraphView>(graph: &G, node: NodeId) -> Result<Vec<NodeId>> {
    if !graph.has_node(node) {
        return Err(GraphError::NodeNotFound(node));
    }
    let rev = ReverseIndex::build(graph, false);
    let mut visited = vec![false; graph.node_capacity()];
    let mut queue = VecDeque::new();
    visited[node.as_usize()] = true;
    queue.push_back(node);
    let mut ancestors = Vec::new();

    while let Some(v) = queue.pop_front() {
        for &u in rev.in_neighbors(v) {
            let ui = u.as_usize();
            if !visited[ui] {
                visited[ui] = true;
                ancestors.push(u);
                queue.push_back(u);
            }
        }
    }
    Ok(ancestors)
}

/// Returns all descendants of `node` (nodes reachable from `node`), excluding `node`.
pub fn dag_descendants<G: GraphView>(graph: &G, node: NodeId) -> Result<Vec<NodeId>> {
    if !graph.has_node(node) {
        return Err(GraphError::NodeNotFound(node));
    }
    let mut visited = vec![false; graph.node_capacity()];
    let mut queue = VecDeque::new();
    visited[node.as_usize()] = true;
    queue.push_back(node);
    let mut descendants = Vec::new();

    while let Some(u) = queue.pop_front() {
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            if !visited[vi] {
                visited[vi] = true;
                descendants.push(v);
                queue.push_back(v);
            }
        });
    }
    Ok(descendants)
}

/// Computes the transitive reduction edge list of a DAG.
pub fn dag_transitive_reduction<G: GraphView>(graph: &G) -> Result<Vec<(NodeId, NodeId)>> {
    let order = topological_sort(graph)?;
    let n = graph.node_capacity();
    let mut reachable = vec![vec![false; n]; n];

    // Traverse in reverse topological order to compute transitive reachability
    for &u in order.iter().rev() {
        let ui = u.as_usize();
        graph.visit_out_neighbors(u, |v, _| {
            let vi = v.as_usize();
            reachable[ui][vi] = true;
            for k in 0..n {
                if reachable[vi][k] {
                    reachable[ui][k] = true;
                }
            }
        });
    }

    let mut reduced = Vec::new();
    for &u in &order {
        let mut outs = graph.out_neighbors_vec(u);
        outs.sort_unstable();
        outs.dedup();
        for &v in &outs {
            let mut indirect = false;
            for &mid in &outs {
                if mid != v && reachable[mid.as_usize()][v.as_usize()] {
                    indirect = true;
                    break;
                }
            }
            if !indirect {
                reduced.push((u, v));
            }
        }
    }
    Ok(reduced)
}
