use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;
use crate::workspace::TraversalWorkspace;

/// Result of a Breadth-First Search starting from `source`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BfsResult {
    pub order: Vec<NodeId>,
    pub parents: Vec<u32>,
    pub distances: Vec<u32>,
}

/// Result of a Depth-First Search starting from `source`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DfsResult {
    pub order: Vec<NodeId>,
    pub parents: Vec<u32>,
}

/// Runs iterative Breadth-First Search from `source` using a reusable `TraversalWorkspace`.
pub fn bfs_with_workspace<G: GraphView>(
    graph: &G,
    source: NodeId,
    ws: &mut TraversalWorkspace,
) -> Result<BfsResult> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    let n = graph.node_capacity();
    ws.prepare(n);

    let mut order = Vec::new();
    ws.visited.set(source.as_usize());
    ws.distances[source.as_usize()] = 0;
    ws.queue.push_back(source);

    while let Some(u) = ws.queue.pop_front() {
        order.push(u);
        let next_dist = ws.distances[u.as_usize()] + 1;
        if let Some(slice) = graph.out_neighbors_slice(u) {
            for &v in slice {
                let vi = v.as_usize();
                if ws.visited.test_and_set(vi) {
                    ws.parents[vi] = u.as_u32();
                    ws.distances[vi] = next_dist;
                    ws.queue.push_back(v);
                }
            }
        } else {
            graph.visit_out_neighbors(u, |v, _| {
                let vi = v.as_usize();
                if ws.visited.test_and_set(vi) {
                    ws.parents[vi] = u.as_u32();
                    ws.distances[vi] = next_dist;
                    ws.queue.push_back(v);
                }
            });
        }
    }

    Ok(BfsResult {
        order,
        parents: ws.parents.clone(),
        distances: ws.distances.clone(),
    })
}

/// Convenience wrapper for BFS without an external workspace.
pub fn bfs<G: GraphView>(graph: &G, source: NodeId) -> Result<BfsResult> {
    let mut ws = TraversalWorkspace::new();
    bfs_with_workspace(graph, source, &mut ws)
}

/// Runs iterative Depth-First Search from `source` using a reusable `TraversalWorkspace`.
pub fn dfs_with_workspace<G: GraphView>(
    graph: &G,
    source: NodeId,
    ws: &mut TraversalWorkspace,
) -> Result<DfsResult> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    let n = graph.node_capacity();
    ws.prepare(n);

    let mut order = Vec::new();
    ws.stack.push(source);

    let mut scratch_nbrs = Vec::new();
    while let Some(u) = ws.stack.pop() {
        let ui = u.as_usize();
        if !ws.visited.test_and_set(ui) {
            continue;
        }
        order.push(u);
        scratch_nbrs.clear();
        if let Some(slice) = graph.out_neighbors_slice(u) {
            scratch_nbrs.extend_from_slice(slice);
        } else {
            graph.visit_out_neighbors(u, |v, _| scratch_nbrs.push(v));
        }
        // Push in reverse so first neighbor is popped first
        for &v in scratch_nbrs.iter().rev() {
            let vi = v.as_usize();
            if !ws.visited.get(vi) {
                if ws.parents[vi] == u32::MAX && v != source {
                    ws.parents[vi] = u.as_u32();
                }
                ws.stack.push(v);
            }
        }
    }

    Ok(DfsResult {
        order,
        parents: ws.parents.clone(),
    })
}

/// Convenience wrapper for DFS without an external workspace.
pub fn dfs<G: GraphView>(graph: &G, source: NodeId) -> Result<DfsResult> {
    let mut ws = TraversalWorkspace::new();
    dfs_with_workspace(graph, source, &mut ws)
}
