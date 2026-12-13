use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

/// Result of a minimum/maximum spanning tree (or forest) computation.
#[derive(Clone, Debug, PartialEq)]
pub struct MstResult {
    pub edges: Vec<(NodeId, NodeId, f64)>,
    pub total_weight: f64,
}

fn kruskal_ordered<G: GraphView>(graph: &G, descending: bool) -> Result<MstResult> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let n = graph.node_capacity();
    let mut edges: Vec<(NodeId, NodeId, f64)> = Vec::new();
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, w| {
            if u.0 < v.0 {
                edges.push((u, v, w));
            }
        });
    }

    if descending {
        edges.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| (a.0, a.1).cmp(&(b.0, b.1))));
    } else {
        edges.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| (a.0, a.1).cmp(&(b.0, b.1))));
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank: Vec<u8> = vec![0; n];

    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }

    let mut mst_edges = Vec::new();
    let mut total_weight = 0.0;
    for (u, v, w) in edges {
        let mut ru = find(&mut parent, u.as_u32());
        let mut rv = find(&mut parent, v.as_u32());
        if ru != rv {
            if rank[ru as usize] < rank[rv as usize] {
                std::mem::swap(&mut ru, &mut rv);
            }
            parent[rv as usize] = ru;
            if rank[ru as usize] == rank[rv as usize] {
                rank[ru as usize] += 1;
            }
            mst_edges.push((u, v, w));
            total_weight += w;
        }
    }

    Ok(MstResult {
        edges: mst_edges,
        total_weight,
    })
}

/// Computes a Minimum Spanning Forest on an undirected graph using Kruskal's algorithm.
pub fn kruskal_mst<G: GraphView>(graph: &G) -> Result<MstResult> {
    kruskal_ordered(graph, false)
}

/// Computes a Maximum Spanning Forest on an undirected graph using Kruskal's algorithm.
pub fn maximum_spanning_tree<G: GraphView>(graph: &G) -> Result<MstResult> {
    kruskal_ordered(graph, true)
}

#[derive(Copy, Clone, Debug)]
struct PrimEdge {
    weight: f64,
    from: NodeId,
    to: NodeId,
}

impl PartialEq for PrimEdge {
    fn eq(&self, other: &Self) -> bool {
        self.weight.to_bits() == other.weight.to_bits()
            && self.from == other.from
            && self.to == other.to
    }
}
impl Eq for PrimEdge {}
impl Ord for PrimEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .weight
            .total_cmp(&self.weight)
            .then_with(|| other.to.cmp(&self.to))
            .then_with(|| other.from.cmp(&self.from))
    }
}
impl PartialOrd for PrimEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes a Minimum Spanning Forest on an undirected graph using Prim's algorithm.
pub fn prim_mst<G: GraphView>(graph: &G) -> Result<MstResult> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let n = graph.node_capacity();
    let mut visited = vec![false; n];
    let mut mst_edges = Vec::new();
    let mut total_weight = 0.0;
    let mut heap = BinaryHeap::new();

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        graph.visit_out_neighbors(start, |v, w| {
            if v != start && !visited[v.as_usize()] {
                heap.push(PrimEdge {
                    weight: w,
                    from: start,
                    to: v,
                });
            }
        });

        while let Some(PrimEdge { weight, from, to }) = heap.pop() {
            let ti = to.as_usize();
            if visited[ti] {
                continue;
            }
            visited[ti] = true;
            let (a, b) = if from.0 < to.0 {
                (from, to)
            } else {
                (to, from)
            };
            mst_edges.push((a, b, weight));
            total_weight += weight;
            graph.visit_out_neighbors(to, |nbr, w| {
                if !visited[nbr.as_usize()] {
                    heap.push(PrimEdge {
                        weight: w,
                        from: to,
                        to: nbr,
                    });
                }
            });
        }
    }

    Ok(MstResult {
        edges: mst_edges,
        total_weight,
    })
}
