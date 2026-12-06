use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

#[inline]
fn collect_sorted_unique_neighbors<G: GraphView>(graph: &G, u: NodeId) -> Vec<NodeId> {
    let mut nbrs = graph.out_neighbors_vec(u);
    nbrs.sort_unstable();
    nbrs.dedup();
    nbrs
}

#[inline]
fn sorted_intersect_into(a: &[NodeId], b: &[NodeId], out: &mut Vec<NodeId>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
}

fn resolve_pairs<G: GraphView>(
    graph: &G,
    pairs: Option<&[(NodeId, NodeId)]>,
) -> Result<Vec<(NodeId, NodeId)>> {
    if let Some(p) = pairs {
        for &(u, v) in p {
            if !graph.has_node(u) {
                return Err(GraphError::NodeNotFound(u));
            }
            if !graph.has_node(v) {
                return Err(GraphError::NodeNotFound(v));
            }
        }
        return Ok(p.to_vec());
    }
    let cap = graph.node_capacity();
    let active: Vec<NodeId> = (0..cap)
        .filter_map(|i| {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                Some(u)
            } else {
                None
            }
        })
        .collect();
    let mut non_edges = Vec::new();
    for (idx, &u) in active.iter().enumerate() {
        for &v in &active[idx + 1..] {
            if !graph.has_edge(u, v) {
                non_edges.push((u, v));
            }
        }
    }
    Ok(non_edges)
}

fn prepare_neighbor_sets<G: GraphView>(graph: &G) -> Vec<Vec<NodeId>> {
    let cap = graph.node_capacity();
    let mut sets = vec![Vec::new(); cap];
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            sets[i] = collect_sorted_unique_neighbors(graph, u);
        }
    }
    sets
}

/// Returns the sorted list of common neighbors of `u` and `v` in an undirected graph.
pub fn common_neighbors<G: GraphView>(graph: &G, u: NodeId, v: NodeId) -> Result<Vec<NodeId>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    if !graph.has_node(u) {
        return Err(GraphError::NodeNotFound(u));
    }
    if !graph.has_node(v) {
        return Err(GraphError::NodeNotFound(v));
    }
    let a = collect_sorted_unique_neighbors(graph, u);
    let b = collect_sorted_unique_neighbors(graph, v);
    let mut out = Vec::new();
    sorted_intersect_into(&a, &b, &mut out);
    Ok(out)
}

/// Computes Jaccard coefficient `|N(u) ∩ N(v)| / |N(u) ∪ N(v)|` for `pairs`
/// (or all non-edges when `pairs` is `None`).
pub fn jaccard_coefficient<G: GraphView>(
    graph: &G,
    pairs: Option<&[(NodeId, NodeId)]>,
) -> Result<Vec<(NodeId, NodeId, f64)>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let target_pairs = resolve_pairs(graph, pairs)?;
    let sets = prepare_neighbor_sets(graph);
    let mut common = Vec::new();
    let mut out = Vec::with_capacity(target_pairs.len());

    for (u, v) in target_pairs {
        let nu = &sets[u.as_usize()];
        let nv = &sets[v.as_usize()];
        sorted_intersect_into(nu, nv, &mut common);
        let inter = common.len();
        let union_size = nu.len() + nv.len() - inter;
        let score = if union_size == 0 {
            0.0
        } else {
            (inter as f64) / (union_size as f64)
        };
        out.push((u, v, score));
    }
    Ok(out)
}

/// Computes Adamic-Adar index `sum_{w in N(u) ∩ N(v)} 1 / ln(|N(w)|)` for `pairs`.
pub fn adamic_adar_index<G: GraphView>(
    graph: &G,
    pairs: Option<&[(NodeId, NodeId)]>,
) -> Result<Vec<(NodeId, NodeId, f64)>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let target_pairs = resolve_pairs(graph, pairs)?;
    let sets = prepare_neighbor_sets(graph);
    let mut common = Vec::new();
    let mut out = Vec::with_capacity(target_pairs.len());

    for (u, v) in target_pairs {
        let nu = &sets[u.as_usize()];
        let nv = &sets[v.as_usize()];
        sorted_intersect_into(nu, nv, &mut common);
        let mut score = 0.0;
        for &w in &common {
            let deg = sets[w.as_usize()].len();
            if deg > 1 {
                score += 1.0 / (deg as f64).ln();
            }
        }
        out.push((u, v, score));
    }
    Ok(out)
}

/// Computes Resource Allocation index `sum_{w in N(u) ∩ N(v)} 1 / |N(w)|` for `pairs`.
pub fn resource_allocation_index<G: GraphView>(
    graph: &G,
    pairs: Option<&[(NodeId, NodeId)]>,
) -> Result<Vec<(NodeId, NodeId, f64)>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let target_pairs = resolve_pairs(graph, pairs)?;
    let sets = prepare_neighbor_sets(graph);
    let mut common = Vec::new();
    let mut out = Vec::with_capacity(target_pairs.len());

    for (u, v) in target_pairs {
        let nu = &sets[u.as_usize()];
        let nv = &sets[v.as_usize()];
        sorted_intersect_into(nu, nv, &mut common);
        let mut score = 0.0;
        for &w in &common {
            let deg = sets[w.as_usize()].len();
            if deg > 0 {
                score += 1.0 / (deg as f64);
            }
        }
        out.push((u, v, score));
    }
    Ok(out)
}

/// Computes Preferential Attachment score `|N(u)| * |N(v)|` for `pairs`.
pub fn preferential_attachment<G: GraphView>(
    graph: &G,
    pairs: Option<&[(NodeId, NodeId)]>,
) -> Result<Vec<(NodeId, NodeId, u64)>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let target_pairs = resolve_pairs(graph, pairs)?;
    let mut out = Vec::with_capacity(target_pairs.len());
    for (u, v) in target_pairs {
        let du = graph.out_degree(u) as u64;
        let dv = graph.out_degree(v) as u64;
        out.push((u, v, du * dv));
    }
    Ok(out)
}
