use std::collections::{HashMap, HashSet};

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{CsrGraph, GraphView};

fn dense_node_map<G: GraphView>(graph: &G) -> (Vec<NodeId>, Vec<u32>) {
    let cap = graph.node_capacity();
    let mut dense_to_orig = Vec::with_capacity(graph.node_count());
    let mut orig_to_dense = vec![u32::MAX; cap];
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            orig_to_dense[i] = dense_to_orig.len() as u32;
            dense_to_orig.push(u);
        }
    }
    (dense_to_orig, orig_to_dense)
}

fn collect_csr_from_edge_map(
    num_nodes: usize,
    directed: bool,
    edge_weights: HashMap<(u32, u32), Option<f64>>,
) -> Result<CsrGraph> {
    let mut edges = Vec::with_capacity(edge_weights.len());
    let mut weights = Vec::with_capacity(edge_weights.len());
    let mut has_weight = false;
    let mut pairs: Vec<_> = edge_weights.into_iter().collect();
    pairs.sort_unstable_by_key(|&(k, _)| k);
    for ((u, v), w_opt) in pairs {
        edges.push((NodeId(u), NodeId(v)));
        if let Some(w) = w_opt {
            has_weight = true;
            weights.push(w);
        } else {
            weights.push(1.0);
        }
    }
    CsrGraph::from_edges(
        num_nodes,
        directed,
        &edges,
        if has_weight { Some(&weights) } else { None },
    )
}

/// Composes two indexed graphs over aligned node slots (`0..max(cap1, cap2)`),
/// keeping the union of edges (edges from `g2` overwrite `g1` weights on overlap).
pub fn compose_graphs<G1: GraphView, G2: GraphView>(g1: &G1, g2: &G2) -> Result<CsrGraph> {
    if g1.is_directed() != g2.is_directed() {
        return Err(GraphError::PropertyError(
            "compose requires both graphs to have matching directedness".into(),
        ));
    }
    let directed = g1.is_directed();
    let cap = g1.node_capacity().max(g2.node_capacity());
    let mut map: HashMap<(u32, u32), Option<f64>> = HashMap::new();

    for u_idx in 0..g1.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !g1.has_node(u) {
            continue;
        }
        g1.visit_out_neighbors(u, |v, w| {
            if directed || u <= v {
                let weight = if (w - 1.0).abs() > f64::EPSILON {
                    Some(w)
                } else {
                    None
                };
                map.insert((u.0, v.0), weight);
            }
        });
    }
    for u_idx in 0..g2.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !g2.has_node(u) {
            continue;
        }
        g2.visit_out_neighbors(u, |v, w| {
            if directed || u <= v {
                let weight = if (w - 1.0).abs() > f64::EPSILON {
                    Some(w)
                } else {
                    None
                };
                map.insert((u.0, v.0), weight);
            }
        });
    }

    collect_csr_from_edge_map(cap, directed, map)
}

/// Computes the edge/node intersection of two graphs over shared active slots.
pub fn intersection_graphs<G1: GraphView, G2: GraphView>(g1: &G1, g2: &G2) -> Result<CsrGraph> {
    if g1.is_directed() != g2.is_directed() {
        return Err(GraphError::PropertyError(
            "intersection requires both graphs to have matching directedness".into(),
        ));
    }
    let directed = g1.is_directed();
    let cap = g1.node_capacity().min(g2.node_capacity());
    let mut map: HashMap<(u32, u32), Option<f64>> = HashMap::new();

    for u_idx in 0..cap {
        let u = NodeId(u_idx as u32);
        if !g1.has_node(u) || !g2.has_node(u) {
            continue;
        }
        g1.visit_out_neighbors(u, |v, w| {
            if (directed || u <= v) && g2.has_edge(u, v) {
                let weight = if (w - 1.0).abs() > f64::EPSILON {
                    Some(w)
                } else {
                    None
                };
                map.insert((u.0, v.0), weight);
            }
        });
    }

    collect_csr_from_edge_map(cap, directed, map)
}

/// Computes the disjoint union of two graphs, compacting `g1` nodes then shifting `g2` nodes.
pub fn disjoint_union_graphs<G1: GraphView, G2: GraphView>(
    g1: &G1,
    g2: &G2,
) -> Result<CsrGraph> {
    if g1.is_directed() != g2.is_directed() {
        return Err(GraphError::PropertyError(
            "disjoint_union requires both graphs to have matching directedness".into(),
        ));
    }
    let directed = g1.is_directed();
    let (d1, map1) = dense_node_map(g1);
    let (d2, map2) = dense_node_map(g2);
    let offset = d1.len() as u32;
    let total_nodes = d1.len() + d2.len();

    let mut edges = Vec::with_capacity(g1.edge_count() + g2.edge_count());
    let mut weights = Vec::with_capacity(g1.edge_count() + g2.edge_count());
    let mut has_weight = false;

    for (du, &u) in d1.iter().enumerate() {
        g1.visit_out_neighbors(u, |v, w| {
            let dv = map1[v.as_usize()];
            if directed || du as u32 <= dv {
                edges.push((NodeId(du as u32), NodeId(dv)));
                if (w - 1.0).abs() > f64::EPSILON {
                    has_weight = true;
                }
                weights.push(w);
            }
        });
    }
    for (du, &u) in d2.iter().enumerate() {
        g2.visit_out_neighbors(u, |v, w| {
            let dv = map2[v.as_usize()];
            if directed || du as u32 <= dv {
                edges.push((NodeId(offset + du as u32), NodeId(offset + dv)));
                if (w - 1.0).abs() > f64::EPSILON {
                    has_weight = true;
                }
                weights.push(w);
            }
        });
    }

    CsrGraph::from_edges(
        total_nodes,
        directed,
        &edges,
        if has_weight { Some(&weights) } else { None },
    )
}

/// Returns the complement graph over active nodes (all missing non-self edges).
pub fn complement_graph<G: GraphView>(graph: &G) -> Result<CsrGraph> {
    let (dense, _) = dense_node_map(graph);
    let n = dense.len();
    let directed = graph.is_directed();
    let mut edges = Vec::new();
    for i in 0..n {
        let u = dense[i];
        let start_j = if directed { 0 } else { i + 1 };
        for j in start_j..n {
            if i == j {
                continue;
            }
            let v = dense[j];
            if !graph.has_edge(u, v) {
                edges.push((NodeId(i as u32), NodeId(j as u32)));
            }
        }
    }
    CsrGraph::from_edges(n, directed, &edges, None)
}

/// Returns a new `CsrGraph` with reversed edge orientations (or equivalent undirected CSR).
pub fn reverse_graph<G: GraphView>(graph: &G) -> Result<CsrGraph> {
    let (dense, map) = dense_node_map(graph);
    let directed = graph.is_directed();
    let mut edges = Vec::with_capacity(graph.edge_count());
    let mut weights = Vec::with_capacity(graph.edge_count());
    let mut has_weight = false;

    for (du, &u) in dense.iter().enumerate() {
        g_visit_weighted(graph, u, |v, w| {
            let dv = map[v.as_usize()];
            if directed {
                edges.push((NodeId(dv), NodeId(du as u32)));
                if (w - 1.0).abs() > f64::EPSILON {
                    has_weight = true;
                }
                weights.push(w);
            } else if du as u32 <= dv {
                edges.push((NodeId(du as u32), NodeId(dv)));
                if (w - 1.0).abs() > f64::EPSILON {
                    has_weight = true;
                }
                weights.push(w);
            }
        });
    }

    CsrGraph::from_edges(
        dense.len(),
        directed,
        &edges,
        if has_weight { Some(&weights) } else { None },
    )
}

#[inline]
fn g_visit_weighted<G: GraphView, F: FnMut(NodeId, f64)>(graph: &G, u: NodeId, mut f: F) {
    graph.visit_out_neighbors(u, |v, w| f(v, w));
}

/// Converts any graph to an undirected `CsrGraph`.
pub fn to_undirected_graph<G: GraphView>(graph: &G) -> Result<CsrGraph> {
    let (dense, map) = dense_node_map(graph);
    let mut seen: HashMap<(u32, u32), Option<f64>> = HashMap::new();
    for (du, &u) in dense.iter().enumerate() {
        let du32 = du as u32;
        graph.visit_out_neighbors(u, |v, w| {
            let dv = map[v.as_usize()];
            let key = if du32 <= dv { (du32, dv) } else { (dv, du32) };
            let weight = if (w - 1.0).abs() > f64::EPSILON {
                Some(w)
            } else {
                None
            };
            seen.insert(key, weight);
        });
    }
    collect_csr_from_edge_map(dense.len(), false, seen)
}

/// Converts any graph to a directed `CsrGraph` (each undirected edge becomes two directed edges).
pub fn to_directed_graph<G: GraphView>(graph: &G) -> Result<CsrGraph> {
    let (dense, map) = dense_node_map(graph);
    let mut edges = Vec::with_capacity(graph.edge_count() * 2);
    let mut weights = Vec::with_capacity(graph.edge_count() * 2);
    let mut has_weight = false;
    let mut seen: HashSet<(u32, u32)> = HashSet::new();

    for (du, &u) in dense.iter().enumerate() {
        let du32 = du as u32;
        graph.visit_out_neighbors(u, |v, w| {
            let dv = map[v.as_usize()];
            if seen.insert((du32, dv)) {
                edges.push((NodeId(du32), NodeId(dv)));
                if (w - 1.0).abs() > f64::EPSILON {
                    has_weight = true;
                }
                weights.push(w);
            }
        });
    }

    CsrGraph::from_edges(
        dense.len(),
        true,
        &edges,
        if has_weight { Some(&weights) } else { None },
    )
}
