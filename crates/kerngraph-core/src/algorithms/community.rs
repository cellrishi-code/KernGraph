use std::collections::HashMap;

use crate::node::NodeId;
use crate::storage::GraphView;

/// Fast asynchronous-order label propagation community detection.
pub fn label_propagation_communities<G: GraphView>(
    graph: &G,
    max_iter: usize,
) -> Vec<Vec<NodeId>> {
    let n = graph.node_capacity();
    let mut labels: Vec<u32> = (0..n as u32).collect();
    let mut freq: HashMap<u32, f64> = HashMap::new();

    for _ in 0..max_iter.max(1) {
        let mut changed = false;
        for u_idx in 0..n {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            freq.clear();
            graph.visit_out_neighbors(u, |v, w| {
                *freq.entry(labels[v.as_usize()]).or_insert(0.0) += w.abs().max(1.0);
            });
            if let Some((&best, _)) = freq
                .iter()
                .max_by(|(la, ca), (lb, cb)| ca.total_cmp(cb).then_with(|| lb.cmp(la)))
            {
                if best != labels[u_idx] {
                    labels[u_idx] = best;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    group_by_label(graph, &labels)
}

/// Louvain modularity optimization returning `(communities, modularity_q)`.
///
/// Operates over undirected (or symmetrized) edge weights in pure Rust.
pub fn louvain_communities<G: GraphView>(
    graph: &G,
    resolution: f64,
    max_iter: usize,
) -> (Vec<Vec<NodeId>>, f64) {
    let n = graph.node_capacity();
    let active: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    if active.is_empty() {
        return (Vec::new(), 0.0);
    }

    // Build symmetric weighted adjacency list once for phase 1/2
    let mut k_i = vec![0.0f64; n];
    let mut two_m = 0.0f64;
    for &ui in &active {
        let u = NodeId(ui as u32);
        graph.visit_out_neighbors(u, |v, w| {
            let weight = w.abs().max(0.0);
            k_i[ui] += weight;
            if graph.is_directed() && v != u {
                k_i[v.as_usize()] += weight;
                two_m += 2.0 * weight;
            } else if !graph.is_directed() && v == u {
                k_i[ui] += weight;
                two_m += 2.0 * weight;
            } else {
                two_m += weight;
            }
        });
    }
    if two_m <= 0.0 {
        return (active.into_iter().map(|i| vec![NodeId(i as u32)]).collect(), 0.0);
    }

    let mut comm: Vec<u32> = (0..n as u32).collect();
    let mut sigma_tot = k_i.clone();
    let mut nbr_comm_weight: HashMap<u32, f64> = HashMap::new();

    for _ in 0..max_iter.max(1) {
        let mut moved = false;
        for &ui in &active {
            let u = NodeId(ui as u32);
            let old_c = comm[ui];
            sigma_tot[old_c as usize] -= k_i[ui];

            nbr_comm_weight.clear();
            graph.visit_out_neighbors(u, |v, w| {
                if v != u {
                    *nbr_comm_weight.entry(comm[v.as_usize()]).or_insert(0.0) += w.abs().max(0.0);
                }
            });

            let mut best_c = old_c;
            let mut best_gain = 0.0f64;
            let mut candidates: Vec<(u32, f64)> = nbr_comm_weight.drain().collect();
            candidates.sort_unstable_by_key(|&(c, _)| c);

            for (target_c, k_i_in) in candidates {
                let gain = k_i_in - resolution * (sigma_tot[target_c as usize] * k_i[ui]) / two_m;
                if gain > best_gain + 1e-12 {
                    best_gain = gain;
                    best_c = target_c;
                }
            }

            comm[ui] = best_c;
            sigma_tot[best_c as usize] += k_i[ui];
            if best_c != old_c {
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    // Compute modularity Q
    let mut sum_in = vec![0.0f64; n];
    for &ui in &active {
        let u = NodeId(ui as u32);
        let cu = comm[ui] as usize;
        graph.visit_out_neighbors(u, |v, w| {
            if comm[v.as_usize()] as usize == cu {
                sum_in[cu] += w.abs().max(0.0);
            }
        });
    }
    let mut q = 0.0f64;
    for c in 0..n {
        if sigma_tot[c] > 0.0 || sum_in[c] > 0.0 {
            q += (sum_in[c] / two_m) - resolution * (sigma_tot[c] / two_m).powi(2);
        }
    }

    (group_by_label(graph, &comm), q)
}

fn group_by_label<G: GraphView>(graph: &G, labels: &[u32]) -> Vec<Vec<NodeId>> {
    let mut buckets: HashMap<u32, Vec<NodeId>> = HashMap::new();
    for i in 0..graph.node_capacity() {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            buckets.entry(labels[i]).or_default().push(u);
        }
    }
    let mut out: Vec<Vec<NodeId>> = buckets.into_values().collect();
    out.sort_by_key(|c| c[0]);
    out
}
