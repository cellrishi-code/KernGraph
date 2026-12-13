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
/// Runs multi-level Phase 1 (local modularity optimization) + Phase 2 (community coarsening)
/// over undirected (or symmetrized) edge weights in pure Rust.
pub fn louvain_communities<G: GraphView>(
    graph: &G,
    resolution: f64,
    max_iter: usize,
) -> (Vec<Vec<NodeId>>, f64) {
    let n_cap = graph.node_capacity();
    let active: Vec<usize> = (0..n_cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    if active.is_empty() {
        return (Vec::new(), 0.0);
    }

    let m_nodes = active.len();
    let mut orig_to_dense = vec![usize::MAX; n_cap];
    for (dense_i, &orig_i) in active.iter().enumerate() {
        orig_to_dense[orig_i] = dense_i;
    }

    // Build initial symmetric undirected adjacency list over dense indices 0..m_nodes
    let mut edge_map: HashMap<(usize, usize), f64> = HashMap::new();
    for (ui, &orig_u) in active.iter().enumerate() {
        let u = NodeId(orig_u as u32);
        graph.visit_out_neighbors(u, |v, w| {
            let vi = orig_to_dense[v.as_usize()];
            if vi == usize::MAX {
                return;
            }
            let weight = w.abs().max(0.0);
            if weight == 0.0 {
                return;
            }
            if graph.is_directed() {
                if ui == vi {
                    *edge_map.entry((ui, ui)).or_insert(0.0) += weight;
                } else {
                    let (a, b) = if ui < vi { (ui, vi) } else { (vi, ui) };
                    *edge_map.entry((a, b)).or_insert(0.0) += weight;
                }
            } else if ui <= vi {
                *edge_map.entry((ui, vi)).or_insert(0.0) += weight;
            }
        });
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m_nodes];
    for ((a, b), w) in edge_map {
        if a == b {
            adj[a].push((a, w));
        } else {
            adj[a].push((b, w));
            adj[b].push((a, w));
        }
    }

    let compute_q = |adj_list: &[Vec<(usize, f64)>], comm: &[usize], two_m: f64| -> f64 {
        if two_m <= 0.0 {
            return 0.0;
        }
        let k_len = adj_list.len();
        let mut sigma_tot = vec![0.0f64; k_len];
        let mut sum_in = vec![0.0f64; k_len];
        for (u, nbrs) in adj_list.iter().enumerate() {
            let cu = comm[u];
            for &(v, w) in nbrs {
                sigma_tot[cu] += w;
                if comm[v] == cu {
                    sum_in[cu] += w;
                }
            }
        }
        let mut q = 0.0f64;
        for c in 0..k_len {
            if sigma_tot[c] > 0.0 || sum_in[c] > 0.0 {
                q += (sum_in[c] / two_m) - resolution * (sigma_tot[c] / two_m).powi(2);
            }
        }
        q
    };

    let mut two_m = 0.0f64;
    for nbrs in &adj {
        for &(_, w) in nbrs {
            two_m += w;
        }
    }
    if two_m <= 0.0 {
        return (
            active.into_iter().map(|i| vec![NodeId(i as u32)]).collect(),
            0.0,
        );
    }

    // Track current mapping from each original dense node -> current supernode index
    let mut node_to_super: Vec<usize> = (0..m_nodes).collect();
    let mut best_q = compute_q(&adj, &node_to_super, two_m);
    let max_passes = max_iter.max(1);

    for _level in 0..max_passes {
        let cur_n = adj.len();
        let mut k_i = vec![0.0f64; cur_n];
        for (u, nbrs) in adj.iter().enumerate() {
            let mut deg = 0.0;
            for &(_, w) in nbrs {
                deg += w;
            }
            k_i[u] = deg;
        }

        let mut comm: Vec<usize> = (0..cur_n).collect();
        let mut sigma_tot = k_i.clone();
        let mut nbr_comm_weight: HashMap<usize, f64> = HashMap::new();
        let mut any_level_move = false;

        for _ in 0..max_passes {
            let mut moved = false;
            for u in 0..cur_n {
                let old_c = comm[u];
                sigma_tot[old_c] -= k_i[u];

                nbr_comm_weight.clear();
                for &(v, w) in &adj[u] {
                    if v != u {
                        *nbr_comm_weight.entry(comm[v]).or_insert(0.0) += w;
                    }
                }

                let k_u_old = nbr_comm_weight.get(&old_c).copied().unwrap_or(0.0);
                let mut best_c = old_c;
                let mut best_gain = 0.0f64;

                let mut candidates: Vec<(usize, f64)> = nbr_comm_weight.drain().collect();
                candidates.sort_unstable_by_key(|&(c, _)| c);

                for (target_c, k_u_in) in candidates {
                    if target_c == old_c {
                        continue;
                    }
                    let gain = (k_u_in - k_u_old)
                        - resolution * k_i[u] * (sigma_tot[target_c] - sigma_tot[old_c]) / two_m;
                    if gain > best_gain + 1e-12 {
                        best_gain = gain;
                        best_c = target_c;
                    }
                }

                comm[u] = best_c;
                sigma_tot[best_c] += k_i[u];
                if best_c != old_c {
                    moved = true;
                    any_level_move = true;
                }
            }
            if !moved {
                break;
            }
        }

        if !any_level_move {
            break;
        }

        // Renumber communities compactly 0..new_n
        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut new_comm = vec![0usize; cur_n];
        for (u, &c) in comm.iter().enumerate() {
            let next_id = remap.len();
            let id = *remap.entry(c).or_insert(next_id);
            new_comm[u] = id;
        }
        let new_n = remap.len();
        let new_q = compute_q(&adj, &new_comm, two_m);
        if new_q <= best_q + 1e-12 {
            break;
        }
        best_q = new_q;

        for s in &mut node_to_super {
            *s = new_comm[*s];
        }

        if new_n == cur_n || new_n <= 1 {
            break;
        }

        // Phase 2: Coarsen graph into `new_n` supernodes preserving total edge weights & self-loops
        let mut super_edges: HashMap<(usize, usize), f64> = HashMap::new();
        for (u, nbrs) in adj.iter().enumerate() {
            let cu = new_comm[u];
            for &(v, w) in nbrs {
                let cv = new_comm[v];
                if cu == cv {
                    *super_edges.entry((cu, cu)).or_insert(0.0) += w;
                } else if cu < cv {
                    // Each undirected edge (u, v) is visited from both u and v; sum once
                    *super_edges.entry((cu, cv)).or_insert(0.0) += w;
                }
            }
        }

        let mut next_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); new_n];
        for ((a, b), w) in super_edges {
            if a == b {
                next_adj[a].push((a, w));
            } else {
                next_adj[a].push((b, w));
                next_adj[b].push((a, w));
            }
        }
        adj = next_adj;
    }

    let mut final_labels = vec![0u32; n_cap];
    for (dense_i, &orig_i) in active.iter().enumerate() {
        final_labels[orig_i] = node_to_super[dense_i] as u32;
    }

    (group_by_label(graph, &final_labels), best_q)
}

/// Computes Newman-Girvan modularity Q for a node partition.
pub fn modularity<G: GraphView>(
    graph: &G,
    communities: &[Vec<NodeId>],
    resolution: f64,
) -> crate::Result<f64> {
    let n_cap = graph.node_capacity();
    let mut node_comm = vec![usize::MAX; n_cap];
    for (cid, comp) in communities.iter().enumerate() {
        for &u in comp {
            if !graph.has_node(u) {
                return Err(crate::GraphError::NodeNotFound(u));
            }
            if node_comm[u.as_usize()] != usize::MAX {
                return Err(crate::GraphError::PropertyError(
                    "Communities must be a disjoint partition of nodes".into(),
                ));
            }
            node_comm[u.as_usize()] = cid;
        }
    }

    let mut two_m = 0.0f64;
    let mut out_deg = vec![0.0f64; communities.len()];
    let mut in_deg = vec![0.0f64; communities.len()];
    let mut intra = vec![0.0f64; communities.len()];

    for u_idx in 0..n_cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let cu = node_comm[u_idx];
        graph.visit_out_neighbors(u, |v, w| {
            let weight = w.abs().max(0.0);
            if graph.is_directed() {
                two_m += weight;
                if cu != usize::MAX {
                    out_deg[cu] += weight;
                }
                let cv = node_comm[v.as_usize()];
                if cv != usize::MAX {
                    in_deg[cv] += weight;
                }
                if cu != usize::MAX && cu == cv {
                    intra[cu] += weight;
                }
            } else {
                let factor = if v == u { 2.0 } else { 1.0 };
                two_m += weight * factor;
                if cu != usize::MAX {
                    out_deg[cu] += weight * factor;
                    let cv = node_comm[v.as_usize()];
                    if cu == cv {
                        intra[cu] += weight * factor;
                    }
                }
            }
        });
    }

    if two_m <= 0.0 {
        return Ok(0.0);
    }

    let mut q = 0.0f64;
    for c in 0..communities.len() {
        if graph.is_directed() {
            q += (intra[c] / two_m) - resolution * (out_deg[c] * in_deg[c]) / (two_m * two_m);
        } else {
            q += (intra[c] / two_m) - resolution * (out_deg[c] / two_m).powi(2);
        }
    }
    Ok(q)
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
