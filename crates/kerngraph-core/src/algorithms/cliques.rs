use std::collections::HashSet;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

fn build_simple_undirected_adj<G: GraphView>(graph: &G) -> Result<(Vec<NodeId>, Vec<Vec<usize>>)> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    let cap = graph.node_capacity();
    let mut active = Vec::with_capacity(graph.node_count());
    let mut orig_to_dense = vec![usize::MAX; cap];
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            orig_to_dense[i] = active.len();
            active.push(u);
        }
    }

    let n = active.len();
    let mut adj = vec![Vec::new(); n];
    for (ui, &u) in active.iter().enumerate() {
        graph.visit_out_neighbors(u, |v, _| {
            let vi = orig_to_dense[v.as_usize()];
            if vi != usize::MAX && vi != ui {
                adj[ui].push(vi);
            }
        });
        adj[ui].sort_unstable();
        adj[ui].dedup();
    }
    Ok((active, adj))
}

/// Enumerates all maximal cliques in an undirected graph using Bron-Kerbosch with Tomita pivoting.
pub fn find_cliques<G: GraphView>(graph: &G) -> Result<Vec<Vec<NodeId>>> {
    let (active, adj) = build_simple_undirected_adj(graph)?;
    let n = active.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Compute degeneracy ordering for top-level efficiency
    let mut deg: Vec<usize> = adj.iter().map(|nbrs| nbrs.len()).collect();
    let mut removed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = 0usize;
        let mut best_d = usize::MAX;
        for u in 0..n {
            if !removed[u] && deg[u] < best_d {
                best_d = deg[u];
                best = u;
            }
        }
        removed[best] = true;
        order.push(best);
        for &v in &adj[best] {
            if !removed[v] {
                deg[v] = deg[v].saturating_sub(1);
            }
        }
    }

    let mut cliques: Vec<Vec<NodeId>> = Vec::new();
    let mut r_buf: Vec<usize> = Vec::new();
    let mut processed = vec![false; n];

    fn bron_kerbosch_pivot(
        adj: &[Vec<usize>],
        active: &[NodeId],
        r: &mut Vec<usize>,
        p: Vec<usize>,
        x: Vec<usize>,
        out: &mut Vec<Vec<NodeId>>,
    ) {
        if p.is_empty() && x.is_empty() {
            out.push(r.iter().map(|&idx| active[idx]).collect());
            return;
        }

        let p_set: HashSet<usize> = p.iter().copied().collect();
        // Choose pivot u in P U X maximizing |N(u) ∩ P|
        let mut pivot = p.first().copied().unwrap_or_else(|| x[0]);
        let mut best_overlap = 0usize;
        for &u in p.iter().chain(x.iter()) {
            let overlap = adj[u].iter().filter(|v| p_set.contains(v)).count();
            if overlap >= best_overlap {
                best_overlap = overlap;
                pivot = u;
            }
        }

        let pivot_nbrs: HashSet<usize> = adj[pivot].iter().copied().collect();
        let candidates: Vec<usize> = p
            .iter()
            .copied()
            .filter(|v| !pivot_nbrs.contains(v))
            .collect();

        let mut cur_p = p_set;
        let mut cur_x: HashSet<usize> = x.into_iter().collect();

        for v in candidates {
            r.push(v);
            let new_p: Vec<usize> = adj[v].iter().copied().filter(|w| cur_p.contains(w)).collect();
            let new_x: Vec<usize> = adj[v].iter().copied().filter(|w| cur_x.contains(w)).collect();
            bron_kerbosch_pivot(adj, active, r, new_p, new_x, out);
            r.pop();
            cur_p.remove(&v);
            cur_x.insert(v);
        }
    }

    for &v in &order {
        r_buf.clear();
        r_buf.push(v);
        let mut p = Vec::new();
        let mut x = Vec::new();
        for &nbr in &adj[v] {
            if processed[nbr] {
                x.push(nbr);
            } else {
                p.push(nbr);
            }
        }
        bron_kerbosch_pivot(&adj, &active, &mut r_buf, p, x, &mut cliques);
        processed[v] = true;
    }

    Ok(cliques)
}

/// Returns the size of the largest clique in an undirected graph.
pub fn graph_clique_number<G: GraphView>(graph: &G) -> Result<usize> {
    let cliques = find_cliques(graph)?;
    Ok(cliques.into_iter().map(|c| c.len()).max().unwrap_or(0))
}

/// Computes a maximal independent set of nodes (optionally seeded with `initial` nodes).
pub fn maximal_independent_set<G: GraphView>(
    graph: &G,
    initial: &[NodeId],
    seed: u64,
) -> Result<Vec<NodeId>> {
    let cap = graph.node_capacity();
    let mut active = Vec::with_capacity(graph.node_count());
    let mut orig_to_dense = vec![usize::MAX; cap];
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            orig_to_dense[i] = active.len();
            active.push(u);
        }
    }
    let n = active.len();
    let mut adj = vec![Vec::new(); n];
    for (ui, &u) in active.iter().enumerate() {
        graph.visit_out_neighbors(u, |v, _| {
            let vi = orig_to_dense[v.as_usize()];
            if vi != usize::MAX && vi != ui {
                adj[ui].push(vi);
                if graph.is_directed() {
                    adj[vi].push(ui);
                }
            }
        });
    }

    let mut available = vec![true; n];
    let mut indep = Vec::new();
    let mut in_set = vec![false; n];

    for &node in initial {
        if !graph.has_node(node) {
            return Err(GraphError::NodeNotFound(node));
        }
        let di = orig_to_dense[node.as_usize()];
        if !available[di] {
            return Err(GraphError::PropertyError(
                "Initial nodes do not form an independent set".into(),
            ));
        }
        in_set[di] = true;
        available[di] = false;
        indep.push(node);
        for &nbr in &adj[di] {
            if in_set[nbr] {
                return Err(GraphError::PropertyError(
                    "Initial nodes do not form an independent set".into(),
                ));
            }
            available[nbr] = false;
        }
    }

    // Deterministic xorshift64 shuffle of remaining candidate nodes
    let mut rest: Vec<usize> = (0..n).filter(|&i| available[i]).collect();
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    if rng == 0 {
        rng = 1;
    }
    for i in (1..rest.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        rest.swap(i, j);
    }

    for u in rest {
        if available[u] {
            indep.push(active[u]);
            available[u] = false;
            for &nbr in &adj[u] {
                available[nbr] = false;
            }
        }
    }
    Ok(indep)
}
