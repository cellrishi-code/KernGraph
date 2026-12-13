use std::collections::HashSet;

use crate::algorithms::connectivity::strongly_connected_components;
use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

/// Finds a fundamental cycle basis for an undirected graph (Paton's algorithm).
pub fn cycle_basis<G: GraphView>(graph: &G, root: Option<NodeId>) -> Result<Vec<Vec<NodeId>>> {
    if graph.is_directed() {
        return Err(GraphError::RequiresUndirected);
    }
    if let Some(r) = root {
        if !graph.has_node(r) {
            return Err(GraphError::NodeNotFound(r));
        }
    }
    let cap = graph.node_capacity();
    let mut cycles: Vec<Vec<NodeId>> = Vec::new();
    let mut start_nodes: Vec<usize> = (0..cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    if let Some(r) = root {
        let ri = r.as_usize();
        if let Some(pos) = start_nodes.iter().position(|&x| x == ri) {
            start_nodes.remove(pos);
            start_nodes.insert(0, ri);
        }
    }

    let mut remaining: HashSet<usize> = start_nodes.iter().copied().collect();
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    for s in start_nodes {
        if !remaining.contains(&s) {
            continue;
        }
        let mut used: Vec<Vec<usize>> = vec![Vec::new(); cap];
        let mut in_used: Vec<HashSet<usize>> = vec![HashSet::new(); cap];
        used[s].push(s);
        in_used[s].insert(s);
        let mut stack = vec![s];

        while let Some(z) = stack.pop() {
            remaining.remove(&z);
            let mut nbrs = Vec::new();
            let mut has_self_loop = false;
            graph.visit_out_neighbors(NodeId(z as u32), |v, _| {
                let vi = v.as_usize();
                if vi == z {
                    has_self_loop = true;
                } else {
                    nbrs.push(vi);
                }
            });
            if has_self_loop && seen_edges.insert((z, z)) {
                cycles.push(vec![NodeId(z as u32)]);
            }
            nbrs.sort_unstable();
            nbrs.dedup();
            for nbr in nbrs {
                let ek = if z < nbr { (z, nbr) } else { (nbr, z) };
                if !seen_edges.insert(ek) {
                    continue;
                }
                if !in_used[nbr].is_empty() {
                    // Non-tree edge between z and already-discovered nbr: walk to LCA
                    let pn = &used[nbr];
                    let mut cyc = vec![NodeId(nbr as u32), NodeId(z as u32)];
                    let mut i = used[z].len();
                    while i > 0 {
                        let node = used[z][i - 1];
                        if node == z {
                            i -= 1;
                            continue;
                        }
                        if pn.contains(&node) {
                            cyc.push(NodeId(node as u32));
                            let pos_in_pn = pn.iter().position(|&x| x == node).unwrap();
                            for &pnode in pn[pos_in_pn + 1..pn.len() - 1].iter().rev() {
                                cyc.push(NodeId(pnode as u32));
                            }
                            break;
                        }
                        cyc.push(NodeId(node as u32));
                        i -= 1;
                    }
                    cycles.push(cyc);
                } else {
                    let mut path = used[z].clone();
                    path.push(nbr);
                    in_used[nbr] = path.iter().copied().collect();
                    used[nbr] = path;
                    stack.push(nbr);
                }
            }
        }
    }

    Ok(cycles)
}

/// Enumerates all elementary simple cycles in a graph.
///
/// Uses Johnson's algorithm over strongly connected components for directed graphs,
/// and canonical cycle enumeration for undirected graphs.
pub fn simple_cycles<G: GraphView>(graph: &G) -> Result<Vec<Vec<NodeId>>> {
    let cap = graph.node_capacity();
    let mut cycles: Vec<Vec<NodeId>> = Vec::new();

    if !graph.is_directed() {
        // Build simple undirected adjacency and run canonical DFS from smallest node
        let active: Vec<usize> = (0..cap)
            .filter(|&i| graph.has_node(NodeId(i as u32)))
            .collect();
        let mut adj = vec![Vec::new(); cap];
        for &u in &active {
            graph.visit_out_neighbors(NodeId(u as u32), |v, _| {
                let vi = v.as_usize();
                if vi != u {
                    adj[u].push(vi);
                }
            });
            adj[u].sort_unstable();
            adj[u].dedup();
        }
        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        let mut path = Vec::new();
        let mut on_path = vec![false; cap];

        fn dfs_undir(
            start: usize,
            u: usize,
            parent: usize,
            adj: &[Vec<usize>],
            on_path: &mut [bool],
            path: &mut Vec<usize>,
            seen: &mut HashSet<Vec<usize>>,
            out: &mut Vec<Vec<NodeId>>,
        ) {
            for &v in &adj[u] {
                if v < start || v == parent {
                    continue;
                }
                if v == start && path.len() >= 3 {
                    // Canonicalize direction: second element < last element
                    let mut canon = path.clone();
                    if canon[1] > canon[canon.len() - 1] {
                        canon[1..].reverse();
                    }
                    if seen.insert(canon.clone()) {
                        out.push(canon.into_iter().map(|i| NodeId(i as u32)).collect());
                    }
                } else if !on_path[v] && v > start {
                    on_path[v] = true;
                    path.push(v);
                    dfs_undir(start, v, u, adj, on_path, path, seen, out);
                    path.pop();
                    on_path[v] = false;
                }
            }
        }

        for &s in &active {
            on_path[s] = true;
            path.push(s);
            dfs_undir(s, s, usize::MAX, &adj, &mut on_path, &mut path, &mut seen, &mut cycles);
            path.pop();
            on_path[s] = false;
        }
        return Ok(cycles);
    }

    // Directed graph: Johnson's algorithm
    // Self-loops first
    for i in 0..cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) && graph.has_edge(u, u) {
            cycles.push(vec![u]);
        }
    }

    let sccs = strongly_connected_components(graph);
    for mut comp in sccs {
        if comp.len() < 2 {
            continue;
        }
        comp.sort_unstable();
        let k = comp.len();
        let mut global_to_local = vec![usize::MAX; cap];
        for (li, &u) in comp.iter().enumerate() {
            global_to_local[u.as_usize()] = li;
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (li, &u) in comp.iter().enumerate() {
            graph.visit_out_neighbors(u, |v, _| {
                let lv = global_to_local[v.as_usize()];
                if lv != usize::MAX && lv != li {
                    adj[li].push(lv);
                }
            });
            adj[li].sort_unstable();
            adj[li].dedup();
        }

        let mut blocked = vec![false; k];
        let mut b_map: Vec<HashSet<usize>> = vec![HashSet::new(); k];
        let mut stack: Vec<usize> = Vec::new();

        fn unblock(u: usize, blocked: &mut [bool], b_map: &mut [HashSet<usize>]) {
            let mut work = vec![u];
            while let Some(curr) = work.pop() {
                if blocked[curr] {
                    blocked[curr] = false;
                    for w in b_map[curr].drain() {
                        if blocked[w] {
                            work.push(w);
                        }
                    }
                }
            }
        }

        fn circuit(
            s: usize,
            v: usize,
            adj: &[Vec<usize>],
            comp: &[NodeId],
            blocked: &mut [bool],
            b_map: &mut [HashSet<usize>],
            stack: &mut Vec<usize>,
            out: &mut Vec<Vec<NodeId>>,
        ) -> bool {
            let mut found = false;
            stack.push(v);
            blocked[v] = true;

            for &w in &adj[v] {
                if w < s {
                    continue;
                }
                if w == s {
                    out.push(stack.iter().map(|&idx| comp[idx]).collect());
                    found = true;
                } else if !blocked[w] && circuit(s, w, adj, comp, blocked, b_map, stack, out) {
                    found = true;
                }
            }

            if found {
                unblock(v, blocked, b_map);
            } else {
                for &w in &adj[v] {
                    if w >= s {
                        b_map[w].insert(v);
                    }
                }
            }
            stack.pop();
            found
        }

        for s in 0..k {
            for i in s..k {
                blocked[i] = false;
                b_map[i].clear();
            }
            circuit(
                s,
                s,
                &adj,
                &comp,
                &mut blocked,
                &mut b_map,
                &mut stack,
                &mut cycles,
            );
        }
    }

    Ok(cycles)
}

/// Finds a single cycle in the graph (directed or undirected), returning its edge list if one exists.
pub fn find_cycle<G: GraphView>(
    graph: &G,
    source: Option<NodeId>,
) -> Result<Option<Vec<(NodeId, NodeId)>>> {
    if let Some(s) = source {
        if !graph.has_node(s) {
            return Err(GraphError::NodeNotFound(s));
        }
    }
    let cap = graph.node_capacity();
    let mut nodes: Vec<usize> = if let Some(s) = source {
        vec![s.as_usize()]
    } else {
        (0..cap).filter(|&i| graph.has_node(NodeId(i as u32))).collect()
    };

    if nodes.is_empty() {
        return Ok(None);
    }

    // State: 0 = unvisited, 1 = exploring (on stack), 2 = finished
    let mut state = vec![0u8; cap];
    let mut parent = vec![usize::MAX; cap];

    for start in nodes.drain(..) {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
        let mut nbrs0 = Vec::new();
        graph.visit_out_neighbors(NodeId(start as u32), |v, _| nbrs0.push(v.as_usize()));
        state[start] = 1;
        stack.push((start, nbrs0, 0));

        while let Some((u, nbrs, cursor)) = stack.last_mut() {
            let u_val = *u;
            if *cursor >= nbrs.len() {
                state[u_val] = 2;
                stack.pop();
                continue;
            }
            let v = nbrs[*cursor];
            *cursor += 1;

            if !graph.is_directed() && v == parent[u_val] {
                continue;
            }
            if state[v] == 1 {
                // Reconstruct cycle edges ending with (u_val, v)
                let mut edges = vec![(NodeId(u_val as u32), NodeId(v as u32))];
                let mut cur = u_val;
                while cur != v && parent[cur] != usize::MAX {
                    let p = parent[cur];
                    edges.push((NodeId(p as u32), NodeId(cur as u32)));
                    cur = p;
                }
                edges.reverse();
                return Ok(Some(edges));
            } else if state[v] == 0 {
                parent[v] = u_val;
                state[v] = 1;
                let mut v_nbrs = Vec::new();
                graph.visit_out_neighbors(NodeId(v as u32), |w, _| v_nbrs.push(w.as_usize()));
                stack.push((v, v_nbrs, 0));
            }
        }
    }

    Ok(None)
}
