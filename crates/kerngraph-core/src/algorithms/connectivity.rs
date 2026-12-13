use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::node::NodeId;
use crate::storage::GraphView;
use crate::workspace::ComponentWorkspace;

/// Finds connected components (undirected graphs) or weakly connected components (directed).
pub fn connected_components<G: GraphView>(graph: &G) -> Vec<Vec<NodeId>> {
    let mut ws = ComponentWorkspace::new();
    connected_components_with_workspace(graph, &mut ws)
}

/// Finds connected components using a reusable `ComponentWorkspace`.
pub fn connected_components_with_workspace<G: GraphView>(
    graph: &G,
    ws: &mut ComponentWorkspace,
) -> Vec<Vec<NodeId>> {
    if graph.is_directed() {
        return weakly_connected_components(graph);
    }

    let n = graph.node_capacity();
    ws.prepare(n);
    let mut components = Vec::new();

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || !ws.visited.test_and_set(start_idx) {
            continue;
        }
        ws.queue.clear();
        ws.queue.push(start);
        let mut comp = Vec::new();
        let mut head = 0usize;

        while head < ws.queue.len() {
            let u = ws.queue[head];
            head += 1;
            comp.push(u);

            if let Some(slice) = graph.out_neighbors_slice(u) {
                for &v in slice {
                    if ws.visited.test_and_set(v.as_usize()) {
                        ws.queue.push(v);
                    }
                }
            } else {
                graph.visit_out_neighbors(u, |v, _| {
                    if ws.visited.test_and_set(v.as_usize()) {
                        ws.queue.push(v);
                    }
                });
            }
        }
        components.push(comp);
    }

    components
}

/// Finds weakly connected components on directed or undirected graphs using union-find.
///
/// Works without constructing an explicit reverse adjacency list, keeping memory O(V).
pub fn weakly_connected_components<G: GraphView>(graph: &G) -> Vec<Vec<NodeId>> {
    let n = graph.node_capacity();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank: Vec<u8> = vec![0; n];

    #[inline]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union(parent: &mut [u32], rank: &mut [u8], a: u32, b: u32) {
        let mut ra = find(parent, a);
        let mut rb = find(parent, b);
        if ra == rb {
            return;
        }
        if rank[ra as usize] < rank[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        parent[rb as usize] = ra;
        if rank[ra as usize] == rank[rb as usize] {
            rank[ra as usize] += 1;
        }
    }

    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            union(&mut parent, &mut rank, u_idx as u32, v.as_u32());
        });
    }

    let mut root_to_idx: Vec<u32> = vec![u32::MAX; n];
    let mut components: Vec<Vec<NodeId>> = Vec::new();
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let r = find(&mut parent, u_idx as u32) as usize;
        let comp_idx = if root_to_idx[r] == u32::MAX {
            let id = components.len() as u32;
            root_to_idx[r] = id;
            components.push(Vec::new());
            id as usize
        } else {
            root_to_idx[r] as usize
        };
        components[comp_idx].push(u);
    }

    components
}

/// Finds strongly connected components using iterative Tarjan's algorithm.
///
/// Iterative execution prevents recursion stack overflow on million-node graphs.
pub fn strongly_connected_components<G: GraphView>(graph: &G) -> Vec<Vec<NodeId>> {
    if !graph.is_directed() {
        return connected_components(graph);
    }
    let n = graph.node_capacity();
    let mut index_counter = 0u32;
    let mut indices = vec![u32::MAX; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<NodeId> = Vec::new();
    let mut call_stack: Vec<(NodeId, usize)> = Vec::new();
    let mut sccs: Vec<Vec<NodeId>> = Vec::new();

    // Pre-extract neighbor lists lazily via slice or scratch buffer per frame
    let mut neighbor_cache: Vec<Vec<NodeId>> = Vec::new();
    let use_slice = graph.node_capacity() > 0
        && (0..n)
            .find(|&i| graph.has_node(NodeId(i as u32)))
            .and_then(|i| graph.out_neighbors_slice(NodeId(i as u32)))
            .is_some();

    if !use_slice {
        neighbor_cache.resize(n, Vec::new());
        for i in 0..n {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                graph.visit_out_neighbors(u, |v, _| neighbor_cache[i].push(v));
            }
        }
    }

    for start_idx in 0..n {
        let start = NodeId(start_idx as u32);
        if !graph.has_node(start) || indices[start_idx] != u32::MAX {
            continue;
        }

        indices[start_idx] = index_counter;
        lowlink[start_idx] = index_counter;
        index_counter += 1;
        on_stack[start_idx] = true;
        tarjan_stack.push(start);
        call_stack.push((start, 0));

        while let Some((u, next_pos)) = call_stack.last_mut() {
            let u_node = *u;
            let ui = u_node.as_usize();
            let nbrs: &[NodeId] = if use_slice {
                graph.out_neighbors_slice(u_node).unwrap_or(&[])
            } else {
                &neighbor_cache[ui]
            };

            if *next_pos < nbrs.len() {
                let v = nbrs[*next_pos];
                let vi = v.as_usize();
                *next_pos += 1;

                if indices[vi] == u32::MAX {
                    indices[vi] = index_counter;
                    lowlink[vi] = index_counter;
                    index_counter += 1;
                    on_stack[vi] = true;
                    tarjan_stack.push(v);
                    call_stack.push((v, 0));
                } else if on_stack[vi] {
                    lowlink[ui] = lowlink[ui].min(indices[vi]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    let pi = parent.as_usize();
                    lowlink[pi] = lowlink[pi].min(lowlink[ui]);
                }
                if lowlink[ui] == indices[ui] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        let wi = w.as_usize();
                        on_stack[wi] = false;
                        comp.push(w);
                        if w == u_node {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    sccs
}

/// Finds connected (or weakly connected) components in parallel using a lock-free
/// Shiloach-Vishkin pointer-jumping algorithm over `AtomicU32` parent links.
pub fn connected_components_parallel<G: GraphView>(
    graph: &G,
    workers: Option<usize>,
) -> Vec<Vec<NodeId>> {
    let n = graph.node_capacity();
    if graph.node_count() == 0 {
        return Vec::new();
    }
    let parent: Vec<AtomicU32> = (0..n as u32).map(AtomicU32::new).collect();
    let active: Vec<usize> = (0..n)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();

    let run = || {
        use std::sync::atomic::AtomicBool;
        loop {
            let changed = AtomicBool::new(false);

            // Hook phase
            active.par_iter().for_each(|&ui| {
                let u = NodeId(ui as u32);
                graph.visit_out_neighbors(u, |v, _| {
                    let mut pu = parent[ui].load(Ordering::Relaxed);
                    let mut pv = parent[v.as_usize()].load(Ordering::Relaxed);
                    while pu != pv {
                        let hi = pu.max(pv) as usize;
                        let lo = pu.min(pv);
                        match parent[hi].compare_exchange_weak(
                            hi as u32,
                            lo,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                changed.store(true, Ordering::Relaxed);
                                break;
                            }
                            Err(actual) => {
                                if actual == lo {
                                    break;
                                }
                                pu = parent[ui].load(Ordering::Relaxed);
                                pv = parent[v.as_usize()].load(Ordering::Relaxed);
                            }
                        }
                    }
                });
            });

            // Shortcut / pointer-jumping phase
            active.par_iter().for_each(|&ui| {
                let mut p = parent[ui].load(Ordering::Relaxed);
                loop {
                    let gp = parent[p as usize].load(Ordering::Relaxed);
                    if gp == p {
                        break;
                    }
                    let _ = parent[ui].compare_exchange_weak(
                        p,
                        gp,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    p = gp;
                }
            });

            if !changed.load(Ordering::Relaxed) {
                break;
            }
        }
    };

    if let Some(w) = workers {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(w.max(1)).build() {
            pool.install(run);
        } else {
            run();
        }
    } else {
        run();
    }

    let mut root_to_idx = vec![u32::MAX; n];
    let mut comps: Vec<Vec<NodeId>> = Vec::new();
    for &ui in &active {
        let mut p = parent[ui].load(Ordering::Relaxed);
        while parent[p as usize].load(Ordering::Relaxed) != p {
            p = parent[p as usize].load(Ordering::Relaxed);
        }
        let cid = if root_to_idx[p as usize] == u32::MAX {
            let id = comps.len() as u32;
            root_to_idx[p as usize] = id;
            comps.push(Vec::new());
            id as usize
        } else {
            root_to_idx[p as usize] as usize
        };
        comps[cid].push(NodeId(ui as u32));
    }
    comps
}

fn unit_dinic_flow(adj_edges: &[Vec<usize>], n_verts: usize, source: usize, sink: usize) -> usize {
    #[derive(Clone)]
    struct Edge {
        to: usize,
        rev: usize,
        cap: i32,
    }
    let mut adj = vec![Vec::<Edge>::new(); n_verts];
    for (u, nbrs) in adj_edges.iter().enumerate() {
        for &v in nbrs {
            let fwd = adj[u].len();
            let rev = adj[v].len();
            adj[u].push(Edge { to: v, rev, cap: 1 });
            adj[v].push(Edge { to: u, rev: fwd, cap: 0 });
        }
    }
    let mut level = vec![-1i32; n_verts];
    let mut ptr = vec![0usize; n_verts];
    let mut q = std::collections::VecDeque::new();
    let mut flow = 0usize;

    fn dfs(
        adj: &mut [Vec<Edge>],
        level: &[i32],
        ptr: &mut [usize],
        u: usize,
        t: usize,
        pushed: i32,
    ) -> i32 {
        if pushed == 0 || u == t {
            return pushed;
        }
        while ptr[u] < adj[u].len() {
            let i = ptr[u];
            let to = adj[u][i].to;
            let cap = adj[u][i].cap;
            if level[to] == level[u] + 1 && cap > 0 {
                let tr = dfs(adj, level, ptr, to, t, pushed.min(cap));
                if tr > 0 {
                    let rev = adj[u][i].rev;
                    adj[u][i].cap -= tr;
                    adj[to][rev].cap += tr;
                    return tr;
                }
            }
            ptr[u] += 1;
        }
        0
    }

    loop {
        level.fill(-1);
        level[source] = 0;
        q.clear();
        q.push_back(source);
        while let Some(u) = q.pop_front() {
            for e in &adj[u] {
                if e.cap > 0 && level[e.to] < 0 {
                    level[e.to] = level[u] + 1;
                    q.push_back(e.to);
                }
            }
        }
        if level[sink] < 0 {
            break;
        }
        ptr.fill(0);
        loop {
            let pushed = dfs(&mut adj, &level, &mut ptr, source, sink, i32::MAX);
            if pushed == 0 {
                break;
            }
            flow += pushed as usize;
        }
    }
    flow
}

/// Computes local `(s, t)` or global edge connectivity.
pub fn edge_connectivity<G: GraphView>(
    graph: &G,
    source: Option<NodeId>,
    target: Option<NodeId>,
) -> crate::Result<usize> {
    let cap = graph.node_capacity();
    if let (Some(s), Some(t)) = (source, target) {
        if !graph.has_node(s) {
            return Err(crate::GraphError::NodeNotFound(s));
        }
        if !graph.has_node(t) {
            return Err(crate::GraphError::NodeNotFound(t));
        }
        if s == t {
            return Ok(0);
        }
        let mut adj = vec![Vec::new(); cap];
        for i in 0..cap {
            let u = NodeId(i as u32);
            if graph.has_node(u) {
                graph.visit_out_neighbors(u, |v, _| {
                    if v != u {
                        adj[i].push(v.as_usize());
                    }
                });
            }
        }
        return Ok(unit_dinic_flow(&adj, cap, s.as_usize(), t.as_usize()));
    }

    let active: Vec<usize> = (0..cap).filter(|&i| graph.has_node(NodeId(i as u32))).collect();
    if active.len() <= 1 {
        return Ok(0);
    }
    if weakly_connected_components(graph).len() > 1 {
        return Ok(0);
    }

    let mut adj = vec![Vec::new(); cap];
    for &i in &active {
        let u = NodeId(i as u32);
        graph.visit_out_neighbors(u, |v, _| {
            if v.as_usize() != i {
                adj[i].push(v.as_usize());
            }
        });
    }

    // For global edge connectivity: minimum over fixed node s and all other active nodes t (and reverse if directed)
    let mut best = usize::MAX;
    let s = active[0];
    for &t in &active[1..] {
        let f = unit_dinic_flow(&adj, cap, s, t);
        best = best.min(f);
        if graph.is_directed() {
            best = best.min(unit_dinic_flow(&adj, cap, t, s));
        }
        if best == 0 {
            return Ok(0);
        }
    }
    Ok(best)
}

/// Computes local `(s, t)` or global node connectivity via vertex-splitting Dinic flow.
pub fn node_connectivity<G: GraphView>(
    graph: &G,
    source: Option<NodeId>,
    target: Option<NodeId>,
) -> crate::Result<usize> {
    let cap = graph.node_capacity();
    let active: Vec<usize> = (0..cap).filter(|&i| graph.has_node(NodeId(i as u32))).collect();

    let st_node_conn = |s: usize, t: usize| -> usize {
        if s == t {
            return 0;
        }
        // Vertex split: i_in = 2*i, i_out = 2*i + 1
        let n_verts = cap * 2;
        #[derive(Clone)]
        struct Edge {
            to: usize,
            rev: usize,
            cap: i32,
        }
        let mut adj = vec![Vec::<Edge>::new(); n_verts];
        let add_e = |adj: &mut Vec<Vec<Edge>>, u: usize, v: usize, c: i32| {
            let f = adj[u].len();
            let r = adj[v].len();
            adj[u].push(Edge { to: v, rev: r, cap: c });
            adj[v].push(Edge { to: u, rev: f, cap: 0 });
        };

        let inf = (active.len() as i32) + 5;
        for &i in &active {
            let c = if i == s || i == t { inf } else { 1 };
            add_e(&mut adj, 2 * i, 2 * i + 1, c);
            let u = NodeId(i as u32);
            graph.visit_out_neighbors(u, |v, _| {
                let vi = v.as_usize();
                if vi != i {
                    add_e(&mut adj, 2 * i + 1, 2 * vi, inf);
                }
            });
        }

        let src = 2 * s + 1;
        let snk = 2 * t;
        let mut level = vec![-1i32; n_verts];
        let mut ptr = vec![0usize; n_verts];
        let mut q = std::collections::VecDeque::new();
        let mut flow = 0i32;

        fn dfs(
            adj: &mut [Vec<Edge>],
            level: &[i32],
            ptr: &mut [usize],
            u: usize,
            t: usize,
            pushed: i32,
        ) -> i32 {
            if pushed == 0 || u == t {
                return pushed;
            }
            while ptr[u] < adj[u].len() {
                let i = ptr[u];
                let to = adj[u][i].to;
                let cap = adj[u][i].cap;
                if level[to] == level[u] + 1 && cap > 0 {
                    let tr = dfs(adj, level, ptr, to, t, pushed.min(cap));
                    if tr > 0 {
                        let rev = adj[u][i].rev;
                        adj[u][i].cap -= tr;
                        adj[to][rev].cap += tr;
                        return tr;
                    }
                }
                ptr[u] += 1;
            }
            0
        }

        loop {
            level.fill(-1);
            level[src] = 0;
            q.clear();
            q.push_back(src);
            while let Some(u) = q.pop_front() {
                for e in &adj[u] {
                    if e.cap > 0 && level[e.to] < 0 {
                        level[e.to] = level[u] + 1;
                        q.push_back(e.to);
                    }
                }
            }
            if level[snk] < 0 {
                break;
            }
            ptr.fill(0);
            loop {
                let pushed = dfs(&mut adj, &level, &mut ptr, src, snk, i32::MAX);
                if pushed == 0 {
                    break;
                }
                flow += pushed;
                if flow >= inf {
                    return active.len().saturating_sub(1);
                }
            }
        }
        flow as usize
    };

    if let (Some(s), Some(t)) = (source, target) {
        if !graph.has_node(s) {
            return Err(crate::GraphError::NodeNotFound(s));
        }
        if !graph.has_node(t) {
            return Err(crate::GraphError::NodeNotFound(t));
        }
        return Ok(st_node_conn(s.as_usize(), t.as_usize()));
    }

    if active.len() <= 1 {
        return Ok(0);
    }
    if weakly_connected_components(graph).len() > 1 {
        return Ok(0);
    }

    let mut best = active.len() - 1;
    // Pick minimum-degree node `v_min` and test against non-neighbors (+ neighbors for complete graphs)
    for (idx_i, &u) in active.iter().enumerate() {
        for &v in &active[idx_i + 1..] {
            if !graph.has_edge(NodeId(u as u32), NodeId(v as u32)) {
                best = best.min(st_node_conn(u, v));
            }
            if graph.is_directed() && !graph.has_edge(NodeId(v as u32), NodeId(u as u32)) {
                best = best.min(st_node_conn(v, u));
            }
            if best == 0 {
                return Ok(0);
            }
        }
    }
    Ok(best)
}
