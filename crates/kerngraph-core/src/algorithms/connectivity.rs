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
