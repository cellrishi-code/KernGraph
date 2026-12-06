use std::collections::VecDeque;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::GraphView;

#[derive(Clone, Debug)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
}

/// Computes maximum flow from `source` to `sink` using Dinic's algorithm.
///
/// Uses edge weights as capacities (defaulting to `1.0` for unweighted graphs).
pub fn dinic_max_flow<G: GraphView>(graph: &G, source: NodeId, sink: NodeId) -> Result<f64> {
    if !graph.has_node(source) {
        return Err(GraphError::NodeNotFound(source));
    }
    if !graph.has_node(sink) {
        return Err(GraphError::NodeNotFound(sink));
    }
    if source == sink {
        return Ok(0.0);
    }

    let n = graph.node_capacity();
    let mut adj: Vec<Vec<FlowEdge>> = vec![Vec::new(); n];
    for u_idx in 0..n {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, w| {
            let vi = v.as_usize();
            if u_idx == vi {
                return;
            }
            if !graph.is_directed() && u_idx > vi {
                return;
            }
            let cap = w.max(0.0);
            if cap <= 0.0 {
                return;
            }
            let fwd_idx = adj[u_idx].len();
            let rev_idx = adj[vi].len();
            adj[u_idx].push(FlowEdge {
                to: vi,
                rev: rev_idx,
                cap,
            });
            adj[vi].push(FlowEdge {
                to: u_idx,
                rev: fwd_idx,
                cap: if graph.is_directed() { 0.0 } else { cap },
            });
        });
    }

    let s = source.as_usize();
    let t = sink.as_usize();
    let mut level = vec![-1i32; n];
    let mut ptr = vec![0usize; n];
    let mut queue = VecDeque::new();
    let mut flow = 0.0f64;

    loop {
        level.fill(-1);
        level[s] = 0;
        queue.clear();
        queue.push_back(s);
        while let Some(u) = queue.pop_front() {
            for e in &adj[u] {
                if e.cap > 1e-12 && level[e.to] < 0 {
                    level[e.to] = level[u] + 1;
                    queue.push_back(e.to);
                }
            }
        }
        if level[t] < 0 {
            break;
        }
        ptr.fill(0);

        loop {
            let pushed = dfs_flow(&mut adj, &level, &mut ptr, s, t, f64::INFINITY);
            if pushed <= 1e-12 {
                break;
            }
            flow += pushed;
        }
    }

    Ok(flow)
}

fn dfs_flow(
    adj: &mut [Vec<FlowEdge>],
    level: &[i32],
    ptr: &mut [usize],
    u: usize,
    t: usize,
    pushed: f64,
) -> f64 {
    if pushed <= 1e-12 || u == t {
        return pushed;
    }
    while ptr[u] < adj[u].len() {
        let idx = ptr[u];
        let to = adj[u][idx].to;
        let cap = adj[u][idx].cap;
        if level[to] == level[u] + 1 && cap > 1e-12 {
            let tr = dfs_flow(adj, level, ptr, to, t, pushed.min(cap));
            if tr > 1e-12 {
                let rev = adj[u][idx].rev;
                adj[u][idx].cap -= tr;
                adj[to][rev].cap += tr;
                return tr;
            }
        }
        ptr[u] += 1;
    }
    0.0
}
