use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use rayon::prelude::*;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{GraphView, ReverseIndex};
use crate::workspace::CentralityWorkspace;

/// Result of PageRank computation.
#[derive(Clone, Debug, PartialEq)]
pub struct PageRankResult {
    pub scores: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

/// Computes PageRank on any `GraphView` (single-threaded) using a reusable `CentralityWorkspace`.
pub fn pagerank_with_workspace<G: GraphView>(
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    ws: &mut CentralityWorkspace,
) -> PageRankResult {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }

    let init = 1.0 / (n_active as f64);
    ws.prepare(n_cap, 0.0);
    let mut active_nodes = Vec::with_capacity(n_active);
    let mut dangling_nodes = Vec::new();
    let mut out_deg = vec![0usize; n_cap];

    for i in 0..n_cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            ws.current[i] = init;
            active_nodes.push(u);
            let d = graph.out_degree(u);
            out_deg[i] = d;
            if d == 0 {
                dangling_nodes.push(i);
            }
        }
    }

    let teleport = (1.0 - alpha) / (n_active as f64);
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        let mut dangling_sum = 0.0;
        for &di in &dangling_nodes {
            dangling_sum += ws.current[di];
        }
        let base = teleport + alpha * (dangling_sum / (n_active as f64));
        ws.next.fill(0.0);
        for &u in &active_nodes {
            ws.next[u.as_usize()] = base;
        }

        for &u in &active_nodes {
            let ui = u.as_usize();
            let d = out_deg[ui];
            if d == 0 {
                continue;
            }
            let contrib = alpha * ws.current[ui] / (d as f64);
            if let Some(slice) = graph.out_neighbors_slice(u) {
                for &v in slice {
                    ws.next[v.as_usize()] += contrib;
                }
            } else {
                graph.visit_out_neighbors(u, |v, _| {
                    ws.next[v.as_usize()] += contrib;
                });
            }
        }

        let mut err = 0.0;
        for &u in &active_nodes {
            let ui = u.as_usize();
            err += (ws.next[ui] - ws.current[ui]).abs();
        }
        std::mem::swap(&mut ws.current, &mut ws.next);
        if err < (n_active as f64) * tol {
            converged = true;
            break;
        }
    }

    PageRankResult {
        scores: ws.current.clone(),
        iterations: iters,
        converged,
    }
}

/// Computes single-threaded PageRank with optional edge weights and personalization vector.
pub fn pagerank_ex<G: GraphView>(
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    weighted: bool,
    personalization: Option<&[f64]>,
) -> PageRankResult {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }

    let mut pers = vec![0.0f64; n_cap];
    if let Some(p_vec) = personalization {
        let mut sum = 0.0;
        for i in 0..n_cap.min(p_vec.len()) {
            if graph.has_node(NodeId(i as u32)) && p_vec[i] > 0.0 {
                pers[i] = p_vec[i];
                sum += p_vec[i];
            }
        }
        if sum > 0.0 {
            for x in &mut pers {
                *x /= sum;
            }
        } else {
            let u_val = 1.0 / (n_active as f64);
            for i in 0..n_cap {
                if graph.has_node(NodeId(i as u32)) {
                    pers[i] = u_val;
                }
            }
        }
    } else {
        let u_val = 1.0 / (n_active as f64);
        for i in 0..n_cap {
            if graph.has_node(NodeId(i as u32)) {
                pers[i] = u_val;
            }
        }
    }

    let init = 1.0 / (n_active as f64);
    let mut current = vec![0.0f64; n_cap];
    let mut next = vec![0.0f64; n_cap];
    let mut active_nodes = Vec::with_capacity(n_active);
    let mut dangling_nodes = Vec::new();
    let mut out_weight_sum = vec![0.0f64; n_cap];

    for i in 0..n_cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            current[i] = init;
            active_nodes.push(u);
            let wsum = if weighted {
                let mut s = 0.0;
                graph.visit_out_neighbors(u, |_, w| {
                    if w > 0.0 {
                        s += w;
                    }
                });
                s
            } else {
                graph.out_degree(u) as f64
            };
            out_weight_sum[i] = wsum;
            if wsum <= 0.0 {
                dangling_nodes.push(i);
            }
        }
    }

    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        let mut dangling_sum = 0.0;
        for &di in &dangling_nodes {
            dangling_sum += current[di];
        }
        next.fill(0.0);
        for &u in &active_nodes {
            let ui = u.as_usize();
            next[ui] = (1.0 - alpha + alpha * dangling_sum) * pers[ui];
        }

        for &u in &active_nodes {
            let ui = u.as_usize();
            let denom = out_weight_sum[ui];
            if denom <= 0.0 {
                continue;
            }
            if weighted {
                let scale = alpha * current[ui] / denom;
                graph.visit_out_neighbors(u, |v, w| {
                    if w > 0.0 {
                        next[v.as_usize()] += scale * w;
                    }
                });
            } else {
                let contrib = alpha * current[ui] / denom;
                if let Some(slice) = graph.out_neighbors_slice(u) {
                    for &v in slice {
                        next[v.as_usize()] += contrib;
                    }
                } else {
                    graph.visit_out_neighbors(u, |v, _| {
                        next[v.as_usize()] += contrib;
                    });
                }
            }
        }

        let mut err = 0.0;
        for &u in &active_nodes {
            let ui = u.as_usize();
            err += (next[ui] - current[ui]).abs();
        }
        std::mem::swap(&mut current, &mut next);
        if err < (n_active as f64) * tol {
            converged = true;
            break;
        }
    }

    PageRankResult {
        scores: current,
        iterations: iters,
        converged,
    }
}

/// Computes single-threaded PageRank.
pub fn pagerank<G: GraphView>(
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> PageRankResult {
    let mut ws = CentralityWorkspace::new();
    pagerank_with_workspace(graph, alpha, max_iter, tol, &mut ws)
}

/// Computes parallel PageRank using Rayon with a pull-based formulation (race-free).
///
/// For undirected graphs, reads directly from `out_neighbors_slice` without allocating a
/// redundant reverse CSR. Supports weighted edges and personalization vectors.
pub fn pagerank_parallel_ex<G: GraphView>(
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    weighted: bool,
    personalization: Option<&[f64]>,
    workers: Option<usize>,
) -> PageRankResult {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }

    let mut pers = vec![0.0f64; n_cap];
    if let Some(p_vec) = personalization {
        let mut sum = 0.0;
        for i in 0..n_cap.min(p_vec.len()) {
            if graph.has_node(NodeId(i as u32)) && p_vec[i] > 0.0 {
                pers[i] = p_vec[i];
                sum += p_vec[i];
            }
        }
        if sum > 0.0 {
            for x in &mut pers {
                *x /= sum;
            }
        } else {
            let u_val = 1.0 / (n_active as f64);
            for i in 0..n_cap {
                if graph.has_node(NodeId(i as u32)) {
                    pers[i] = u_val;
                }
            }
        }
    } else {
        let u_val = 1.0 / (n_active as f64);
        for i in 0..n_cap {
            if graph.has_node(NodeId(i as u32)) {
                pers[i] = u_val;
            }
        }
    }

    let mut active_mask = vec![false; n_cap];
    let mut out_weight_sum = vec![0.0f64; n_cap];
    for u_idx in 0..n_cap {
        let u = NodeId(u_idx as u32);
        if graph.has_node(u) {
            active_mask[u_idx] = true;
            out_weight_sum[u_idx] = if weighted {
                let mut s = 0.0;
                graph.visit_out_neighbors(u, |_, w| {
                    if w > 0.0 {
                        s += w;
                    }
                });
                s
            } else {
                graph.out_degree(u) as f64
            };
        }
    }

    // Fast path for undirected unweighted graphs with direct slices: zero reverse CSR allocation!
    let can_use_direct_undirected = !graph.is_directed()
        && !weighted
        && (0..n_cap)
            .find(|&i| active_mask[i])
            .and_then(|i| graph.out_neighbors_slice(NodeId(i as u32)))
            .is_some();

    let (in_offsets, in_sources, in_weights) = if can_use_direct_undirected {
        (Vec::new(), Vec::new(), None)
    } else {
        let mut in_counts = vec![0usize; n_cap];
        for u_idx in 0..n_cap {
            if active_mask[u_idx] {
                graph.visit_out_neighbors(NodeId(u_idx as u32), |v, w| {
                    if !weighted || w > 0.0 {
                        in_counts[v.as_usize()] += 1;
                    }
                });
            }
        }
        let mut offsets = Vec::with_capacity(n_cap + 1);
        offsets.push(0);
        let mut total_in = 0usize;
        for &c in &in_counts {
            total_in += c;
            offsets.push(total_in);
        }
        let mut sources = vec![NodeId::TOMBSTONE; total_in];
        let mut weights_vec = if weighted { vec![1.0f64; total_in] } else { Vec::new() };
        let mut cursor = offsets[..n_cap].to_vec();
        for u_idx in 0..n_cap {
            if !active_mask[u_idx] {
                continue;
            }
            let u = NodeId(u_idx as u32);
            graph.visit_out_neighbors(u, |v, w| {
                if weighted && w <= 0.0 {
                    return;
                }
                let vi = v.as_usize();
                let pos = cursor[vi];
                cursor[vi] += 1;
                sources[pos] = u;
                if weighted {
                    weights_vec[pos] = w;
                }
            });
        }
        (offsets, sources, if weighted { Some(weights_vec) } else { None })
    };

    let run = || {
        let init = 1.0 / (n_active as f64);
        let mut current = vec![0.0f64; n_cap];
        for (i, &is_act) in active_mask.iter().enumerate() {
            if is_act {
                current[i] = init;
            }
        }
        let mut next = vec![0.0f64; n_cap];
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 0..max_iter {
            iters = iter + 1;
            let dangling_sum: f64 = (0..n_cap)
                .into_par_iter()
                .filter(|&i| active_mask[i] && out_weight_sum[i] <= 0.0)
                .map(|i| current[i])
                .sum();
            let base_factor = 1.0 - alpha + alpha * dangling_sum;

            if can_use_direct_undirected {
                next.par_iter_mut().enumerate().for_each(|(v, dst)| {
                    if !active_mask[v] {
                        *dst = 0.0;
                        return;
                    }
                    let slice = graph.out_neighbors_slice(NodeId(v as u32)).unwrap_or(&[]);
                    let mut sum = 0.0f64;
                    for &u in slice {
                        let ui = u.as_usize();
                        sum += current[ui] / out_weight_sum[ui];
                    }
                    *dst = base_factor * pers[v] + alpha * sum;
                });
            } else {
                next.par_iter_mut().enumerate().for_each(|(v, dst)| {
                    if !active_mask[v] {
                        *dst = 0.0;
                        return;
                    }
                    let start = in_offsets[v];
                    let end = in_offsets[v + 1];
                    let mut sum = 0.0f64;
                    if let Some(ref ws) = in_weights {
                        for (&u, &w) in in_sources[start..end].iter().zip(ws[start..end].iter()) {
                            let ui = u.as_usize();
                            sum += current[ui] * w / out_weight_sum[ui];
                        }
                    } else {
                        for &u in &in_sources[start..end] {
                            let ui = u.as_usize();
                            sum += current[ui] / out_weight_sum[ui];
                        }
                    }
                    *dst = base_factor * pers[v] + alpha * sum;
                });
            }

            let err: f64 = (0..n_cap)
                .into_par_iter()
                .filter(|&i| active_mask[i])
                .map(|i| (next[i] - current[i]).abs())
                .sum();

            std::mem::swap(&mut current, &mut next);
            if err < (n_active as f64) * tol {
                converged = true;
                break;
            }
        }

        PageRankResult {
            scores: current,
            iterations: iters,
            converged,
        }
    };

    if let Some(num_threads) = workers {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
        {
            return pool.install(run);
        }
    }
    run()
}

pub fn pagerank_parallel<G: GraphView>(
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    workers: Option<usize>,
) -> PageRankResult {
    pagerank_parallel_ex(graph, alpha, max_iter, tol, false, None, workers)
}

/// Computes normalized degree centrality for every node slot (`0.0` for inactive slots).
///
/// Matches NetworkX convention: `degree / (n - 1)` for undirected, `(in_deg + out_deg) / (n - 1)` for directed.
pub fn degree_centrality<G: GraphView>(graph: &G) -> Vec<f64> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    let mut scores = vec![0.0; n_cap];
    if n_active <= 1 {
        return scores;
    }
    let denom = (n_active - 1) as f64;
    for i in 0..n_cap {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let deg = if graph.is_directed() {
                graph.in_degree(u) + graph.out_degree(u)
            } else {
                graph.out_degree(u)
            };
            scores[i] = (deg as f64) / denom;
        }
    }
    scores
}

/// Computes Wasserman-Faust closeness centrality (unweighted shortest path distances).
pub fn closeness_centrality<G: GraphView>(
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<f64> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active <= 1 {
        return vec![0.0; n_cap];
    }

    let active_nodes: Vec<usize> = (0..n_cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();

    let compute_for = |source_idx: usize| -> f64 {
        let mut dist = vec![u32::MAX; n_cap];
        let mut queue = VecDeque::new();
        dist[source_idx] = 0;
        queue.push_back(NodeId(source_idx as u32));
        let mut sum_dist = 0u64;
        let mut reached = 0usize;

        while let Some(u) = queue.pop_front() {
            let d = dist[u.as_usize()];
            if u.as_usize() != source_idx {
                sum_dist += d as u64;
                reached += 1;
            }
            graph.visit_out_neighbors(u, |v, _| {
                let vi = v.as_usize();
                if dist[vi] == u32::MAX {
                    dist[vi] = d + 1;
                    queue.push_back(v);
                }
            });
        }

        if sum_dist == 0 || reached == 0 {
            0.0
        } else {
            let raw = (reached as f64) / (sum_dist as f64);
            // Wasserman-Faust scaling for disconnected graphs
            raw * (reached as f64) / ((n_active - 1) as f64)
        }
    };

    let mut scores = vec![0.0; n_cap];
    if parallel {
        let run = || {
            active_nodes
                .par_iter()
                .map(|&s| (s, compute_for(s)))
                .collect::<Vec<_>>()
        };
        let pairs = if let Some(w) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(w.max(1))
                .build()
                .map(|p| p.install(run))
                .unwrap_or_else(|_| run())
        } else {
            run()
        };
        for (idx, val) in pairs {
            scores[idx] = val;
        }
    } else {
        for &s in &active_nodes {
            scores[s] = compute_for(s);
        }
    }
    scores
}

#[derive(Copy, Clone, Debug)]
struct WeightedState {
    dist: f64,
    node: NodeId,
}

impl PartialEq for WeightedState {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}
impl Eq for WeightedState {}
impl Ord for WeightedState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}
impl PartialOrd for WeightedState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes Brandes betweenness centrality (supporting both unweighted and weighted graphs).
pub fn betweenness_centrality<G: GraphView>(
    graph: &G,
    normalized: bool,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<f64> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active <= 2 {
        return vec![0.0; n_cap];
    }

    let active_nodes: Vec<usize> = (0..n_cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();

    let single_source_contrib = |s: usize| -> Vec<f64> {
        let mut stack: Vec<usize> = Vec::new();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_cap];
        let mut sigma = vec![0.0f64; n_cap];
        sigma[s] = 1.0;

        if !weighted {
            let mut dist = vec![-1i64; n_cap];
            dist[s] = 0;
            let mut queue = VecDeque::new();
            queue.push_back(s);

            while let Some(v) = queue.pop_front() {
                stack.push(v);
                let d_v = dist[v];
                graph.visit_out_neighbors(NodeId(v as u32), |w_id, _| {
                    let w = w_id.as_usize();
                    if dist[w] < 0 {
                        dist[w] = d_v + 1;
                        queue.push_back(w);
                    }
                    if dist[w] == d_v + 1 {
                        sigma[w] += sigma[v];
                        preds[w].push(v);
                    }
                });
            }
        } else {
            let mut dist = vec![f64::INFINITY; n_cap];
            dist[s] = 0.0;
            let mut heap = BinaryHeap::new();
            heap.push(WeightedState {
                dist: 0.0,
                node: NodeId(s as u32),
            });
            let mut seen = vec![false; n_cap];

            while let Some(WeightedState { dist: d_v, node: v_id }) = heap.pop() {
                let v = v_id.as_usize();
                if seen[v] {
                    continue;
                }
                seen[v] = true;
                stack.push(v);
                graph.visit_out_neighbors(v_id, |w_id, weight| {
                    let w = w_id.as_usize();
                    let alt = d_v + weight.max(0.0);
                    if alt + 1e-12 < dist[w] {
                        dist[w] = alt;
                        sigma[w] = sigma[v];
                        preds[w].clear();
                        preds[w].push(v);
                        heap.push(WeightedState {
                            dist: alt,
                            node: w_id,
                        });
                    } else if (alt - dist[w]).abs() <= 1e-12 {
                        sigma[w] += sigma[v];
                        preds[w].push(v);
                    }
                });
            }
        }

        let mut delta = vec![0.0f64; n_cap];
        let mut local_cb = vec![0.0f64; n_cap];
        while let Some(w) = stack.pop() {
            for &v in &preds[w] {
                if sigma[w] > 0.0 {
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w]);
                }
            }
            if w != s {
                local_cb[w] += delta[w];
            }
        }
        local_cb
    };

    let mut cb = vec![0.0f64; n_cap];
    if parallel {
        let run = || {
            active_nodes
                .par_iter()
                .map(|&s| single_source_contrib(s))
                .reduce(
                    || vec![0.0f64; n_cap],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        };
        cb = if let Some(w) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(w.max(1))
                .build()
                .map(|p| p.install(run))
                .unwrap_or_else(|_| run())
        } else {
            run()
        };
    } else {
        for &s in &active_nodes {
            let local = single_source_contrib(s);
            for (x, y) in cb.iter_mut().zip(local.iter()) {
                *x += *y;
            }
        }
    }

    let scale = if !graph.is_directed() { 0.5 } else { 1.0 };
    let norm = if normalized && n_active > 2 {
        let n = n_active as f64;
        if graph.is_directed() {
            1.0 / ((n - 1.0) * (n - 2.0))
        } else {
            1.0 / ((n - 1.0) * (n - 2.0) / 2.0)
        }
    } else {
        1.0
    };

    for x in &mut cb {
        *x = *x * scale * norm;
    }
    cb
}

/// Result of HITS (Hubs and Authorities) computation.
#[derive(Clone, Debug, PartialEq)]
pub struct HitsResult {
    pub hubs: Vec<f64>,
    pub authorities: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

#[inline]
fn run_with_optional_pool<T: Send, F: FnOnce() -> T + Send>(workers: Option<usize>, f: F) -> T {
    if let Some(w) = workers {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(w.max(1)).build() {
            return pool.install(f);
        }
    }
    f()
}

/// Computes HITS hubs and authorities scores via power iteration.
pub fn hits<G: GraphView>(
    graph: &G,
    max_iter: usize,
    tol: f64,
    normalized: bool,
) -> Result<HitsResult> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return Ok(HitsResult {
            hubs: Vec::new(),
            authorities: Vec::new(),
            iterations: 0,
            converged: true,
        });
    }
    if graph.edge_count() == 0 {
        let init = if normalized { 1.0 / (n_active as f64) } else { 0.0 };
        let mut hubs = vec![0.0f64; n_cap];
        let mut authorities = vec![0.0f64; n_cap];
        for i in 0..n_cap {
            if graph.has_node(NodeId(i as u32)) {
                hubs[i] = init;
                authorities[i] = init;
            }
        }
        return Ok(HitsResult {
            hubs,
            authorities,
            iterations: 0,
            converged: true,
        });
    }

    let rev = if graph.is_directed() {
        Some(ReverseIndex::build(graph, true))
    } else {
        None
    };

    let init = 1.0 / (n_active as f64);
    let mut hubs = vec![0.0f64; n_cap];
    for i in 0..n_cap {
        if graph.has_node(NodeId(i as u32)) {
            hubs[i] = init;
        }
    }
    let mut auth = vec![0.0f64; n_cap];
    let mut next_hubs = vec![0.0f64; n_cap];
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter.max(1) {
        iters = iter + 1;
        auth.fill(0.0);
        if let Some(ref rev_idx) = rev {
            for v_idx in 0..n_cap {
                if !graph.has_node(NodeId(v_idx as u32)) {
                    continue;
                }
                let v = NodeId(v_idx as u32);
                let mut sum = 0.0f64;
                let srcs = rev_idx.in_neighbors(v);
                let ws = rev_idx.in_weights(v).unwrap();
                for (&u, &w) in srcs.iter().zip(ws.iter()) {
                    sum += hubs[u.as_usize()] * w;
                }
                auth[v_idx] = sum;
            }
        } else {
            for u_idx in 0..n_cap {
                let u = NodeId(u_idx as u32);
                if !graph.has_node(u) {
                    continue;
                }
                let hu = hubs[u_idx];
                graph.visit_out_neighbors(u, |v, w| {
                    auth[v.as_usize()] += hu * w;
                });
            }
        }

        let max_a = auth.iter().copied().fold(0.0f64, f64::max);
        if max_a > 0.0 {
            for a in &mut auth {
                *a /= max_a;
            }
        }

        next_hubs.fill(0.0);
        for u_idx in 0..n_cap {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            let mut sum = 0.0f64;
            graph.visit_out_neighbors(u, |v, w| {
                sum += auth[v.as_usize()] * w;
            });
            next_hubs[u_idx] = sum;
        }

        let max_h = next_hubs.iter().copied().fold(0.0f64, f64::max);
        if max_h > 0.0 {
            for h in &mut next_hubs {
                *h /= max_h;
            }
        }

        let err: f64 = next_hubs
            .iter()
            .zip(hubs.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut hubs, &mut next_hubs);
        if err < (n_active as f64) * tol {
            converged = true;
            break;
        }
    }

    if normalized {
        let sum_h: f64 = hubs.iter().sum();
        if sum_h > 0.0 {
            for h in &mut hubs {
                *h /= sum_h;
            }
        }
        let sum_a: f64 = auth.iter().sum();
        if sum_a > 0.0 {
            for a in &mut auth {
                *a /= sum_a;
            }
        }
    }

    Ok(HitsResult {
        hubs,
        authorities: auth,
        iterations: iters,
        converged,
    })
}

/// Computes eigenvector centrality via L2-normalized power iteration.
pub fn eigenvector_centrality<G: GraphView>(
    graph: &G,
    max_iter: usize,
    tol: f64,
    weighted: bool,
) -> Result<Vec<f64>> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return Ok(Vec::new());
    }
    let init = 1.0 / (n_active as f64).sqrt();
    let mut x = vec![0.0f64; n_cap];
    for i in 0..n_cap {
        if graph.has_node(NodeId(i as u32)) {
            x[i] = init;
        }
    }
    let mut x_next = vec![0.0f64; n_cap];

    for _ in 0..max_iter.max(1) {
        x_next.clone_from_slice(&x);
        for u_idx in 0..n_cap {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            let xu = x[u_idx];
            graph.visit_out_neighbors(u, |v, w| {
                let weight = if weighted { w } else { 1.0 };
                x_next[v.as_usize()] += xu * weight;
            });
        }
        let norm: f64 = x_next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            return Ok(x);
        }
        let inv = 1.0 / norm;
        for v in &mut x_next {
            *v *= inv;
        }
        let err: f64 = x_next
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut x, &mut x_next);
        if err < (n_active as f64) * tol {
            return Ok(x);
        }
    }

    Err(GraphError::PropertyError(format!(
        "eigenvector_centrality failed to converge within {max_iter} iterations"
    )))
}

/// Computes Katz centrality `x_{t+1}[v] = alpha * sum_{u->v} w_{uv} * x_t[u] + beta`.
pub fn katz_centrality<G: GraphView>(
    graph: &G,
    alpha: f64,
    beta: f64,
    max_iter: usize,
    tol: f64,
    weighted: bool,
    normalized: bool,
) -> Result<Vec<f64>> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active == 0 {
        return Ok(Vec::new());
    }
    let mut x = vec![0.0f64; n_cap];
    let mut x_next = vec![0.0f64; n_cap];
    let mut active = Vec::with_capacity(n_active);
    for i in 0..n_cap {
        if graph.has_node(NodeId(i as u32)) {
            active.push(i);
        }
    }

    for _ in 0..max_iter.max(1) {
        x_next.fill(0.0);
        for &i in &active {
            x_next[i] = beta;
        }
        for &u_idx in &active {
            let xu = x[u_idx];
            if xu == 0.0 {
                continue;
            }
            graph.visit_out_neighbors(NodeId(u_idx as u32), |v, w| {
                let weight = if weighted { w } else { 1.0 };
                x_next[v.as_usize()] += alpha * xu * weight;
            });
        }
        let err: f64 = active
            .iter()
            .map(|&i| (x_next[i] - x[i]).abs())
            .sum();
        std::mem::swap(&mut x, &mut x_next);
        if err < (n_active as f64) * tol {
            if normalized {
                let norm: f64 = active.iter().map(|&i| x[i] * x[i]).sum::<f64>().sqrt();
                if norm > 0.0 {
                    for &i in &active {
                        x[i] /= norm;
                    }
                }
            }
            return Ok(x);
        }
    }

    Err(GraphError::PropertyError(format!(
        "katz_centrality failed to converge within {max_iter} iterations"
    )))
}

/// Computes harmonic centrality `H(v) = sum_{u != v} 1 / d(u, v)` matching NetworkX semantics.
pub fn harmonic_centrality<G: GraphView>(
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<f64> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    if n_active <= 1 {
        return vec![0.0; n_cap];
    }
    let active: Vec<usize> = (0..n_cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();

    let single_source = |s: usize| -> Vec<f64> {
        let mut dist = vec![-1i32; n_cap];
        let mut contrib = vec![0.0f64; n_cap];
        let mut queue = VecDeque::new();
        dist[s] = 0;
        queue.push_back(s);
        while let Some(u) = queue.pop_front() {
            let d = dist[u] + 1;
            graph.visit_out_neighbors(NodeId(u as u32), |v_id, _| {
                let v = v_id.as_usize();
                if dist[v] < 0 {
                    dist[v] = d;
                    contrib[v] = 1.0 / (d as f64);
                    queue.push_back(v);
                }
            });
        }
        contrib
    };

    if parallel {
        run_with_optional_pool(workers, || {
            active
                .par_iter()
                .map(|&s| single_source(s))
                .reduce(
                    || vec![0.0f64; n_cap],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        })
    } else {
        let mut scores = vec![0.0f64; n_cap];
        for &s in &active {
            let local = single_source(s);
            for (x, y) in scores.iter_mut().zip(local.iter()) {
                *x += *y;
            }
        }
        scores
    }
}

/// Computes Brandes edge betweenness centrality, returning `((u, v), score)` for each edge.
pub fn edge_betweenness_centrality<G: GraphView>(
    graph: &G,
    normalized: bool,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<(NodeId, NodeId, f64)> {
    let n_cap = graph.node_capacity();
    let n_active = graph.node_count();
    let mut edge_list: Vec<(NodeId, NodeId)> = Vec::with_capacity(graph.edge_count());
    let mut edge_to_idx: HashMap<(u32, u32), usize> = HashMap::with_capacity(graph.edge_count());

    for u_idx in 0..n_cap {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        graph.visit_out_neighbors(u, |v, _| {
            if graph.is_directed() || u <= v {
                let key = (u.0, v.0);
                edge_to_idx.entry(key).or_insert_with(|| {
                    let id = edge_list.len();
                    edge_list.push((u, v));
                    id
                });
            }
        });
    }

    let m = edge_list.len();
    if m == 0 || n_active <= 1 {
        return edge_list.into_iter().map(|(u, v)| (u, v, 0.0)).collect();
    }

    let active: Vec<usize> = (0..n_cap)
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    let directed = graph.is_directed();

    let single_source_edges = |s: usize| -> Vec<f64> {
        let mut stack: Vec<usize> = Vec::new();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_cap];
        let mut sigma = vec![0.0f64; n_cap];
        sigma[s] = 1.0;

        if !weighted {
            let mut dist = vec![-1i64; n_cap];
            dist[s] = 0;
            let mut queue = VecDeque::new();
            queue.push_back(s);
            while let Some(v) = queue.pop_front() {
                stack.push(v);
                let d_v = dist[v];
                graph.visit_out_neighbors(NodeId(v as u32), |w_id, _| {
                    let w = w_id.as_usize();
                    if dist[w] < 0 {
                        dist[w] = d_v + 1;
                        queue.push_back(w);
                    }
                    if dist[w] == d_v + 1 {
                        sigma[w] += sigma[v];
                        preds[w].push(v);
                    }
                });
            }
        } else {
            let mut dist = vec![f64::INFINITY; n_cap];
            dist[s] = 0.0;
            let mut heap = BinaryHeap::new();
            heap.push(WeightedState {
                dist: 0.0,
                node: NodeId(s as u32),
            });
            let mut seen = vec![false; n_cap];
            while let Some(WeightedState { dist: d_v, node: v_id }) = heap.pop() {
                let v = v_id.as_usize();
                if seen[v] {
                    continue;
                }
                seen[v] = true;
                stack.push(v);
                graph.visit_out_neighbors(v_id, |w_id, weight| {
                    let w = w_id.as_usize();
                    let alt = d_v + weight.max(0.0);
                    if alt + 1e-12 < dist[w] {
                        dist[w] = alt;
                        sigma[w] = sigma[v];
                        preds[w].clear();
                        preds[w].push(v);
                        heap.push(WeightedState {
                            dist: alt,
                            node: w_id,
                        });
                    } else if (alt - dist[w]).abs() <= 1e-12 {
                        sigma[w] += sigma[v];
                        preds[w].push(v);
                    }
                });
            }
        }

        let mut delta = vec![0.0f64; n_cap];
        let mut local = vec![0.0f64; m];
        while let Some(w) = stack.pop() {
            for &v in &preds[w] {
                if sigma[w] > 0.0 {
                    let c = (sigma[v] / sigma[w]) * (1.0 + delta[w]);
                    let key = if directed || v <= w {
                        (v as u32, w as u32)
                    } else {
                        (w as u32, v as u32)
                    };
                    if let Some(&eidx) = edge_to_idx.get(&key) {
                        local[eidx] += c;
                    }
                    delta[v] += c;
                }
            }
        }
        local
    };

    let mut totals = if parallel {
        run_with_optional_pool(workers, || {
            active
                .par_iter()
                .map(|&s| single_source_edges(s))
                .reduce(
                    || vec![0.0f64; m],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        })
    } else {
        let mut acc = vec![0.0f64; m];
        for &s in &active {
            let local = single_source_edges(s);
            for (x, y) in acc.iter_mut().zip(local.iter()) {
                *x += *y;
            }
        }
        acc
    };

    let scale = if directed { 1.0 } else { 0.5 };
    let norm = if normalized && n_active > 1 {
        let n = n_active as f64;
        if directed {
            1.0 / (n * (n - 1.0))
        } else {
            2.0 / (n * (n - 1.0))
        }
    } else {
        1.0
    };

    edge_list
        .into_iter()
        .zip(totals.drain(..))
        .map(|((u, v), s)| (u, v, s * scale * norm))
        .collect()
}
