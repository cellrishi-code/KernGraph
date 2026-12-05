use kerngraph_core::{GraphView, NodeId};

use crate::error::{Result, VizError};
use crate::preprocess::detect_communities;

/// Available pure-Rust layout algorithms.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    ForceDirected,
    FruchtermanReingold,
    Spring,
    Circular,
    Spectral,
    Hierarchical,
    Community,
}

impl LayoutKind {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "force" | "force_directed" | "force-directed" => Ok(Self::ForceDirected),
            "fruchterman_reingold" | "fruchterman-reingold" | "fr" => Ok(Self::FruchtermanReingold),
            "spring" => Ok(Self::Spring),
            "circular" | "circle" => Ok(Self::Circular),
            "spectral" => Ok(Self::Spectral),
            "hierarchical" | "hierarchy" | "layered" => Ok(Self::Hierarchical),
            "community" => Ok(Self::Community),
            _ => Err(VizError::UnsupportedLayout(name.to_string())),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ForceDirected => "force_directed",
            Self::FruchtermanReingold => "fruchterman_reingold",
            Self::Spring => "spring",
            Self::Circular => "circular",
            Self::Spectral => "spectral",
            Self::Hierarchical => "hierarchical",
            Self::Community => "community",
        }
    }
}

/// Configuration for layout computation.
#[derive(Copy, Clone, Debug)]
pub struct LayoutConfig {
    pub kind: LayoutKind,
    pub iterations: usize,
    pub seed: u64,
    /// Threshold above which force layouts switch from exact O(V^2) repulsion to spatial grid approximation.
    pub approx_threshold: usize,
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            kind: LayoutKind::ForceDirected,
            iterations: 60,
            seed: 42,
            approx_threshold: 400,
        }
    }
}

/// Metadata describing how a layout was computed, explicitly distinguishing estimated from exact layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutMetadata {
    pub algorithm: String,
    pub iterations: usize,
    pub is_approximate: bool,
    pub node_count: usize,
    pub edge_count: usize,
}

/// 2D node coordinates preserving original `NodeId` identity.
#[derive(Clone, Debug)]
pub struct LayoutResult {
    pub node_ids: Vec<NodeId>,
    pub positions: Vec<[f64; 2]>,
    pub metadata: LayoutMetadata,
}

#[derive(Copy, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Computes a 2D graph layout in pure Rust over any `GraphView` without copying the graph.
pub fn compute_layout<G: GraphView>(graph: &G, config: LayoutConfig) -> Result<LayoutResult> {
    let n_cap = graph.node_capacity();
    let mut node_ids = Vec::with_capacity(graph.node_count());
    let mut id_to_dense = vec![usize::MAX; n_cap];
    for idx in 0..n_cap {
        let u = NodeId(idx as u32);
        if graph.has_node(u) {
            id_to_dense[idx] = node_ids.len();
            node_ids.push(u);
        }
    }
    let m = node_ids.len();
    if m == 0 {
        return Ok(LayoutResult {
            node_ids,
            positions: Vec::new(),
            metadata: LayoutMetadata {
                algorithm: config.kind.as_str().to_string(),
                iterations: 0,
                is_approximate: false,
                node_count: 0,
                edge_count: 0,
            },
        });
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for (du, &u) in node_ids.iter().enumerate() {
        graph.visit_out_neighbors(u, |v, _| {
            let dv = id_to_dense[v.as_usize()];
            if dv != usize::MAX && du != dv && (graph.is_directed() || du < dv) {
                edges.push((du, dv));
            }
        });
    }

    let (positions, is_approximate, iters_used) = match config.kind {
        LayoutKind::Circular => (circular_positions(m), false, 1),
        LayoutKind::ForceDirected | LayoutKind::FruchtermanReingold => {
            let approx = m > config.approx_threshold;
            let pos = if approx {
                fruchterman_reingold_grid(m, &edges, config.iterations, config.seed)
            } else {
                fruchterman_reingold_exact(m, &edges, config.iterations, config.seed)
            };
            (pos, approx, config.iterations)
        }
        LayoutKind::Spring => {
            let approx = m > config.approx_threshold;
            let pos = spring_layout(m, &edges, config.iterations, config.seed, approx);
            (pos, approx, config.iterations)
        }
        LayoutKind::Spectral => (spectral_positions(m, &edges, config.seed), true, 40),
        LayoutKind::Hierarchical => (hierarchical_positions(graph, &node_ids, &id_to_dense), false, 1),
        LayoutKind::Community => {
            let comms = detect_communities(graph, 12);
            (
                community_positions(&node_ids, &edges, &comms),
                true,
                12,
            )
        }
    };

    Ok(LayoutResult {
        node_ids,
        positions,
        metadata: LayoutMetadata {
            algorithm: config.kind.as_str().to_string(),
            iterations: iters_used,
            is_approximate,
            node_count: m,
            edge_count: edges.len(),
        },
    })
}

fn circular_positions(n: usize) -> Vec<[f64; 2]> {
    if n == 1 {
        return vec![[0.0, 0.0]];
    }
    let tau = std::f64::consts::TAU;
    (0..n)
        .map(|i| {
            let theta = tau * (i as f64) / (n as f64);
            [theta.cos(), theta.sin()]
        })
        .collect()
}

fn init_positions(n: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| [(rng.next_unit() - 0.5) * 2.0, (rng.next_unit() - 0.5) * 2.0])
        .collect()
}

fn normalize_positions(pos: &mut [[f64; 2]]) {
    if pos.is_empty() {
        return;
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in pos.iter() {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1e-9);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    for p in pos.iter_mut() {
        p[0] = (p[0] - cx) / (0.5 * span);
        p[1] = (p[1] - cy) / (0.5 * span);
    }
}

fn fruchterman_reingold_exact(
    n: usize,
    edges: &[(usize, usize)],
    iterations: usize,
    seed: u64,
) -> Vec<[f64; 2]> {
    let mut pos = init_positions(n, seed);
    let area = 4.0;
    let k = (area / (n as f64)).sqrt().max(1e-3);
    let k2 = k * k;
    let mut disp = vec![[0.0f64; 2]; n];
    let mut temp = 0.5;
    let iters = iterations.max(1);

    for iter in 0..iters {
        disp.fill([0.0, 0.0]);
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = pos[i][0] - pos[j][0];
                let dy = pos[i][1] - pos[j][1];
                let dist2 = (dx * dx + dy * dy).max(1e-9);
                let dist = dist2.sqrt();
                let force = k2 / dist;
                let fx = (dx / dist) * force;
                let fy = (dy / dist) * force;
                disp[i][0] += fx;
                disp[i][1] += fy;
                disp[j][0] -= fx;
                disp[j][1] -= fy;
            }
        }
        for &(u, v) in edges {
            let dx = pos[u][0] - pos[v][0];
            let dy = pos[u][1] - pos[v][1];
            let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
            let force = (dist * dist) / k;
            let fx = (dx / dist) * force;
            let fy = (dy / dist) * force;
            disp[u][0] -= fx;
            disp[u][1] -= fy;
            disp[v][0] += fx;
            disp[v][1] += fy;
        }
        for i in 0..n {
            let d = (disp[i][0] * disp[i][0] + disp[i][1] * disp[i][1])
                .sqrt()
                .max(1e-9);
            let step = d.min(temp);
            pos[i][0] += (disp[i][0] / d) * step;
            pos[i][1] += (disp[i][1] / d) * step;
        }
        temp *= 1.0 - (iter as f64 + 1.0) / (iters as f64 + 1.0) * 0.5;
    }
    normalize_positions(&mut pos);
    pos
}

/// Spatial-grid approximate Fruchterman-Reingold for large graphs (O(V + E) per iteration).
fn fruchterman_reingold_grid(
    n: usize,
    edges: &[(usize, usize)],
    iterations: usize,
    seed: u64,
) -> Vec<[f64; 2]> {
    let mut pos = init_positions(n, seed);
    let k = (4.0 / (n as f64)).sqrt().max(1e-4);
    let k2 = k * k;
    let grid_dim = ((n as f64).sqrt() as usize).clamp(8, 64);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); grid_dim * grid_dim];
    let mut disp = vec![[0.0f64; 2]; n];
    let iters = iterations.max(1);
    let mut temp = 0.4;

    for iter in 0..iters {
        disp.fill([0.0, 0.0]);
        for b in &mut buckets {
            b.clear();
        }
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[x, y] in &pos {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let wx = (max_x - min_x).max(1e-6);
        let wy = (max_y - min_y).max(1e-6);

        let mut cell_of = vec![(0usize, 0usize); n];
        for i in 0..n {
            let gx = (((pos[i][0] - min_x) / wx) * (grid_dim as f64 - 1.0))
                .clamp(0.0, (grid_dim - 1) as f64) as usize;
            let gy = (((pos[i][1] - min_y) / wy) * (grid_dim as f64 - 1.0))
                .clamp(0.0, (grid_dim - 1) as f64) as usize;
            cell_of[i] = (gx, gy);
            buckets[gy * grid_dim + gx].push(i);
        }

        // Repulsion only within 3x3 neighboring cells
        for i in 0..n {
            let (gx, gy) = cell_of[i];
            let x0 = gx.saturating_sub(1);
            let x1 = (gx + 1).min(grid_dim - 1);
            let y0 = gy.saturating_sub(1);
            let y1 = (gy + 1).min(grid_dim - 1);
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    for &j in &buckets[cy * grid_dim + cx] {
                        if j <= i {
                            continue;
                        }
                        let dx = pos[i][0] - pos[j][0];
                        let dy = pos[i][1] - pos[j][1];
                        let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
                        let force = k2 / dist;
                        let fx = (dx / dist) * force;
                        let fy = (dy / dist) * force;
                        disp[i][0] += fx;
                        disp[i][1] += fy;
                        disp[j][0] -= fx;
                        disp[j][1] -= fy;
                    }
                }
            }
        }

        for &(u, v) in edges {
            let dx = pos[u][0] - pos[v][0];
            let dy = pos[u][1] - pos[v][1];
            let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
            let force = (dist * dist) / k;
            let fx = (dx / dist) * force;
            let fy = (dy / dist) * force;
            disp[u][0] -= fx;
            disp[u][1] -= fy;
            disp[v][0] += fx;
            disp[v][1] += fy;
        }

        for i in 0..n {
            let d = (disp[i][0] * disp[i][0] + disp[i][1] * disp[i][1])
                .sqrt()
                .max(1e-9);
            let step = d.min(temp);
            pos[i][0] += (disp[i][0] / d) * step;
            pos[i][1] += (disp[i][1] / d) * step;
        }
        temp *= 1.0 - (iter as f64 + 1.0) / (iters as f64 + 1.0) * 0.5;
    }
    normalize_positions(&mut pos);
    pos
}

fn spring_layout(
    n: usize,
    edges: &[(usize, usize)],
    iterations: usize,
    seed: u64,
    approx: bool,
) -> Vec<[f64; 2]> {
    if approx {
        fruchterman_reingold_grid(n, edges, iterations, seed ^ 0x5555)
    } else {
        fruchterman_reingold_exact(n, edges, iterations, seed ^ 0x5555)
    }
}

/// Computes approximate 2D spectral coordinates using power iteration on `I + A_norm`.
fn spectral_positions(n: usize, edges: &[(usize, usize)], seed: u64) -> Vec<[f64; 2]> {
    if n <= 2 {
        return circular_positions(n);
    }
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }

    let mut rng = SplitMix64(seed);
    let mut v1: Vec<f64> = (0..n).map(|_| rng.next_unit() - 0.5).collect();
    let mut v2: Vec<f64> = (0..n).map(|_| rng.next_unit() - 0.5).collect();

    let ortho_norm = |vec: &mut [f64], other: Option<&[f64]>| {
        let mean = vec.iter().sum::<f64>() / (vec.len() as f64);
        for x in vec.iter_mut() {
            *x -= mean;
        }
        if let Some(o) = other {
            let dot: f64 = vec.iter().zip(o.iter()).map(|(a, b)| a * b).sum();
            for (x, &ox) in vec.iter_mut().zip(o.iter()) {
                *x -= dot * ox;
            }
        }
        let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in vec.iter_mut() {
            *x /= norm;
        }
    };

    ortho_norm(&mut v1, None);
    ortho_norm(&mut v2, Some(&v1));

    let mut next = vec![0.0; n];
    for _ in 0..40 {
        for i in 0..n {
            let deg = adj[i].len();
            if deg == 0 {
                next[i] = v1[i];
            } else {
                let avg: f64 = adj[i].iter().map(|&j| v1[j]).sum::<f64>() / (deg as f64);
                next[i] = 0.5 * v1[i] + 0.5 * avg;
            }
        }
        v1.copy_from_slice(&next);
        ortho_norm(&mut v1, None);

        for i in 0..n {
            let deg = adj[i].len();
            if deg == 0 {
                next[i] = v2[i];
            } else {
                let avg: f64 = adj[i].iter().map(|&j| v2[j]).sum::<f64>() / (deg as f64);
                next[i] = 0.5 * v2[i] + 0.5 * avg;
            }
        }
        v2.copy_from_slice(&next);
        ortho_norm(&mut v2, Some(&v1));
    }

    let mut pos: Vec<[f64; 2]> = (0..n).map(|i| [v1[i], v2[i]]).collect();
    normalize_positions(&mut pos);
    pos
}

fn hierarchical_positions<G: GraphView>(
    graph: &G,
    node_ids: &[NodeId],
    id_to_dense: &[usize],
) -> Vec<[f64; 2]> {
    use std::collections::VecDeque;
    let m = node_ids.len();
    let mut layer = vec![usize::MAX; m];
    let mut queue = VecDeque::new();

    // Seed from zero-in-degree roots (or node 0 if cyclic/undirected)
    for (du, &u) in node_ids.iter().enumerate() {
        if graph.is_directed() && graph.in_degree(u) == 0 {
            layer[du] = 0;
            queue.push_back(du);
        }
    }
    if queue.is_empty() && m > 0 {
        layer[0] = 0;
        queue.push_back(0);
    }

    while let Some(du) = queue.pop_front() {
        let u = node_ids[du];
        let next_l = layer[du] + 1;
        graph.visit_out_neighbors(u, |v, _| {
            let dv = id_to_dense[v.as_usize()];
            if dv != usize::MAX && layer[dv] == usize::MAX {
                layer[dv] = next_l;
                queue.push_back(dv);
            }
        });
    }

    // Handle disconnected nodes
    for du in 0..m {
        if layer[du] == usize::MAX {
            layer[du] = 0;
            let mut q = VecDeque::new();
            q.push_back(du);
            while let Some(cur) = q.pop_front() {
                let u = node_ids[cur];
                let nl = layer[cur] + 1;
                graph.visit_out_neighbors(u, |v, _| {
                    let dv = id_to_dense[v.as_usize()];
                    if dv != usize::MAX && layer[dv] == usize::MAX {
                        layer[dv] = nl;
                        q.push_back(dv);
                    }
                });
            }
        }
    }

    let max_layer = layer.iter().copied().max().unwrap_or(0);
    let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); max_layer + 1];
    for (du, &l) in layer.iter().enumerate() {
        by_layer[l].push(du);
    }

    let mut pos = vec![[0.0, 0.0]; m];
    for (l, nodes) in by_layer.iter().enumerate() {
        let y = if max_layer == 0 {
            0.0
        } else {
            1.0 - 2.0 * (l as f64) / (max_layer as f64)
        };
        let count = nodes.len();
        for (idx, &du) in nodes.iter().enumerate() {
            let x = if count <= 1 {
                0.0
            } else {
                -1.0 + 2.0 * (idx as f64) / ((count - 1) as f64)
            };
            pos[du] = [x, y];
        }
    }
    pos
}

fn community_positions(
    node_ids: &[NodeId],
    _edges: &[(usize, usize)],
    communities: &[u32],
) -> Vec<[f64; 2]> {
    use std::collections::HashMap;
    let m = node_ids.len();
    let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
    for (du, &nid) in node_ids.iter().enumerate() {
        let cid = communities[nid.as_usize()];
        groups.entry(cid).or_default().push(du);
    }
    let mut group_list: Vec<(u32, Vec<usize>)> = groups.into_iter().collect();
    group_list.sort_by_key(|(cid, _)| *cid);

    let k = group_list.len().max(1);
    let mut pos = vec![[0.0, 0.0]; m];
    let tau = std::f64::consts::TAU;

    for (gi, (_, members)) in group_list.iter().enumerate() {
        let angle = tau * (gi as f64) / (k as f64);
        let cx = if k == 1 { 0.0 } else { 0.7 * angle.cos() };
        let cy = if k == 1 { 0.0 } else { 0.7 * angle.sin() };
        let sub_r = if k == 1 { 0.8 } else { (1.5 / (k as f64)).clamp(0.12, 0.35) };
        let len = members.len();
        for (mi, &du) in members.iter().enumerate() {
            if len == 1 {
                pos[du] = [cx, cy];
            } else {
                let a = tau * (mi as f64) / (len as f64);
                pos[du] = [cx + sub_r * a.cos(), cy + sub_r * a.sin()];
            }
        }
    }
    normalize_positions(&mut pos);
    pos
}
