use std::collections::HashSet;

use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{GraphView, MutableGraph};

/// Fast deterministic SplitMix64 PRNG so generators require zero external RNG dependencies.
#[derive(Clone, Debug)]
struct FastRng {
    state: u64,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1) avoiding exact 0.0 for log() stability
        let bits = (self.next_u64() >> 11) | 1;
        (bits as f64) / ((1u64 << 53) as f64)
    }

    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() % (bound as u64)) as usize
        }
    }
}

#[inline]
fn add_edge_pair(g: &mut MutableGraph, u: usize, v: usize) -> Result<()> {
    g.add_edge(NodeId(u as u32), NodeId(v as u32), None)?;
    Ok(())
}

/// Generates a complete graph `K_n`.
pub fn complete_graph(n: usize, directed: bool) -> Result<MutableGraph> {
    let mut g = MutableGraph::new(n, directed)?;
    for i in 0..n {
        let start = if directed { 0 } else { i + 1 };
        for j in start..n {
            if i != j {
                add_edge_pair(&mut g, i, j)?;
            }
        }
    }
    Ok(g)
}

/// Generates a cycle graph `C_n`.
pub fn cycle_graph(n: usize, directed: bool) -> Result<MutableGraph> {
    let mut g = MutableGraph::new(n, directed)?;
    if n <= 1 {
        return Ok(g);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        if directed || i < j || (i == n - 1 && j == 0 && n > 2) {
            add_edge_pair(&mut g, i, j)?;
        }
    }
    if n == 2 && directed {
        add_edge_pair(&mut g, 1, 0)?;
    }
    Ok(g)
}

/// Generates a path graph `P_n`.
pub fn path_graph(n: usize, directed: bool) -> Result<MutableGraph> {
    let mut g = MutableGraph::new(n, directed)?;
    for i in 0..n.saturating_sub(1) {
        add_edge_pair(&mut g, i, i + 1)?;
    }
    Ok(g)
}

/// Generates a star graph with `n + 1` nodes (center `0` connected to `1..=n`).
pub fn star_graph(n: usize) -> Result<MutableGraph> {
    let mut g = MutableGraph::new(n + 1, false)?;
    for i in 1..=n {
        add_edge_pair(&mut g, 0, i)?;
    }
    Ok(g)
}

/// Generates a 2D grid graph of `rows * cols` nodes with row-major indices `r * cols + c`.
pub fn grid_2d_graph(rows: usize, cols: usize, periodic: bool) -> Result<MutableGraph> {
    let total = rows.saturating_mul(cols);
    let mut g = MutableGraph::new(total, false)?;
    if rows == 0 || cols == 0 {
        return Ok(g);
    }
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                add_edge_pair(&mut g, u, r * cols + (c + 1))?;
            } else if periodic && cols > 2 {
                add_edge_pair(&mut g, u, r * cols)?;
            }
            if r + 1 < rows {
                add_edge_pair(&mut g, u, (r + 1) * cols + c)?;
            } else if periodic && rows > 2 {
                add_edge_pair(&mut g, u, c)?;
            }
        }
    }
    Ok(g)
}

/// Generates an Erdos-Renyi `G(n, p)` graph in `O(n + m)` expected time using geometric skips.
pub fn erdos_renyi_graph(n: usize, p: f64, seed: u64, directed: bool) -> Result<MutableGraph> {
    if !(0.0..=1.0).contains(&p) || p.is_nan() {
        return Err(GraphError::PropertyError(format!(
            "Probability p must be in [0, 1], got {p}"
        )));
    }
    if p == 0.0 || n <= 1 {
        return MutableGraph::new(n, directed);
    }
    if p == 1.0 {
        return complete_graph(n, directed);
    }

    let mut g = MutableGraph::new(n, directed)?;
    let mut rng = FastRng::new(seed);
    let lp = (1.0 - p).ln();

    if !directed {
        let mut v: isize = 1;
        let mut w: isize = -1;
        while v < n as isize {
            let r = rng.next_f64();
            w = w + 1 + (r.ln() / lp).floor() as isize;
            while w >= v && v < n as isize {
                w -= v;
                v += 1;
            }
            if v < n as isize {
                add_edge_pair(&mut g, v as usize, w as usize)?;
            }
        }
    } else {
        let mut v: isize = 0;
        let mut w: isize = -1;
        while v < n as isize {
            let r = rng.next_f64();
            w = w + 1 + (r.ln() / lp).floor() as isize;
            if v == w {
                w += 1;
            }
            while w >= n as isize && v < n as isize {
                w -= n as isize;
                v += 1;
                if v == w {
                    w += 1;
                }
            }
            if v < n as isize && w < n as isize {
                add_edge_pair(&mut g, v as usize, w as usize)?;
            }
        }
    }
    Ok(g)
}

/// Generates an Erdos-Renyi `G(n, m)` random graph with `m` distinct edges.
pub fn gnm_random_graph(
    n: usize,
    m: usize,
    seed: u64,
    directed: bool,
) -> Result<MutableGraph> {
    let max_edges = if n <= 1 {
        0
    } else if directed {
        n.saturating_mul(n - 1)
    } else {
        n.saturating_mul(n - 1) / 2
    };
    let target_m = m.min(max_edges);
    let mut g = MutableGraph::new(n, directed)?;
    if target_m == 0 || n <= 1 {
        return Ok(g);
    }
    if target_m == max_edges {
        return complete_graph(n, directed);
    }

    let mut rng = FastRng::new(seed);
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(target_m);
    while seen.len() < target_m {
        let u = rng.gen_range(n);
        let v = rng.gen_range(n);
        if u == v {
            continue;
        }
        let key = if directed || u < v { (u, v) } else { (v, u) };
        if seen.insert(key) {
            add_edge_pair(&mut g, key.0, key.1)?;
        }
    }
    Ok(g)
}

/// Generates a Barabasi-Albert preferential attachment graph with `n` nodes and `m` edges per new node.
pub fn barabasi_albert_graph(n: usize, m: usize, seed: u64) -> Result<MutableGraph> {
    if m < 1 || m >= n {
        return Err(GraphError::PropertyError(format!(
            "Barabasi-Albert requires 1 <= m < n, got m={m}, n={n}"
        )));
    }
    let mut g = MutableGraph::new(n, false)?;
    let mut rng = FastRng::new(seed);
    let mut repeated_nodes: Vec<usize> = Vec::with_capacity(2 * n * m);
    let mut targets: Vec<usize> = (0..m).collect();
    let mut chosen: HashSet<usize> = HashSet::with_capacity(m);

    for source in m..n {
        for &t in &targets {
            add_edge_pair(&mut g, source, t)?;
            repeated_nodes.push(t);
            repeated_nodes.push(source);
        }
        if source + 1 < n {
            chosen.clear();
            targets.clear();
            while targets.len() < m {
                let candidate = repeated_nodes[rng.gen_range(repeated_nodes.len())];
                if chosen.insert(candidate) {
                    targets.push(candidate);
                }
            }
        }
    }
    Ok(g)
}

/// Generates a Watts-Strogatz small-world graph on `n` nodes, each connected to `k` nearest ring neighbors,
/// with edge rewiring probability `p`.
pub fn watts_strogatz_graph(n: usize, k: usize, p: f64, seed: u64) -> Result<MutableGraph> {
    if !(0.0..=1.0).contains(&p) || p.is_nan() {
        return Err(GraphError::PropertyError(format!(
            "Probability p must be in [0, 1], got {p}"
        )));
    }
    if k >= n {
        return Err(GraphError::PropertyError(format!(
            "k must be < n, got k={k}, n={n}"
        )));
    }
    let mut g = MutableGraph::new(n, false)?;
    let mut rng = FastRng::new(seed);
    let half_k = k / 2;

    for j in 1..=half_k {
        for u in 0..n {
            let v = (u + j) % n;
            add_edge_pair(&mut g, u, v)?;
        }
    }
    for j in 1..=half_k {
        for u in 0..n {
            let v = (u + j) % n;
            if rng.next_f64() < p {
                let mut new_v = rng.gen_range(n);
                let mut attempts = 0usize;
                while (new_v == u || g.has_edge(NodeId(u as u32), NodeId(new_v as u32)))
                    && attempts < n * 2
                {
                    new_v = rng.gen_range(n);
                    attempts += 1;
                }
                if new_v != u && !g.has_edge(NodeId(u as u32), NodeId(new_v as u32)) {
                    g.remove_edge(NodeId(u as u32), NodeId(v as u32))?;
                    add_edge_pair(&mut g, u, new_v)?;
                }
            }
        }
    }
    Ok(g)
}

/// Generates a stochastic block model graph from block `sizes` and inter-block probabilities `probs`.
pub fn stochastic_block_model(
    sizes: &[usize],
    probs: &[Vec<f64>],
    seed: u64,
    directed: bool,
) -> Result<MutableGraph> {
    let k = sizes.len();
    if probs.len() != k || probs.iter().any(|row| row.len() != k) {
        return Err(GraphError::PropertyError(
            "probs must be a square k x k matrix matching sizes.len()".into(),
        ));
    }
    let total: usize = sizes.iter().sum();
    let mut g = MutableGraph::new(total, directed)?;
    let mut offsets = Vec::with_capacity(k + 1);
    offsets.push(0usize);
    for &sz in sizes {
        offsets.push(offsets.last().unwrap() + sz);
    }

    let mut rng = FastRng::new(seed);
    for r in 0..k {
        let c_start = if directed { 0 } else { r };
        for c in c_start..k {
            let p = probs[r][c];
            if !(0.0..=1.0).contains(&p) || p.is_nan() {
                return Err(GraphError::PropertyError(format!(
                    "Block probability [{r}][{c}] out of [0, 1]: {p}"
                )));
            }
            if p == 0.0 {
                continue;
            }
            let r_start = offsets[r];
            let r_end = offsets[r + 1];
            let c_lo = offsets[c];
            let c_hi = offsets[c + 1];

            if r == c {
                let sz = r_end - r_start;
                if sz <= 1 {
                    continue;
                }
                for i in r_start..r_end {
                    let j_begin = if directed { r_start } else { i + 1 };
                    for j in j_begin..r_end {
                        if i != j && (p == 1.0 || rng.next_f64() < p) {
                            add_edge_pair(&mut g, i, j)?;
                        }
                    }
                }
            } else {
                for i in r_start..r_end {
                    for j in c_lo..c_hi {
                        if p == 1.0 || rng.next_f64() < p {
                            add_edge_pair(&mut g, i, j)?;
                        }
                    }
                }
            }
        }
    }
    Ok(g)
}

/// Generates Zachary's Karate Club graph (34 nodes, 78 undirected edges).
pub fn karate_club_graph() -> Result<MutableGraph> {
    const EDGES: [(usize, usize); 78] = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11),
        (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31), (1, 2), (1, 3), (1, 7), (1, 13),
        (1, 17), (1, 19), (1, 21), (1, 30), (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27),
        (2, 28), (2, 32), (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
        (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32),
        (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32), (22, 33),
        (23, 25), (23, 27), (23, 29), (23, 32), (23, 33), (24, 25), (24, 27), (24, 31),
        (25, 31), (26, 29), (26, 33), (27, 33), (28, 31), (28, 33), (29, 32), (29, 33),
        (30, 32), (30, 33), (31, 32), (31, 33), (32, 33),
    ];
    let mut g = MutableGraph::new(34, false)?;
    for &(u, v) in &EDGES {
        add_edge_pair(&mut g, u, v)?;
    }
    Ok(g)
}
