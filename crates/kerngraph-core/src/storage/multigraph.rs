use std::mem::size_of;

use crate::attributes::{PropertyValue, TypedPropertyStore};
use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::csr::CsrGraph;
use crate::storage::{GraphView, MemoryReport};
use crate::workspace::CompactBitset;

/// Single parallel edge entry in a `MutableMultiGraph`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MultiEdgeEntry {
    pub target: NodeId,
    pub key: u32,
    pub weight: f64,
}

/// Pure-Rust mutable multigraph supporting parallel edges keyed by `u32`.
///
/// Implements `GraphView` so all KernGraph algorithms, queries, and layouts operate
/// directly over multigraphs without copying.
#[derive(Clone, Debug)]
pub struct MutableMultiGraph {
    directed: bool,
    alive: CompactBitset,
    active_nodes: usize,
    num_edges: usize,
    out_adj: Vec<Vec<MultiEdgeEntry>>,
    out_degrees: Vec<u32>,
    in_degrees: Vec<u32>,
    node_props: TypedPropertyStore,
}

impl MutableMultiGraph {
    pub fn new(num_nodes: usize, directed: bool) -> Result<Self> {
        if num_nodes >= u32::MAX as usize {
            return Err(GraphError::NodeCapacityExceeded(num_nodes));
        }
        Ok(Self {
            directed,
            alive: CompactBitset::all_ones(num_nodes),
            active_nodes: num_nodes,
            num_edges: 0,
            out_adj: vec![Vec::new(); num_nodes],
            out_degrees: vec![0; num_nodes],
            in_degrees: if directed { vec![0; num_nodes] } else { Vec::new() },
            node_props: TypedPropertyStore::new(num_nodes),
        })
    }

    pub fn empty(directed: bool) -> Self {
        Self {
            directed,
            alive: CompactBitset::new(0),
            active_nodes: 0,
            num_edges: 0,
            out_adj: Vec::new(),
            out_degrees: Vec::new(),
            in_degrees: Vec::new(),
            node_props: TypedPropertyStore::new(0),
        }
    }

    pub fn add_node(&mut self) -> Result<NodeId> {
        let idx = self.out_adj.len();
        let id = NodeId::try_from_usize(idx)?;
        self.ensure_capacity(idx + 1)?;
        self.activate_node(id);
        Ok(id)
    }

    pub fn ensure_node(&mut self, id: NodeId) -> Result<()> {
        if id.is_tombstone() {
            return Err(GraphError::NodeCapacityExceeded(u32::MAX as usize));
        }
        let idx = id.as_usize();
        if idx >= self.out_adj.len() {
            self.ensure_capacity(idx + 1)?;
        }
        self.activate_node(id);
        Ok(())
    }

    fn ensure_capacity(&mut self, new_len: usize) -> Result<()> {
        if new_len >= u32::MAX as usize {
            return Err(GraphError::NodeCapacityExceeded(new_len));
        }
        if new_len <= self.out_adj.len() {
            return Ok(());
        }
        self.alive.resize(new_len, false);
        self.out_adj.resize_with(new_len, Vec::new);
        self.out_degrees.resize(new_len, 0);
        if self.directed {
            self.in_degrees.resize(new_len, 0);
        }
        self.node_props.resize(new_len);
        Ok(())
    }

    #[inline]
    fn activate_node(&mut self, id: NodeId) {
        if self.alive.test_and_set(id.as_usize()) {
            self.active_nodes += 1;
        }
    }

    fn next_key_for_pair(&self, u: NodeId, v: NodeId) -> u32 {
        let adj = &self.out_adj[u.as_usize()];
        let mut k = 0u32;
        while adj.iter().any(|e| e.target == v && e.key == k) {
            k += 1;
        }
        k
    }

    /// Adds or updates a parallel edge `(u, v)` with optional `key` and `weight`.
    ///
    /// Returns the assigned or matched `u32` edge key.
    pub fn add_edge_with_key(
        &mut self,
        u: NodeId,
        v: NodeId,
        key: Option<u32>,
        weight: Option<f64>,
    ) -> Result<u32> {
        if u.is_tombstone() || v.is_tombstone() {
            return Err(GraphError::NodeCapacityExceeded(u32::MAX as usize));
        }
        let max_idx = u.as_usize().max(v.as_usize());
        self.ensure_capacity(max_idx + 1)?;
        self.activate_node(u);
        self.activate_node(v);

        let w_val = weight.unwrap_or(1.0);
        let assigned_key = match key {
            Some(k) => {
                if let Some(entry) = self.out_adj[u.as_usize()]
                    .iter_mut()
                    .find(|e| e.target == v && e.key == k)
                {
                    entry.weight = w_val;
                    if !self.directed && u != v {
                        if let Some(rev) = self.out_adj[v.as_usize()]
                            .iter_mut()
                            .find(|e| e.target == u && e.key == k)
                        {
                            rev.weight = w_val;
                        }
                    }
                    return Ok(k);
                }
                k
            }
            None => self.next_key_for_pair(u, v),
        };

        self.out_adj[u.as_usize()].push(MultiEdgeEntry {
            target: v,
            key: assigned_key,
            weight: w_val,
        });
        if self.directed {
            self.out_degrees[u.as_usize()] += 1;
            self.in_degrees[v.as_usize()] += 1;
        } else if u == v {
            self.out_degrees[u.as_usize()] += 2;
        } else {
            self.out_degrees[u.as_usize()] += 1;
            self.out_adj[v.as_usize()].push(MultiEdgeEntry {
                target: u,
                key: assigned_key,
                weight: w_val,
            });
            self.out_degrees[v.as_usize()] += 1;
        }
        self.num_edges += 1;
        Ok(assigned_key)
    }

    pub fn remove_edge_key(&mut self, u: NodeId, v: NodeId, key: Option<u32>) -> Result<()> {
        if !self.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        if !self.has_node(v) {
            return Err(GraphError::NodeNotFound(v));
        }
        let pos = match key {
            Some(k) => self.out_adj[u.as_usize()]
                .iter()
                .position(|e| e.target == v && e.key == k),
            None => self.out_adj[u.as_usize()]
                .iter()
                .rposition(|e| e.target == v),
        };
        let idx = pos.ok_or(GraphError::EdgeNotFound(u, v))?;
        let removed = self.out_adj[u.as_usize()].remove(idx);
        if self.directed {
            self.out_degrees[u.as_usize()] -= 1;
            self.in_degrees[v.as_usize()] -= 1;
        } else if u == v {
            self.out_degrees[u.as_usize()] -= 2;
        } else {
            self.out_degrees[u.as_usize()] -= 1;
            if let Some(rpos) = self.out_adj[v.as_usize()]
                .iter()
                .position(|e| e.target == u && e.key == removed.key)
            {
                self.out_adj[v.as_usize()].remove(rpos);
                self.out_degrees[v.as_usize()] -= 1;
            }
        }
        self.num_edges -= 1;
        Ok(())
    }

    pub fn remove_node(&mut self, u: NodeId) -> Result<()> {
        if !self.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        let ui = u.as_usize();
        let outgoing = std::mem::take(&mut self.out_adj[ui]);
        if self.directed {
            self.num_edges -= outgoing.len();
            for e in outgoing {
                if e.target != u {
                    self.in_degrees[e.target.as_usize()] -= 1;
                }
            }
            for x_idx in 0..self.out_adj.len() {
                if x_idx == ui || !self.alive.get(x_idx) {
                    continue;
                }
                let before = self.out_adj[x_idx].len();
                self.out_adj[x_idx].retain(|e| e.target != u);
                let removed = before - self.out_adj[x_idx].len();
                self.out_degrees[x_idx] -= removed as u32;
                self.num_edges -= removed;
            }
            self.in_degrees[ui] = 0;
        } else {
            let mut self_loops = 0usize;
            for e in outgoing {
                if e.target == u {
                    self_loops += 1;
                } else {
                    let vi = e.target.as_usize();
                    let before = self.out_adj[vi].len();
                    self.out_adj[vi].retain(|re| re.target != u);
                    let removed = before - self.out_adj[vi].len();
                    self.out_degrees[vi] -= removed as u32;
                    self.num_edges -= 1;
                }
            }
            self.num_edges -= self_loops;
        }
        self.out_degrees[ui] = 0;
        self.alive.clear(ui);
        self.active_nodes -= 1;
        Ok(())
    }

    pub fn edge_keys(&self, u: NodeId, v: NodeId) -> Vec<u32> {
        if !self.has_node(u) || !self.has_node(v) {
            return Vec::new();
        }
        self.out_adj[u.as_usize()]
            .iter()
            .filter(|e| e.target == v)
            .map(|e| e.key)
            .collect()
    }

    pub fn has_edge_key(&self, u: NodeId, v: NodeId, key: u32) -> bool {
        if !self.has_node(u) || !self.has_node(v) {
            return false;
        }
        self.out_adj[u.as_usize()]
            .iter()
            .any(|e| e.target == v && e.key == key)
    }

    pub fn edge_weight_key(&self, u: NodeId, v: NodeId, key: u32) -> Option<f64> {
        if !self.has_node(u) || !self.has_node(v) {
            return None;
        }
        self.out_adj[u.as_usize()]
            .iter()
            .find(|e| e.target == v && e.key == key)
            .map(|e| e.weight)
    }

    pub fn edges_with_keys(&self) -> Vec<(NodeId, NodeId, u32, f64)> {
        let mut out = Vec::with_capacity(self.num_edges);
        for u_idx in 0..self.out_adj.len() {
            let u = NodeId(u_idx as u32);
            if !self.has_node(u) {
                continue;
            }
            for e in &self.out_adj[u_idx] {
                if self.directed || u.0 <= e.target.0 {
                    out.push((u, e.target, e.key, e.weight));
                }
            }
        }
        out
    }

    pub fn set_node_property(&mut self, u: NodeId, key: &str, value: PropertyValue) -> Result<()> {
        if !self.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        self.node_props.set(key, u.as_usize(), value)
    }

    pub fn node_property(&self, u: NodeId, key: &str) -> Option<PropertyValue> {
        if !self.has_node(u) {
            return None;
        }
        self.node_props.get(key, u.as_usize())
    }

    pub fn node_properties_mut(&mut self) -> &mut TypedPropertyStore {
        &mut self.node_props
    }

    pub fn alive_bitset(&self) -> &CompactBitset {
        &self.alive
    }

    /// Packs parallel edges and keys into CSR-ordered buffers for `.kg` serialization.
    pub fn to_csr_with_keys(&self) -> Result<(CsrGraph, Vec<u32>)> {
        let n = self.out_adj.len();
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let total: usize = self.out_adj.iter().map(|v| v.len()).sum();
        let mut destinations = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);
        let mut keys = Vec::with_capacity(total);
        let mut has_non_unit_weight = false;

        for u_idx in 0..n {
            if self.alive.get(u_idx) {
                for e in &self.out_adj[u_idx] {
                    destinations.push(e.target);
                    weights.push(e.weight);
                    keys.push(e.key);
                    if (e.weight - 1.0).abs() > f64::EPSILON {
                        has_non_unit_weight = true;
                    }
                }
            }
            offsets.push(destinations.len());
        }

        let csr = CsrGraph::from_parts(
            self.directed,
            n,
            self.num_edges,
            offsets,
            destinations,
            if has_non_unit_weight {
                Some(weights)
            } else {
                None
            },
            self.node_props.clone(),
        )?;
        Ok((csr, keys))
    }

    /// Converts to a simple `CsrGraph` (merging parallel edges by keeping minimum weight).
    pub fn to_simple_csr(&self) -> CsrGraph {
        let n = self.out_adj.len();
        let mut edges = Vec::new();
        let mut weights = Vec::new();
        let mut has_w = false;
        for u_idx in 0..n {
            let u = NodeId(u_idx as u32);
            if !self.has_node(u) {
                continue;
            }
            let mut best: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
            for e in &self.out_adj[u_idx] {
                if self.directed || u.0 <= e.target.0 {
                    best.entry(e.target.0)
                        .and_modify(|cur| *cur = cur.min(e.weight))
                        .or_insert(e.weight);
                }
            }
            for (v, w) in best {
                edges.push((u, NodeId(v)));
                weights.push(w);
                if (w - 1.0).abs() > f64::EPSILON {
                    has_w = true;
                }
            }
        }
        CsrGraph::from_edges(n, self.directed, &edges, if has_w { Some(&weights) } else { None })
            .expect("valid simple CSR projection")
    }
}

impl GraphView for MutableMultiGraph {
    #[inline]
    fn node_capacity(&self) -> usize {
        self.out_adj.len()
    }

    #[inline]
    fn node_count(&self) -> usize {
        self.active_nodes
    }

    #[inline]
    fn edge_count(&self) -> usize {
        self.num_edges
    }

    #[inline]
    fn is_directed(&self) -> bool {
        self.directed
    }

    #[inline]
    fn has_node(&self, node: NodeId) -> bool {
        !node.is_tombstone() && self.alive.get(node.as_usize())
    }

    #[inline]
    fn out_degree(&self, node: NodeId) -> usize {
        if !self.has_node(node) {
            0
        } else {
            self.out_degrees[node.as_usize()] as usize
        }
    }

    #[inline]
    fn in_degree(&self, node: NodeId) -> usize {
        if !self.has_node(node) {
            0
        } else if self.directed {
            self.in_degrees[node.as_usize()] as usize
        } else {
            self.out_degrees[node.as_usize()] as usize
        }
    }

    #[inline]
    fn out_neighbors_slice(&self, _node: NodeId) -> Option<&[NodeId]> {
        None
    }

    fn visit_out_neighbors<F>(&self, node: NodeId, mut f: F)
    where
        Self: Sized,
        F: FnMut(NodeId, f64),
    {
        if !self.has_node(node) {
            return;
        }
        for e in &self.out_adj[node.as_usize()] {
            f(e.target, e.weight);
        }
    }

    fn visit_out_neighbors_dyn(&self, node: NodeId, f: &mut dyn FnMut(NodeId, f64)) {
        self.visit_out_neighbors(node, |n, w| f(n, w));
    }

    fn visit_active_nodes<F>(&self, mut f: F)
    where
        Self: Sized,
        F: FnMut(NodeId),
    {
        for idx in self.alive.iter_ones() {
            f(NodeId(idx as u32));
        }
    }

    fn has_edge(&self, u: NodeId, v: NodeId) -> bool {
        if !self.has_node(u) || !self.has_node(v) {
            return false;
        }
        self.out_adj[u.as_usize()].iter().any(|e| e.target == v)
    }

    fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64> {
        if !self.has_node(u) || !self.has_node(v) {
            return None;
        }
        self.out_adj[u.as_usize()]
            .iter()
            .filter(|e| e.target == v)
            .map(|e| e.weight)
            .min_by(|a, b| a.total_cmp(b))
    }

    fn node_properties(&self) -> Option<&TypedPropertyStore> {
        if self.node_props.is_empty() {
            None
        } else {
            Some(&self.node_props)
        }
    }

    fn memory_report(&self) -> MemoryReport {
        let node_storage_bytes = self.alive.memory_bytes()
            + self.out_degrees.capacity() * size_of::<u32>()
            + self.in_degrees.capacity() * size_of::<u32>()
            + self.out_adj.capacity() * size_of::<Vec<MultiEdgeEntry>>();
        let edge_topology_bytes: usize = self
            .out_adj
            .iter()
            .map(|v| v.capacity() * size_of::<MultiEdgeEntry>())
            .sum();
        let node_attributes_bytes = self.node_props.memory_bytes();
        MemoryReport {
            representation: "MutableMultiGraph".to_string(),
            num_nodes: self.active_nodes,
            num_edges: self.num_edges,
            node_storage_bytes,
            edge_topology_bytes,
            edge_properties_bytes: 0,
            node_attributes_bytes,
            workspace_bytes: 0,
            total_allocated_bytes: node_storage_bytes
                + edge_topology_bytes
                + node_attributes_bytes,
        }
    }
}
