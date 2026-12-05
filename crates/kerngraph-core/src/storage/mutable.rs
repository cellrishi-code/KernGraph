use std::mem::size_of;

use crate::attributes::{PropertyValue, TypedPropertyStore};
use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::csr::CsrGraph;
use crate::storage::{CompactionStats, GraphView, MemoryReport};
use crate::workspace::CompactBitset;

const TOMBSTONE_THRESHOLD: usize = 64;

/// Memory-efficient mutable graph backed by Rust adjacency vectors and compact bitsets.
///
/// Edge weights and node properties are allocated lazily: an unweighted graph allocates
/// zero weight vectors and zero property tables.
#[derive(Clone, Debug)]
pub struct MutableGraph {
    directed: bool,
    alive: CompactBitset,
    active_nodes: usize,
    num_edges: usize,
    out_adj: Vec<Vec<NodeId>>,
    out_weights: Option<Vec<Vec<f64>>>,
    out_degrees: Vec<u32>,
    in_degrees: Vec<u32>,
    tombstone_count: usize,
    node_props: TypedPropertyStore,
}

impl MutableGraph {
    /// Creates a new `MutableGraph` with `num_nodes` pre-activated indexed nodes (`0..num_nodes`).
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
            out_weights: None,
            out_degrees: vec![0; num_nodes],
            in_degrees: if directed { vec![0; num_nodes] } else { Vec::new() },
            tombstone_count: 0,
            node_props: TypedPropertyStore::new(num_nodes),
        })
    }

    /// Creates an empty `MutableGraph` with zero nodes.
    pub fn empty(directed: bool) -> Self {
        Self {
            directed,
            alive: CompactBitset::new(0),
            active_nodes: 0,
            num_edges: 0,
            out_adj: Vec::new(),
            out_weights: None,
            out_degrees: Vec::new(),
            in_degrees: Vec::new(),
            tombstone_count: 0,
            node_props: TypedPropertyStore::new(0),
        }
    }

    pub fn is_directed(&self) -> bool {
        self.directed
    }

    pub fn has_weights(&self) -> bool {
        self.out_weights.is_some()
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstone_count
    }

    /// Allocates and activates the next node ID.
    pub fn add_node(&mut self) -> Result<NodeId> {
        let idx = self.out_adj.len();
        let id = NodeId::try_from_usize(idx)?;
        self.ensure_capacity(idx + 1)?;
        self.activate_node(id);
        Ok(id)
    }

    /// Ensures slot `id` exists and is marked active.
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
        if let Some(ref mut weights) = self.out_weights {
            weights.resize_with(new_len, Vec::new);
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

    /// Lazily allocates per-edge weight storage, backfilling `1.0` for existing edges.
    fn ensure_weights(&mut self) {
        if self.out_weights.is_some() {
            return;
        }
        let mut weights = Vec::with_capacity(self.out_adj.len());
        for adj in &self.out_adj {
            let mut w = Vec::with_capacity(adj.len());
            for &nbr in adj {
                w.push(if nbr.is_tombstone() { f64::NAN } else { 1.0 });
            }
            weights.push(w);
        }
        self.out_weights = Some(weights);
    }

    /// Adds or updates an edge `(u, v)` with an optional weight.
    ///
    /// Automatically activates `u` and `v` if they are within capacity or expands capacity.
    /// Returns `true` if a new edge was inserted, `false` if an existing edge was updated.
    pub fn add_edge(&mut self, u: NodeId, v: NodeId, weight: Option<f64>) -> Result<bool> {
        let max_idx = u.as_usize().max(v.as_usize());
        if u.is_tombstone() || v.is_tombstone() {
            return Err(GraphError::NodeCapacityExceeded(u32::MAX as usize));
        }
        self.ensure_capacity(max_idx + 1)?;
        self.activate_node(u);
        self.activate_node(v);

        if let Some(w) = weight {
            if (w - 1.0).abs() > f64::EPSILON {
                self.ensure_weights();
            }
        }
        let w_val = weight.unwrap_or(1.0);

        if let Some(pos) = self.find_neighbor_pos(u, v) {
            if let Some(ref mut weights) = self.out_weights {
                weights[u.as_usize()][pos] = w_val;
            }
            if !self.directed && u != v {
                if let Some(rev_pos) = self.find_neighbor_pos(v, u) {
                    if let Some(ref mut weights) = self.out_weights {
                        weights[v.as_usize()][rev_pos] = w_val;
                    }
                }
            }
            return Ok(false);
        }

        self.insert_directed_entry(u, v, w_val);
        if self.directed {
            self.in_degrees[v.as_usize()] += 1;
        } else if u != v {
            self.insert_directed_entry(v, u, w_val);
        }
        self.num_edges += 1;
        Ok(true)
    }

    fn insert_directed_entry(&mut self, u: NodeId, v: NodeId, w: f64) {
        let ui = u.as_usize();
        self.out_adj[ui].push(v);
        self.out_degrees[ui] += 1;
        if let Some(ref mut weights) = self.out_weights {
            weights[ui].push(w);
        }
    }

    #[inline]
    fn find_neighbor_pos(&self, u: NodeId, v: NodeId) -> Option<usize> {
        self.out_adj
            .get(u.as_usize())?
            .iter()
            .position(|&x| x == v)
    }

    /// Bulk-inserts unweighted edges `(u, v)`.
    ///
    /// Deduplicates parallel edges and sorts per-node adjacency lists in O(E log d)
    /// so star/hub graphs avoid quadratic scans.
    pub fn add_edges_from<I>(&mut self, edges: I) -> Result<usize>
    where
        I: IntoIterator<Item = (NodeId, NodeId)>,
    {
        let iter = edges.into_iter();
        let (lower, _) = iter.size_hint();
        let mut batch = Vec::with_capacity(lower);
        let mut max_idx = self.out_adj.len();
        for (u, v) in iter {
            if u.is_tombstone() || v.is_tombstone() {
                return Err(GraphError::NodeCapacityExceeded(u32::MAX as usize));
            }
            max_idx = max_idx.max(u.as_usize() + 1).max(v.as_usize() + 1);
            batch.push((u, v));
        }
        if batch.is_empty() {
            return Ok(0);
        }

        self.ensure_capacity(max_idx)?;
        let mut touched = CompactBitset::new(self.out_adj.len());
        for &(u, v) in &batch {
            self.activate_node(u);
            self.activate_node(v);
            self.out_adj[u.as_usize()].push(v);
            touched.set(u.as_usize());
            if let Some(ref mut weights) = self.out_weights {
                weights[u.as_usize()].push(1.0);
            }
            if !self.directed && u != v {
                self.out_adj[v.as_usize()].push(u);
                touched.set(v.as_usize());
                if let Some(ref mut weights) = self.out_weights {
                    weights[v.as_usize()].push(1.0);
                }
            }
        }

        let prev_edges = self.num_edges;
        self.dedup_touched_nodes(&touched);
        Ok(self.num_edges - prev_edges)
    }

    /// Bulk-inserts weighted edges `(u, v, weight)`.
    pub fn add_weighted_edges_from<I>(&mut self, edges: I) -> Result<usize>
    where
        I: IntoIterator<Item = (NodeId, NodeId, f64)>,
    {
        let iter = edges.into_iter();
        let (lower, _) = iter.size_hint();
        let mut batch = Vec::with_capacity(lower);
        let mut max_idx = self.out_adj.len();
        let mut needs_weights = self.out_weights.is_some();
        for (u, v, w) in iter {
            if u.is_tombstone() || v.is_tombstone() {
                return Err(GraphError::NodeCapacityExceeded(u32::MAX as usize));
            }
            if (w - 1.0).abs() > f64::EPSILON {
                needs_weights = true;
            }
            max_idx = max_idx.max(u.as_usize() + 1).max(v.as_usize() + 1);
            batch.push((u, v, w));
        }
        if batch.is_empty() {
            return Ok(0);
        }

        self.ensure_capacity(max_idx)?;
        if needs_weights {
            self.ensure_weights();
        }
        let mut touched = CompactBitset::new(self.out_adj.len());
        for &(u, v, w) in &batch {
            self.activate_node(u);
            self.activate_node(v);
            self.out_adj[u.as_usize()].push(v);
            touched.set(u.as_usize());
            if let Some(ref mut weights) = self.out_weights {
                weights[u.as_usize()].push(w);
            }
            if !self.directed && u != v {
                self.out_adj[v.as_usize()].push(u);
                touched.set(v.as_usize());
                if let Some(ref mut weights) = self.out_weights {
                    weights[v.as_usize()].push(w);
                }
            }
        }

        let prev_edges = self.num_edges;
        self.dedup_touched_nodes(&touched);
        Ok(self.num_edges - prev_edges)
    }

    fn dedup_touched_nodes(&mut self, touched: &CompactBitset) {
        let mut directed_entries = 0usize;
        let mut self_loops = 0usize;

        for u_idx in touched.iter_ones() {
            let adj = &mut self.out_adj[u_idx];
            if let Some(ref mut weights) = self.out_weights {
                let w_vec = &mut weights[u_idx];
                // Strip tombstones, sort keeping latest weight on duplicate
                let mut pairs: Vec<(NodeId, usize, f64)> = adj
                    .iter()
                    .zip(w_vec.iter())
                    .enumerate()
                    .filter(|(_, (&nid, _))| !nid.is_tombstone())
                    .map(|(seq, (&nid, &w))| (nid, seq, w))
                    .collect();
                pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                adj.clear();
                w_vec.clear();
                for (nid, _seq, w) in pairs {
                    if adj.last().copied() == Some(nid) {
                        if let Some(last_w) = w_vec.last_mut() {
                            *last_w = w;
                        }
                    } else {
                        adj.push(nid);
                        w_vec.push(w);
                    }
                }
            } else {
                adj.retain(|x| !x.is_tombstone());
                adj.sort_unstable();
                adj.dedup();
            }
            self.out_degrees[u_idx] = adj.len() as u32;
        }

        // Recompute exact global edge count and directed in_degrees
        if self.directed {
            self.in_degrees.fill(0);
            for u_idx in 0..self.out_adj.len() {
                if !self.alive.get(u_idx) {
                    continue;
                }
                for &v in &self.out_adj[u_idx] {
                    if !v.is_tombstone() {
                        directed_entries += 1;
                        self.in_degrees[v.as_usize()] += 1;
                    }
                }
            }
            self.num_edges = directed_entries;
        } else {
            for u_idx in 0..self.out_adj.len() {
                if !self.alive.get(u_idx) {
                    continue;
                }
                let u_id = NodeId(u_idx as u32);
                for &v in &self.out_adj[u_idx] {
                    if v.is_tombstone() {
                        continue;
                    }
                    if v == u_id {
                        self_loops += 1;
                    } else {
                        directed_entries += 1;
                    }
                }
            }
            self.num_edges = (directed_entries / 2) + self_loops;
        }
        // Any tombstones inside touched nodes were stripped above
        self.tombstone_count = self
            .out_adj
            .iter()
            .flat_map(|v| v.iter())
            .filter(|n| n.is_tombstone())
            .count();
    }

    /// Removes edge `(u, v)`. Returns `Err(EdgeNotFound)` if not present.
    pub fn remove_edge(&mut self, u: NodeId, v: NodeId) -> Result<()> {
        if !self.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        if !self.has_node(v) {
            return Err(GraphError::NodeNotFound(v));
        }
        let pos = self
            .find_neighbor_pos(u, v)
            .ok_or(GraphError::EdgeNotFound(u, v))?;
        self.remove_directed_at(u, pos);
        if self.directed {
            self.in_degrees[v.as_usize()] = self.in_degrees[v.as_usize()].saturating_sub(1);
        } else if u != v {
            if let Some(rev_pos) = self.find_neighbor_pos(v, u) {
                self.remove_directed_at(v, rev_pos);
            }
        }
        self.num_edges = self.num_edges.saturating_sub(1);
        Ok(())
    }

    fn remove_directed_at(&mut self, u: NodeId, pos: usize) {
        let ui = u.as_usize();
        if self.out_adj[ui].len() > TOMBSTONE_THRESHOLD {
            self.out_adj[ui][pos] = NodeId::TOMBSTONE;
            if let Some(ref mut weights) = self.out_weights {
                weights[ui][pos] = f64::NAN;
            }
            self.tombstone_count += 1;
        } else {
            self.out_adj[ui].swap_remove(pos);
            if let Some(ref mut weights) = self.out_weights {
                weights[ui].swap_remove(pos);
            }
        }
        self.out_degrees[ui] = self.out_degrees[ui].saturating_sub(1);
    }

    /// Removes node `u` and all incident edges.
    pub fn remove_node(&mut self, u: NodeId) -> Result<()> {
        if !self.has_node(u) {
            return Err(GraphError::NodeNotFound(u));
        }
        let ui = u.as_usize();
        let neighbors: Vec<NodeId> = self.out_adj[ui]
            .iter()
            .copied()
            .filter(|n| !n.is_tombstone())
            .collect();

        if self.directed {
            // Remove outgoing edges from u
            for v in neighbors {
                self.in_degrees[v.as_usize()] = self.in_degrees[v.as_usize()].saturating_sub(1);
                self.num_edges = self.num_edges.saturating_sub(1);
            }
            // Remove incoming edges to u from all other active nodes
            for src_idx in 0..self.out_adj.len() {
                if src_idx == ui || !self.alive.get(src_idx) {
                    continue;
                }
                while let Some(pos) = self.out_adj[src_idx].iter().position(|&x| x == u) {
                    self.remove_directed_at(NodeId(src_idx as u32), pos);
                    self.num_edges = self.num_edges.saturating_sub(1);
                }
            }
            self.in_degrees[ui] = 0;
        } else {
            for v in neighbors {
                if v != u {
                    if let Some(pos) = self.find_neighbor_pos(v, u) {
                        self.remove_directed_at(v, pos);
                    }
                }
                self.num_edges = self.num_edges.saturating_sub(1);
            }
        }

        self.out_adj[ui].clear();
        if let Some(ref mut weights) = self.out_weights {
            weights[ui].clear();
        }
        self.out_degrees[ui] = 0;
        self.alive.clear(ui);
        self.active_nodes -= 1;
        self.node_props.clear_row(ui);
        Ok(())
    }

    /// Purges tombstones and shrinks excess vector capacities while preserving live NodeIds.
    pub fn compact(&mut self) -> CompactionStats {
        let bytes_before = self.memory_report().total_allocated_bytes;
        let mut tombstones_removed = 0usize;

        for idx in 0..self.out_adj.len() {
            let adj = &mut self.out_adj[idx];
            if let Some(ref mut weights) = self.out_weights {
                let w_vec = &mut weights[idx];
                let mut write = 0usize;
                for read in 0..adj.len() {
                    if !adj[read].is_tombstone() {
                        adj[write] = adj[read];
                        w_vec[write] = w_vec[read];
                        write += 1;
                    } else {
                        tombstones_removed += 1;
                    }
                }
                adj.truncate(write);
                w_vec.truncate(write);
                w_vec.shrink_to_fit();
            } else {
                let before = adj.len();
                adj.retain(|n| !n.is_tombstone());
                tombstones_removed += before - adj.len();
            }
            adj.shrink_to_fit();
        }
        self.tombstone_count = 0;
        let bytes_after = self.memory_report().total_allocated_bytes;
        CompactionStats {
            tombstones_removed,
            bytes_before,
            bytes_after,
        }
    }

    /// Sets a typed property on node `u`.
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

    /// Converts this mutable graph into an immutable, cache-friendly `CsrGraph`.
    pub fn to_csr(&self) -> CsrGraph {
        CsrGraph::from_mutable(self)
    }

    pub fn alive_bitset(&self) -> &CompactBitset {
        &self.alive
    }

    pub(crate) fn raw_out_adj(&self) -> &[Vec<NodeId>] {
        &self.out_adj
    }

    pub(crate) fn raw_out_weights(&self) -> Option<&[Vec<f64>]> {
        self.out_weights.as_deref()
    }
}

impl GraphView for MutableGraph {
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
    fn out_neighbors_slice(&self, node: NodeId) -> Option<&[NodeId]> {
        if self.tombstone_count == 0 && self.has_node(node) {
            Some(&self.out_adj[node.as_usize()])
        } else {
            None
        }
    }

    fn visit_out_neighbors<F>(&self, node: NodeId, mut f: F)
    where
        Self: Sized,
        F: FnMut(NodeId, f64),
    {
        if !self.has_node(node) {
            return;
        }
        let ui = node.as_usize();
        let adj = &self.out_adj[ui];
        if let Some(ref weights) = self.out_weights {
            let w = &weights[ui];
            for (&nbr, &weight) in adj.iter().zip(w.iter()) {
                if !nbr.is_tombstone() {
                    f(nbr, weight);
                }
            }
        } else {
            for &nbr in adj {
                if !nbr.is_tombstone() {
                    f(nbr, 1.0);
                }
            }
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
        self.out_adj[u.as_usize()].contains(&v)
    }

    fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64> {
        if !self.has_node(u) || !self.has_node(v) {
            return None;
        }
        let pos = self.find_neighbor_pos(u, v)?;
        Some(
            self.out_weights
                .as_ref()
                .map_or(1.0, |w| w[u.as_usize()][pos]),
        )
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
            + self.out_adj.capacity() * size_of::<Vec<NodeId>>();

        let edge_topology_bytes: usize = self
            .out_adj
            .iter()
            .map(|v| v.capacity() * size_of::<NodeId>())
            .sum();

        let edge_properties_bytes: usize = self.out_weights.as_ref().map_or(0, |ws| {
            ws.capacity() * size_of::<Vec<f64>>()
                + ws.iter()
                    .map(|v| v.capacity() * size_of::<f64>())
                    .sum::<usize>()
        });

        let node_attributes_bytes = self.node_props.memory_bytes();
        let total_allocated_bytes = node_storage_bytes
            + edge_topology_bytes
            + edge_properties_bytes
            + node_attributes_bytes;

        MemoryReport {
            representation: "MutableGraph".to_string(),
            num_nodes: self.active_nodes,
            num_edges: self.num_edges,
            node_storage_bytes,
            edge_topology_bytes,
            edge_properties_bytes,
            node_attributes_bytes,
            workspace_bytes: 0,
            total_allocated_bytes,
        }
    }
}
