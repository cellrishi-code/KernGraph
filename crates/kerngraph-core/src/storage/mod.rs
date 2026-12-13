pub mod csr;
pub mod multigraph;
pub mod mutable;

use std::fmt;

use crate::attributes::TypedPropertyStore;
use crate::node::NodeId;

pub use csr::CsrGraph;
pub use multigraph::{MultiEdgeEntry, MutableMultiGraph};
pub use mutable::MutableGraph;

/// Detailed breakdown of Rust-owned memory allocations for a graph.
///
/// All values are measured in bytes from actual container capacities and element sizes.
/// Process-level RSS is intentionally separate and never conflated with graph-owned memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub representation: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub node_storage_bytes: usize,
    pub edge_topology_bytes: usize,
    pub edge_properties_bytes: usize,
    pub node_attributes_bytes: usize,
    pub workspace_bytes: usize,
    pub total_allocated_bytes: usize,
}

impl MemoryReport {
    pub fn bytes_per_node(&self) -> f64 {
        if self.num_nodes == 0 {
            0.0
        } else {
            self.total_allocated_bytes as f64 / self.num_nodes as f64
        }
    }

    pub fn bytes_per_edge(&self) -> f64 {
        if self.num_edges == 0 {
            0.0
        } else {
            self.edge_topology_bytes as f64 / self.num_edges as f64
        }
    }
}

impl fmt::Display for MemoryReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "KernGraph MemoryReport ({})", self.representation)?;
        writeln!(f, "  nodes: {}, edges: {}", self.num_nodes, self.num_edges)?;
        writeln!(f, "  node_storage_bytes:    {}", self.node_storage_bytes)?;
        writeln!(f, "  edge_topology_bytes:   {}", self.edge_topology_bytes)?;
        writeln!(f, "  edge_properties_bytes: {}", self.edge_properties_bytes)?;
        writeln!(f, "  node_attributes_bytes: {}", self.node_attributes_bytes)?;
        writeln!(f, "  workspace_bytes:       {}", self.workspace_bytes)?;
        write!(f, "  total_allocated_bytes: {}", self.total_allocated_bytes)
    }
}

/// Statistics returned after compacting a `MutableGraph`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    pub tombstones_removed: usize,
    pub bytes_before: usize,
    pub bytes_after: usize,
}

/// Unified read-only view over graph representations (`MutableGraph`, `CsrGraph`, `MmapCsrGraph`).
///
/// Algorithms run generically against `GraphView` without copying the underlying graph.
pub trait GraphView: Sync {
    /// Total node slot capacity (valid IDs are `< node_capacity()`).
    fn node_capacity(&self) -> usize;

    /// Number of active nodes in the graph.
    fn node_count(&self) -> usize;

    /// Number of logical edges in the graph.
    fn edge_count(&self) -> usize;

    /// Whether edges are directed.
    fn is_directed(&self) -> bool;

    /// Whether a node slot is active.
    fn has_node(&self, node: NodeId) -> bool;

    /// Out-degree (or total degree for undirected graphs) of `node`.
    fn out_degree(&self, node: NodeId) -> usize;

    /// In-degree (equals `out_degree` for undirected graphs) of `node`.
    fn in_degree(&self, node: NodeId) -> usize;

    /// Direct contiguous slice of out-neighbors when backed by CSR without tombstones.
    fn out_neighbors_slice(&self, node: NodeId) -> Option<&[NodeId]>;

    /// Visits each outgoing `(neighbor, weight)` pair without allocation.
    fn visit_out_neighbors<F>(&self, node: NodeId, f: F)
    where
        Self: Sized,
        F: FnMut(NodeId, f64);

    /// Visits each outgoing `(neighbor, weight)` pair via dynamic dispatch.
    fn visit_out_neighbors_dyn(&self, node: NodeId, f: &mut dyn FnMut(NodeId, f64));

    /// Visits all active `NodeId`s in ascending order.
    fn visit_active_nodes<F>(&self, f: F)
    where
        Self: Sized,
        F: FnMut(NodeId);

    /// Returns whether edge `(u, v)` exists.
    fn has_edge(&self, u: NodeId, v: NodeId) -> bool;

    /// Returns edge weight for `(u, v)` if present.
    fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64>;

    /// Optional typed node property store.
    fn node_properties(&self) -> Option<&TypedPropertyStore> {
        None
    }

    /// Detailed memory usage breakdown for this graph.
    fn memory_report(&self) -> MemoryReport;

    /// Collects outgoing neighbor IDs for `node`.
    fn out_neighbors_vec(&self, node: NodeId) -> Vec<NodeId>
    where
        Self: Sized,
    {
        if !self.has_node(node) {
            return Vec::new();
        }
        if let Some(slice) = self.out_neighbors_slice(node) {
            return slice.to_vec();
        }
        let mut out = Vec::with_capacity(self.out_degree(node));
        self.visit_out_neighbors(node, |v, _| out.push(v));
        out
    }

    /// Collects incoming neighbor IDs for `node` (equals out-neighbors on undirected graphs).
    fn in_neighbors_vec(&self, node: NodeId) -> Vec<NodeId>
    where
        Self: Sized,
    {
        if !self.has_node(node) {
            return Vec::new();
        }
        if !self.is_directed() {
            return self.out_neighbors_vec(node);
        }
        let mut incoming = Vec::with_capacity(self.in_degree(node));
        for u_idx in 0..self.node_capacity() {
            let u = NodeId(u_idx as u32);
            if self.has_node(u) && self.has_edge(u, node) {
                incoming.push(u);
            }
        }
        incoming
    }
}

/// Compact CSR-backed incoming adjacency index built on demand from any `GraphView`.
#[derive(Clone, Debug)]
pub struct ReverseIndex {
    pub offsets: Vec<usize>,
    pub sources: Vec<NodeId>,
    pub weights: Option<Vec<f64>>,
}

impl ReverseIndex {
    /// Builds a reverse adjacency CSR index in O(V + E).
    pub fn build<G: GraphView>(graph: &G, weighted: bool) -> Self {
        let n = graph.node_capacity();
        let mut counts = vec![0usize; n];
        for u_idx in 0..n {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            graph.visit_out_neighbors(u, |v, _| {
                counts[v.as_usize()] += 1;
            });
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut total = 0usize;
        for &c in &counts {
            total += c;
            offsets.push(total);
        }
        let mut sources = vec![NodeId::TOMBSTONE; total];
        let mut weights_vec = if weighted {
            vec![1.0f64; total]
        } else {
            Vec::new()
        };
        let mut cursor = offsets[..n].to_vec();
        for u_idx in 0..n {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            graph.visit_out_neighbors(u, |v, w| {
                let vi = v.as_usize();
                let pos = cursor[vi];
                cursor[vi] += 1;
                sources[pos] = u;
                if weighted {
                    weights_vec[pos] = w;
                }
            });
        }
        Self {
            offsets,
            sources,
            weights: if weighted { Some(weights_vec) } else { None },
        }
    }

    #[inline]
    pub fn in_neighbors(&self, node: NodeId) -> &[NodeId] {
        let idx = node.as_usize();
        if idx + 1 >= self.offsets.len() {
            return &[];
        }
        &self.sources[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    pub fn in_weights(&self, node: NodeId) -> Option<&[f64]> {
        let ws = self.weights.as_ref()?;
        let idx = node.as_usize();
        if idx + 1 >= self.offsets.len() {
            return Some(&[]);
        }
        Some(&ws[self.offsets[idx]..self.offsets[idx + 1]])
    }
}

/// Partition metadata describing how a graph's vertices are assigned to shards.
///
/// Kept outside `MutableGraph` so single-machine storage remains lean while enabling
/// partition-aware execution and future distributed processing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionMetadata {
    pub num_partitions: usize,
    pub vertex_to_partition: Vec<u32>,
}

impl PartitionMetadata {
    /// Builds a simple range/modulo vertex partition assignment over `num_nodes`.
    pub fn range_partition(num_nodes: usize, num_partitions: usize) -> Self {
        let parts = num_partitions.max(1);
        let chunk = (num_nodes + parts - 1) / parts;
        let mut vertex_to_partition = Vec::with_capacity(num_nodes);
        for v in 0..num_nodes {
            let p = if chunk == 0 { 0 } else { (v / chunk).min(parts - 1) };
            vertex_to_partition.push(p as u32);
        }
        Self {
            num_partitions: parts,
            vertex_to_partition,
        }
    }

    #[inline]
    pub fn owner(&self, node: NodeId) -> Option<u32> {
        self.vertex_to_partition.get(node.as_usize()).copied()
    }

    /// Counts cross-partition edges for any `GraphView`.
    pub fn count_cut_edges<G: GraphView>(&self, graph: &G) -> usize {
        let mut cut = 0usize;
        for u_idx in 0..graph.node_capacity() {
            let u = NodeId(u_idx as u32);
            if !graph.has_node(u) {
                continue;
            }
            let p_u = self.owner(u);
            graph.visit_out_neighbors(u, |v, _| {
                if (graph.is_directed() || u.0 <= v.0) && p_u != self.owner(v) {
                    cut += 1;
                }
            });
        }
        cut
    }
}
