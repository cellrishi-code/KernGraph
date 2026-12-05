pub mod csr;
pub mod mutable;

use std::fmt;

use crate::attributes::TypedPropertyStore;
use crate::node::NodeId;

pub use csr::CsrGraph;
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
