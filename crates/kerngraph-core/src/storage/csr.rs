use std::mem::size_of;

use crate::attributes::TypedPropertyStore;
use crate::error::{GraphError, Result};
use crate::node::NodeId;
use crate::storage::{GraphView, MemoryReport, MutableGraph};

/// Compressed Sparse Row (CSR) graph representation optimized for read-heavy analytics.
///
/// Stores contiguous `offsets` and `destinations` arrays with optional lazy `weights`
/// and `node_props`. Note that CSR represents dense node IDs `0..num_nodes`.
#[derive(Clone, Debug)]
pub struct CsrGraph {
    directed: bool,
    num_nodes: usize,
    num_edges: usize,
    offsets: Vec<usize>,
    destinations: Vec<NodeId>,
    weights: Option<Vec<f64>>,
    in_degrees: Option<Vec<u32>>,
    node_props: TypedPropertyStore,
    sorted: bool,
}

impl CsrGraph {
    /// Constructs a validated `CsrGraph` from raw CSR buffers.
    pub fn from_parts(
        directed: bool,
        num_nodes: usize,
        num_edges: usize,
        offsets: Vec<usize>,
        destinations: Vec<NodeId>,
        weights: Option<Vec<f64>>,
        node_props: TypedPropertyStore,
    ) -> Result<Self> {
        if num_nodes >= u32::MAX as usize {
            return Err(GraphError::NodeCapacityExceeded(num_nodes));
        }
        if offsets.len() != num_nodes + 1 {
            return Err(GraphError::InvalidCsr(format!(
                "offsets length {} does not match num_nodes + 1 ({})",
                offsets.len(),
                num_nodes + 1
            )));
        }
        if offsets[0] != 0 {
            return Err(GraphError::InvalidCsr(format!(
                "offsets[0] must be 0, got {}",
                offsets[0]
            )));
        }
        for w in offsets.windows(2) {
            if w[0] > w[1] {
                return Err(GraphError::InvalidCsr(
                    "offsets must be monotonically non-decreasing".to_string(),
                ));
            }
        }
        let total_entries = *offsets.last().unwrap_or(&0);
        if total_entries != destinations.len() {
            return Err(GraphError::InvalidCsr(format!(
                "offsets last {} != destinations len {}",
                total_entries,
                destinations.len()
            )));
        }
        if let Some(ref ws) = weights {
            if ws.len() != destinations.len() {
                return Err(GraphError::InvalidCsr(format!(
                    "weights len {} != destinations len {}",
                    ws.len(),
                    destinations.len()
                )));
            }
        }
        for &dst in &destinations {
            if dst.as_usize() >= num_nodes {
                return Err(GraphError::NodeOutOfBounds(dst, num_nodes));
            }
        }

        let in_degrees = if directed {
            let mut in_deg = vec![0u32; num_nodes];
            for &dst in &destinations {
                in_deg[dst.as_usize()] += 1;
            }
            Some(in_deg)
        } else {
            None
        };

        let mut sorted = true;
        for u in 0..num_nodes {
            if !destinations[offsets[u]..offsets[u + 1]].is_sorted() {
                sorted = false;
                break;
            }
        }

        Ok(Self {
            directed,
            num_nodes,
            num_edges,
            offsets,
            destinations,
            weights,
            in_degrees,
            node_props,
            sorted,
        })
    }

    /// Converts a `MutableGraph` into a compact `CsrGraph`.
    ///
    /// Preserves node IDs `0..node_capacity()`, strips any tombstones, and packs
    /// adjacency lists contiguously.
    pub fn from_mutable(graph: &MutableGraph) -> Self {
        let n = graph.node_capacity();
        let directed = graph.is_directed();
        let raw_adj = graph.raw_out_adj();
        let raw_weights = graph.raw_out_weights();
        let alive = graph.alive_bitset();

        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut total = 0usize;
        for u in 0..n {
            if alive.get(u) {
                total += raw_adj[u].iter().filter(|nid| !nid.is_tombstone()).count();
            }
            offsets.push(total);
        }

        let mut destinations = Vec::with_capacity(total);
        let mut weights = raw_weights.map(|_| Vec::with_capacity(total));
        let mut in_degrees = if directed { Some(vec![0u32; n]) } else { None };

        for u in 0..n {
            if !alive.get(u) {
                continue;
            }
            if let (Some(rw), Some(ref mut w_out)) = (raw_weights, weights.as_mut()) {
                for (&nbr, &w) in raw_adj[u].iter().zip(rw[u].iter()) {
                    if !nbr.is_tombstone() {
                        destinations.push(nbr);
                        w_out.push(w);
                        if let Some(ref mut in_deg) = in_degrees {
                            in_deg[nbr.as_usize()] += 1;
                        }
                    }
                }
            } else {
                for &nbr in &raw_adj[u] {
                    if !nbr.is_tombstone() {
                        destinations.push(nbr);
                        if let Some(ref mut in_deg) = in_degrees {
                            in_deg[nbr.as_usize()] += 1;
                        }
                    }
                }
            }
        }

        let mut sorted = true;
        for u in 0..n {
            let start = offsets[u];
            let end = offsets[u + 1];
            if end - start > 1 && !destinations[start..end].is_sorted() {
                if let Some(ref mut ws) = weights {
                    let mut pairs: Vec<(NodeId, f64)> = destinations[start..end]
                        .iter()
                        .copied()
                        .zip(ws[start..end].iter().copied())
                        .collect();
                    pairs.sort_unstable_by_key(|p| p.0);
                    for (idx, (nid, w)) in pairs.into_iter().enumerate() {
                        destinations[start + idx] = nid;
                        ws[start + idx] = w;
                    }
                } else {
                    destinations[start..end].sort_unstable();
                }
            }
            if !destinations[start..end].is_sorted() {
                sorted = false;
            }
        }

        let node_props = graph
            .node_properties()
            .cloned()
            .unwrap_or_else(|| TypedPropertyStore::new(n));

        Self {
            directed,
            num_nodes: n,
            num_edges: graph.edge_count(),
            offsets,
            destinations,
            weights,
            in_degrees,
            node_props,
            sorted,
        }
    }

    /// Builds a `CsrGraph` directly from an edge list in O(V + E log d) without
    /// allocating intermediate `Vec<Vec<NodeId>>` per node.
    pub fn from_edges(
        num_nodes: usize,
        directed: bool,
        edges: &[(NodeId, NodeId)],
        edge_weights: Option<&[f64]>,
    ) -> Result<Self> {
        if num_nodes >= u32::MAX as usize {
            return Err(GraphError::NodeCapacityExceeded(num_nodes));
        }
        if let Some(ws) = edge_weights {
            if ws.len() != edges.len() {
                return Err(GraphError::InvalidCsr(
                    "edge_weights length must match edges length".to_string(),
                ));
            }
        }
        for &(u, v) in edges {
            if u.as_usize() >= num_nodes {
                return Err(GraphError::NodeOutOfBounds(u, num_nodes));
            }
            if v.as_usize() >= num_nodes {
                return Err(GraphError::NodeOutOfBounds(v, num_nodes));
            }
        }

        let mut degrees = vec![0usize; num_nodes];
        for &(u, v) in edges {
            degrees[u.as_usize()] += 1;
            if !directed && u != v {
                degrees[v.as_usize()] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(num_nodes + 1);
        offsets.push(0);
        let mut acc = 0usize;
        for &d in &degrees {
            acc += d;
            offsets.push(acc);
        }

        let mut destinations = vec![NodeId::TOMBSTONE; acc];
        let mut weights = edge_weights.map(|_| vec![1.0f64; acc]);
        let mut cursor = offsets[..num_nodes].to_vec();

        for (i, &(u, v)) in edges.iter().enumerate() {
            let w = edge_weights.map_or(1.0, |ws| ws[i]);
            let pos = cursor[u.as_usize()];
            cursor[u.as_usize()] += 1;
            destinations[pos] = v;
            if let Some(ref mut ws) = weights {
                ws[pos] = w;
            }
            if !directed && u != v {
                let pos_r = cursor[v.as_usize()];
                cursor[v.as_usize()] += 1;
                destinations[pos_r] = u;
                if let Some(ref mut ws) = weights {
                    ws[pos_r] = w;
                }
            }
        }

        for u in 0..num_nodes {
            let start = offsets[u];
            let end = offsets[u + 1];
            if end - start > 1 {
                if let Some(ref mut ws) = weights {
                    let mut pairs: Vec<(NodeId, f64)> = destinations[start..end]
                        .iter()
                        .copied()
                        .zip(ws[start..end].iter().copied())
                        .collect();
                    pairs.sort_unstable_by_key(|p| p.0);
                    for (idx, (nid, w)) in pairs.into_iter().enumerate() {
                        destinations[start + idx] = nid;
                        ws[start + idx] = w;
                    }
                } else {
                    destinations[start..end].sort_unstable();
                }
            }
        }

        let in_degrees = if directed {
            let mut in_deg = vec![0u32; num_nodes];
            for &dst in &destinations {
                in_deg[dst.as_usize()] += 1;
            }
            Some(in_deg)
        } else {
            None
        };

        Ok(Self {
            directed,
            num_nodes,
            num_edges: edges.len(),
            offsets,
            destinations,
            weights,
            in_degrees,
            node_props: TypedPropertyStore::new(num_nodes),
            sorted: true,
        })
    }

    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    #[inline]
    pub fn destinations(&self) -> &[NodeId] {
        &self.destinations
    }

    #[inline]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    #[inline]
    pub fn neighbors_slice(&self, node: NodeId) -> &[NodeId] {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return &[];
        }
        &self.destinations[self.offsets[u]..self.offsets[u + 1]]
    }

    #[inline]
    pub fn neighbor_weights_slice(&self, node: NodeId) -> Option<&[f64]> {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return None;
        }
        self.weights
            .as_ref()
            .map(|w| &w[self.offsets[u]..self.offsets[u + 1]])
    }

    /// Builds the reversed CSR graph (useful for reverse reachability on directed graphs).
    pub fn reverse_csr(&self) -> Self {
        let mut counts = vec![0usize; self.num_nodes];
        for &dst in &self.destinations {
            counts[dst.as_usize()] += 1;
        }
        let mut rev_offsets = Vec::with_capacity(self.num_nodes + 1);
        rev_offsets.push(0);
        let mut acc = 0usize;
        for &c in &counts {
            acc += c;
            rev_offsets.push(acc);
        }
        let mut rev_dests = vec![NodeId::TOMBSTONE; acc];
        let mut rev_weights = self.weights.as_ref().map(|_| vec![1.0; acc]);
        let mut cursor = rev_offsets[..self.num_nodes].to_vec();

        for u in 0..self.num_nodes {
            let start = self.offsets[u];
            let end = self.offsets[u + 1];
            for idx in start..end {
                let v = self.destinations[idx];
                let pos = cursor[v.as_usize()];
                cursor[v.as_usize()] += 1;
                rev_dests[pos] = NodeId(u as u32);
                if let (Some(ref src_w), Some(ref mut dst_w)) = (&self.weights, &mut rev_weights) {
                    dst_w[pos] = src_w[idx];
                }
            }
        }

        let in_degrees = if self.directed {
            let mut in_deg = vec![0u32; self.num_nodes];
            for u in 0..self.num_nodes {
                in_deg[u] = (self.offsets[u + 1] - self.offsets[u]) as u32;
            }
            Some(in_deg)
        } else {
            None
        };

        Self {
            directed: self.directed,
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
            offsets: rev_offsets,
            destinations: rev_dests,
            weights: rev_weights,
            in_degrees,
            node_props: self.node_props.clone(),
            sorted: true,
        }
    }

    #[inline]
    pub fn is_sorted(&self) -> bool {
        self.sorted
    }
}

impl GraphView for CsrGraph {
    #[inline]
    fn node_capacity(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    fn node_count(&self) -> usize {
        self.num_nodes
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
        node.as_usize() < self.num_nodes
    }

    #[inline]
    fn out_degree(&self, node: NodeId) -> usize {
        let u = node.as_usize();
        if u >= self.num_nodes {
            0
        } else {
            self.offsets[u + 1] - self.offsets[u]
        }
    }

    #[inline]
    fn in_degree(&self, node: NodeId) -> usize {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return 0;
        }
        match &self.in_degrees {
            Some(in_deg) => in_deg[u] as usize,
            None => self.out_degree(node),
        }
    }

    #[inline]
    fn out_neighbors_slice(&self, node: NodeId) -> Option<&[NodeId]> {
        if self.has_node(node) {
            Some(self.neighbors_slice(node))
        } else {
            None
        }
    }

    fn visit_out_neighbors<F>(&self, node: NodeId, mut f: F)
    where
        Self: Sized,
        F: FnMut(NodeId, f64),
    {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return;
        }
        let start = self.offsets[u];
        let end = self.offsets[u + 1];
        if let Some(ref weights) = self.weights {
            for (&nbr, &w) in self.destinations[start..end]
                .iter()
                .zip(weights[start..end].iter())
            {
                f(nbr, w);
            }
        } else {
            for &nbr in &self.destinations[start..end] {
                f(nbr, 1.0);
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
        for u in 0..self.num_nodes {
            f(NodeId(u as u32));
        }
    }

    fn has_edge(&self, u: NodeId, v: NodeId) -> bool {
        if !self.has_node(u) || !self.has_node(v) {
            return false;
        }
        let nbrs = self.neighbors_slice(u);
        if self.sorted {
            nbrs.binary_search(&v).is_ok()
        } else {
            nbrs.contains(&v)
        }
    }

    fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64> {
        if !self.has_node(u) || !self.has_node(v) {
            return None;
        }
        let start = self.offsets[u.as_usize()];
        let end = self.offsets[u.as_usize() + 1];
        let nbrs = &self.destinations[start..end];
        let pos = if self.sorted {
            nbrs.binary_search(&v).ok()?
        } else {
            nbrs.iter().position(|&x| x == v)?
        };
        Some(self.weights.as_ref().map_or(1.0, |w| w[start + pos]))
    }

    fn node_properties(&self) -> Option<&TypedPropertyStore> {
        if self.node_props.is_empty() {
            None
        } else {
            Some(&self.node_props)
        }
    }

    fn memory_report(&self) -> MemoryReport {
        let node_storage_bytes = self.offsets.capacity() * size_of::<usize>()
            + self
                .in_degrees
                .as_ref()
                .map_or(0, |v| v.capacity() * size_of::<u32>());
        let edge_topology_bytes = self.destinations.capacity() * size_of::<NodeId>();
        let edge_properties_bytes = self
            .weights
            .as_ref()
            .map_or(0, |w| w.capacity() * size_of::<f64>());
        let node_attributes_bytes = self.node_props.memory_bytes();
        let total_allocated_bytes = node_storage_bytes
            + edge_topology_bytes
            + edge_properties_bytes
            + node_attributes_bytes;

        MemoryReport {
            representation: "CsrGraph".to_string(),
            num_nodes: self.num_nodes,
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
