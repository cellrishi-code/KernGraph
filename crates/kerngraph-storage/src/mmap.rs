use std::fs::File;
use std::mem::{align_of, size_of};
use std::path::Path;

use kerngraph_core::{GraphView, MemoryReport, NodeId};
use memmap2::Mmap;

use crate::checksum::crc32;
use crate::error::{Result, StorageError};
use crate::format::{
    parse_header, parse_trailing_labels_range, FLAG_DIRECTED, FLAG_WEIGHTED, KG_HEADER_SIZE,
};

/// Read-only memory-mapped CSR graph backed directly by a `.kg` file.
///
/// Owns the underlying `memmap2::Mmap` mapping safely. Provides zero-copy neighbor
/// slice access on little-endian architectures when mapped offsets are aligned.
///
/// Limitations:
/// - Read-only and immutable.
/// - Designed for large, mostly static graph topologies; algorithms still allocate
///   per-vertex working state in RAM (does not automatically make algorithms out-of-core).
#[derive(Debug)]
pub struct MmapCsrGraph {
    mmap: Mmap,
    directed: bool,
    num_nodes: usize,
    num_edges: usize,
    offsets_start: usize,
    dests_start: usize,
    total_adj: usize,
    weights_start: Option<usize>,
    in_degrees: Option<Vec<u32>>,
    zero_copy_aligned: bool,
    labels_range: Option<(usize, usize)>,
}

impl MmapCsrGraph {
    /// Opens a `.kg` snapshot file as a read-only memory-mapped CSR graph.
    ///
    /// Validates the file header, optional full-payload CRC32 checksum, CSR offset
    /// monotonicity, destination bounds, and buffer alignment before returning.
    pub fn open(path: &Path, verify_checksum: bool) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: The file is opened read-only and we validate header/bounds/checksums below.
        // External truncation/modification of the underlying file while mapped is outside
        // Rust's control and documented as a standard mmap precondition.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap, verify_checksum)
    }

    fn from_mmap(mmap: Mmap, verify_checksum: bool) -> Result<Self> {
        let bytes: &[u8] = &mmap;
        let hdr = parse_header(bytes)?;
        if verify_checksum {
            let actual = crc32(&bytes[KG_HEADER_SIZE..]);
            if actual != hdr.payload_crc32 {
                return Err(StorageError::ChecksumMismatch {
                    expected: hdr.payload_crc32,
                    actual,
                });
            }
        }

        let meta_end = KG_HEADER_SIZE + hdr.metadata_len;
        if meta_end > bytes.len() {
            return Err(StorageError::Truncated("metadata"));
        }
        let offsets_start = (meta_end + 7) & !7;
        let offsets_bytes_len = (hdr.num_nodes + 1)
            .checked_mul(size_of::<u64>())
            .ok_or_else(|| StorageError::Corrupted("offsets size overflow".into()))?;
        let dests_start = offsets_start
            .checked_add(offsets_bytes_len)
            .ok_or_else(|| StorageError::Corrupted("offsets end overflow".into()))?;
        if dests_start > bytes.len() {
            return Err(StorageError::Truncated("CSR offsets"));
        }

        // Validate offsets monotonicity
        let mut prev_off = 0usize;
        for i in 0..=hdr.num_nodes {
            let pos = offsets_start + i * 8;
            let off = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
            if i == 0 && off != 0 {
                return Err(StorageError::Corrupted(format!(
                    "first CSR offset must be 0, got {off}"
                )));
            }
            if off < prev_off {
                return Err(StorageError::Corrupted(
                    "CSR offsets are not monotonic".to_string(),
                ));
            }
            prev_off = off;
        }

        let total_adj = prev_off;
        let dests_bytes_len = total_adj
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| StorageError::Corrupted("destinations size overflow".into()))?;
        let dests_end = dests_start
            .checked_add(dests_bytes_len)
            .ok_or_else(|| StorageError::Corrupted("destinations end overflow".into()))?;
        if dests_end > bytes.len() {
            return Err(StorageError::Truncated("CSR destinations"));
        }

        // Validate destination NodeIds
        let directed = (hdr.flags & FLAG_DIRECTED) != 0;
        let mut in_degrees = if directed {
            Some(vec![0u32; hdr.num_nodes])
        } else {
            None
        };
        for i in 0..total_adj {
            let pos = dests_start + i * 4;
            let dst = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            if dst as usize >= hdr.num_nodes {
                return Err(StorageError::Corrupted(format!(
                    "destination node {dst} out of bounds ({})",
                    hdr.num_nodes
                )));
            }
            if let Some(ref mut in_deg) = in_degrees {
                in_deg[dst as usize] += 1;
            }
        }

        let weights_start = if (hdr.flags & FLAG_WEIGHTED) != 0 {
            let ws_start = (dests_end + 7) & !7;
            let ws_len = total_adj
                .checked_mul(size_of::<f64>())
                .ok_or_else(|| StorageError::Corrupted("weights size overflow".into()))?;
            if ws_start + ws_len > bytes.len() {
                return Err(StorageError::Truncated("CSR weights"));
            }
            Some(ws_start)
        } else {
            None
        };

        let after_weights = match weights_start {
            Some(ws) => ws + total_adj * size_of::<f64>(),
            None => (dests_end + 7) & !7,
        };
        let labels_range = parse_trailing_labels_range(bytes, &hdr, after_weights)?;

        let base_ptr = bytes.as_ptr() as usize;
        let zero_copy_aligned = cfg!(target_endian = "little")
            && (base_ptr + offsets_start) % align_of::<u64>() == 0
            && (base_ptr + dests_start) % align_of::<NodeId>() == 0
            && weights_start.map_or(true, |ws| (base_ptr + ws) % align_of::<f64>() == 0);

        Ok(Self {
            mmap,
            directed,
            num_nodes: hdr.num_nodes,
            num_edges: hdr.num_edges,
            offsets_start,
            dests_start,
            total_adj,
            weights_start,
            in_degrees,
            zero_copy_aligned,
            labels_range,
        })
    }

    /// Returns the raw optional label table bytes if stored in the `.kg` file.
    pub fn labels_blob(&self) -> Option<&[u8]> {
        let (start, len) = self.labels_range?;
        Some(&self.mmap[start..start + len])
    }

    pub fn is_zero_copy_aligned(&self) -> bool {
        self.zero_copy_aligned
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    fn offset_at(&self, idx: usize) -> usize {
        let bytes: &[u8] = &self.mmap;
        let pos = self.offsets_start + idx * 8;
        u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize
    }

    #[inline]
    fn dest_slice_zero_copy(&self) -> Option<&[NodeId]> {
        if !self.zero_copy_aligned {
            return None;
        }
        let ptr = unsafe { self.mmap.as_ptr().add(self.dests_start) as *const NodeId };
        // SAFETY: On little-endian platforms with verified alignment (`zero_copy_aligned`),
        // `NodeId` is `#[repr(transparent)]` over `u32`, and `dests_start + total_adj * 4 <= mmap.len()`.
        Some(unsafe { std::slice::from_raw_parts(ptr, self.total_adj) })
    }

    #[inline]
    fn weights_slice_zero_copy(&self) -> Option<&[f64]> {
        if !self.zero_copy_aligned {
            return None;
        }
        let ws_start = self.weights_start?;
        let ptr = unsafe { self.mmap.as_ptr().add(ws_start) as *const f64 };
        // SAFETY: Alignment, endianness, and bounds verified in `from_mmap`.
        Some(unsafe { std::slice::from_raw_parts(ptr, self.total_adj) })
    }
}

impl GraphView for MmapCsrGraph {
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
            self.offset_at(u + 1) - self.offset_at(u)
        }
    }

    #[inline]
    fn in_degree(&self, node: NodeId) -> usize {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return 0;
        }
        match &self.in_degrees {
            Some(v) => v[u] as usize,
            None => self.out_degree(node),
        }
    }

    #[inline]
    fn out_neighbors_slice(&self, node: NodeId) -> Option<&[NodeId]> {
        let u = node.as_usize();
        if u >= self.num_nodes {
            return None;
        }
        let dests = self.dest_slice_zero_copy()?;
        let start = self.offset_at(u);
        let end = self.offset_at(u + 1);
        Some(&dests[start..end])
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
        let start = self.offset_at(u);
        let end = self.offset_at(u + 1);
        if let Some(dests) = self.dest_slice_zero_copy() {
            if let Some(ws) = self.weights_slice_zero_copy() {
                for (&dst, &w) in dests[start..end].iter().zip(ws[start..end].iter()) {
                    f(dst, w);
                }
            } else {
                for &dst in &dests[start..end] {
                    f(dst, 1.0);
                }
            }
            return;
        }
        let bytes: &[u8] = &self.mmap;
        for idx in start..end {
            let dpos = self.dests_start + idx * 4;
            let dst = NodeId(u32::from_le_bytes(bytes[dpos..dpos + 4].try_into().unwrap()));
            let w = if let Some(ws_start) = self.weights_start {
                let wpos = ws_start + idx * 8;
                f64::from_le_bytes(bytes[wpos..wpos + 8].try_into().unwrap())
            } else {
                1.0
            };
            f(dst, w);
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
        if let Some(slice) = self.out_neighbors_slice(u) {
            return slice.contains(&v);
        }
        let mut found = false;
        self.visit_out_neighbors(u, |nbr, _| {
            if nbr == v {
                found = true;
            }
        });
        found
    }

    fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64> {
        if !self.has_node(u) || !self.has_node(v) {
            return None;
        }
        let mut found = None;
        self.visit_out_neighbors(u, |nbr, w| {
            if nbr == v && found.is_none() {
                found = Some(w);
            }
        });
        found
    }

    fn memory_report(&self) -> MemoryReport {
        let in_deg_bytes = self
            .in_degrees
            .as_ref()
            .map_or(0, |v| v.capacity() * size_of::<u32>());
        MemoryReport {
            representation: "MmapCsrGraph".to_string(),
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
            node_storage_bytes: in_deg_bytes,
            edge_topology_bytes: 0,
            edge_properties_bytes: 0,
            node_attributes_bytes: 0,
            workspace_bytes: 0,
            total_allocated_bytes: in_deg_bytes,
        }
    }
}
