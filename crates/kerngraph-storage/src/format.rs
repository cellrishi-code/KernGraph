use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use kerngraph_core::{
    CompactBitset, CsrGraph, GraphView, MutableGraph, MutableMultiGraph, NodeId, PropertyColumn,
    PropertyType, PropertyValue, TypedPropertyStore,
};

use crate::checksum::crc32;
use crate::error::{Result, StorageError};

pub const KG_MAGIC: &[u8; 8] = b"KERNGRPH";
pub const KG_VERSION: u32 = 1;
pub const KG_HEADER_SIZE: usize = 48;

pub const FLAG_DIRECTED: u32 = 1 << 0;
pub const FLAG_WEIGHTED: u32 = 1 << 1;
pub const FLAG_CSR: u32 = 1 << 2;
pub const FLAG_HAS_LABELS: u32 = 1 << 3;
pub const FLAG_HAS_NODE_PROPS: u32 = 1 << 4;
pub const FLAG_HAS_ALIVE_MASK: u32 = 1 << 5;
pub const FLAG_MULTIGRAPH: u32 = 1 << 6;

/// Policy governing how Python node labels and attributes are serialized.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SerializationPolicy {
    /// Only allow portable primitive/JSON-compatible labels and typed properties.
    Strict,
    /// Omit non-portable Python labels and attributes, persisting topology and typed properties.
    OmitLabels,
}

/// Decoded header of a `.kg` graph snapshot file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotHeader {
    pub version: u32,
    pub flags: u32,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub metadata_len: usize,
    pub payload_crc32: u32,
}

/// Snapshot container returned when loading a `.kg` file into memory.
#[derive(Clone, Debug)]
pub enum LoadedGraph {
    Csr {
        graph: CsrGraph,
        metadata: String,
        labels_blob: Option<Vec<u8>>,
    },
    Mutable {
        graph: MutableGraph,
        metadata: String,
        labels_blob: Option<Vec<u8>>,
    },
    Multi {
        graph: MutableMultiGraph,
        metadata: String,
        labels_blob: Option<Vec<u8>>,
    },
}

fn align_up_8(x: usize) -> usize {
    (x + 7) & !7
}

fn push_padded_zeros(buf: &mut Vec<u8>) {
    let rem = buf.len() & 7;
    if rem != 0 {
        buf.resize(buf.len() + (8 - rem), 0);
    }
}

fn encode_properties(props: &TypedPropertyStore, buf: &mut Vec<u8>) {
    let map = props.columns_map();
    buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    for key in keys {
        let col = &map[key];
        let key_bytes = key.as_bytes();
        buf.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(key_bytes);
        let tag: u8 = match col.property_type() {
            PropertyType::Int => 0,
            PropertyType::Float => 1,
            PropertyType::Bool => 2,
            PropertyType::Str => 3,
        };
        buf.push(tag);
        buf.extend_from_slice(&(col.len() as u64).to_le_bytes());
        match col {
            PropertyColumn::Int(vs) => {
                for opt in vs {
                    match opt {
                        Some(v) => {
                            buf.push(1);
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                        None => buf.push(0),
                    }
                }
            }
            PropertyColumn::Float(vs) => {
                for opt in vs {
                    match opt {
                        Some(v) => {
                            buf.push(1);
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                        None => buf.push(0),
                    }
                }
            }
            PropertyColumn::Bool(vs) => {
                for opt in vs {
                    match opt {
                        Some(v) => {
                            buf.push(1);
                            buf.push(if *v { 1 } else { 0 });
                        }
                        None => buf.push(0),
                    }
                }
            }
            PropertyColumn::Str(vs) => {
                for opt in vs {
                    match opt {
                        Some(s) => {
                            buf.push(1);
                            let sb = s.as_bytes();
                            buf.extend_from_slice(&(sb.len() as u32).to_le_bytes());
                            buf.extend_from_slice(sb);
                        }
                        None => buf.push(0),
                    }
                }
            }
        }
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_exact(&mut self, len: usize, label: &'static str) -> Result<&'a [u8]> {
        if self.pos + len > self.data.len() {
            return Err(StorageError::Truncated(label));
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_u8(&mut self, label: &'static str) -> Result<u8> {
        Ok(self.read_exact(1, label)?[0])
    }

    fn read_u32(&mut self, label: &'static str) -> Result<u32> {
        let b = self.read_exact(4, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self, label: &'static str) -> Result<u64> {
        let b = self.read_exact(8, label)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self, label: &'static str) -> Result<i64> {
        let b = self.read_exact(8, label)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64(&mut self, label: &'static str) -> Result<f64> {
        let b = self.read_exact(8, label)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn align_8(&mut self, label: &'static str) -> Result<()> {
        let aligned = align_up_8(self.pos);
        if aligned > self.data.len() {
            return Err(StorageError::Truncated(label));
        }
        self.pos = aligned;
        Ok(())
    }
}

fn decode_properties(reader: &mut ByteReader<'_>, num_nodes: usize) -> Result<TypedPropertyStore> {
    let mut store = TypedPropertyStore::new(num_nodes);
    let num_cols = reader.read_u32("property column count")? as usize;
    for _ in 0..num_cols {
        let key_len = reader.read_u32("property key len")? as usize;
        let key_bytes = reader.read_exact(key_len, "property key")?;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|e| StorageError::Corrupted(format!("invalid UTF-8 property key: {e}")))?
            .to_string();
        let tag = reader.read_u8("property type tag")?;
        let len = reader.read_u64("property column len")? as usize;
        let col = match tag {
            0 => {
                let mut vs = Vec::with_capacity(len);
                for _ in 0..len {
                    if reader.read_u8("int presence")? == 1 {
                        vs.push(Some(reader.read_i64("int value")?));
                    } else {
                        vs.push(None);
                    }
                }
                PropertyColumn::Int(vs)
            }
            1 => {
                let mut vs = Vec::with_capacity(len);
                for _ in 0..len {
                    if reader.read_u8("float presence")? == 1 {
                        vs.push(Some(reader.read_f64("float value")?));
                    } else {
                        vs.push(None);
                    }
                }
                PropertyColumn::Float(vs)
            }
            2 => {
                let mut vs = Vec::with_capacity(len);
                for _ in 0..len {
                    if reader.read_u8("bool presence")? == 1 {
                        vs.push(Some(reader.read_u8("bool value")? != 0));
                    } else {
                        vs.push(None);
                    }
                }
                PropertyColumn::Bool(vs)
            }
            3 => {
                let mut vs = Vec::with_capacity(len);
                for _ in 0..len {
                    if reader.read_u8("str presence")? == 1 {
                        let slen = reader.read_u32("str len")? as usize;
                        let sb = reader.read_exact(slen, "str value")?;
                        let s = std::str::from_utf8(sb)
                            .map_err(|e| {
                                StorageError::Corrupted(format!("invalid UTF-8 property: {e}"))
                            })?
                            .to_string();
                        vs.push(Some(s));
                    } else {
                        vs.push(None);
                    }
                }
                PropertyColumn::Str(vs)
            }
            other => {
                return Err(StorageError::Corrupted(format!(
                    "unknown property type tag {other}"
                )))
            }
        };
        store.insert_column(key, col);
    }
    Ok(store)
}

/// Encodes a `CsrGraph` into the versioned `.kg` binary format.
pub fn encode_csr_snapshot(
    graph: &CsrGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Vec<u8> {
    encode_snapshot_inner(graph, true, None, None, metadata, labels_blob)
}

/// Encodes a `MutableGraph` into the versioned `.kg` binary format.
pub fn encode_mutable_snapshot(
    graph: &MutableGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Vec<u8> {
    let csr = graph.to_csr();
    encode_snapshot_inner(
        &csr,
        false,
        Some(graph.alive_bitset()),
        None,
        metadata,
        labels_blob,
    )
}

/// Encodes a `MutableMultiGraph` into the versioned `.kg` binary format.
pub fn encode_multigraph_snapshot(
    graph: &MutableMultiGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let (csr, keys) = graph.to_csr_with_keys()?;
    Ok(encode_snapshot_inner(
        &csr,
        false,
        Some(graph.alive_bitset()),
        Some(&keys),
        metadata,
        labels_blob,
    ))
}

fn encode_snapshot_inner(
    csr: &CsrGraph,
    is_csr_origin: bool,
    alive_mask: Option<&CompactBitset>,
    edge_keys: Option<&[u32]>,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Vec<u8> {
    let mut flags = 0u32;
    if csr.is_directed() {
        flags |= FLAG_DIRECTED;
    }
    if csr.weights().is_some() {
        flags |= FLAG_WEIGHTED;
    }
    if is_csr_origin {
        flags |= FLAG_CSR;
    }
    if labels_blob.is_some() {
        flags |= FLAG_HAS_LABELS;
    }
    let has_props = csr.node_properties().is_some_and(|p| !p.is_empty());
    if has_props {
        flags |= FLAG_HAS_NODE_PROPS;
    }
    if alive_mask.is_some() {
        flags |= FLAG_HAS_ALIVE_MASK;
    }
    if edge_keys.is_some() {
        flags |= FLAG_MULTIGRAPH;
    }

    let meta_bytes = metadata.as_bytes();
    let mut body = Vec::new();
    body.extend_from_slice(meta_bytes);
    push_padded_zeros(&mut body);

    // CSR offsets (8-byte aligned, u64 little-endian)
    for &off in csr.offsets() {
        body.extend_from_slice(&(off as u64).to_le_bytes());
    }
    // CSR destinations (u32 little-endian)
    for &dst in csr.destinations() {
        body.extend_from_slice(&dst.as_u32().to_le_bytes());
    }
    push_padded_zeros(&mut body);

    // Optional edge weights (8-byte aligned, f64 little-endian)
    if let Some(ws) = csr.weights() {
        for &w in ws {
            body.extend_from_slice(&w.to_le_bytes());
        }
    }

    // Optional edge keys for MutableMultiGraph
    if let Some(keys) = edge_keys {
        for &k in keys {
            body.extend_from_slice(&k.to_le_bytes());
        }
        push_padded_zeros(&mut body);
    }

    // Optional alive bitset for MutableGraph
    if let Some(alive) = alive_mask {
        body.extend_from_slice(&(alive.len() as u64).to_le_bytes());
        body.extend_from_slice(&(alive.words().len() as u64).to_le_bytes());
        for &word in alive.words() {
            body.extend_from_slice(&word.to_le_bytes());
        }
    }

    // Optional typed node properties
    if let Some(props) = csr.node_properties() {
        if !props.is_empty() {
            encode_properties(props, &mut body);
        }
    }

    // Optional labels blob
    if let Some(lbls) = labels_blob {
        body.extend_from_slice(&(lbls.len() as u64).to_le_bytes());
        body.extend_from_slice(lbls);
    }

    let payload_crc = crc32(&body);
    let mut out = Vec::with_capacity(KG_HEADER_SIZE + body.len());
    out.extend_from_slice(KG_MAGIC);
    out.extend_from_slice(&KG_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(csr.node_capacity() as u64).to_le_bytes());
    out.extend_from_slice(&(csr.edge_count() as u64).to_le_bytes());
    out.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_crc.to_le_bytes());

    let header_crc = crc32(&out);
    out.extend_from_slice(&header_crc.to_le_bytes());
    debug_assert_eq!(out.len(), KG_HEADER_SIZE);
    out.extend_from_slice(&body);
    out
}

/// Validates and parses the 48-byte `.kg` header.
pub fn parse_header(bytes: &[u8]) -> Result<SnapshotHeader> {
    if bytes.len() < KG_HEADER_SIZE {
        return Err(StorageError::Truncated("header"));
    }
    if &bytes[0..8] != KG_MAGIC {
        return Err(StorageError::InvalidMagic);
    }
    let expected_hdr_crc = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
    let actual_hdr_crc = crc32(&bytes[0..44]);
    if expected_hdr_crc != actual_hdr_crc {
        return Err(StorageError::ChecksumMismatch {
            expected: expected_hdr_crc,
            actual: actual_hdr_crc,
        });
    }

    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != KG_VERSION {
        return Err(StorageError::UnsupportedVersion(version));
    }
    let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let num_nodes = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let num_edges = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    let metadata_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
    let payload_crc32 = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);

    Ok(SnapshotHeader {
        version,
        flags,
        num_nodes,
        num_edges,
        metadata_len,
        payload_crc32,
    })
}

/// Locates the `(offset, len)` byte range of the optional trailing `labels_blob`
/// inside a full `.kg` snapshot buffer, starting immediately after edge weights.
pub(crate) fn parse_trailing_labels_range(
    bytes: &[u8],
    hdr: &SnapshotHeader,
    after_weights_abs: usize,
) -> Result<Option<(usize, usize)>> {
    if (hdr.flags & FLAG_HAS_LABELS) == 0 {
        return Ok(None);
    }
    if after_weights_abs < KG_HEADER_SIZE || after_weights_abs > bytes.len() {
        return Err(StorageError::Truncated("trailing sections"));
    }
    let body = &bytes[KG_HEADER_SIZE..];
    let mut reader = ByteReader::new(body);
    reader.pos = after_weights_abs - KG_HEADER_SIZE;

    if (hdr.flags & FLAG_HAS_ALIVE_MASK) != 0 {
        let _len_bits = reader.read_u64("alive bits len")?;
        let num_words = reader.read_u64("alive words len")? as usize;
        let words_bytes = num_words
            .checked_mul(8)
            .ok_or_else(|| StorageError::Corrupted("alive mask size overflow".into()))?;
        reader.read_exact(words_bytes, "alive word")?;
    }

    if (hdr.flags & FLAG_HAS_NODE_PROPS) != 0 {
        let _ = decode_properties(&mut reader, hdr.num_nodes)?;
    }

    let len = reader.read_u64("labels len")? as usize;
    let start = KG_HEADER_SIZE + reader.pos;
    reader.read_exact(len, "labels blob")?;
    Ok(Some((start, len)))
}

/// Decodes and validates a `.kg` snapshot from raw bytes.
pub fn decode_snapshot(bytes: &[u8]) -> Result<LoadedGraph> {
    let hdr = parse_header(bytes)?;
    let body = &bytes[KG_HEADER_SIZE..];
    let actual_crc = crc32(body);
    if actual_crc != hdr.payload_crc32 {
        return Err(StorageError::ChecksumMismatch {
            expected: hdr.payload_crc32,
            actual: actual_crc,
        });
    }

    let mut reader = ByteReader::new(body);
    let meta_bytes = reader.read_exact(hdr.metadata_len, "metadata")?;
    let metadata = std::str::from_utf8(meta_bytes)
        .map_err(|e| StorageError::Corrupted(format!("invalid UTF-8 metadata: {e}")))?
        .to_string();
    reader.align_8("metadata padding")?;

    let mut offsets = Vec::with_capacity(hdr.num_nodes + 1);
    for _ in 0..=hdr.num_nodes {
        offsets.push(reader.read_u64("csr offset")? as usize);
    }
    let total_adj = *offsets.last().unwrap_or(&0);
    let mut destinations = Vec::with_capacity(total_adj);
    for _ in 0..total_adj {
        destinations.push(NodeId(reader.read_u32("csr destination")?));
    }
    reader.align_8("destination padding")?;

    let weights = if (hdr.flags & FLAG_WEIGHTED) != 0 {
        let mut ws = Vec::with_capacity(total_adj);
        for _ in 0..total_adj {
            ws.push(reader.read_f64("csr weight")?);
        }
        Some(ws)
    } else {
        None
    };

    let edge_keys = if (hdr.flags & FLAG_MULTIGRAPH) != 0 {
        let mut ks = Vec::with_capacity(total_adj);
        for _ in 0..total_adj {
            ks.push(reader.read_u32("multi edge key")?);
        }
        reader.align_8("edge key padding")?;
        Some(ks)
    } else {
        None
    };

    let alive_mask = if (hdr.flags & FLAG_HAS_ALIVE_MASK) != 0 {
        let len_bits = reader.read_u64("alive bits len")? as usize;
        let num_words = reader.read_u64("alive words len")? as usize;
        let mut words = Vec::with_capacity(num_words);
        for _ in 0..num_words {
            words.push(reader.read_u64("alive word")?);
        }
        Some(CompactBitset::from_raw(words, len_bits))
    } else {
        None
    };

    let node_props = if (hdr.flags & FLAG_HAS_NODE_PROPS) != 0 {
        decode_properties(&mut reader, hdr.num_nodes)?
    } else {
        TypedPropertyStore::new(hdr.num_nodes)
    };

    let labels_blob = if (hdr.flags & FLAG_HAS_LABELS) != 0 {
        let len = reader.read_u64("labels len")? as usize;
        Some(reader.read_exact(len, "labels blob")?.to_vec())
    } else {
        None
    };

    let directed = (hdr.flags & FLAG_DIRECTED) != 0;
    let csr = CsrGraph::from_parts(
        directed,
        hdr.num_nodes,
        hdr.num_edges,
        offsets,
        destinations,
        weights,
        node_props,
    )?;

    if let Some(keys) = edge_keys {
        let mut mmg = MutableMultiGraph::new(hdr.num_nodes, directed)?;
        if let Some(ref mask) = alive_mask {
            for u_idx in 0..hdr.num_nodes {
                if !mask.get(u_idx) {
                    mmg.remove_node(NodeId(u_idx as u32))?;
                }
            }
        }
        let ws_opt = csr.weights();
        for u_idx in 0..hdr.num_nodes {
            let u = NodeId(u_idx as u32);
            let start = csr.offsets()[u_idx];
            let end = csr.offsets()[u_idx + 1];
            for pos in start..end {
                let v = csr.destinations()[pos];
                if directed || u.0 <= v.0 {
                    let k = keys[pos];
                    let w = ws_opt.map(|ws| ws[pos]);
                    mmg.add_edge_with_key(u, v, Some(k), w)?;
                }
            }
        }
        if let Some(props) = csr.node_properties() {
            for key in props.keys() {
                for u_idx in 0..hdr.num_nodes {
                    if let Some(val) = props.get(key, u_idx) {
                        let _ = mmg.set_node_property(NodeId(u_idx as u32), key, val);
                    }
                }
            }
        }
        return Ok(LoadedGraph::Multi {
            graph: mmg,
            metadata,
            labels_blob,
        });
    }

    if (hdr.flags & FLAG_CSR) != 0 {
        Ok(LoadedGraph::Csr {
            graph: csr,
            metadata,
            labels_blob,
        })
    } else {
        let mut mg = MutableGraph::new(hdr.num_nodes, directed)?;
        // Deactivate nodes not in alive_mask if present
        if let Some(ref mask) = alive_mask {
            for u_idx in 0..hdr.num_nodes {
                if !mask.get(u_idx) {
                    mg.remove_node(NodeId(u_idx as u32))?;
                }
            }
        }
        if let Some(ws) = csr.weights() {
            let mut batch = Vec::with_capacity(csr.edge_count());
            for u_idx in 0..hdr.num_nodes {
                let u = NodeId(u_idx as u32);
                let start = csr.offsets()[u_idx];
                let end = csr.offsets()[u_idx + 1];
                for pos in start..end {
                    let v = csr.destinations()[pos];
                    if directed || u.0 <= v.0 {
                        batch.push((u, v, ws[pos]));
                    }
                }
            }
            mg.add_weighted_edges_from(batch)?;
        } else {
            let mut batch = Vec::with_capacity(csr.edge_count());
            for u_idx in 0..hdr.num_nodes {
                let u = NodeId(u_idx as u32);
                for &v in csr.neighbors_slice(u) {
                    if directed || u.0 <= v.0 {
                        batch.push((u, v));
                    }
                }
            }
            mg.add_edges_from(batch)?;
        }
        if let Some(props) = csr.node_properties() {
            for key in props.keys() {
                for u_idx in 0..hdr.num_nodes {
                    if let Some(val) = props.get(key, u_idx) {
                        let _ = mg.set_node_property(
                            NodeId(u_idx as u32),
                            key,
                            match val {
                                PropertyValue::Int(x) => PropertyValue::Int(x),
                                PropertyValue::Float(x) => PropertyValue::Float(x),
                                PropertyValue::Bool(x) => PropertyValue::Bool(x),
                                PropertyValue::Str(s) => PropertyValue::Str(s),
                            },
                        );
                    }
                }
            }
        }
        Ok(LoadedGraph::Mutable {
            graph: mg,
            metadata,
            labels_blob,
        })
    }
}

/// Atomically writes bytes to `path` via a temporary sibling file and rename.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("snapshot.kg");
    let tmp_path = parent.join(format!(".{file_name}.tmp"));
    {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(data)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Saves a `CsrGraph` snapshot atomically to disk.
pub fn save_csr(
    path: &Path,
    graph: &CsrGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Result<()> {
    let bytes = encode_csr_snapshot(graph, metadata, labels_blob);
    write_atomic(path, &bytes)
}

/// Saves a `MutableGraph` snapshot atomically to disk.
pub fn save_mutable(
    path: &Path,
    graph: &MutableGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Result<()> {
    let bytes = encode_mutable_snapshot(graph, metadata, labels_blob);
    write_atomic(path, &bytes)
}

/// Saves a `MutableMultiGraph` snapshot atomically to disk.
pub fn save_multigraph(
    path: &Path,
    graph: &MutableMultiGraph,
    metadata: &str,
    labels_blob: Option<&[u8]>,
) -> Result<()> {
    let bytes = encode_multigraph_snapshot(graph, metadata, labels_blob)?;
    write_atomic(path, &bytes)
}

/// Loads and validates a `.kg` snapshot file from disk.
pub fn load_snapshot(path: &Path) -> Result<LoadedGraph> {
    let bytes = std::fs::read(path)?;
    decode_snapshot(&bytes)
}
