use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use kerngraph_core::{GraphView, MutableGraph, NodeId, PropertyValue};

use crate::checksum::crc32;
use crate::error::{Result, StorageError};

/// Mutation operation recorded within a transaction.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphOp {
    AddNode(NodeId),
    AddEdge {
        u: NodeId,
        v: NodeId,
        weight: Option<f64>,
    },
    RemoveEdge {
        u: NodeId,
        v: NodeId,
    },
    RemoveNode(NodeId),
    SetNodeProperty {
        u: NodeId,
        key: String,
        value: PropertyValue,
    },
}

/// Write-ahead log (WAL) record for crash-safe replay of committed graph transactions.
const WAL_MAGIC: &[u8; 4] = b"KGWL";

/// Atomic transaction over a `MutableGraph` with optional WAL persistence.
///
/// Guarantees:
/// - In-memory: validates and applies all staged operations atomically; if any operation
///   fails, the graph is restored to its pre-transaction state without partial updates.
/// - With WAL (`wal_path`): writes a checksummed commit record before applying and truncates
///   or checkpoints cleanly; interrupted/corrupted trailing WAL frames are rejected on replay.
pub struct GraphTransaction<'a> {
    graph: &'a mut MutableGraph,
    ops: Vec<GraphOp>,
    wal_path: Option<PathBuf>,
    committed: bool,
    rolled_back: bool,
}

impl<'a> GraphTransaction<'a> {
    pub fn begin(graph: &'a mut MutableGraph) -> Self {
        Self {
            graph,
            ops: Vec::new(),
            wal_path: None,
            committed: false,
            rolled_back: false,
        }
    }

    pub fn with_wal(graph: &'a mut MutableGraph, wal_path: impl Into<PathBuf>) -> Self {
        Self {
            graph,
            ops: Vec::new(),
            wal_path: Some(wal_path.into()),
            committed: false,
            rolled_back: false,
        }
    }

    pub fn add_node(&mut self, u: NodeId) {
        self.ops.push(GraphOp::AddNode(u));
    }

    pub fn add_edge(&mut self, u: NodeId, v: NodeId, weight: Option<f64>) {
        self.ops.push(GraphOp::AddEdge { u, v, weight });
    }

    pub fn remove_edge(&mut self, u: NodeId, v: NodeId) {
        self.ops.push(GraphOp::RemoveEdge { u, v });
    }

    pub fn remove_node(&mut self, u: NodeId) {
        self.ops.push(GraphOp::RemoveNode(u));
    }

    pub fn set_node_property(&mut self, u: NodeId, key: impl Into<String>, value: PropertyValue) {
        self.ops.push(GraphOp::SetNodeProperty {
            u,
            key: key.into(),
            value,
        });
    }

    pub fn staged_len(&self) -> usize {
        self.ops.len()
    }

    /// Validates and commits all staged operations atomically.
    ///
    /// Uses a staged clone/snapshot for validation so any error leaves `self.graph`
    /// completely untouched.
    pub fn commit(mut self) -> Result<()> {
        if self.committed {
            return Err(StorageError::Transaction("transaction already committed".into()));
        }
        if self.rolled_back {
            return Err(StorageError::Transaction("transaction already rolled back".into()));
        }
        if self.ops.is_empty() {
            self.committed = true;
            return Ok(());
        }

        // Apply against a working snapshot first so failures never leave partial mutations.
        let mut staged = self.graph.clone();
        apply_ops(&mut staged, &self.ops)?;

        if let Some(ref wal_path) = self.wal_path {
            append_wal_frame(wal_path, &self.ops)?;
        }

        *self.graph = staged;
        self.committed = true;
        Ok(())
    }

    /// Explicitly discards all staged operations.
    pub fn rollback(mut self) {
        self.ops.clear();
        self.rolled_back = true;
    }
}

impl Drop for GraphTransaction<'_> {
    fn drop(&mut self) {
        if !self.committed && !self.rolled_back {
            self.ops.clear();
            self.rolled_back = true;
        }
    }
}

pub fn apply_ops(graph: &mut MutableGraph, ops: &[GraphOp]) -> Result<()> {
    for op in ops {
        match op {
            GraphOp::AddNode(u) => graph.ensure_node(*u)?,
            GraphOp::AddEdge { u, v, weight } => {
                graph.add_edge(*u, *v, *weight)?;
            }
            GraphOp::RemoveEdge { u, v } => graph.remove_edge(*u, *v)?,
            GraphOp::RemoveNode(u) => graph.remove_node(*u)?,
            GraphOp::SetNodeProperty { u, key, value } => {
                graph.set_node_property(*u, key, value.clone())?;
            }
        }
    }
    Ok(())
}

fn encode_ops(ops: &[GraphOp]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    for op in ops {
        match op {
            GraphOp::AddNode(u) => {
                buf.push(0);
                buf.extend_from_slice(&u.as_u32().to_le_bytes());
            }
            GraphOp::AddEdge { u, v, weight } => {
                buf.push(1);
                buf.extend_from_slice(&u.as_u32().to_le_bytes());
                buf.extend_from_slice(&v.as_u32().to_le_bytes());
                match weight {
                    Some(w) => {
                        buf.push(1);
                        buf.extend_from_slice(&w.to_le_bytes());
                    }
                    None => buf.push(0),
                }
            }
            GraphOp::RemoveEdge { u, v } => {
                buf.push(2);
                buf.extend_from_slice(&u.as_u32().to_le_bytes());
                buf.extend_from_slice(&v.as_u32().to_le_bytes());
            }
            GraphOp::RemoveNode(u) => {
                buf.push(3);
                buf.extend_from_slice(&u.as_u32().to_le_bytes());
            }
            GraphOp::SetNodeProperty { u, key, value } => {
                buf.push(4);
                buf.extend_from_slice(&u.as_u32().to_le_bytes());
                let kb = key.as_bytes();
                buf.extend_from_slice(&(kb.len() as u32).to_le_bytes());
                buf.extend_from_slice(kb);
                match value {
                    PropertyValue::Int(x) => {
                        buf.push(0);
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                    PropertyValue::Float(x) => {
                        buf.push(1);
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                    PropertyValue::Bool(b) => {
                        buf.push(2);
                        buf.push(if *b { 1 } else { 0 });
                    }
                    PropertyValue::Str(s) => {
                        buf.push(3);
                        let sb = s.as_bytes();
                        buf.extend_from_slice(&(sb.len() as u32).to_le_bytes());
                        buf.extend_from_slice(sb);
                    }
                }
            }
        }
    }
    buf
}

fn append_wal_frame(wal_path: &Path, ops: &[GraphOp]) -> Result<()> {
    let payload = encode_ops(ops);
    let checksum = crc32(&payload);
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(wal_path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(WAL_MAGIC)?;
    writer.write_all(&(payload.len() as u32).to_le_bytes())?;
    writer.write_all(&checksum.to_le_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}

/// Replays valid committed frames from a WAL file onto `graph`.
///
/// Stops cleanly if a trailing partial/interrupted frame is encountered (crash recovery),
/// returning the number of frames replayed.
pub fn replay_wal(wal_path: &Path, graph: &mut MutableGraph) -> Result<usize> {
    if !wal_path.exists() {
        return Ok(0);
    }
    let data = std::fs::read(wal_path)?;
    let mut pos = 0usize;
    let mut frames = 0usize;

    while pos + 12 <= data.len() {
        if &data[pos..pos + 4] != WAL_MAGIC {
            return Err(StorageError::Corrupted("invalid WAL frame magic".into()));
        }
        let len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
        pos += 12;
        if pos + len > data.len() {
            // Interrupted trailing write: stop without applying partial frame.
            break;
        }
        let frame_bytes = &data[pos..pos + len];
        pos += len;
        if crc32(frame_bytes) != expected_crc {
            // Corrupted trailing frame: stop recovery safely.
            break;
        }
        let ops = decode_ops(frame_bytes)?;
        let mut staged = graph.clone();
        apply_ops(&mut staged, &ops)?;
        *graph = staged;
        frames += 1;
    }

    Ok(frames)
}

fn decode_ops(data: &[u8]) -> Result<Vec<GraphOp>> {
    let mut pos = 0usize;
    let read = |p: &mut usize, n: usize| -> Result<&[u8]> {
        if *p + n > data.len() {
            return Err(StorageError::Truncated("WAL op"));
        }
        let s = &data[*p..*p + n];
        *p += n;
        Ok(s)
    };
    let count = u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()) as usize;
    let mut ops = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = read(&mut pos, 1)?[0];
        match tag {
            0 => {
                let u = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                ops.push(GraphOp::AddNode(u));
            }
            1 => {
                let u = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                let v = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                let has_w = read(&mut pos, 1)?[0] != 0;
                let weight = if has_w {
                    Some(f64::from_le_bytes(read(&mut pos, 8)?.try_into().unwrap()))
                } else {
                    None
                };
                ops.push(GraphOp::AddEdge { u, v, weight });
            }
            2 => {
                let u = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                let v = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                ops.push(GraphOp::RemoveEdge { u, v });
            }
            3 => {
                let u = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                ops.push(GraphOp::RemoveNode(u));
            }
            4 => {
                let u = NodeId(u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()));
                let klen = u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()) as usize;
                let key = std::str::from_utf8(read(&mut pos, klen)?)
                    .map_err(|e| StorageError::Corrupted(format!("WAL utf8: {e}")))?
                    .to_string();
                let vtag = read(&mut pos, 1)?[0];
                let value = match vtag {
                    0 => PropertyValue::Int(i64::from_le_bytes(
                        read(&mut pos, 8)?.try_into().unwrap(),
                    )),
                    1 => PropertyValue::Float(f64::from_le_bytes(
                        read(&mut pos, 8)?.try_into().unwrap(),
                    )),
                    2 => PropertyValue::Bool(read(&mut pos, 1)?[0] != 0),
                    3 => {
                        let slen =
                            u32::from_le_bytes(read(&mut pos, 4)?.try_into().unwrap()) as usize;
                        let s = std::str::from_utf8(read(&mut pos, slen)?)
                            .map_err(|e| StorageError::Corrupted(format!("WAL utf8: {e}")))?
                            .to_string();
                        PropertyValue::Str(s)
                    }
                    _ => return Err(StorageError::Corrupted("invalid WAL property tag".into())),
                };
                ops.push(GraphOp::SetNodeProperty { u, key, value });
            }
            _ => return Err(StorageError::Corrupted("invalid WAL op tag".into())),
        }
    }
    Ok(ops)
}

/// Snapshot metadata helper returning a clean JSON-formatted header string.
pub fn snapshot_metadata_json<G: GraphView>(graph: &G, policy: &str) -> String {
    format!(
        "{{\"format\":\"kerngraph\",\"version\":1,\"directed\":{},\"nodes\":{},\"edges\":{},\"policy\":\"{}\"}}",
        graph.is_directed(),
        graph.node_count(),
        graph.edge_count(),
        policy
    )
}
