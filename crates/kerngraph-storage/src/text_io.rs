use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use kerngraph_core::{CsrGraph, GraphView, MutableGraph, NodeId};

use crate::error::{Result, StorageError};

/// Exports any `GraphView` to a CSV edge list (`source,target,weight`) using buffered Rust I/O.
pub fn export_csv<G: GraphView>(graph: &G, path: &Path, include_header: bool) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    if include_header {
        writer.write_all(b"source,target,weight\n")?;
    }
    let directed = graph.is_directed();
    for u_idx in 0..graph.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut io_err: Option<std::io::Error> = None;
        graph.visit_out_neighbors(u, |v, w| {
            if io_err.is_some() {
                return;
            }
            if !directed && u.0 > v.0 {
                return;
            }
            if let Err(e) = writeln!(writer, "{},{},{}", u.0, v.0, w) {
                io_err = Some(e);
            }
        });
        if let Some(e) = io_err {
            return Err(e.into());
        }
    }
    writer.flush()?;
    Ok(())
}

/// Imports a CSV edge list (`source,target[,weight]`) directly into a `MutableGraph` in Rust.
pub fn import_csv(path: &Path, directed: bool, has_header: bool) -> Result<MutableGraph> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut unweighted: Vec<(NodeId, NodeId)> = Vec::new();
    let mut weighted: Option<Vec<(NodeId, NodeId, f64)>> = None;
    let mut max_node = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if line_idx == 0 && has_header {
            // Skip header if non-numeric first token
            let first = trimmed.split([',', '\t', ' ']).next().unwrap_or("");
            if first.parse::<u32>().is_err() {
                continue;
            }
        }
        let mut parts = trimmed.split([',', '\t']).map(str::trim);
        let u_s = parts
            .next()
            .ok_or_else(|| StorageError::Corrupted(format!("CSV line {line_idx}: missing source")))?;
        let v_s = parts
            .next()
            .ok_or_else(|| StorageError::Corrupted(format!("CSV line {line_idx}: missing target")))?;
        let u_id: u32 = u_s.parse().map_err(|_| {
            StorageError::Corrupted(format!("CSV line {line_idx}: invalid source '{u_s}'"))
        })?;
        let v_id: u32 = v_s.parse().map_err(|_| {
            StorageError::Corrupted(format!("CSV line {line_idx}: invalid target '{v_s}'"))
        })?;
        let u = NodeId::try_from_usize(u_id as usize)?;
        let v = NodeId::try_from_usize(v_id as usize)?;
        max_node = max_node.max(u.as_usize() + 1).max(v.as_usize() + 1);

        if let Some(w_s) = parts.next() {
            if !w_s.is_empty() {
                let w: f64 = w_s.parse().map_err(|_| {
                    StorageError::Corrupted(format!("CSV line {line_idx}: invalid weight '{w_s}'"))
                })?;
                if (w - 1.0).abs() > f64::EPSILON || weighted.is_some() {
                    if weighted.is_none() {
                        weighted = Some(
                            unweighted
                                .drain(..)
                                .map(|(a, b)| (a, b, 1.0))
                                .collect(),
                        );
                    }
                    if let Some(ref mut ws) = weighted {
                        ws.push((u, v, w));
                    }
                    continue;
                }
            }
        }

        if let Some(ref mut ws) = weighted {
            ws.push((u, v, 1.0));
        } else {
            unweighted.push((u, v));
        }
    }

    let mut g = MutableGraph::new(max_node, directed)?;
    if let Some(ws) = weighted {
        g.add_weighted_edges_from(ws)?;
    } else {
        g.add_edges_from(unweighted)?;
    }
    Ok(g)
}

/// Exports any `GraphView` to a compact node-link JSON file in buffered Rust I/O.
pub fn export_json<G: GraphView>(graph: &G, path: &Path) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);
    let directed = graph.is_directed();
    write!(
        w,
        "{{\"directed\":{},\"num_nodes\":{},\"edges\":[",
        directed,
        graph.node_count()
    )?;
    let mut first = true;
    for u_idx in 0..graph.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut io_err: Option<std::io::Error> = None;
        graph.visit_out_neighbors(u, |v, weight| {
            if io_err.is_some() {
                return;
            }
            if !directed && u.0 > v.0 {
                return;
            }
            let res = if first {
                first = false;
                write!(w, "[{},{},{}]", u.0, v.0, weight)
            } else {
                write!(w, ",[{},{},{}]", u.0, v.0, weight)
            };
            if let Err(e) = res {
                io_err = Some(e);
            }
        });
        if let Some(e) = io_err {
            return Err(e.into());
        }
    }
    w.write_all(b"]}\n")?;
    w.flush()?;
    Ok(())
}

/// Imports a KernGraph JSON file (`{"directed":..., "num_nodes":..., "edges":[[u,v,w],...]}`) in Rust.
pub fn import_json(path: &Path) -> Result<CsrGraph> {
    let text = std::fs::read_to_string(path)?;
    let directed = extract_json_bool(&text, "\"directed\"")?;
    let num_nodes = extract_json_usize(&text, "\"num_nodes\"")?;

    let edges_key = text
        .find("\"edges\"")
        .ok_or_else(|| StorageError::Corrupted("JSON missing 'edges' field".into()))?;
    let rest = &text[edges_key..];
    let arr_start = rest
        .find('[')
        .ok_or_else(|| StorageError::Corrupted("JSON malformed 'edges' array".into()))?;
    let inner = &rest[arr_start + 1..];
    let arr_end = inner
        .rfind(']')
        .ok_or_else(|| StorageError::Corrupted("JSON unterminated 'edges' array".into()))?;
    let body = &inner[..arr_end];

    let mut edges: Vec<(NodeId, NodeId)> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut has_non_unit = false;

    let mut pos = 0usize;
    let bytes = body.as_bytes();
    while pos < bytes.len() {
        if bytes[pos] == b'[' {
            let start = pos + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b']' {
                end += 1;
            }
            if end >= bytes.len() {
                return Err(StorageError::Corrupted("JSON unterminated edge tuple".into()));
            }
            let tuple_str = &body[start..end];
            let mut nums = tuple_str.split(',').map(str::trim);
            let u_val: u32 = nums
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| StorageError::Corrupted("JSON invalid edge source".into()))?;
            let v_val: u32 = nums
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| StorageError::Corrupted("JSON invalid edge target".into()))?;
            let w_val: f64 = nums
                .next()
                .map_or(Ok(1.0), |s| s.parse())
                .map_err(|_| StorageError::Corrupted("JSON invalid edge weight".into()))?;
            if (w_val - 1.0).abs() > f64::EPSILON {
                has_non_unit = true;
            }
            edges.push((NodeId::try_from_usize(u_val as usize)?, NodeId::try_from_usize(v_val as usize)?));
            weights.push(w_val);
            pos = end + 1;
        } else {
            pos += 1;
        }
    }

    Ok(CsrGraph::from_edges(
        num_nodes,
        directed,
        &edges,
        if has_non_unit { Some(&weights) } else { None },
    )?)
}

fn extract_json_bool(text: &str, key: &str) -> Result<bool> {
    let idx = text
        .find(key)
        .ok_or_else(|| StorageError::Corrupted(format!("JSON missing {key}")))?;
    let after = text[idx + key.len()..]
        .trim_start()
        .strip_prefix(':')
        .ok_or_else(|| StorageError::Corrupted(format!("JSON expected ':' after {key}")))?
        .trim_start();
    if after.starts_with("true") {
        Ok(true)
    } else if after.starts_with("false") {
        Ok(false)
    } else {
        Err(StorageError::Corrupted(format!("JSON invalid bool for {key}")))
    }
}

fn extract_json_usize(text: &str, key: &str) -> Result<usize> {
    let idx = text
        .find(key)
        .ok_or_else(|| StorageError::Corrupted(format!("JSON missing {key}")))?;
    let after = text[idx + key.len()..]
        .trim_start()
        .strip_prefix(':')
        .ok_or_else(|| StorageError::Corrupted(format!("JSON expected ':' after {key}")))?
        .trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits
        .parse::<usize>()
        .map_err(|_| StorageError::Corrupted(format!("JSON invalid integer for {key}")))
}

/// Exports any `GraphView` to a whitespace-delimited edge list (`u v` or `u v weight`).
pub fn export_edgelist<G: GraphView>(
    graph: &G,
    path: &Path,
    include_weights: bool,
) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    let directed = graph.is_directed();
    for u_idx in 0..graph.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut io_err: Option<std::io::Error> = None;
        graph.visit_out_neighbors(u, |v, w| {
            if io_err.is_some() {
                return;
            }
            if !directed && u.0 > v.0 {
                return;
            }
            let res = if include_weights {
                writeln!(writer, "{} {} {}", u.0, v.0, w)
            } else {
                writeln!(writer, "{} {}", u.0, v.0)
            };
            if let Err(e) = res {
                io_err = Some(e);
            }
        });
        if let Some(e) = io_err {
            return Err(e.into());
        }
    }
    writer.flush()?;
    Ok(())
}

/// Imports a whitespace-delimited integer edge list (`u v [weight]`), ignoring `#` comments.
pub fn import_edgelist(path: &Path, directed: bool) -> Result<MutableGraph> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut unweighted: Vec<(NodeId, NodeId)> = Vec::new();
    let mut weighted: Option<Vec<(NodeId, NodeId, f64)>> = None;
    let mut max_node = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let no_comment = line.split('#').next().unwrap_or("").trim();
        if no_comment.is_empty() {
            continue;
        }
        let mut parts = no_comment.split_whitespace();
        let u_s = parts.next().ok_or_else(|| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: missing source"))
        })?;
        let v_s = parts.next().ok_or_else(|| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: missing target"))
        })?;
        let u_id: u32 = u_s.parse().map_err(|_| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: invalid source '{u_s}'"))
        })?;
        let v_id: u32 = v_s.parse().map_err(|_| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: invalid target '{v_s}'"))
        })?;
        let u = NodeId::try_from_usize(u_id as usize)?;
        let v = NodeId::try_from_usize(v_id as usize)?;
        max_node = max_node.max(u.as_usize() + 1).max(v.as_usize() + 1);

        if let Some(w_s) = parts.next() {
            let w: f64 = w_s.parse().map_err(|_| {
                StorageError::Corrupted(format!("EdgeList line {line_idx}: invalid weight '{w_s}'"))
            })?;
            if (w - 1.0).abs() > f64::EPSILON || weighted.is_some() {
                if weighted.is_none() {
                    weighted = Some(unweighted.drain(..).map(|(a, b)| (a, b, 1.0)).collect());
                }
                if let Some(ref mut ws) = weighted {
                    ws.push((u, v, w));
                }
                continue;
            }
        }
        if let Some(ref mut ws) = weighted {
            ws.push((u, v, 1.0));
        } else {
            unweighted.push((u, v));
        }
    }

    let mut g = MutableGraph::new(max_node, directed)?;
    if let Some(ws) = weighted {
        g.add_weighted_edges_from(ws)?;
    } else {
        g.add_edges_from(unweighted)?;
    }
    Ok(g)
}

/// Imports a whitespace-delimited edge list with arbitrary string node IDs, returning `(graph, labels)`.
pub fn import_edgelist_labelled(
    path: &Path,
    directed: bool,
) -> Result<(MutableGraph, Vec<String>)> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut map: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut labels: Vec<String> = Vec::new();
    let mut unweighted: Vec<(NodeId, NodeId)> = Vec::new();
    let mut weighted: Option<Vec<(NodeId, NodeId, f64)>> = None;

    let mut intern = |tok: &str| -> Result<NodeId> {
        if let Some(&id) = map.get(tok) {
            return Ok(NodeId(id));
        }
        let next = NodeId::try_from_usize(labels.len())?;
        map.insert(tok.to_owned(), next.0);
        labels.push(tok.to_owned());
        Ok(next)
    };

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let no_comment = line.split('#').next().unwrap_or("").trim();
        if no_comment.is_empty() {
            continue;
        }
        let mut parts = no_comment.split_whitespace();
        let u_s = parts.next().ok_or_else(|| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: missing source"))
        })?;
        let v_s = parts.next().ok_or_else(|| {
            StorageError::Corrupted(format!("EdgeList line {line_idx}: missing target"))
        })?;
        let u = intern(u_s)?;
        let v = intern(v_s)?;

        if let Some(w_s) = parts.next() {
            let w: f64 = w_s.parse().map_err(|_| {
                StorageError::Corrupted(format!("EdgeList line {line_idx}: invalid weight '{w_s}'"))
            })?;
            if (w - 1.0).abs() > f64::EPSILON || weighted.is_some() {
                if weighted.is_none() {
                    weighted = Some(unweighted.drain(..).map(|(a, b)| (a, b, 1.0)).collect());
                }
                if let Some(ref mut ws) = weighted {
                    ws.push((u, v, w));
                }
                continue;
            }
        }
        if let Some(ref mut ws) = weighted {
            ws.push((u, v, 1.0));
        } else {
            unweighted.push((u, v));
        }
    }

    let mut g = MutableGraph::new(labels.len(), directed)?;
    if let Some(ws) = weighted {
        g.add_weighted_edges_from(ws)?;
    } else {
        g.add_edges_from(unweighted)?;
    }
    Ok((g, labels))
}
