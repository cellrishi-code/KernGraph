use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use kerngraph_core::{GraphView, MutableGraph, NodeId};

use crate::error::{Result, StorageError};

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Exports any `GraphView` to GraphML XML, using optional node `labels`.
pub fn export_graphml<G: GraphView>(
    graph: &G,
    path: &Path,
    labels: Option<&[String]>,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);
    let directed = graph.is_directed();
    let edge_default = if directed { "directed" } else { "undirected" };

    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
    writeln!(
        w,
        r#"<graphml xmlns="http://graphml.graphdrawing.org/xmlns">"#
    )?;
    writeln!(
        w,
        r#"  <key id="d_weight" for="edge" attr.name="weight" attr.type="double"/>"#
    )?;
    writeln!(w, r#"  <graph id="G" edgedefault="{edge_default}">"#)?;

    let label_for = |nid: NodeId| -> String {
        if let Some(lbls) = labels {
            if let Some(s) = lbls.get(nid.as_usize()) {
                return xml_escape(s);
            }
        }
        nid.0.to_string()
    };

    for i in 0..graph.node_capacity() {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let lbl = label_for(u);
            writeln!(w, r#"    <node id="{lbl}"/>"#)?;
        }
    }

    for i in 0..graph.node_capacity() {
        let u = NodeId(i as u32);
        if !graph.has_node(u) {
            continue;
        }
        let su = label_for(u);
        let mut io_err: Option<std::io::Error> = None;
        graph.visit_out_neighbors(u, |v, weight| {
            if io_err.is_some() {
                return;
            }
            if !directed && u.0 > v.0 {
                return;
            }
            let sv = label_for(v);
            let res = if (weight - 1.0).abs() > f64::EPSILON {
                writeln!(
                    w,
                    r#"    <edge source="{su}" target="{sv}"><data key="d_weight">{weight}</data></edge>"#
                )
            } else {
                writeln!(w, r#"    <edge source="{su}" target="{sv}"/>"#)
            };
            if let Err(e) = res {
                io_err = Some(e);
            }
        });
        if let Some(e) = io_err {
            return Err(e.into());
        }
    }

    writeln!(w, "  </graph>")?;
    writeln!(w, "</graphml>")?;
    w.flush()?;
    Ok(())
}

fn extract_attr<'a>(tag_body: &'a str, name: &str) -> Option<String> {
    let double_pat = format!(r#"{name}=""#);
    if let Some(pos) = tag_body.find(&double_pat) {
        let rest = &tag_body[pos + double_pat.len()..];
        if let Some(end) = rest.find('"') {
            return Some(xml_unescape(&rest[..end]));
        }
    }
    let single_pat = format!(r#"{name}='"#);
    if let Some(pos) = tag_body.find(&single_pat) {
        let rest = &tag_body[pos + single_pat.len()..];
        if let Some(end) = rest.find('\'') {
            return Some(xml_unescape(&rest[..end]));
        }
    }
    None
}

/// Imports a GraphML XML file into `(MutableGraph, node_labels)`.
pub fn import_graphml(path: &Path) -> Result<(MutableGraph, Vec<String>)> {
    let content = fs::read_to_string(path)?;
    let mut directed = false;
    let mut weight_key_ids: Vec<String> = vec!["weight".into(), "d_weight".into()];

    let mut labels: Vec<String> = Vec::new();
    let mut id_map: HashMap<String, NodeId> = HashMap::new();
    let mut edges: Vec<(NodeId, NodeId, Option<f64>)> = Vec::new();

    let mut intern = |raw_id: String| -> Result<NodeId> {
        if let Some(&id) = id_map.get(&raw_id) {
            return Ok(id);
        }
        let nid = NodeId::try_from_usize(labels.len())?;
        id_map.insert(raw_id.clone(), nid);
        labels.push(raw_id);
        Ok(nid)
    };

    let bytes = content.as_bytes();
    let mut pos = 0usize;
    let mut in_edge: Option<(NodeId, NodeId, Option<f64>)> = None;

    while let Some(lt_rel) = content[pos..].find('<') {
        let lt = pos + lt_rel;
        if content[lt..].starts_with("<!--") {
            if let Some(end_c) = content[lt + 4..].find("-->") {
                pos = lt + 4 + end_c + 3;
                continue;
            } else {
                break;
            }
        }
        if content[lt..].starts_with("<?") {
            if let Some(end_p) = content[lt + 2..].find("?>") {
                pos = lt + 2 + end_p + 2;
                continue;
            } else {
                break;
            }
        }
        let Some(gt_rel) = content[lt..].find('>') else {
            return Err(StorageError::Corrupted("Malformed GraphML tag".into()));
        };
        let gt = lt + gt_rel;
        let tag_raw = content[lt + 1..gt].trim();
        pos = gt + 1;
        let _ = bytes;

        let self_closing = tag_raw.ends_with('/');
        let tag = tag_raw.trim_end_matches('/').trim();

        if let Some(rest) = tag.strip_prefix("key") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                if extract_attr(rest, "attr.name").as_deref() == Some("weight") {
                    if let Some(kid) = extract_attr(rest, "id") {
                        weight_key_ids.push(kid);
                    }
                }
            }
        } else if let Some(rest) = tag.strip_prefix("graph") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                if let Some(ed) = extract_attr(rest, "edgedefault") {
                    directed = ed == "directed";
                }
            }
        } else if let Some(rest) = tag.strip_prefix("node") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                let nid = extract_attr(rest, "id").ok_or_else(|| {
                    StorageError::Corrupted("GraphML <node> missing id attribute".into())
                })?;
                intern(nid)?;
            }
        } else if let Some(rest) = tag.strip_prefix("edge") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                let src = extract_attr(rest, "source").ok_or_else(|| {
                    StorageError::Corrupted("GraphML <edge> missing source attribute".into())
                })?;
                let dst = extract_attr(rest, "target").ok_or_else(|| {
                    StorageError::Corrupted("GraphML <edge> missing target attribute".into())
                })?;
                let u = intern(src)?;
                let v = intern(dst)?;
                if self_closing {
                    edges.push((u, v, None));
                } else {
                    in_edge = Some((u, v, None));
                }
            }
        } else if tag == "/edge" {
            if let Some(e) = in_edge.take() {
                edges.push(e);
            }
        } else if let Some(rest) = tag.strip_prefix("data") {
            if (rest.is_empty() || rest.starts_with(char::is_whitespace)) && !self_closing {
                if let Some(end_data_rel) = content[pos..].find("</data>") {
                    let val_str = xml_unescape(content[pos..pos + end_data_rel].trim());
                    let key = extract_attr(rest, "key").unwrap_or_default();
                    if let Some((_, _, ref mut w_slot)) = in_edge {
                        if weight_key_ids.iter().any(|k| k == &key) {
                            if let Ok(parsed_w) = val_str.parse::<f64>() {
                                *w_slot = Some(parsed_w);
                            }
                        }
                    }
                    pos += end_data_rel + "</data>".len();
                }
            }
        }
    }
    if let Some(e) = in_edge.take() {
        edges.push(e);
    }

    let mut g = MutableGraph::new(labels.len(), directed)?;
    let has_weights = edges.iter().any(|(_, _, w)| w.is_some());
    if has_weights {
        let weighted: Vec<(NodeId, NodeId, f64)> = edges
            .into_iter()
            .map(|(u, v, w)| (u, v, w.unwrap_or(1.0)))
            .collect();
        g.add_weighted_edges_from(weighted)?;
    } else {
        let unweighted: Vec<(NodeId, NodeId)> = edges.into_iter().map(|(u, v, _)| (u, v)).collect();
        g.add_edges_from(unweighted)?;
    }

    Ok((g, labels))
}
