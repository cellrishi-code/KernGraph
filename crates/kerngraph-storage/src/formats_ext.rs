use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use kerngraph_core::{GraphView, MutableGraph, NodeId};

use crate::error::{Result, StorageError};

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Exports a graph to GEXF 1.2 XML format.
pub fn export_gexf<G: GraphView>(
    graph: &G,
    path: &Path,
    labels: Option<&[String]>,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    let edge_type = if graph.is_directed() {
        "directed"
    } else {
        "undirected"
    };
    writeln!(w, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")?;
    writeln!(w, "<gexf xmlns=\"http://www.gexf.net/1.2draft\" version=\"1.2\">")?;
    writeln!(w, "  <graph mode=\"static\" defaultedgetype=\"{edge_type}\">")?;
    writeln!(w, "    <nodes>")?;
    for i in 0..graph.node_capacity() {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let lbl = labels
                .and_then(|ls| ls.get(i))
                .map(|s| xml_escape(s))
                .unwrap_or_else(|| i.to_string());
            writeln!(w, "      <node id=\"{lbl}\" label=\"{lbl}\" />")?;
        }
    }
    writeln!(w, "    </nodes>")?;
    writeln!(w, "    <edges>")?;
    let mut eid = 0usize;
    for u_idx in 0..graph.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let su = labels
            .and_then(|ls| ls.get(u_idx))
            .map(|s| xml_escape(s))
            .unwrap_or_else(|| u_idx.to_string());
        let mut nbrs = Vec::new();
        graph.visit_out_neighbors(u, |v, wt| {
            if graph.is_directed() || u_idx <= v.as_usize() {
                nbrs.push((v.as_usize(), wt));
            }
        });
        for (vi, wt) in nbrs {
            let sv = labels
                .and_then(|ls| ls.get(vi))
                .map(|s| xml_escape(s))
                .unwrap_or_else(|| vi.to_string());
            writeln!(
                w,
                "      <edge id=\"{eid}\" source=\"{su}\" target=\"{sv}\" weight=\"{wt}\" />"
            )?;
            eid += 1;
        }
    }
    writeln!(w, "    </edges>")?;
    writeln!(w, "  </graph>")?;
    writeln!(w, "</gexf>")?;
    w.flush()?;
    Ok(())
}

/// Exports a graph to GML format.
pub fn export_gml<G: GraphView>(
    graph: &G,
    path: &Path,
    labels: Option<&[String]>,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "graph [")?;
    writeln!(w, "  directed {}", if graph.is_directed() { 1 } else { 0 })?;
    for i in 0..graph.node_capacity() {
        let u = NodeId(i as u32);
        if graph.has_node(u) {
            let lbl = labels
                .and_then(|ls| ls.get(i))
                .map(|s| s.replace('"', "'"))
                .unwrap_or_else(|| i.to_string());
            writeln!(w, "  node [")?;
            writeln!(w, "    id {i}")?;
            writeln!(w, "    label \"{lbl}\"")?;
            writeln!(w, "  ]")?;
        }
    }
    for u_idx in 0..graph.node_capacity() {
        let u = NodeId(u_idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut nbrs = Vec::new();
        graph.visit_out_neighbors(u, |v, wt| {
            if graph.is_directed() || u_idx <= v.as_usize() {
                nbrs.push((v.as_usize(), wt));
            }
        });
        for (vi, wt) in nbrs {
            writeln!(w, "  edge [")?;
            writeln!(w, "    source {u_idx}")?;
            writeln!(w, "    target {vi}")?;
            if (wt - 1.0).abs() > f64::EPSILON {
                writeln!(w, "    weight {wt}")?;
            }
            writeln!(w, "  ]")?;
        }
    }
    writeln!(w, "]")?;
    w.flush()?;
    Ok(())
}

/// Exports a graph to Pajek `.net` format.
pub fn export_pajek<G: GraphView>(
    graph: &G,
    path: &Path,
    labels: Option<&[String]>,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    let active: Vec<usize> = (0..graph.node_capacity())
        .filter(|&i| graph.has_node(NodeId(i as u32)))
        .collect();
    let mut to_pajek = HashMap::with_capacity(active.len());
    writeln!(w, "*Vertices {}", active.len())?;
    for (pidx, &orig) in active.iter().enumerate() {
        let one_based = pidx + 1;
        to_pajek.insert(orig, one_based);
        let lbl = labels
            .and_then(|ls| ls.get(orig))
            .map(|s| s.replace('"', "'"))
            .unwrap_or_else(|| orig.to_string());
        writeln!(w, "{one_based} \"{lbl}\"")?;
    }
    writeln!(
        w,
        "{}",
        if graph.is_directed() { "*Arcs" } else { "*Edges" }
    )?;
    for &u_idx in &active {
        let u = NodeId(u_idx as u32);
        let pu = to_pajek[&u_idx];
        let mut nbrs = Vec::new();
        graph.visit_out_neighbors(u, |v, wt| {
            if graph.is_directed() || u_idx <= v.as_usize() {
                nbrs.push((v.as_usize(), wt));
            }
        });
        for (vi, wt) in nbrs {
            if let Some(&pv) = to_pajek.get(&vi) {
                writeln!(w, "{pu} {pv} {wt}")?;
            }
        }
    }
    w.flush()?;
    Ok(())
}

/// Imports a Pajek `.net` graph into a `MutableGraph` and label table.
pub fn import_pajek(path: &Path) -> Result<(MutableGraph, Vec<String>)> {
    let text = std::fs::read_to_string(path)?;
    let mut mode = "";
    let mut labels: Vec<String> = Vec::new();
    let mut id_map: HashMap<usize, u32> = HashMap::new();
    let mut directed = false;
    let mut raw_edges: Vec<(u32, u32, Option<f64>)> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("*vertices") {
            mode = "vertices";
            continue;
        }
        if lower.starts_with("*arcs") {
            mode = "edges";
            directed = true;
            continue;
        }
        if lower.starts_with("*edges") {
            mode = "edges";
            directed = false;
            continue;
        }
        if mode == "vertices" {
            let mut parts = trimmed.splitn(2, char::is_whitespace);
            let idx_str = parts.next().unwrap_or("");
            let vid: usize = idx_str
                .parse()
                .map_err(|_| StorageError::Corrupted(format!("Invalid Pajek vertex id: {idx_str}")))?;
            let rest = parts.next().unwrap_or("").trim();
            let lbl = if rest.starts_with('"') {
                if let Some(end_q) = rest[1..].find('"') {
                    rest[1..1 + end_q].to_string()
                } else {
                    rest.trim_matches('"').to_string()
                }
            } else if !rest.is_empty() {
                rest.split_whitespace().next().unwrap_or("").to_string()
            } else {
                vid.to_string()
            };
            let local = labels.len() as u32;
            labels.push(lbl);
            id_map.insert(vid, local);
        } else if mode == "edges" {
            let toks: Vec<&str> = trimmed.split_whitespace().collect();
            if toks.len() < 2 {
                continue;
            }
            let su: usize = toks[0]
                .parse()
                .map_err(|_| StorageError::Corrupted(format!("Invalid Pajek edge u: {}", toks[0])))?;
            let sv: usize = toks[1]
                .parse()
                .map_err(|_| StorageError::Corrupted(format!("Invalid Pajek edge v: {}", toks[1])))?;
            let w = if toks.len() >= 3 {
                toks[2].parse::<f64>().ok()
            } else {
                None
            };
            let u = *id_map.entry(su).or_insert_with(|| {
                let id = labels.len() as u32;
                labels.push(su.to_string());
                id
            });
            let v = *id_map.entry(sv).or_insert_with(|| {
                let id = labels.len() as u32;
                labels.push(sv.to_string());
                id
            });
            raw_edges.push((u, v, w));
        }
    }

    let mut g = MutableGraph::new(labels.len(), directed)?;
    for (u, v, w) in raw_edges {
        g.add_edge(NodeId(u), NodeId(v), w)?;
    }
    Ok((g, labels))
}
