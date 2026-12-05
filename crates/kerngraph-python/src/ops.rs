use kerngraph_core::algorithms::{
    articulation_points, average_clustering, bellman_ford, betweenness_centrality, bfs, bridges,
    closeness_centrality, connected_components, degree_centrality, dfs, dijkstra_path,
    dijkstra_with_workspace, has_cycle, kruskal_mst, local_clustering_coefficients, pagerank,
    pagerank_parallel, prim_mst, strongly_connected_components, topological_sort,
    unweighted_shortest_path, weakly_connected_components,
};
use kerngraph_core::{
    GraphView, NodeId, ShortestPathWorkspace, TraversalWorkspace,
};
use kerngraph_query::{compile_query, execute_compiled};
use kerngraph_viz::{
    aggregate_by_community, compute_layout, edge_bundle_controls, lod_select, sample_graph,
    LayoutConfig, LayoutKind, SamplingStrategy,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::conversion::{
    build_query_spec_from_py, memory_report_to_dict, py_to_node_id, query_result_to_py,
};
use crate::errors::{graph_err_to_py, query_err_to_py, viz_err_to_py};

pub fn py_bfs<G: GraphView>(py: Python<'_>, graph: &G, source: i64) -> PyResult<Py<PyDict>> {
    let s = py_to_node_id(source)?;
    let res = py
        .detach(|| bfs(graph, s))
        .map_err(graph_err_to_py)?;
    let d = PyDict::new(py);
    let order: Vec<u32> = res.order.into_iter().map(|n| n.as_u32()).collect();
    let parents: Vec<Option<u32>> = res
        .parents
        .into_iter()
        .map(|p| if p == u32::MAX { None } else { Some(p) })
        .collect();
    let distances: Vec<Option<u32>> = res
        .distances
        .into_iter()
        .map(|x| if x == u32::MAX { None } else { Some(x) })
        .collect();
    d.set_item("order", order)?;
    d.set_item("parents", parents)?;
    d.set_item("distances", distances)?;
    Ok(d.unbind())
}

pub fn py_dfs<G: GraphView>(py: Python<'_>, graph: &G, source: i64) -> PyResult<Py<PyDict>> {
    let s = py_to_node_id(source)?;
    let res = py
        .detach(|| dfs(graph, s))
        .map_err(graph_err_to_py)?;
    let d = PyDict::new(py);
    let order: Vec<u32> = res.order.into_iter().map(|n| n.as_u32()).collect();
    let parents: Vec<Option<u32>> = res
        .parents
        .into_iter()
        .map(|p| if p == u32::MAX { None } else { Some(p) })
        .collect();
    d.set_item("order", order)?;
    d.set_item("parents", parents)?;
    Ok(d.unbind())
}

pub fn py_shortest_path<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
    weighted: bool,
) -> PyResult<Option<Vec<u32>>> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    let path = py
        .detach(|| {
            if weighted {
                dijkstra_path(graph, s, t).map(|opt| opt.map(|(_, p)| p))
            } else {
                let mut ws = TraversalWorkspace::new();
                unweighted_shortest_path(graph, s, t, &mut ws)
            }
        })
        .map_err(graph_err_to_py)?;
    Ok(path.map(|p| p.into_iter().map(|n| n.as_u32()).collect()))
}

pub fn py_dijkstra<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: Option<i64>,
) -> PyResult<Py<PyAny>> {
    let s = py_to_node_id(source)?;
    let t = target.map(py_to_node_id).transpose()?;
    if let Some(target_node) = t {
        let res = py
            .detach(|| dijkstra_path(graph, s, target_node))
            .map_err(graph_err_to_py)?;
        match res {
            Some((dist, path)) => {
                let d = PyDict::new(py);
                d.set_item("distance", dist)?;
                let ids: Vec<u32> = path.into_iter().map(|n| n.as_u32()).collect();
                d.set_item("path", ids)?;
                Ok(d.into_any().unbind())
            }
            None => Ok(py.None()),
        }
    } else {
        let res = py
            .detach(|| {
                let mut ws = ShortestPathWorkspace::new();
                dijkstra_with_workspace(graph, s, None, &mut ws)
            })
            .map_err(graph_err_to_py)?;
        let d = PyDict::new(py);
        d.set_item("distances", res.distances)?;
        let parents: Vec<Option<u32>> = res
            .parents
            .into_iter()
            .map(|p| if p == u32::MAX { None } else { Some(p) })
            .collect();
        d.set_item("parents", parents)?;
        Ok(d.into_any().unbind())
    }
}

pub fn py_bellman_ford<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
) -> PyResult<Py<PyDict>> {
    let s = py_to_node_id(source)?;
    let res = py
        .detach(|| bellman_ford(graph, s))
        .map_err(graph_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("distances", res.distances)?;
    let parents: Vec<Option<u32>> = res
        .parents
        .into_iter()
        .map(|p| if p == u32::MAX { None } else { Some(p) })
        .collect();
    d.set_item("parents", parents)?;
    Ok(d.unbind())
}

pub fn py_connected_components<G: GraphView>(py: Python<'_>, graph: &G) -> Vec<Vec<u32>> {
    let comps = py.detach(|| connected_components(graph));
    comps
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect()
}

pub fn py_weakly_connected_components<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> Vec<Vec<u32>> {
    let comps = py.detach(|| weakly_connected_components(graph));
    comps
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect()
}

pub fn py_strongly_connected_components<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> Vec<Vec<u32>> {
    let comps = py.detach(|| strongly_connected_components(graph));
    comps
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect()
}

pub fn py_pagerank<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    parallel: bool,
    workers: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let res = py.detach(|| {
        if parallel {
            pagerank_parallel(graph, alpha, max_iter, tol, workers)
        } else {
            pagerank(graph, alpha, max_iter, tol)
        }
    });
    let d = PyDict::new(py);
    d.set_item("scores", res.scores)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("converged", res.converged)?;
    Ok(d.unbind())
}

pub fn py_degree_centrality<G: GraphView>(py: Python<'_>, graph: &G) -> Vec<f64> {
    py.detach(|| degree_centrality(graph))
}

pub fn py_closeness_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<f64> {
    py.detach(|| closeness_centrality(graph, parallel, workers))
}

pub fn py_betweenness_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    normalized: bool,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<f64> {
    py.detach(|| betweenness_centrality(graph, normalized, weighted, parallel, workers))
}

pub fn py_mst<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    algorithm: &str,
) -> PyResult<Py<PyDict>> {
    let res = match algorithm.to_ascii_lowercase().as_str() {
        "kruskal" => py.detach(|| kruskal_mst(graph)).map_err(graph_err_to_py)?,
        "prim" => py.detach(|| prim_mst(graph)).map_err(graph_err_to_py)?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown MST algorithm '{algorithm}' (expected 'kruskal' or 'prim')"
            )))
        }
    };
    let d = PyDict::new(py);
    let edges: Vec<(u32, u32, f64)> = res
        .edges
        .into_iter()
        .map(|(u, v, w)| (u.as_u32(), v.as_u32(), w))
        .collect();
    d.set_item("edges", edges)?;
    d.set_item("total_weight", res.total_weight)?;
    Ok(d.unbind())
}

pub fn py_topological_sort<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<u32>> {
    let order = py
        .detach(|| topological_sort(graph))
        .map_err(graph_err_to_py)?;
    Ok(order.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_has_cycle<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| has_cycle(graph))
}

pub fn py_clustering_coefficients<G: GraphView>(py: Python<'_>, graph: &G) -> Vec<f64> {
    py.detach(|| local_clustering_coefficients(graph))
}

pub fn py_average_clustering<G: GraphView>(py: Python<'_>, graph: &G) -> f64 {
    py.detach(|| average_clustering(graph))
}

pub fn py_bridges<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<(u32, u32)>> {
    let bs = py.detach(|| bridges(graph)).map_err(graph_err_to_py)?;
    Ok(bs
        .into_iter()
        .map(|(u, v)| (u.as_u32(), v.as_u32()))
        .collect())
}

pub fn py_articulation_points<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<u32>> {
    let pts = py
        .detach(|| articulation_points(graph))
        .map_err(graph_err_to_py)?;
    Ok(pts.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_memory_report<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Py<PyDict>> {
    let rep = graph.memory_report();
    memory_report_to_dict(py, &rep)
}

#[allow(clippy::too_many_arguments)]
pub fn py_execute_query<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    target: &str,
    seed: Option<i64>,
    hops: Option<usize>,
    include_seed: bool,
    source: Option<i64>,
    dst_target: Option<i64>,
    weighted: bool,
    predicates: Vec<(String, String, Bound<'_, PyAny>)>,
    select: Vec<String>,
    order_by: Option<(String, bool)>,
    limit: Option<usize>,
    extract_subgraph: bool,
    aggregations: Vec<(String, String, Option<String>)>,
) -> PyResult<Py<PyDict>> {
    let spec = build_query_spec_from_py(
        target,
        seed,
        hops,
        include_seed,
        source,
        dst_target,
        weighted,
        predicates,
        select,
        order_by,
        limit,
        extract_subgraph,
        aggregations,
    )?;
    let compiled = compile_query(spec).map_err(query_err_to_py)?;
    let mut res = py
        .detach(|| execute_compiled(graph, &compiled))
        .map_err(query_err_to_py)?;
    let sub_py = if let Some(sub) = res.subgraph.take() {
        let wrapped = Py::new(py, crate::NativeCsrGraph { inner: sub })?;
        Some(wrapped.into_any())
    } else {
        None
    };
    query_result_to_py(py, res, sub_py)
}

pub fn py_layout<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    algorithm: &str,
    iterations: usize,
    seed: u64,
    approx_threshold: usize,
) -> PyResult<Py<PyDict>> {
    let kind = LayoutKind::parse(algorithm).map_err(viz_err_to_py)?;
    let cfg = LayoutConfig {
        kind,
        iterations,
        seed,
        approx_threshold,
    };
    let res = py
        .detach(|| compute_layout(graph, cfg))
        .map_err(viz_err_to_py)?;
    let d = PyDict::new(py);
    let ids: Vec<u32> = res.node_ids.into_iter().map(|n| n.as_u32()).collect();
    let xs: Vec<f64> = res.positions.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = res.positions.iter().map(|p| p[1]).collect();
    d.set_item("node_ids", ids)?;
    d.set_item("x", xs)?;
    d.set_item("y", ys)?;
    let meta = PyDict::new(py);
    meta.set_item("algorithm", res.metadata.algorithm)?;
    meta.set_item("iterations", res.metadata.iterations)?;
    meta.set_item("is_approximate", res.metadata.is_approximate)?;
    meta.set_item("node_count", res.metadata.node_count)?;
    meta.set_item("edge_count", res.metadata.edge_count)?;
    d.set_item("metadata", meta)?;
    Ok(d.unbind())
}

pub fn py_sample<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    max_nodes: usize,
    max_edges: usize,
    strategy: &str,
) -> PyResult<Py<PyDict>> {
    let strat = match strategy.to_ascii_lowercase().as_str() {
        "degree" | "degree_weighted" => SamplingStrategy::DegreeWeighted,
        "snowball" | "bfs" | "snowball_bfs" => SamplingStrategy::SnowballBfs,
        "uniform" | "random" => SamplingStrategy::Uniform,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown sampling strategy '{strategy}'"
            )))
        }
    };
    let prep = py.detach(|| sample_graph(graph, max_nodes, max_edges, strat));
    prepared_to_py(py, prep)
}

pub fn py_lod_select<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    max_nodes: usize,
    max_edges: usize,
    focus_node: Option<i64>,
) -> PyResult<Py<PyDict>> {
    let focus = focus_node.map(py_to_node_id).transpose()?;
    let prep = py.detach(|| lod_select(graph, max_nodes, max_edges, focus));
    prepared_to_py(py, prep)
}

pub fn py_aggregate_communities<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    max_iter: usize,
) -> PyResult<Py<PyDict>> {
    let agg = py.detach(|| aggregate_by_community(graph, max_iter));
    let d = PyDict::new(py);
    d.set_item("supernodes", agg.supernodes)?;
    d.set_item("supernode_sizes", agg.supernode_sizes)?;
    d.set_item("superedges", agg.superedges)?;
    d.set_item("node_to_community", agg.node_to_community)?;
    Ok(d.unbind())
}

fn prepared_to_py(py: Python<'_>, prep: kerngraph_viz::PreparedGraph) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let nodes: Vec<u32> = prep.nodes.into_iter().map(|n| n.as_u32()).collect();
    let edges: Vec<(u32, u32, f64)> = prep
        .edges
        .into_iter()
        .map(|(u, v, w)| (u.as_u32(), v.as_u32(), w))
        .collect();
    d.set_item("nodes", nodes)?;
    d.set_item("edges", edges)?;
    d.set_item("node_weights", prep.node_weights)?;
    d.set_item("is_sampled", prep.is_sampled)?;
    d.set_item("is_aggregated", prep.is_aggregated)?;
    d.set_item("original_node_count", prep.original_node_count)?;
    d.set_item("original_edge_count", prep.original_edge_count)?;
    Ok(d.unbind())
}

pub fn py_edge_bundle_controls(
    xs: &[f64],
    ys: &[f64],
    edges: &[(usize, usize)],
    strength: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("xs and ys lengths must match"));
    }
    let pos: Vec<[f64; 2]> = xs.iter().zip(ys.iter()).map(|(&x, &y)| [x, y]).collect();
    for &(u, v) in edges {
        if u >= pos.len() || v >= pos.len() {
            return Err(PyValueError::new_err("edge index out of bounds"));
        }
    }
    let ctrls = edge_bundle_controls(&pos, edges, strength);
    let cx: Vec<f64> = ctrls.iter().map(|p| p[0]).collect();
    let cy: Vec<f64> = ctrls.iter().map(|p| p[1]).collect();
    Ok((cx, cy))
}

pub fn py_neighbors<G: GraphView>(graph: &G, node: i64) -> PyResult<Vec<u32>> {
    let u = py_to_node_id(node)?;
    if !graph.has_node(u) {
        return Err(graph_err_to_py(kerngraph_core::GraphError::NodeNotFound(u)));
    }
    if let Some(slice) = graph.out_neighbors_slice(u) {
        Ok(slice.iter().map(|n| n.as_u32()).collect())
    } else {
        let mut out = Vec::with_capacity(graph.out_degree(u));
        graph.visit_out_neighbors(u, |v, _| out.push(v.as_u32()));
        Ok(out)
    }
}

pub fn py_active_nodes<G: GraphView>(graph: &G) -> Vec<u32> {
    let mut out = Vec::with_capacity(graph.node_count());
    graph.visit_active_nodes(|n| out.push(n.as_u32()));
    out
}

pub fn py_edges_list<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    include_weights: bool,
) -> PyResult<Py<PyList>> {
    let list = PyList::empty(py);
    let directed = graph.is_directed();
    for idx in 0..graph.node_capacity() {
        let u = NodeId(idx as u32);
        if !graph.has_node(u) {
            continue;
        }
        let mut err: Option<PyErr> = None;
        graph.visit_out_neighbors(u, |v, w| {
            if err.is_some() {
                return;
            }
            if !directed && u.0 > v.0 {
                return;
            }
            let res = if include_weights {
                list.append((u.as_u32(), v.as_u32(), w))
            } else {
                list.append((u.as_u32(), v.as_u32()))
            };
            if let Err(e) = res {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }
    Ok(list.unbind())
}
