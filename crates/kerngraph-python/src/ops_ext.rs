use kerngraph_core::algorithms::{
    adamic_adar_index, all_simple_paths, bipartite_maximum_matching, common_neighbors,
    complement_graph, condensation, dag_ancestors, dag_descendants, dag_transitive_reduction,
    edge_betweenness_centrality, eigenvector_centrality, eulerian_circuit, greedy_color,
    harmonic_centrality, has_eulerian_path, has_path, hits, is_eulerian, is_forest, is_tree,
    jaccard_coefficient, k_shortest_paths, katz_centrality, lexicographical_topological_sort,
    minimum_cut, preferential_attachment, resource_allocation_index, reverse_graph,
    single_source_shortest_path_lengths, to_directed_graph, to_undirected_graph,
};
use kerngraph_core::{GraphError, GraphView, NodeId, ReverseIndex};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::conversion::{f64_vec_to_py_bytes, py_to_node_id};
use crate::errors::graph_err_to_py;
use crate::NativeCsrGraph;

fn parse_pairs(pairs: Option<Vec<(i64, i64)>>) -> PyResult<Option<Vec<(NodeId, NodeId)>>> {
    match pairs {
        None => Ok(None),
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for (u, v) in list {
                out.push((py_to_node_id(u)?, py_to_node_id(v)?));
            }
            Ok(Some(out))
        }
    }
}

pub fn py_predecessors<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    node: i64,
) -> PyResult<Vec<u32>> {
    let u = py_to_node_id(node)?;
    if !graph.has_node(u) {
        return Err(graph_err_to_py(GraphError::NodeNotFound(u)));
    }
    let preds = py.detach(|| graph.in_neighbors_vec(u));
    Ok(preds.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_in_edges<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    include_weights: bool,
) -> PyResult<Py<PyList>> {
    let directed = graph.is_directed();
    if !directed {
        return crate::ops::py_edges_list(py, graph, include_weights);
    }
    let rev = py.detach(|| ReverseIndex::build(graph, include_weights));
    let list = PyList::empty(py);
    for v_idx in 0..graph.node_capacity() {
        let v = NodeId(v_idx as u32);
        if !graph.has_node(v) {
            continue;
        }
        let srcs = rev.in_neighbors(v);
        if include_weights {
            let ws = rev.in_weights(v).unwrap();
            for (&u, &w) in srcs.iter().zip(ws.iter()) {
                list.append((u.as_u32(), v.as_u32(), w))?;
            }
        } else {
            for &u in srcs {
                list.append((u.as_u32(), v.as_u32()))?;
            }
        }
    }
    Ok(list.unbind())
}

pub fn py_common_neighbors<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    u: i64,
    v: i64,
) -> PyResult<Vec<u32>> {
    let uid = py_to_node_id(u)?;
    let vid = py_to_node_id(v)?;
    let res = py
        .detach(|| common_neighbors(graph, uid, vid))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_jaccard_coefficient<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    pairs: Option<Vec<(i64, i64)>>,
) -> PyResult<Vec<(u32, u32, f64)>> {
    let parsed = parse_pairs(pairs)?;
    let res = py
        .detach(|| jaccard_coefficient(graph, parsed.as_deref()))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v, s)| (u.as_u32(), v.as_u32(), s))
        .collect())
}

pub fn py_adamic_adar_index<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    pairs: Option<Vec<(i64, i64)>>,
) -> PyResult<Vec<(u32, u32, f64)>> {
    let parsed = parse_pairs(pairs)?;
    let res = py
        .detach(|| adamic_adar_index(graph, parsed.as_deref()))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v, s)| (u.as_u32(), v.as_u32(), s))
        .collect())
}

pub fn py_resource_allocation_index<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    pairs: Option<Vec<(i64, i64)>>,
) -> PyResult<Vec<(u32, u32, f64)>> {
    let parsed = parse_pairs(pairs)?;
    let res = py
        .detach(|| resource_allocation_index(graph, parsed.as_deref()))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v, s)| (u.as_u32(), v.as_u32(), s))
        .collect())
}

pub fn py_preferential_attachment<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    pairs: Option<Vec<(i64, i64)>>,
) -> PyResult<Vec<(u32, u32, u64)>> {
    let parsed = parse_pairs(pairs)?;
    let res = py
        .detach(|| preferential_attachment(graph, parsed.as_deref()))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v, s)| (u.as_u32(), v.as_u32(), s))
        .collect())
}

pub fn py_hits<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    max_iter: usize,
    tol: f64,
    normalized: bool,
    raw_bytes: bool,
) -> PyResult<Py<PyDict>> {
    let res = py
        .detach(|| hits(graph, max_iter, tol, normalized))
        .map_err(graph_err_to_py)?;
    let d = PyDict::new(py);
    if raw_bytes {
        d.set_item("hubs_bytes", f64_vec_to_py_bytes(py, &res.hubs))?;
        d.set_item("authorities_bytes", f64_vec_to_py_bytes(py, &res.authorities))?;
    } else {
        d.set_item("hubs", res.hubs)?;
        d.set_item("authorities", res.authorities)?;
    }
    d.set_item("iterations", res.iterations)?;
    d.set_item("converged", res.converged)?;
    Ok(d.unbind())
}

pub fn py_eigenvector_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    max_iter: usize,
    tol: f64,
    weighted: bool,
    raw_bytes: bool,
) -> PyResult<Py<PyAny>> {
    let scores = py
        .detach(|| eigenvector_centrality(graph, max_iter, tol, weighted))
        .map_err(graph_err_to_py)?;
    if raw_bytes {
        Ok(f64_vec_to_py_bytes(py, &scores).into_any())
    } else {
        Ok(scores.into_pyobject(py)?.into_any().unbind())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn py_katz_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    alpha: f64,
    beta: f64,
    max_iter: usize,
    tol: f64,
    weighted: bool,
    normalized: bool,
    raw_bytes: bool,
) -> PyResult<Py<PyAny>> {
    let scores = py
        .detach(|| katz_centrality(graph, alpha, beta, max_iter, tol, weighted, normalized))
        .map_err(graph_err_to_py)?;
    if raw_bytes {
        Ok(f64_vec_to_py_bytes(py, &scores).into_any())
    } else {
        Ok(scores.into_pyobject(py)?.into_any().unbind())
    }
}

pub fn py_harmonic_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
    raw_bytes: bool,
) -> PyResult<Py<PyAny>> {
    let scores = py.detach(|| harmonic_centrality(graph, parallel, workers));
    if raw_bytes {
        Ok(f64_vec_to_py_bytes(py, &scores).into_any())
    } else {
        Ok(scores.into_pyobject(py)?.into_any().unbind())
    }
}

pub fn py_edge_betweenness_centrality<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    normalized: bool,
    weighted: bool,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<(u32, u32, f64)> {
    py.detach(|| edge_betweenness_centrality(graph, normalized, weighted, parallel, workers))
        .into_iter()
        .map(|(u, v, s)| (u.as_u32(), v.as_u32(), s))
        .collect()
}

pub fn py_has_path<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
) -> PyResult<bool> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    py.detach(|| has_path(graph, s, t)).map_err(graph_err_to_py)
}

pub fn py_single_source_shortest_path_length<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    cutoff: Option<usize>,
) -> PyResult<Vec<(u32, usize)>> {
    let s = py_to_node_id(source)?;
    let res = py
        .detach(|| single_source_shortest_path_lengths(graph, s, cutoff))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|(n, d)| (n.as_u32(), d)).collect())
}

pub fn py_k_shortest_paths<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
    k: usize,
    weighted: bool,
) -> PyResult<Vec<(Vec<u32>, f64)>> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    let res = py
        .detach(|| k_shortest_paths(graph, s, t, k, weighted))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(p, c)| (p.into_iter().map(|n| n.as_u32()).collect(), c))
        .collect())
}

pub fn py_all_simple_paths<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
    cutoff: Option<usize>,
) -> PyResult<Vec<Vec<u32>>> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    let res = py
        .detach(|| all_simple_paths(graph, s, t, cutoff))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|p| p.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_minimum_cut<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    sink: i64,
) -> PyResult<(f64, Vec<u32>, Vec<u32>)> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(sink)?;
    let (val, reach, non_reach) = py
        .detach(|| minimum_cut(graph, s, t))
        .map_err(graph_err_to_py)?;
    Ok((
        val,
        reach.into_iter().map(|n| n.as_u32()).collect(),
        non_reach.into_iter().map(|n| n.as_u32()).collect(),
    ))
}

pub fn py_bipartite_maximum_matching<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    top_nodes: Option<Vec<i64>>,
) -> PyResult<Vec<(u32, u32)>> {
    let tops = match top_nodes {
        None => None,
        Some(list) => Some(
            list.into_iter()
                .map(py_to_node_id)
                .collect::<PyResult<Vec<_>>>()?,
        ),
    };
    let res = py
        .detach(|| bipartite_maximum_matching(graph, tops.as_deref()))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v)| (u.as_u32(), v.as_u32()))
        .collect())
}

pub fn py_dag_ancestors<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    node: i64,
) -> PyResult<Vec<u32>> {
    let u = py_to_node_id(node)?;
    let res = py
        .detach(|| dag_ancestors(graph, u))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_dag_descendants<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    node: i64,
) -> PyResult<Vec<u32>> {
    let u = py_to_node_id(node)?;
    let res = py
        .detach(|| dag_descendants(graph, u))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_dag_transitive_reduction<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> PyResult<Vec<(u32, u32)>> {
    let res = py
        .detach(|| dag_transitive_reduction(graph))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v)| (u.as_u32(), v.as_u32()))
        .collect())
}

pub fn py_lexicographical_topological_sort<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> PyResult<Vec<u32>> {
    let res = py
        .detach(|| lexicographical_topological_sort(graph))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_greedy_color<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    strategy: &str,
) -> PyResult<Vec<isize>> {
    let res = py
        .detach(|| greedy_color(graph, strategy))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|c| if c == usize::MAX { -1 } else { c as isize })
        .collect())
}

pub fn py_condensation<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> PyResult<(NativeCsrGraph, Vec<isize>)> {
    let (csr, map) = py
        .detach(|| condensation(graph))
        .map_err(graph_err_to_py)?;
    let map_py: Vec<isize> = map
        .into_iter()
        .map(|c| if c == usize::MAX { -1 } else { c as isize })
        .collect();
    Ok((NativeCsrGraph { inner: csr }, map_py))
}

pub fn py_is_tree<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| is_tree(graph))
}

pub fn py_is_forest<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| is_forest(graph))
}

pub fn py_is_eulerian<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| is_eulerian(graph))
}

pub fn py_has_eulerian_path<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| has_eulerian_path(graph))
}

pub fn py_eulerian_circuit<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: Option<i64>,
) -> PyResult<Vec<(u32, u32)>> {
    let s = source.map(py_to_node_id).transpose()?;
    let res = py
        .detach(|| eulerian_circuit(graph, s))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|(u, v)| (u.as_u32(), v.as_u32()))
        .collect())
}

pub fn py_complement<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<NativeCsrGraph> {
    let csr = py
        .detach(|| complement_graph(graph))
        .map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

pub fn py_reverse_graph<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<NativeCsrGraph> {
    let csr = py
        .detach(|| reverse_graph(graph))
        .map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

pub fn py_to_undirected<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<NativeCsrGraph> {
    let csr = py
        .detach(|| to_undirected_graph(graph))
        .map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

pub fn py_to_directed<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<NativeCsrGraph> {
    let csr = py
        .detach(|| to_directed_graph(graph))
        .map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}
