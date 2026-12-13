use std::cell::RefCell;

use kerngraph_core::algorithms::{
    adamic_adar_index, all_shortest_paths, all_simple_paths, astar_path, biconnected_components,
    bipartite_maximum_matching, bipartite_projected_graph, center, common_neighbors,
    complement_graph, condensation, cycle_basis, dag_ancestors, dag_descendants,
    dag_transitive_reduction, degree_assortativity_coefficient, degree_histogram,
    dinic_max_flow_edges, eccentricities, edge_betweenness_centrality, edge_connectivity,
    eigenvector_centrality, eulerian_circuit, find_cliques, find_cycle, floyd_warshall,
    graph_clique_number, greedy_color, harmonic_centrality, has_eulerian_path, has_path, hits,
    is_eulerian, is_forest, is_tree, jaccard_coefficient, k_shortest_paths, katz_centrality,
    lexicographical_topological_sort, maximal_independent_set, maximal_matching,
    maximum_spanning_tree, minimum_cut, modularity, negative_edge_cycle, node_connectivity,
    periphery, preferential_attachment, reciprocity, resource_allocation_index, reverse_graph,
    simple_cycles, single_source_shortest_path_lengths, stoer_wagner_min_cut, to_directed_graph,
    to_undirected_graph,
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

pub fn py_astar_path<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
    heuristic: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(f64, Vec<u32>)>> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    let res = match heuristic {
        None => py
            .detach(|| astar_path(graph, s, t, |_| 0.0))
            .map_err(graph_err_to_py)?,
        Some(h_fn) => {
            let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
            let out = astar_path(graph, s, t, |u| {
                if py_err.borrow().is_some() {
                    return 0.0;
                }
                match h_fn.call1((u.as_u32(), t.as_u32())) {
                    Ok(val) => match val.extract::<f64>() {
                        Ok(d) => d,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            0.0
                        }
                    },
                    Err(e) => {
                        *py_err.borrow_mut() = Some(e);
                        0.0
                    }
                }
            })
            .map_err(graph_err_to_py)?;
            if let Some(err) = py_err.into_inner() {
                return Err(err);
            }
            out
        }
    };
    Ok(res.map(|(d, path)| (d, path.into_iter().map(|n| n.as_u32()).collect())))
}

pub fn py_eccentricities<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<usize> {
    py.detach(|| eccentricities(graph, parallel, workers))
}

pub fn py_center<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<u32> {
    py.detach(|| center(graph, parallel, workers))
        .into_iter()
        .map(|n| n.as_u32())
        .collect()
}

pub fn py_periphery<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    parallel: bool,
    workers: Option<usize>,
) -> Vec<u32> {
    py.detach(|| periphery(graph, parallel, workers))
        .into_iter()
        .map(|n| n.as_u32())
        .collect()
}

pub fn py_negative_edge_cycle<G: GraphView>(py: Python<'_>, graph: &G) -> bool {
    py.detach(|| negative_edge_cycle(graph))
}

pub fn py_floyd_warshall<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<Vec<f64>>> {
    py.detach(|| floyd_warshall(graph))
        .map_err(graph_err_to_py)
}

pub fn py_all_shortest_paths<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    target: i64,
    weighted: bool,
) -> PyResult<Vec<Vec<u32>>> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(target)?;
    let paths = py
        .detach(|| all_shortest_paths(graph, s, t, weighted))
        .map_err(graph_err_to_py)?;
    Ok(paths
        .into_iter()
        .map(|p| p.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_modularity<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    communities: Vec<Vec<i64>>,
    resolution: f64,
) -> PyResult<f64> {
    let mut parsed = Vec::with_capacity(communities.len());
    for comp in communities {
        let mut group = Vec::with_capacity(comp.len());
        for nid in comp {
            group.push(py_to_node_id(nid)?);
        }
        parsed.push(group);
    }
    py.detach(|| modularity(graph, &parsed, resolution))
        .map_err(graph_err_to_py)
}

pub fn py_find_cliques<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<Vec<u32>>> {
    let res = py.detach(|| find_cliques(graph)).map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_graph_clique_number<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<usize> {
    py.detach(|| graph_clique_number(graph))
        .map_err(graph_err_to_py)
}

pub fn py_maximal_independent_set<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    nodes: Option<Vec<i64>>,
    seed: u64,
) -> PyResult<Vec<u32>> {
    let parsed = match nodes {
        None => Vec::new(),
        Some(list) => list
            .into_iter()
            .map(py_to_node_id)
            .collect::<PyResult<Vec<_>>>()?,
    };
    let res = py
        .detach(|| maximal_independent_set(graph, &parsed, seed))
        .map_err(graph_err_to_py)?;
    Ok(res.into_iter().map(|n| n.as_u32()).collect())
}

pub fn py_cycle_basis<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    root: Option<i64>,
) -> PyResult<Vec<Vec<u32>>> {
    let r = root.map(py_to_node_id).transpose()?;
    let res = py
        .detach(|| cycle_basis(graph, r))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_simple_cycles<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Vec<Vec<u32>>> {
    let res = py
        .detach(|| simple_cycles(graph))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_find_cycle<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: Option<i64>,
) -> PyResult<Option<Vec<(u32, u32)>>> {
    let s = source.map(py_to_node_id).transpose()?;
    let res = py
        .detach(|| find_cycle(graph, s))
        .map_err(graph_err_to_py)?;
    Ok(res.map(|edges| {
        edges
            .into_iter()
            .map(|(u, v)| (u.as_u32(), v.as_u32()))
            .collect()
    }))
}

pub fn py_maximum_flow<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: i64,
    sink: i64,
) -> PyResult<(f64, Vec<(u32, u32, f64)>)> {
    let s = py_to_node_id(source)?;
    let t = py_to_node_id(sink)?;
    let (val, flows) = py
        .detach(|| dinic_max_flow_edges(graph, s, t))
        .map_err(graph_err_to_py)?;
    Ok((
        val,
        flows
            .into_iter()
            .map(|(u, v, f)| (u.as_u32(), v.as_u32(), f))
            .collect(),
    ))
}

pub fn py_stoer_wagner<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> PyResult<(f64, (Vec<u32>, Vec<u32>))> {
    let (val, (p1, p2)) = py
        .detach(|| stoer_wagner_min_cut(graph))
        .map_err(graph_err_to_py)?;
    Ok((
        val,
        (
            p1.into_iter().map(|n| n.as_u32()).collect(),
            p2.into_iter().map(|n| n.as_u32()).collect(),
        ),
    ))
}

pub fn py_node_connectivity<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: Option<i64>,
    target: Option<i64>,
) -> PyResult<usize> {
    let s = source.map(py_to_node_id).transpose()?;
    let t = target.map(py_to_node_id).transpose()?;
    py.detach(|| node_connectivity(graph, s, t))
        .map_err(graph_err_to_py)
}

pub fn py_edge_connectivity<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    source: Option<i64>,
    target: Option<i64>,
) -> PyResult<usize> {
    let s = source.map(py_to_node_id).transpose()?;
    let t = target.map(py_to_node_id).transpose()?;
    py.detach(|| edge_connectivity(graph, s, t))
        .map_err(graph_err_to_py)
}

pub fn py_biconnected_components<G: GraphView>(
    py: Python<'_>,
    graph: &G,
) -> PyResult<Vec<Vec<u32>>> {
    let res = py
        .detach(|| biconnected_components(graph))
        .map_err(graph_err_to_py)?;
    Ok(res
        .into_iter()
        .map(|c| c.into_iter().map(|n| n.as_u32()).collect())
        .collect())
}

pub fn py_maximal_matching<G: GraphView>(py: Python<'_>, graph: &G) -> Vec<(u32, u32)> {
    py.detach(|| maximal_matching(graph))
        .into_iter()
        .map(|(u, v)| (u.as_u32(), v.as_u32()))
        .collect()
}

pub fn py_degree_assortativity_coefficient<G: GraphView>(py: Python<'_>, graph: &G) -> f64 {
    py.detach(|| degree_assortativity_coefficient(graph))
}

pub fn py_reciprocity<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<f64> {
    py.detach(|| reciprocity(graph)).map_err(graph_err_to_py)
}

pub fn py_degree_histogram<G: GraphView>(py: Python<'_>, graph: &G) -> Vec<usize> {
    py.detach(|| degree_histogram(graph))
}

pub fn py_bipartite_projected_graph<G: GraphView>(
    py: Python<'_>,
    graph: &G,
    nodes: Vec<i64>,
    weighted: bool,
) -> PyResult<(NativeCsrGraph, Vec<u32>)> {
    let parsed: Vec<NodeId> = nodes
        .into_iter()
        .map(py_to_node_id)
        .collect::<PyResult<Vec<_>>>()?;
    let (csr, kept) = py
        .detach(|| bipartite_projected_graph(graph, &parsed, weighted))
        .map_err(graph_err_to_py)?;
    Ok((
        NativeCsrGraph { inner: csr },
        kept.into_iter().map(|n| n.as_u32()).collect(),
    ))
}

pub fn py_maximum_spanning_tree<G: GraphView>(py: Python<'_>, graph: &G) -> PyResult<Py<PyDict>> {
    let mst = py
        .detach(|| maximum_spanning_tree(graph))
        .map_err(graph_err_to_py)?;
    let d = PyDict::new(py);
    let edges: Vec<(u32, u32, f64)> = mst
        .edges
        .into_iter()
        .map(|(u, v, w)| (u.as_u32(), v.as_u32(), w))
        .collect();
    d.set_item("edges", edges)?;
    d.set_item("total_weight", mst.total_weight)?;
    Ok(d.unbind())
}
