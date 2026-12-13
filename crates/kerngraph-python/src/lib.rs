mod conversion;
mod errors;
mod ops;
mod ops_ext;

use std::path::PathBuf;

use kerngraph_core::algorithms::{compose_graphs, disjoint_union_graphs, intersection_graphs};
use kerngraph_core::{
    generators, CsrGraph, GraphView, MutableGraph, MutableMultiGraph, NodeId, TypedPropertyStore,
};
use kerngraph_storage::{
    export_edgelist, export_gexf, export_gml, export_graphml, export_pajek, import_csv,
    import_edgelist, import_edgelist_labelled, import_graphml, import_json, import_pajek,
    load_snapshot, replay_wal, save_csr, save_multigraph, save_mutable, snapshot_metadata_json,
    GraphTransaction, LoadedGraph, MmapCsrGraph,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use conversion::{
    extract_1d_node_ids, extract_1d_usize, extract_1d_weights, extract_edge_arrays, extract_edges,
    property_value_to_py, py_to_node_id, py_to_property_value, ExtractedEdges,
};
use errors::{graph_err_to_py, storage_err_to_py};

/// Generates a single `#[pymethods]` block containing both class-specific methods
/// and shared `GraphView` algorithm/query/viz methods without duplicate code.
macro_rules! impl_graph_pymethods {
    ($ty:ty, { $($extra:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($extra)*

            #[getter]
            fn num_nodes(&self) -> usize {
                self.inner.node_count()
            }

            #[getter]
            fn num_edges(&self) -> usize {
                self.inner.edge_count()
            }

            #[getter]
            fn directed(&self) -> bool {
                self.inner.is_directed()
            }

            fn node_capacity(&self) -> usize {
                self.inner.node_capacity()
            }

            fn has_node(&self, node: i64) -> PyResult<bool> {
                Ok(self.inner.has_node(py_to_node_id(node)?))
            }

            fn has_edge(&self, u: i64, v: i64) -> PyResult<bool> {
                Ok(self
                    .inner
                    .has_edge(py_to_node_id(u)?, py_to_node_id(v)?))
            }

            fn edge_weight(&self, u: i64, v: i64) -> PyResult<Option<f64>> {
                Ok(self
                    .inner
                    .edge_weight(py_to_node_id(u)?, py_to_node_id(v)?))
            }

            fn out_degree(&self, node: i64) -> PyResult<usize> {
                Ok(self.inner.out_degree(py_to_node_id(node)?))
            }

            fn in_degree(&self, node: i64) -> PyResult<usize> {
                Ok(self.inner.in_degree(py_to_node_id(node)?))
            }

            fn degree(&self, node: i64) -> PyResult<usize> {
                let u = py_to_node_id(node)?;
                if self.inner.is_directed() {
                    Ok(self.inner.in_degree(u) + self.inner.out_degree(u))
                } else {
                    Ok(self.inner.out_degree(u))
                }
            }

            fn neighbors(&self, node: i64) -> PyResult<Vec<u32>> {
                ops::py_neighbors(&self.inner, node)
            }

            fn nodes(&self) -> Vec<u32> {
                ops::py_active_nodes(&self.inner)
            }

            #[pyo3(signature = (weights=false))]
            fn edges(&self, py: Python<'_>, weights: bool) -> PyResult<Py<PyList>> {
                ops::py_edges_list(py, &self.inner, weights)
            }

            fn memory_usage(&self) -> usize {
                self.inner.memory_report().total_allocated_bytes
            }

            fn memory_report(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
                ops::py_memory_report(py, &self.inner)
            }

            fn bfs(&self, py: Python<'_>, source: i64) -> PyResult<Py<PyDict>> {
                ops::py_bfs(py, &self.inner, source)
            }

            fn dfs(&self, py: Python<'_>, source: i64) -> PyResult<Py<PyDict>> {
                ops::py_dfs(py, &self.inner, source)
            }

            #[pyo3(signature = (source, target, weighted=false))]
            fn shortest_path(
                &self,
                py: Python<'_>,
                source: i64,
                target: i64,
                weighted: bool,
            ) -> PyResult<Option<Vec<u32>>> {
                ops::py_shortest_path(py, &self.inner, source, target, weighted)
            }

            #[pyo3(signature = (source, target=None))]
            fn dijkstra(
                &self,
                py: Python<'_>,
                source: i64,
                target: Option<i64>,
            ) -> PyResult<Py<PyAny>> {
                ops::py_dijkstra(py, &self.inner, source, target)
            }

            fn bellman_ford(&self, py: Python<'_>, source: i64) -> PyResult<Py<PyDict>> {
                ops::py_bellman_ford(py, &self.inner, source)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn connected_components(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<Vec<u32>> {
                ops::py_connected_components(py, &self.inner, parallel, workers)
            }

            fn weakly_connected_components(&self, py: Python<'_>) -> Vec<Vec<u32>> {
                ops::py_weakly_connected_components(py, &self.inner)
            }

            fn strongly_connected_components(&self, py: Python<'_>) -> Vec<Vec<u32>> {
                ops::py_strongly_connected_components(py, &self.inner)
            }

            #[pyo3(signature = (alpha=0.85, max_iter=100, tol=1e-6, weighted=false, personalization=None, parallel=false, workers=None, raw_bytes=false))]
            #[allow(clippy::too_many_arguments)]
            fn pagerank(
                &self,
                py: Python<'_>,
                alpha: f64,
                max_iter: usize,
                tol: f64,
                weighted: bool,
                personalization: Option<Vec<f64>>,
                parallel: bool,
                workers: Option<usize>,
                raw_bytes: bool,
            ) -> PyResult<Py<PyDict>> {
                ops::py_pagerank(
                    py,
                    &self.inner,
                    alpha,
                    max_iter,
                    tol,
                    weighted,
                    personalization,
                    parallel,
                    workers,
                    raw_bytes,
                )
            }

            #[pyo3(signature = (raw_bytes=false))]
            fn degree_centrality(&self, py: Python<'_>, raw_bytes: bool) -> PyResult<Py<PyAny>> {
                ops::py_degree_centrality(py, &self.inner, raw_bytes)
            }

            #[pyo3(signature = (parallel=false, workers=None, raw_bytes=false))]
            fn closeness_centrality(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops::py_closeness_centrality(py, &self.inner, parallel, workers, raw_bytes)
            }

            #[pyo3(signature = (normalized=true, weighted=false, parallel=false, workers=None, raw_bytes=false))]
            fn betweenness_centrality(
                &self,
                py: Python<'_>,
                normalized: bool,
                weighted: bool,
                parallel: bool,
                workers: Option<usize>,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops::py_betweenness_centrality(
                    py, &self.inner, normalized, weighted, parallel, workers, raw_bytes,
                )
            }

            #[pyo3(signature = (algorithm="kruskal"))]
            fn minimum_spanning_tree(
                &self,
                py: Python<'_>,
                algorithm: &str,
            ) -> PyResult<Py<PyDict>> {
                ops::py_mst(py, &self.inner, algorithm)
            }

            fn topological_sort(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
                ops::py_topological_sort(py, &self.inner)
            }

            fn has_cycle(&self, py: Python<'_>) -> bool {
                ops::py_has_cycle(py, &self.inner)
            }

            fn dag_longest_path(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
                ops::py_dag_longest_path(py, &self.inner)
            }

            #[pyo3(signature = (parallel=false, workers=None, raw_bytes=false))]
            fn clustering_coefficients(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops::py_clustering_coefficients(py, &self.inner, parallel, workers, raw_bytes)
            }

            fn average_clustering(&self, py: Python<'_>) -> f64 {
                ops::py_average_clustering(py, &self.inner)
            }

            #[pyo3(signature = (raw_bytes=false))]
            fn triangles(&self, py: Python<'_>, raw_bytes: bool) -> PyResult<Py<PyAny>> {
                ops::py_triangles(py, &self.inner, raw_bytes)
            }

            fn total_triangles(&self, py: Python<'_>) -> PyResult<u64> {
                ops::py_total_triangles(py, &self.inner)
            }

            fn transitivity(&self, py: Python<'_>) -> PyResult<f64> {
                ops::py_transitivity(py, &self.inner)
            }

            fn density(&self, py: Python<'_>) -> f64 {
                ops::py_density(py, &self.inner)
            }

            #[pyo3(signature = (raw_bytes=false))]
            fn core_number(&self, py: Python<'_>, raw_bytes: bool) -> PyResult<Py<PyAny>> {
                ops::py_core_number(py, &self.inner, raw_bytes)
            }

            fn is_bipartite(&self, py: Python<'_>) -> Option<Vec<u8>> {
                ops::py_is_bipartite(py, &self.inner)
            }

            #[pyo3(signature = (weighted=false, parallel=false, workers=None))]
            fn all_pairs_shortest_path(
                &self,
                py: Python<'_>,
                weighted: bool,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<Vec<f64>> {
                ops::py_all_pairs_shortest_path(py, &self.inner, weighted, parallel, workers)
            }

            #[pyo3(signature = (weighted=false, parallel=false, workers=None))]
            fn average_shortest_path_length(
                &self,
                py: Python<'_>,
                weighted: bool,
                parallel: bool,
                workers: Option<usize>,
            ) -> f64 {
                ops::py_average_shortest_path_length(py, &self.inner, weighted, parallel, workers)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn diameter(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> usize {
                ops::py_diameter(py, &self.inner, parallel, workers)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn radius(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> usize {
                ops::py_radius(py, &self.inner, parallel, workers)
            }

            #[pyo3(signature = (resolution=1.0, max_iter=20))]
            fn louvain_communities(
                &self,
                py: Python<'_>,
                resolution: f64,
                max_iter: usize,
            ) -> PyResult<Py<PyDict>> {
                ops::py_louvain_communities(py, &self.inner, resolution, max_iter)
            }

            #[pyo3(signature = (max_iter=15))]
            fn label_propagation_communities(
                &self,
                py: Python<'_>,
                max_iter: usize,
            ) -> Vec<Vec<u32>> {
                ops::py_label_propagation_communities(py, &self.inner, max_iter)
            }

            fn max_flow(&self, py: Python<'_>, source: i64, sink: i64) -> PyResult<f64> {
                ops::py_dinic_max_flow(py, &self.inner, source, sink)
            }

            fn induced_subgraph(
                &self,
                py: Python<'_>,
                nodes: Vec<i64>,
            ) -> PyResult<(NativeCsrGraph, Vec<u32>)> {
                ops::py_induced_subgraph(py, &self.inner, nodes)
            }

            #[pyo3(signature = (center, radius=1))]
            fn ego_graph(
                &self,
                py: Python<'_>,
                center: i64,
                radius: usize,
            ) -> PyResult<(NativeCsrGraph, Vec<u32>)> {
                ops::py_ego_graph(py, &self.inner, center, radius)
            }

            #[pyo3(signature = (path, header=true))]
            fn export_csv(&self, py: Python<'_>, path: PathBuf, header: bool) -> PyResult<()> {
                ops::py_export_csv(py, &self.inner, &path, header)
            }

            fn export_json(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
                ops::py_export_json(py, &self.inner, &path)
            }

            fn bridges(&self, py: Python<'_>) -> PyResult<Vec<(u32, u32)>> {
                ops::py_bridges(py, &self.inner)
            }

            fn articulation_points(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
                ops::py_articulation_points(py, &self.inner)
            }

            fn predecessors(&self, py: Python<'_>, node: i64) -> PyResult<Vec<u32>> {
                ops_ext::py_predecessors(py, &self.inner, node)
            }

            fn successors(&self, node: i64) -> PyResult<Vec<u32>> {
                ops::py_neighbors(&self.inner, node)
            }

            #[pyo3(signature = (weights=false))]
            fn in_edges(&self, py: Python<'_>, weights: bool) -> PyResult<Py<PyList>> {
                ops_ext::py_in_edges(py, &self.inner, weights)
            }

            #[pyo3(signature = (weights=false))]
            fn out_edges(&self, py: Python<'_>, weights: bool) -> PyResult<Py<PyList>> {
                ops::py_edges_list(py, &self.inner, weights)
            }

            fn common_neighbors(&self, py: Python<'_>, u: i64, v: i64) -> PyResult<Vec<u32>> {
                ops_ext::py_common_neighbors(py, &self.inner, u, v)
            }

            #[pyo3(signature = (pairs=None))]
            fn jaccard_coefficient(
                &self,
                py: Python<'_>,
                pairs: Option<Vec<(i64, i64)>>,
            ) -> PyResult<Vec<(u32, u32, f64)>> {
                ops_ext::py_jaccard_coefficient(py, &self.inner, pairs)
            }

            #[pyo3(signature = (pairs=None))]
            fn adamic_adar_index(
                &self,
                py: Python<'_>,
                pairs: Option<Vec<(i64, i64)>>,
            ) -> PyResult<Vec<(u32, u32, f64)>> {
                ops_ext::py_adamic_adar_index(py, &self.inner, pairs)
            }

            #[pyo3(signature = (pairs=None))]
            fn resource_allocation_index(
                &self,
                py: Python<'_>,
                pairs: Option<Vec<(i64, i64)>>,
            ) -> PyResult<Vec<(u32, u32, f64)>> {
                ops_ext::py_resource_allocation_index(py, &self.inner, pairs)
            }

            #[pyo3(signature = (pairs=None))]
            fn preferential_attachment(
                &self,
                py: Python<'_>,
                pairs: Option<Vec<(i64, i64)>>,
            ) -> PyResult<Vec<(u32, u32, u64)>> {
                ops_ext::py_preferential_attachment(py, &self.inner, pairs)
            }

            #[pyo3(signature = (max_iter=100, tol=1e-8, normalized=true, raw_bytes=false))]
            fn hits(
                &self,
                py: Python<'_>,
                max_iter: usize,
                tol: f64,
                normalized: bool,
                raw_bytes: bool,
            ) -> PyResult<Py<PyDict>> {
                ops_ext::py_hits(py, &self.inner, max_iter, tol, normalized, raw_bytes)
            }

            #[pyo3(signature = (max_iter=100, tol=1e-6, weighted=false, raw_bytes=false))]
            fn eigenvector_centrality(
                &self,
                py: Python<'_>,
                max_iter: usize,
                tol: f64,
                weighted: bool,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops_ext::py_eigenvector_centrality(
                    py, &self.inner, max_iter, tol, weighted, raw_bytes,
                )
            }

            #[pyo3(signature = (alpha=0.1, beta=1.0, max_iter=1000, tol=1e-6, weighted=false, normalized=true, raw_bytes=false))]
            #[allow(clippy::too_many_arguments)]
            fn katz_centrality(
                &self,
                py: Python<'_>,
                alpha: f64,
                beta: f64,
                max_iter: usize,
                tol: f64,
                weighted: bool,
                normalized: bool,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops_ext::py_katz_centrality(
                    py, &self.inner, alpha, beta, max_iter, tol, weighted, normalized, raw_bytes,
                )
            }

            #[pyo3(signature = (parallel=false, workers=None, raw_bytes=false))]
            fn harmonic_centrality(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
                raw_bytes: bool,
            ) -> PyResult<Py<PyAny>> {
                ops_ext::py_harmonic_centrality(py, &self.inner, parallel, workers, raw_bytes)
            }

            #[pyo3(signature = (normalized=true, weighted=false, parallel=false, workers=None))]
            fn edge_betweenness_centrality(
                &self,
                py: Python<'_>,
                normalized: bool,
                weighted: bool,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<(u32, u32, f64)> {
                ops_ext::py_edge_betweenness_centrality(
                    py, &self.inner, normalized, weighted, parallel, workers,
                )
            }

            fn has_path(&self, py: Python<'_>, source: i64, target: i64) -> PyResult<bool> {
                ops_ext::py_has_path(py, &self.inner, source, target)
            }

            #[pyo3(signature = (source, cutoff=None))]
            fn single_source_shortest_path_length(
                &self,
                py: Python<'_>,
                source: i64,
                cutoff: Option<usize>,
            ) -> PyResult<Vec<(u32, usize)>> {
                ops_ext::py_single_source_shortest_path_length(py, &self.inner, source, cutoff)
            }

            #[pyo3(signature = (source, target, k, weighted=false))]
            fn k_shortest_paths(
                &self,
                py: Python<'_>,
                source: i64,
                target: i64,
                k: usize,
                weighted: bool,
            ) -> PyResult<Vec<(Vec<u32>, f64)>> {
                ops_ext::py_k_shortest_paths(py, &self.inner, source, target, k, weighted)
            }

            #[pyo3(signature = (source, target, cutoff=None))]
            fn all_simple_paths(
                &self,
                py: Python<'_>,
                source: i64,
                target: i64,
                cutoff: Option<usize>,
            ) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_all_simple_paths(py, &self.inner, source, target, cutoff)
            }

            fn minimum_cut(
                &self,
                py: Python<'_>,
                source: i64,
                sink: i64,
            ) -> PyResult<(f64, Vec<u32>, Vec<u32>)> {
                ops_ext::py_minimum_cut(py, &self.inner, source, sink)
            }

            #[pyo3(signature = (top_nodes=None))]
            fn bipartite_maximum_matching(
                &self,
                py: Python<'_>,
                top_nodes: Option<Vec<i64>>,
            ) -> PyResult<Vec<(u32, u32)>> {
                ops_ext::py_bipartite_maximum_matching(py, &self.inner, top_nodes)
            }

            fn dag_ancestors(&self, py: Python<'_>, node: i64) -> PyResult<Vec<u32>> {
                ops_ext::py_dag_ancestors(py, &self.inner, node)
            }

            fn dag_descendants(&self, py: Python<'_>, node: i64) -> PyResult<Vec<u32>> {
                ops_ext::py_dag_descendants(py, &self.inner, node)
            }

            fn dag_transitive_reduction(&self, py: Python<'_>) -> PyResult<Vec<(u32, u32)>> {
                ops_ext::py_dag_transitive_reduction(py, &self.inner)
            }

            fn lexicographical_topological_sort(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
                ops_ext::py_lexicographical_topological_sort(py, &self.inner)
            }

            #[pyo3(signature = (strategy="largest_first"))]
            fn greedy_color(&self, py: Python<'_>, strategy: &str) -> PyResult<Vec<isize>> {
                ops_ext::py_greedy_color(py, &self.inner, strategy)
            }

            fn condensation(&self, py: Python<'_>) -> PyResult<(NativeCsrGraph, Vec<isize>)> {
                ops_ext::py_condensation(py, &self.inner)
            }

            fn is_tree(&self, py: Python<'_>) -> bool {
                ops_ext::py_is_tree(py, &self.inner)
            }

            fn is_forest(&self, py: Python<'_>) -> bool {
                ops_ext::py_is_forest(py, &self.inner)
            }

            fn is_eulerian(&self, py: Python<'_>) -> bool {
                ops_ext::py_is_eulerian(py, &self.inner)
            }

            fn has_eulerian_path(&self, py: Python<'_>) -> bool {
                ops_ext::py_has_eulerian_path(py, &self.inner)
            }

            #[pyo3(signature = (source=None))]
            fn eulerian_circuit(
                &self,
                py: Python<'_>,
                source: Option<i64>,
            ) -> PyResult<Vec<(u32, u32)>> {
                ops_ext::py_eulerian_circuit(py, &self.inner, source)
            }

            fn complement(&self, py: Python<'_>) -> PyResult<NativeCsrGraph> {
                ops_ext::py_complement(py, &self.inner)
            }

            fn to_reverse_csr(&self, py: Python<'_>) -> PyResult<NativeCsrGraph> {
                ops_ext::py_reverse_graph(py, &self.inner)
            }

            fn to_undirected_csr(&self, py: Python<'_>) -> PyResult<NativeCsrGraph> {
                ops_ext::py_to_undirected(py, &self.inner)
            }

            fn to_directed_csr(&self, py: Python<'_>) -> PyResult<NativeCsrGraph> {
                ops_ext::py_to_directed(py, &self.inner)
            }

            #[pyo3(signature = (source, target, heuristic=None))]
            fn astar_path(
                &self,
                py: Python<'_>,
                source: i64,
                target: i64,
                heuristic: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Option<(f64, Vec<u32>)>> {
                ops_ext::py_astar_path(py, &self.inner, source, target, heuristic)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn eccentricities(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<usize> {
                ops_ext::py_eccentricities(py, &self.inner, parallel, workers)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn center(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<u32> {
                ops_ext::py_center(py, &self.inner, parallel, workers)
            }

            #[pyo3(signature = (parallel=false, workers=None))]
            fn periphery(
                &self,
                py: Python<'_>,
                parallel: bool,
                workers: Option<usize>,
            ) -> Vec<u32> {
                ops_ext::py_periphery(py, &self.inner, parallel, workers)
            }

            fn negative_edge_cycle(&self, py: Python<'_>) -> bool {
                ops_ext::py_negative_edge_cycle(py, &self.inner)
            }

            fn floyd_warshall(&self, py: Python<'_>) -> PyResult<Vec<Vec<f64>>> {
                ops_ext::py_floyd_warshall(py, &self.inner)
            }

            #[pyo3(signature = (source, target, weighted=false))]
            fn all_shortest_paths(
                &self,
                py: Python<'_>,
                source: i64,
                target: i64,
                weighted: bool,
            ) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_all_shortest_paths(py, &self.inner, source, target, weighted)
            }

            #[pyo3(signature = (communities, resolution=1.0))]
            fn modularity(
                &self,
                py: Python<'_>,
                communities: Vec<Vec<i64>>,
                resolution: f64,
            ) -> PyResult<f64> {
                ops_ext::py_modularity(py, &self.inner, communities, resolution)
            }

            fn find_cliques(&self, py: Python<'_>) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_find_cliques(py, &self.inner)
            }

            fn graph_clique_number(&self, py: Python<'_>) -> PyResult<usize> {
                ops_ext::py_graph_clique_number(py, &self.inner)
            }

            #[pyo3(signature = (nodes=None, seed=42))]
            fn maximal_independent_set(
                &self,
                py: Python<'_>,
                nodes: Option<Vec<i64>>,
                seed: u64,
            ) -> PyResult<Vec<u32>> {
                ops_ext::py_maximal_independent_set(py, &self.inner, nodes, seed)
            }

            #[pyo3(signature = (root=None))]
            fn cycle_basis(&self, py: Python<'_>, root: Option<i64>) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_cycle_basis(py, &self.inner, root)
            }

            fn simple_cycles(&self, py: Python<'_>) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_simple_cycles(py, &self.inner)
            }

            #[pyo3(signature = (source=None))]
            fn find_cycle(
                &self,
                py: Python<'_>,
                source: Option<i64>,
            ) -> PyResult<Option<Vec<(u32, u32)>>> {
                ops_ext::py_find_cycle(py, &self.inner, source)
            }

            fn maximum_flow(
                &self,
                py: Python<'_>,
                source: i64,
                sink: i64,
            ) -> PyResult<(f64, Vec<(u32, u32, f64)>)> {
                ops_ext::py_maximum_flow(py, &self.inner, source, sink)
            }

            fn stoer_wagner(&self, py: Python<'_>) -> PyResult<(f64, (Vec<u32>, Vec<u32>))> {
                ops_ext::py_stoer_wagner(py, &self.inner)
            }

            #[pyo3(signature = (source=None, target=None))]
            fn node_connectivity(
                &self,
                py: Python<'_>,
                source: Option<i64>,
                target: Option<i64>,
            ) -> PyResult<usize> {
                ops_ext::py_node_connectivity(py, &self.inner, source, target)
            }

            #[pyo3(signature = (source=None, target=None))]
            fn edge_connectivity(
                &self,
                py: Python<'_>,
                source: Option<i64>,
                target: Option<i64>,
            ) -> PyResult<usize> {
                ops_ext::py_edge_connectivity(py, &self.inner, source, target)
            }

            fn biconnected_components(&self, py: Python<'_>) -> PyResult<Vec<Vec<u32>>> {
                ops_ext::py_biconnected_components(py, &self.inner)
            }

            fn maximal_matching(&self, py: Python<'_>) -> Vec<(u32, u32)> {
                ops_ext::py_maximal_matching(py, &self.inner)
            }

            fn degree_assortativity_coefficient(&self, py: Python<'_>) -> f64 {
                ops_ext::py_degree_assortativity_coefficient(py, &self.inner)
            }

            fn reciprocity(&self, py: Python<'_>) -> PyResult<f64> {
                ops_ext::py_reciprocity(py, &self.inner)
            }

            fn degree_histogram(&self, py: Python<'_>) -> Vec<usize> {
                ops_ext::py_degree_histogram(py, &self.inner)
            }

            #[pyo3(signature = (nodes, weighted=false))]
            fn bipartite_projected_graph(
                &self,
                py: Python<'_>,
                nodes: Vec<i64>,
                weighted: bool,
            ) -> PyResult<(NativeCsrGraph, Vec<u32>)> {
                ops_ext::py_bipartite_projected_graph(py, &self.inner, nodes, weighted)
            }

            fn maximum_spanning_tree(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
                ops_ext::py_maximum_spanning_tree(py, &self.inner)
            }

            #[pyo3(signature = (path, weights=true))]
            fn export_edgelist(
                &self,
                py: Python<'_>,
                path: PathBuf,
                weights: bool,
            ) -> PyResult<()> {
                py.detach(|| export_edgelist(&self.inner, &path, weights))
                    .map_err(storage_err_to_py)
            }

            #[pyo3(signature = (path, labels=None))]
            fn export_graphml(
                &self,
                py: Python<'_>,
                path: PathBuf,
                labels: Option<Vec<String>>,
            ) -> PyResult<()> {
                py.detach(|| export_graphml(&self.inner, &path, labels.as_deref()))
                    .map_err(storage_err_to_py)
            }

            #[pyo3(signature = (path, labels=None))]
            fn export_gexf(
                &self,
                py: Python<'_>,
                path: PathBuf,
                labels: Option<Vec<String>>,
            ) -> PyResult<()> {
                py.detach(|| export_gexf(&self.inner, &path, labels.as_deref()))
                    .map_err(storage_err_to_py)
            }

            #[pyo3(signature = (path, labels=None))]
            fn export_gml(
                &self,
                py: Python<'_>,
                path: PathBuf,
                labels: Option<Vec<String>>,
            ) -> PyResult<()> {
                py.detach(|| export_gml(&self.inner, &path, labels.as_deref()))
                    .map_err(storage_err_to_py)
            }

            #[pyo3(signature = (path, labels=None))]
            fn export_pajek(
                &self,
                py: Python<'_>,
                path: PathBuf,
                labels: Option<Vec<String>>,
            ) -> PyResult<()> {
                py.detach(|| export_pajek(&self.inner, &path, labels.as_deref()))
                    .map_err(storage_err_to_py)
            }

            #[pyo3(signature = (
                target,
                seed=None,
                hops=None,
                include_seed=false,
                source=None,
                dst_target=None,
                weighted=false,
                predicates=vec![],
                select=vec![],
                order_by=None,
                limit=None,
                extract_subgraph=false,
                aggregations=vec![]
            ))]
            #[allow(clippy::too_many_arguments)]
            fn execute_query(
                &self,
                py: Python<'_>,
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
                ops::py_execute_query(
                    py,
                    &self.inner,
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
                )
            }

            #[pyo3(signature = (algorithm="force", iterations=60, seed=42, approx_threshold=400))]
            fn layout(
                &self,
                py: Python<'_>,
                algorithm: &str,
                iterations: usize,
                seed: u64,
                approx_threshold: usize,
            ) -> PyResult<Py<PyDict>> {
                ops::py_layout(py, &self.inner, algorithm, iterations, seed, approx_threshold)
            }

            #[pyo3(signature = (max_nodes=1000, max_edges=5000, strategy="degree"))]
            fn sample_for_viz(
                &self,
                py: Python<'_>,
                max_nodes: usize,
                max_edges: usize,
                strategy: &str,
            ) -> PyResult<Py<PyDict>> {
                ops::py_sample(py, &self.inner, max_nodes, max_edges, strategy)
            }

            #[pyo3(signature = (max_nodes=1000, max_edges=5000, focus_node=None))]
            fn lod_select(
                &self,
                py: Python<'_>,
                max_nodes: usize,
                max_edges: usize,
                focus_node: Option<i64>,
            ) -> PyResult<Py<PyDict>> {
                ops::py_lod_select(py, &self.inner, max_nodes, max_edges, focus_node)
            }

            #[pyo3(signature = (max_iter=12))]
            fn aggregate_communities(
                &self,
                py: Python<'_>,
                max_iter: usize,
            ) -> PyResult<Py<PyDict>> {
                ops::py_aggregate_communities(py, &self.inner, max_iter)
            }
        }
    };
}

/// Rust-owned mutable graph exposed to Python.
#[pyclass(module = "kerngraph._kerngraph")]
pub struct NativeMutableGraph {
    pub inner: MutableGraph,
}

impl_graph_pymethods!(NativeMutableGraph, {
    #[new]
    #[pyo3(signature = (num_nodes=0, directed=false))]
    fn new(num_nodes: usize, directed: bool) -> PyResult<Self> {
        let inner = MutableGraph::new(num_nodes, directed).map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    fn add_node(&mut self) -> PyResult<u32> {
        self.inner
            .add_node()
            .map(|n| n.as_u32())
            .map_err(graph_err_to_py)
    }

    fn ensure_node(&mut self, node: i64) -> PyResult<()> {
        self.inner
            .ensure_node(py_to_node_id(node)?)
            .map_err(graph_err_to_py)
    }

    #[pyo3(signature = (u, v, weight=None))]
    fn add_edge(&mut self, u: i64, v: i64, weight: Option<f64>) -> PyResult<bool> {
        let uid = py_to_node_id(u)?;
        let vid = py_to_node_id(v)?;
        self.inner
            .add_edge(uid, vid, weight)
            .map_err(graph_err_to_py)
    }

    #[pyo3(signature = (edges, weights=None))]
    fn add_edges_from(
        &mut self,
        py: Python<'_>,
        edges: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        match extract_edges(py, edges, weights)? {
            ExtractedEdges::Unweighted(list) => py
                .detach(|| self.inner.add_edges_from(list))
                .map_err(graph_err_to_py),
            ExtractedEdges::Weighted(list) => py
                .detach(|| self.inner.add_weighted_edges_from(list))
                .map_err(graph_err_to_py),
        }
    }

    #[pyo3(signature = (srcs, dsts, weights=None))]
    fn add_edges_from_arrays(
        &mut self,
        py: Python<'_>,
        srcs: &Bound<'_, PyAny>,
        dsts: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        match extract_edge_arrays(py, srcs, dsts, weights)? {
            ExtractedEdges::Unweighted(list) => py
                .detach(|| self.inner.add_edges_from(list))
                .map_err(graph_err_to_py),
            ExtractedEdges::Weighted(list) => py
                .detach(|| self.inner.add_weighted_edges_from(list))
                .map_err(graph_err_to_py),
        }
    }

    fn clear(&mut self) {
        self.inner = MutableGraph::empty(self.inner.is_directed());
    }

    fn remove_edge(&mut self, u: i64, v: i64) -> PyResult<()> {
        self.inner
            .remove_edge(py_to_node_id(u)?, py_to_node_id(v)?)
            .map_err(graph_err_to_py)
    }

    fn remove_node(&mut self, u: i64) -> PyResult<()> {
        self.inner
            .remove_node(py_to_node_id(u)?)
            .map_err(graph_err_to_py)
    }

    fn set_node_property(
        &mut self,
        node: i64,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let u = py_to_node_id(node)?;
        let val = py_to_property_value(value)?;
        self.inner
            .set_node_property(u, key, val)
            .map_err(graph_err_to_py)
    }

    fn get_node_property(&self, py: Python<'_>, node: i64, key: &str) -> PyResult<Py<PyAny>> {
        let u = py_to_node_id(node)?;
        match self.inner.node_property(u, key) {
            Some(v) => property_value_to_py(py, v),
            None => Ok(py.None()),
        }
    }

    fn compact(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let stats = py.detach(|| self.inner.compact());
        let d = PyDict::new(py);
        d.set_item("tombstones_removed", stats.tombstones_removed)?;
        d.set_item("bytes_before", stats.bytes_before)?;
        d.set_item("bytes_after", stats.bytes_after)?;
        Ok(d.unbind())
    }

    fn to_csr(&self, py: Python<'_>) -> NativeCsrGraph {
        let inner = py.detach(|| self.inner.to_csr());
        NativeCsrGraph { inner }
    }

    #[pyo3(signature = (ops_list, wal_path=None))]
    fn apply_transaction(
        &mut self,
        ops_list: Vec<Bound<'_, PyAny>>,
        wal_path: Option<PathBuf>,
    ) -> PyResult<()> {
        let mut tx = if let Some(ref wp) = wal_path {
            GraphTransaction::with_wal(&mut self.inner, wp)
        } else {
            GraphTransaction::begin(&mut self.inner)
        };

        for item in ops_list {
            let tup: Vec<Bound<'_, PyAny>> = item.extract()?;
            if tup.is_empty() {
                return Err(PyValueError::new_err("empty transaction op"));
            }
            let op_name: String = tup[0].extract()?;
            match op_name.as_str() {
                "add_node" => {
                    let u = py_to_node_id(tup[1].extract::<i64>()?)?;
                    tx.add_node(u);
                }
                "add_edge" => {
                    let u = py_to_node_id(tup[1].extract::<i64>()?)?;
                    let v = py_to_node_id(tup[2].extract::<i64>()?)?;
                    let w: Option<f64> = if tup.len() > 3 {
                        tup[3].extract()?
                    } else {
                        None
                    };
                    tx.add_edge(u, v, w);
                }
                "remove_edge" => {
                    let u = py_to_node_id(tup[1].extract::<i64>()?)?;
                    let v = py_to_node_id(tup[2].extract::<i64>()?)?;
                    tx.remove_edge(u, v);
                }
                "remove_node" => {
                    let u = py_to_node_id(tup[1].extract::<i64>()?)?;
                    tx.remove_node(u);
                }
                "set_node_property" => {
                    let u = py_to_node_id(tup[1].extract::<i64>()?)?;
                    let key: String = tup[2].extract()?;
                    let val = py_to_property_value(&tup[3])?;
                    tx.set_node_property(u, key, val);
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported transaction op '{op_name}'"
                    )))
                }
            }
        }
        tx.commit().map_err(storage_err_to_py)
    }

    fn replay_wal(&mut self, wal_path: PathBuf) -> PyResult<usize> {
        replay_wal(&wal_path, &mut self.inner).map_err(storage_err_to_py)
    }

    #[pyo3(signature = (path, labels_blob=None, policy="strict"))]
    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        labels_blob: Option<&[u8]>,
        policy: &str,
    ) -> PyResult<()> {
        let meta = snapshot_metadata_json(&self.inner, policy);
        let blob_owned = labels_blob.map(|b| b.to_vec());
        py.detach(|| save_mutable(&path, &self.inner, &meta, blob_owned.as_deref()))
            .map_err(storage_err_to_py)
    }
});

/// Immutable Compressed Sparse Row (CSR) graph exposed to Python.
#[pyclass(module = "kerngraph._kerngraph")]
pub struct NativeCsrGraph {
    pub inner: CsrGraph,
}

impl_graph_pymethods!(NativeCsrGraph, {
    #[staticmethod]
    #[pyo3(signature = (num_nodes, directed, edges, weights=None))]
    fn from_edges(
        py: Python<'_>,
        num_nodes: usize,
        directed: bool,
        edges: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = match extract_edges(py, edges, weights)? {
            ExtractedEdges::Unweighted(list) => {
                py.detach(|| CsrGraph::from_edges(num_nodes, directed, &list, None))
            }
            ExtractedEdges::Weighted(list) => {
                let pairs: Vec<(NodeId, NodeId)> =
                    list.iter().map(|&(u, v, _)| (u, v)).collect();
                let ws: Vec<f64> = list.iter().map(|&(_, _, w)| w).collect();
                py.detach(|| CsrGraph::from_edges(num_nodes, directed, &pairs, Some(&ws)))
            }
        }
        .map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (num_nodes, directed, offsets, destinations, weights=None))]
    fn from_csr_arrays(
        py: Python<'_>,
        num_nodes: usize,
        directed: bool,
        offsets: &Bound<'_, PyAny>,
        destinations: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let offs = extract_1d_usize(py, offsets)?;
        let dsts = extract_1d_node_ids(py, destinations)?;
        let ws = extract_1d_weights(py, weights)?;
        let num_edges = if directed {
            dsts.len()
        } else {
            let mut self_loops = 0usize;
            for u in 0..num_nodes.min(offs.len().saturating_sub(1)) {
                for &d in &dsts[offs[u]..offs[u + 1]] {
                    if d.as_usize() == u {
                        self_loops += 1;
                    }
                }
            }
            (dsts.len() + self_loops) / 2
        };
        let props = TypedPropertyStore::new(num_nodes);
        let inner = py
            .detach(|| CsrGraph::from_parts(directed, num_nodes, num_edges, offs, dsts, ws, props))
            .map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    fn offsets(&self) -> Vec<usize> {
        self.inner.offsets().to_vec()
    }

    fn destinations(&self) -> Vec<u32> {
        self.inner
            .destinations()
            .iter()
            .map(|n| n.as_u32())
            .collect()
    }

    fn weights(&self) -> Option<Vec<f64>> {
        self.inner.weights().map(|w| w.to_vec())
    }

    fn reverse_csr(&self, py: Python<'_>) -> Self {
        let rev = py.detach(|| self.inner.reverse_csr());
        Self { inner: rev }
    }

    fn get_node_property(&self, py: Python<'_>, node: i64, key: &str) -> PyResult<Py<PyAny>> {
        let u = py_to_node_id(node)?;
        match self
            .inner
            .node_properties()
            .and_then(|p| p.get(key, u.as_usize()))
        {
            Some(v) => property_value_to_py(py, v),
            None => Ok(py.None()),
        }
    }

    #[pyo3(signature = (path, labels_blob=None, policy="strict"))]
    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        labels_blob: Option<&[u8]>,
        policy: &str,
    ) -> PyResult<()> {
        let meta = snapshot_metadata_json(&self.inner, policy);
        let blob_owned = labels_blob.map(|b| b.to_vec());
        py.detach(|| save_csr(&path, &self.inner, &meta, blob_owned.as_deref()))
            .map_err(storage_err_to_py)
    }
});

/// Read-only memory-mapped CSR graph exposed to Python.
#[pyclass(module = "kerngraph._kerngraph")]
pub struct NativeMmapGraph {
    pub inner: MmapCsrGraph,
}

impl_graph_pymethods!(NativeMmapGraph, {
    #[getter]
    fn mapped_bytes(&self) -> usize {
        self.inner.mapped_bytes()
    }

    #[getter]
    fn is_zero_copy_aligned(&self) -> bool {
        self.inner.is_zero_copy_aligned()
    }
});

/// Rust-owned mutable multigraph exposed to Python.
#[pyclass(module = "kerngraph._kerngraph")]
pub struct NativeMultiGraph {
    pub inner: MutableMultiGraph,
}

impl_graph_pymethods!(NativeMultiGraph, {
    #[new]
    #[pyo3(signature = (num_nodes=0, directed=false))]
    fn new(num_nodes: usize, directed: bool) -> PyResult<Self> {
        let inner = MutableMultiGraph::new(num_nodes, directed).map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    fn add_node(&mut self) -> PyResult<u32> {
        self.inner
            .add_node()
            .map(|n| n.as_u32())
            .map_err(graph_err_to_py)
    }

    fn ensure_node(&mut self, node: i64) -> PyResult<()> {
        self.inner
            .ensure_node(py_to_node_id(node)?)
            .map_err(graph_err_to_py)
    }

    #[pyo3(signature = (u, v, key=None, weight=None))]
    fn add_edge_key(
        &mut self,
        u: i64,
        v: i64,
        key: Option<u32>,
        weight: Option<f64>,
    ) -> PyResult<u32> {
        self.inner
            .add_edge_with_key(py_to_node_id(u)?, py_to_node_id(v)?, key, weight)
            .map_err(graph_err_to_py)
    }

    #[pyo3(signature = (u, v, key=None))]
    fn remove_edge_key(&mut self, u: i64, v: i64, key: Option<u32>) -> PyResult<()> {
        self.inner
            .remove_edge_key(py_to_node_id(u)?, py_to_node_id(v)?, key)
            .map_err(graph_err_to_py)
    }

    fn remove_node(&mut self, node: i64) -> PyResult<()> {
        self.inner
            .remove_node(py_to_node_id(node)?)
            .map_err(graph_err_to_py)
    }

    fn edge_keys(&self, u: i64, v: i64) -> PyResult<Vec<u32>> {
        Ok(self.inner.edge_keys(py_to_node_id(u)?, py_to_node_id(v)?))
    }

    fn has_edge_key(&self, u: i64, v: i64, key: u32) -> PyResult<bool> {
        Ok(self
            .inner
            .has_edge_key(py_to_node_id(u)?, py_to_node_id(v)?, key))
    }

    fn edge_weight_key(&self, u: i64, v: i64, key: u32) -> PyResult<Option<f64>> {
        Ok(self
            .inner
            .edge_weight_key(py_to_node_id(u)?, py_to_node_id(v)?, key))
    }

    fn edges_with_keys(&self) -> Vec<(u32, u32, u32, f64)> {
        self.inner
            .edges_with_keys()
            .into_iter()
            .map(|(u, v, k, w)| (u.as_u32(), v.as_u32(), k, w))
            .collect()
    }

    fn set_node_property(
        &mut self,
        node: i64,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let u = py_to_node_id(node)?;
        let val = py_to_property_value(value)?;
        self.inner
            .set_node_property(u, key, val)
            .map_err(graph_err_to_py)
    }

    fn get_node_property(&self, py: Python<'_>, node: i64, key: &str) -> PyResult<Py<PyAny>> {
        let u = py_to_node_id(node)?;
        match self.inner.node_property(u, key) {
            Some(v) => property_value_to_py(py, v),
            None => Ok(py.None()),
        }
    }

    fn clear(&mut self) {
        self.inner = MutableMultiGraph::empty(self.inner.is_directed());
    }

    fn to_simple_csr(&self, py: Python<'_>) -> NativeCsrGraph {
        let inner = py.detach(|| self.inner.to_simple_csr());
        NativeCsrGraph { inner }
    }

    #[pyo3(signature = (path, labels_blob=None, policy="strict"))]
    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        labels_blob: Option<&[u8]>,
        policy: &str,
    ) -> PyResult<()> {
        let meta = snapshot_metadata_json(&self.inner, policy);
        let blob_owned = labels_blob.map(|b| b.to_vec());
        py.detach(|| save_multigraph(&path, &self.inner, &meta, blob_owned.as_deref()))
            .map_err(storage_err_to_py)
    }
});

/// Loads a `.kg` snapshot file either into memory (`mmap=False`) or as read-only mmap (`mmap=True`).
#[pyfunction]
#[pyo3(signature = (path, mmap=false, verify_checksum=true))]
fn load_snapshot_native(
    py: Python<'_>,
    path: PathBuf,
    mmap: bool,
    verify_checksum: bool,
) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    if mmap {
        let mm = py
            .detach(|| MmapCsrGraph::open(&path, verify_checksum))
            .map_err(storage_err_to_py)?;
        let labels_py = match mm.labels_blob() {
            Some(blob) => PyBytes::new(py, blob).into_any().unbind(),
            None => py.None(),
        };
        let py_obj = Py::new(py, NativeMmapGraph { inner: mm })?;
        result.set_item("kind", "mmap")?;
        result.set_item("graph", py_obj)?;
        result.set_item("metadata", "{}")?;
        result.set_item("labels_blob", labels_py)?;
        return Ok(result.unbind());
    }

    let loaded = py
        .detach(|| load_snapshot(&path))
        .map_err(storage_err_to_py)?;
    match loaded {
        LoadedGraph::Csr {
            graph,
            metadata,
            labels_blob,
        } => {
            let py_obj = Py::new(py, NativeCsrGraph { inner: graph })?;
            result.set_item("kind", "csr")?;
            result.set_item("graph", py_obj)?;
            result.set_item("metadata", metadata)?;
            if let Some(blob) = labels_blob {
                result.set_item("labels_blob", PyBytes::new(py, &blob))?;
            } else {
                result.set_item("labels_blob", py.None())?;
            }
        }
        LoadedGraph::Mutable {
            graph,
            metadata,
            labels_blob,
        } => {
            let py_obj = Py::new(py, NativeMutableGraph { inner: graph })?;
            result.set_item("kind", "mutable")?;
            result.set_item("graph", py_obj)?;
            result.set_item("metadata", metadata)?;
            if let Some(blob) = labels_blob {
                result.set_item("labels_blob", PyBytes::new(py, &blob))?;
            } else {
                result.set_item("labels_blob", py.None())?;
            }
        }
        LoadedGraph::Multi {
            graph,
            metadata,
            labels_blob,
        } => {
            let py_obj = Py::new(py, NativeMultiGraph { inner: graph })?;
            result.set_item("kind", "multi")?;
            result.set_item("graph", py_obj)?;
            result.set_item("metadata", metadata)?;
            if let Some(blob) = labels_blob {
                result.set_item("labels_blob", PyBytes::new(py, &blob))?;
            } else {
                result.set_item("labels_blob", py.None())?;
            }
        }
    }
    Ok(result.unbind())
}

#[pyfunction]
#[pyo3(signature = (xs, ys, edges, strength=0.6))]
fn edge_bundle_controls_native(
    xs: Vec<f64>,
    ys: Vec<f64>,
    edges: Vec<(usize, usize)>,
    strength: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    ops::py_edge_bundle_controls(&xs, &ys, &edges, strength)
}

#[pyfunction]
#[pyo3(signature = (path, directed=false, has_header=true))]
fn import_csv_native(
    py: Python<'_>,
    path: PathBuf,
    directed: bool,
    has_header: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| import_csv(&path, directed, has_header))
        .map_err(storage_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
fn import_json_native(py: Python<'_>, path: PathBuf) -> PyResult<NativeCsrGraph> {
    let inner = py
        .detach(|| import_json(&path))
        .map_err(storage_err_to_py)?;
    Ok(NativeCsrGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (path, directed=false))]
fn import_edgelist_native(
    py: Python<'_>,
    path: PathBuf,
    directed: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| import_edgelist(&path, directed))
        .map_err(storage_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (path, directed=false))]
fn import_edgelist_labelled_native(
    py: Python<'_>,
    path: PathBuf,
    directed: bool,
) -> PyResult<(NativeMutableGraph, Vec<String>)> {
    let (inner, labels) = py
        .detach(|| import_edgelist_labelled(&path, directed))
        .map_err(storage_err_to_py)?;
    Ok((NativeMutableGraph { inner }, labels))
}

#[pyfunction]
fn import_graphml_native(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(NativeMutableGraph, Vec<String>)> {
    let (inner, labels) = py
        .detach(|| import_graphml(&path))
        .map_err(storage_err_to_py)?;
    Ok((NativeMutableGraph { inner }, labels))
}

#[pyfunction]
fn import_pajek_native(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(NativeMutableGraph, Vec<String>)> {
    let (inner, labels) = py
        .detach(|| import_pajek(&path))
        .map_err(storage_err_to_py)?;
    Ok((NativeMutableGraph { inner }, labels))
}

enum NativeGraphBorrow<'py> {
    Mutable(PyRef<'py, NativeMutableGraph>),
    Csr(PyRef<'py, NativeCsrGraph>),
    Mmap(PyRef<'py, NativeMmapGraph>),
    Multi(PyRef<'py, NativeMultiGraph>),
}

impl<'py> NativeGraphBorrow<'py> {
    fn extract_any(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(g) = obj.extract::<PyRef<'py, NativeMutableGraph>>() {
            return Ok(Self::Mutable(g));
        }
        if let Ok(g) = obj.extract::<PyRef<'py, NativeCsrGraph>>() {
            return Ok(Self::Csr(g));
        }
        if let Ok(g) = obj.extract::<PyRef<'py, NativeMmapGraph>>() {
            return Ok(Self::Mmap(g));
        }
        if let Ok(g) = obj.extract::<PyRef<'py, NativeMultiGraph>>() {
            return Ok(Self::Multi(g));
        }
        Err(PyValueError::new_err(
            "expected NativeMutableGraph, NativeCsrGraph, NativeMmapGraph, or NativeMultiGraph",
        ))
    }
}

macro_rules! dispatch_binary_op {
    ($g1:expr, $g2:expr, $op:ident) => {
        match ($g1, $g2) {
            (NativeGraphBorrow::Mutable(a), NativeGraphBorrow::Mutable(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Mutable(a), NativeGraphBorrow::Csr(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Mutable(a), NativeGraphBorrow::Mmap(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Mutable(a), NativeGraphBorrow::Multi(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Csr(a), NativeGraphBorrow::Mutable(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Csr(a), NativeGraphBorrow::Csr(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Csr(a), NativeGraphBorrow::Mmap(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Csr(a), NativeGraphBorrow::Multi(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Mmap(a), NativeGraphBorrow::Mutable(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Mmap(a), NativeGraphBorrow::Csr(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Mmap(a), NativeGraphBorrow::Mmap(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Mmap(a), NativeGraphBorrow::Multi(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Multi(a), NativeGraphBorrow::Mutable(b)) => {
                $op(&a.inner, &b.inner)
            }
            (NativeGraphBorrow::Multi(a), NativeGraphBorrow::Csr(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Multi(a), NativeGraphBorrow::Mmap(b)) => $op(&a.inner, &b.inner),
            (NativeGraphBorrow::Multi(a), NativeGraphBorrow::Multi(b)) => {
                $op(&a.inner, &b.inner)
            }
        }
    };
}

#[pyfunction]
fn compose_native(g1: &Bound<'_, PyAny>, g2: &Bound<'_, PyAny>) -> PyResult<NativeCsrGraph> {
    let b1 = NativeGraphBorrow::extract_any(g1)?;
    let b2 = NativeGraphBorrow::extract_any(g2)?;
    let csr = dispatch_binary_op!(b1, b2, compose_graphs).map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

#[pyfunction]
fn intersection_native(g1: &Bound<'_, PyAny>, g2: &Bound<'_, PyAny>) -> PyResult<NativeCsrGraph> {
    let b1 = NativeGraphBorrow::extract_any(g1)?;
    let b2 = NativeGraphBorrow::extract_any(g2)?;
    let csr = dispatch_binary_op!(b1, b2, intersection_graphs).map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

#[pyfunction]
fn disjoint_union_native(g1: &Bound<'_, PyAny>, g2: &Bound<'_, PyAny>) -> PyResult<NativeCsrGraph> {
    let b1 = NativeGraphBorrow::extract_any(g1)?;
    let b2 = NativeGraphBorrow::extract_any(g2)?;
    let csr = dispatch_binary_op!(b1, b2, disjoint_union_graphs).map_err(graph_err_to_py)?;
    Ok(NativeCsrGraph { inner: csr })
}

#[pyfunction]
#[pyo3(signature = (n, directed=false))]
fn gen_complete_graph(n: usize, directed: bool) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::complete_graph(n, directed).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (n, directed=false))]
fn gen_cycle_graph(n: usize, directed: bool) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::cycle_graph(n, directed).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (n, directed=false))]
fn gen_path_graph(n: usize, directed: bool) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::path_graph(n, directed).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_star_graph(n: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::star_graph(n).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (rows, cols, periodic=false))]
fn gen_grid_2d_graph(rows: usize, cols: usize, periodic: bool) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::grid_2d_graph(rows, cols, periodic).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (n, p, seed=42, directed=false))]
fn gen_erdos_renyi_graph(
    py: Python<'_>,
    n: usize,
    p: f64,
    seed: u64,
    directed: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::erdos_renyi_graph(n, p, seed, directed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (n, m, seed=42, directed=false))]
fn gen_gnm_random_graph(
    py: Python<'_>,
    n: usize,
    m: usize,
    seed: u64,
    directed: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::gnm_random_graph(n, m, seed, directed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (n, m, seed=42))]
fn gen_barabasi_albert_graph(
    py: Python<'_>,
    n: usize,
    m: usize,
    seed: u64,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::barabasi_albert_graph(n, m, seed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (n, k, p, seed=42))]
fn gen_watts_strogatz_graph(
    py: Python<'_>,
    n: usize,
    k: usize,
    p: f64,
    seed: u64,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::watts_strogatz_graph(n, k, p, seed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (sizes, probs, seed=42, directed=false))]
fn gen_stochastic_block_model(
    py: Python<'_>,
    sizes: Vec<usize>,
    probs: Vec<Vec<f64>>,
    seed: u64,
    directed: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::stochastic_block_model(&sizes, &probs, seed, directed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
fn gen_karate_club_graph() -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::karate_club_graph().map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_hypercube_graph(n: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::hypercube_graph(n).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_ladder_graph(n: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::ladder_graph(n).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_wheel_graph(n: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::wheel_graph(n).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_barbell_graph(m1: usize, m2: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::barbell_graph(m1, m2).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_lollipop_graph(m: usize, n: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::lollipop_graph(m, n).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_balanced_tree(r: usize, h: usize) -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::balanced_tree(r, h).map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
fn gen_petersen_graph() -> PyResult<NativeMutableGraph> {
    Ok(NativeMutableGraph {
        inner: generators::petersen_graph().map_err(graph_err_to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (deg_sequence, seed=42))]
fn gen_configuration_model(
    py: Python<'_>,
    deg_sequence: Vec<usize>,
    seed: u64,
) -> PyResult<NativeMultiGraph> {
    let inner = py
        .detach(|| generators::configuration_model(&deg_sequence, seed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMultiGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (weights, seed=42, selfloops=false))]
fn gen_expected_degree_graph(
    py: Python<'_>,
    weights: Vec<f64>,
    seed: u64,
    selfloops: bool,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::expected_degree_graph(&weights, seed, selfloops))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (d, n, seed=42))]
fn gen_random_regular_graph(
    py: Python<'_>,
    d: usize,
    n: usize,
    seed: u64,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::random_regular_graph(d, n, seed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pyfunction]
#[pyo3(signature = (n, m, p, seed=42))]
fn gen_powerlaw_cluster_graph(
    py: Python<'_>,
    n: usize,
    m: usize,
    p: f64,
    seed: u64,
) -> PyResult<NativeMutableGraph> {
    let inner = py
        .detach(|| generators::powerlaw_cluster_graph(n, m, p, seed))
        .map_err(graph_err_to_py)?;
    Ok(NativeMutableGraph { inner })
}

#[pymodule]
fn _kerngraph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeMutableGraph>()?;
    m.add_class::<NativeCsrGraph>()?;
    m.add_class::<NativeMmapGraph>()?;
    m.add_class::<NativeMultiGraph>()?;
    m.add_function(wrap_pyfunction!(load_snapshot_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_csv_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_json_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_edgelist_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_edgelist_labelled_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_graphml_native, m)?)?;
    m.add_function(wrap_pyfunction!(import_pajek_native, m)?)?;
    m.add_function(wrap_pyfunction!(edge_bundle_controls_native, m)?)?;
    m.add_function(wrap_pyfunction!(compose_native, m)?)?;
    m.add_function(wrap_pyfunction!(intersection_native, m)?)?;
    m.add_function(wrap_pyfunction!(disjoint_union_native, m)?)?;
    m.add_function(wrap_pyfunction!(gen_complete_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_cycle_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_path_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_star_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_grid_2d_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_erdos_renyi_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_gnm_random_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_barabasi_albert_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_watts_strogatz_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_stochastic_block_model, m)?)?;
    m.add_function(wrap_pyfunction!(gen_karate_club_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_hypercube_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_ladder_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_wheel_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_barbell_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_lollipop_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_balanced_tree, m)?)?;
    m.add_function(wrap_pyfunction!(gen_petersen_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_configuration_model, m)?)?;
    m.add_function(wrap_pyfunction!(gen_expected_degree_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_random_regular_graph, m)?)?;
    m.add_function(wrap_pyfunction!(gen_powerlaw_cluster_graph, m)?)?;
    Ok(())
}
