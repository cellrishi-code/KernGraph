# Changelog

## 0.3.1

### Packaging & Release Metadata
- Bumped the Python package and Rust workspace versions to 0.3.1.
- Corrected the published package author metadata to Rishi Gupta.
- This patch release contains packaging and metadata updates; it does not introduce new runtime API changes.

## 0.3.0

### Python API & NetworkX Compatibility
- Improved NetworkX-style graph construction, graph metadata, and live node/edge attribute views, including mutable attribute proxies and edge lookup behavior.
- Added or exposed `GraphProtocol` and extension-module type stubs for improved static typing and editor support.
- Expanded shortest-path APIs with Bellman–Ford and all-pairs shortest-path lengths.

### Persistence & Interoperability
- Improved labelled graph persistence so node labels and graph data can be restored from snapshots, including memory-mapped loading and conversion to labelled graphs.
- Added Polars and Apache Arrow edge-list adapters alongside the existing Pandas and SciPy sparse interoperability.
- Improved NumPy result buffers for writable array access with less avoidable copying.

### Visualization
- Enhanced the standalone HTML graph explorer with node search, hover tooltips, selection, neighborhood highlighting, improved pan/zoom interactions, and directed-edge rendering.

---
## 0.2.0

### Packaging, Distribution & Documentation
- Added `py.typed` PEP 561 marker and `kg.show_versions()` diagnostic helper.
- Updated `pyproject.toml` with `[project.urls]`, `pydata` (`numpy`, `scipy`, `pandas`) and `all` extras, Python 3.10–3.14 classifiers, and clean `sdist` exclusions.
- Upgraded `.github/workflows/ci.yml` and `.github/workflows/wheels.yml` for cross-platform wheel builds (Linux manylinux, Windows, macOS Intel & Apple Silicon + sdist), wheel smoke tests, GitHub Release attachments, and PyPI Trusted Publishing.
- Updated `README.md` with complete installation, graph selection, and workflow documentation plus `examples/networkx_workflow.py`.

### Everyday NetworkX Parity & Algorithms
- Added lazy NetworkX-style views (`NodeView`, `EdgeView`, `AdjacencyView`, `NeighborDict`, `DegreeView`), subscript indexing (`G[u][v]`), `DiGraph` helpers (`predecessors`, `successors`, `in_edges`, `out_edges`, `reverse`), and lifecycle/conversion methods (`copy`, `clear`, `clear_edges`, `to_directed`, `to_undirected`, `to_indexed`, `relabel_nodes`).
- Added link prediction (`common_neighbors`, `jaccard_coefficient`, `adamic_adar_index`, `resource_allocation_index`, `preferential_attachment`).
- Added `hits`, `eigenvector_centrality`, `katz_centrality`, `harmonic_centrality`, and `edge_betweenness_centrality`.
- Added `has_path`, `single_source_shortest_path_length`, Yen's `k_shortest_paths`, `all_simple_paths`, s-t `minimum_cut`, Hopcroft-Karp `bipartite_maximum_matching`, `dag_ancestors`, `dag_descendants`, `dag_transitive_reduction`, and `lexicographical_topological_sort`.
- Added `greedy_color`, `condensation`, `is_tree`, `is_forest`, `is_eulerian`, `has_eulerian_path`, `eulerian_circuit`, and graph operators (`compose`, `union`, `intersection`, `disjoint_union`, `complement`).
- Added 11 pure-Rust graph generators (`complete_graph`, `cycle_graph`, `path_graph`, `star_graph`, `grid_2d_graph`, `erdos_renyi_graph`, `gnm_random_graph`, `barabasi_albert_graph`, `watts_strogatz_graph`, `stochastic_block_model`, `karate_club_graph`).
- Added EdgeList & GraphML native I/O, `from_pandas_edgelist` / `to_pandas_edgelist`, `from_scipy_sparse_array` / `to_scipy_sparse_array`, and fast `add_edges_from_arrays` / `from_csr_arrays` ingestion.

## 0.1.0 (Initial Release)

- Implemented `kerngraph-core` with `MutableGraph`, `CsrGraph`, `CompactBitset`, `TypedPropertyStore`, reusable algorithm workspaces, and `MemoryReport`.
- Implemented Rust algorithms: BFS, DFS, unweighted shortest path, Dijkstra, Bellman-Ford, connected/weakly/strongly connected components, PageRank (sequential & Rayon parallel), degree/closeness/betweenness centrality, Kruskal & Prim MST, topological sort, cycle detection, clustering coefficients, bridges, and articulation points.
- Implemented `kerngraph-storage` with versioned `.kg` snapshots, CRC32 validation, `MmapCsrGraph`, and atomic `GraphTransaction` with optional WAL.
- Implemented `kerngraph-query` with query validation, planning, early termination, aggregations, and subgraph extraction.
- Implemented `kerngraph-viz` with 7 Rust layouts and sampling/LOD/community aggregation preprocessing.
- Implemented `kerngraph-python` PyO3 bindings and Python `Graph`, `DiGraph`, `IndexedGraph`, `CsrGraph`, `MmapGraph`, `compat`, `query`, and `visualization` modules.
