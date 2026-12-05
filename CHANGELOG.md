# Changelog

## 0.1.0 (Initial Release)

- Implemented `kerngraph-core` with `MutableGraph`, `CsrGraph`, `CompactBitset`, `TypedPropertyStore`, reusable algorithm workspaces, and `MemoryReport`.
- Implemented Rust algorithms: BFS, DFS, unweighted shortest path, Dijkstra, Bellman-Ford, connected/weakly/strongly connected components, PageRank (sequential & Rayon parallel), degree/closeness/betweenness centrality, Kruskal & Prim MST, topological sort, cycle detection, clustering coefficients, bridges, and articulation points.
- Implemented `kerngraph-storage` with versioned `.kg` snapshots, CRC32 validation, `MmapCsrGraph`, and atomic `GraphTransaction` with optional WAL.
- Implemented `kerngraph-query` with query validation, planning, early termination, aggregations, and subgraph extraction.
- Implemented `kerngraph-viz` with 7 Rust layouts and sampling/LOD/community aggregation preprocessing.
- Implemented `kerngraph-python` PyO3 bindings and Python `Graph`, `DiGraph`, `IndexedGraph`, `CsrGraph`, `MmapGraph`, `compat`, `query`, and `visualization` modules.
