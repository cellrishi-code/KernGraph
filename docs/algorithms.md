# Algorithms Reference

All algorithms execute in compiled Rust over any `GraphView` (`MutableGraph`, `CsrGraph`, `MmapCsrGraph`) with GIL release (`py.detach`):

- **Traversal**: `bfs`, `dfs` (iterative, using `CompactBitset` and `TraversalWorkspace`).
- **Shortest Paths**: `shortest_path` (unweighted BFS early-exit or Dijkstra), `dijkstra`, `bellman_ford` (with negative-cycle detection).
- **Connectivity**: `connected_components`, `weakly_connected_components` (union-find), `strongly_connected_components` (iterative Tarjan).
- **Centrality**: `pagerank` (sequential & pull-based lock-free Rayon parallel), `degree_centrality`, `closeness_centrality` (sequential & Rayon parallel), `betweenness_centrality` (unweighted/weighted Brandes, sequential & Rayon parallel).
- **Spanning Trees**: `minimum_spanning_tree(algorithm="kruskal" | "prim")`.
- **DAGs & Structure**: `topological_sort`, `has_cycle`, `clustering_coefficients`, `average_clustering`, `bridges`, `articulation_points` (iterative Tarjan).
