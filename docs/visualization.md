# Visualization Architecture

`kerngraph-viz` separates layout computation and large-graph preprocessing (pure Rust) from rendering backends (optional Python adapters):

- **Layouts**: `force` / `fruchterman_reingold` (exact O(V^2 + E) below `approx_threshold`, spatial-grid O(V + E) approximation above, recorded via `metadata["is_approximate"]`), `spring`, `circular`, `spectral`, `hierarchical`, and `community`.
- **Large-Graph Preprocessing**:
  - `sample_for_viz`: degree-weighted, snowball BFS, or uniform sampling preserving original `NodeId` identity.
  - `aggregate_communities`: label-propagation supernodes and weighted super-edges for overview rendering.
  - `lod_select`: degree backbone or local neighborhood focus selection.
- **Renderers**: Optional `plotly`, `matplotlib`, `graphviz`, and a dependency-free interactive HTML5 Canvas explorer.
