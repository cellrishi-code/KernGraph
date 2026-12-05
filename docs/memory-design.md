# Memory Design

## Objectives

KernGraph prioritizes memory efficiency over dynamic convenience on large graphs:

1. **Compact Identifiers**: `NodeId(u32)` and `EdgeId(u32)` use 4 bytes instead of 8-byte pointers or 28+ byte Python `int` objects.
2. **Contiguous Topology**: `CsrGraph` stores `offsets: Vec<usize>` (`8 * (V + 1)` bytes) and `destinations: Vec<NodeId>` (`4 * E` directed / `8 * E` undirected bytes).
3. **Lazy Weights & Attributes**: Unweighted graphs set `weights: None` (0 bytes). `TypedPropertyStore` creates columns only when properties are inserted.
4. **Compact Bitsets & Workspaces**: `CompactBitset` packs visited/alive flags at 1 bit per node. Algorithm workspaces (`TraversalWorkspace`, `ShortestPathWorkspace`, `CentralityWorkspace`, `ComponentWorkspace`) can be reused across repeated calls.
5. **Strict Memory Accounting**: `MemoryReport` reports exact Rust-owned heap capacities separated by component (`node_storage_bytes`, `edge_topology_bytes`, `edge_properties_bytes`, `node_attributes_bytes`, `workspace_bytes`, `total_allocated_bytes`), plus Python-side `node_labels_bytes`, `python_attributes_bytes`, and optional `process_rss_bytes` without conflating graph allocations with OS process RSS.
