# KernGraph Architecture

## System Layers

```text
PYTHON APPLICATION -> kerngraph (Python API) -> kerngraph._kerngraph (PyO3)
    -> kerngraph-core (Storage, GraphView, Workspaces, Algorithms)
    -> kerngraph-storage (.kg Binary Format, MmapCsrGraph, Transactions/WAL)
    -> kerngraph-query (AST, Validator, Planner, Executor)
    -> kerngraph-viz (Layouts, Sampling, Community Aggregation, LOD)
```

## Core Design Decisions

1. **Compact 32-bit Identifiers (`NodeId(u32)`, `EdgeId(u32)`)**: Halves topology pointer/index footprint on 64-bit platforms compared to 64-bit integers or Python object references. `u32::MAX` serves as a tombstone sentinel.
2. **Dual Storage Model**:
   - `MutableGraph` supports dynamic node/edge insertion, deletion with tombstones on high-degree adjacency lists, and `compact()` to reclaim memory.
   - `CsrGraph` packs topology into contiguous `offsets` and `destinations` arrays for sequential cache-friendly traversal.
3. **Lazy Properties and Weights**: Unweighted graphs allocate `None` for weight vectors. `TypedPropertyStore` allocates columns only when a property key is written.
4. **Unified `GraphView` Trait**: `MutableGraph`, `CsrGraph`, and `MmapCsrGraph` all implement `GraphView`, allowing algorithms, queries, and layouts to run directly against any representation without copying.
5. **GIL-Free Execution**: Heavy construction, CSR conversion, persistence, querying, layouts, and algorithms release the Python GIL via `py.detach(...)`.
6. **Partition-Ready Foundation**: `PartitionMetadata` lives outside `MutableGraph` so single-machine execution incurs no distributed overhead while preparing for future multi-machine partitioning (`kerngraph-distributed`, planned after single-machine benchmarks stabilize).
