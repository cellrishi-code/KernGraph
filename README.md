# KernGraph

<p align="center">
  <img src="assets/kerngraph-logo.webp" alt="KernGraph logo" width="160">
</p>

<p align="center"><strong>The Python Graph Engine, Powered by Rust.</strong></p>

KernGraph is a modular, memory-efficient graph computing and analytics library for Python. It exposes a familiar Python API inspired by NetworkX while storing graph topology and executing algorithms, queries, persistence, and graph layouts in compiled Rust via PyO3.

## Architecture Overview

KernGraph separates the pure-Rust computation and storage subsystems from Python bindings:

- `kerngraph-core`: Independent Rust graph engine (`NodeId(u32)`, `MutableGraph`, `CsrGraph`, `CompactBitset`, lazy `TypedPropertyStore`, reusable algorithm workspaces, `MemoryReport`, and single-threaded + Rayon parallel algorithms). Zero Python dependencies.
- `kerngraph-storage`: Versioned `.kg` binary persistence with IEEE CRC32 validation, atomic writes, read-only memory-mapped CSR (`MmapCsrGraph`), and atomic transactions with optional Write-Ahead Logging (WAL).
- `kerngraph-query`: Declarative query AST, validator, planner (`IndexedNodeLookup`, `FullNodeScan`, `EarlyTermination`), and Rust execution engine.
- `kerngraph-viz`: Pure-Rust graph layout algorithms (Force-directed / Fruchterman-Reingold with spatial grid approximation for large graphs, Spring, Circular, Spectral, Hierarchical, Community) and large-graph preprocessing (sampling, community aggregation, level-of-detail selection, edge bundling controls).
- `kerngraph-python`: PyO3 bindings releasing the GIL (`py.detach`) for heavy construction, I/O, queries, layouts, and algorithms.

## Quickstart

```python
import kerngraph as kg

G = kg.IndexedGraph(num_nodes=100_000, directed=False)
G.add_edges_from([(i, i + 1) for i in range(99_999)])

C = G.to_csr()
print(len(C.connected_components()))
print(C.memory_report())
```

### Labelled Graphs, Queries, Persistence, and Transactions

```python
import kerngraph as kg

G = kg.Graph()
G.add_edges_from([("alice", "bob"), ("bob", "carol"), ("carol", "dave")])

# Declarative query executed in Rust
res = (
    G.query()
     .nodes()
     .where(degree__gte=2)
     .select("id", "degree")
     .execute()
)
print(res.to_dicts())

# Atomic transaction
with G.transaction() as tx:
    tx.add_edge("dave", "eve")

# Versioned binary snapshot & memory-mapped loading
G.save("network.kg")
M = kg.load("network.kg", mmap=True)
```

## Development & Testing

```bash
cargo test --workspace
maturin develop --release
pytest
```

See [docs/architecture.md](docs/architecture.md) for detailed design documentation.
