# KernGraph

<p align="center">
  <img src="assets/kerngraph-logo.webp" alt="KernGraph logo" width="160">
</p>

<p align="center"><strong>The Python Graph Engine, Powered by Rust.</strong></p>

<p align="center">
  <a href="https://github.com/cellrishi-code/KernGraph/actions/workflows/ci.yml"><img src="https://github.com/cellrishi-code/KernGraph/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/kerngraph/"><img src="https://img.shields.io/badge/version-0.3.1-blueviolet" alt="Version 0.3.1"></a>
  <a href="https://pypi.org/project/kerngraph/"><img src="https://img.shields.io/badge/python-3.10%20|%203.12%20|%203.13%20|%203.14-blue" alt="Python versions"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/engine-Rust%20%2B%20PyO3-orange" alt="Engine: Rust + PyO3">
</p>

**KernGraph v0.3.1** is a high-performance, memory-efficient graph analytics library for Python. It gives you a familiar NetworkX-inspired API (`Graph`, `DiGraph`, views, functional algorithms, link prediction, generators, GraphML/EdgeList, and Pandas/SciPy interop) backed by compact Compressed Sparse Row (CSR) storage, parallel Rayon execution, declarative Rust queries, and zero-copy memory mapping (`MmapGraph`).

---

## What's New in v0.3.1

Version 0.3.1 is a packaging and release-metadata update. It corrects the published package author metadata to **Rishi Gupta** and aligns the Python package and Rust workspace versions. There are no new runtime API changes in this patch release.

The feature highlights below describe the runtime capabilities introduced in v0.3.0.

## v0.3.0 Feature Highlights

Version 0.3.0 expanded KernGraph's Python ergonomics, interoperability, persistence, and visualization while keeping graph storage and computation in Rust.

- **More natural Python graph workflows:** live node/edge attribute proxies, richer graph constructors, graph metadata, and improved NetworkX-style behavior.
- **Richer persistence:** labelled graph snapshots preserve node labels and attributes across save/load, including memory-mapped loading and conversion back to labelled graphs.
- **Broader data interoperability:** import and export edge lists through Pandas, Polars, and Apache Arrow, in addition to SciPy sparse arrays.
- **More shortest-path tools:** Bellman–Ford for graphs with negative edge weights (when no reachable negative cycle invalidates shortest paths) and all-pairs shortest-path lengths.
- **Faster numerical access:** NumPy-compatible results can use writable buffers, reducing avoidable conversion overhead.
- **Stronger typing:** public `GraphProtocol` plus extension-module type stubs improve static analysis and editor support.
- **More useful visualization:** the HTML explorer supports node search, hover tooltips, selection, neighborhood highlighting, pan/zoom, and directed-edge indicators.

### v0.3.0 interoperability example

```python
import kerngraph as kg

G = kg.DiGraph(project="network-analysis")
G.add_edge("alice", "bob", weight=2.5, relation="mentor")
G.nodes["alice"]["role"] = "engineer"  # live attribute view

# Pandas edge-list interchange
edges = kg.to_pandas_edgelist(G)
G_from_pandas = kg.from_pandas_edgelist(
    edges, edge_attr="weight", create_using=kg.DiGraph
)

# Optional integrations: install polars or pyarrow to use their adapters
# polars_df = kg.to_polars_edgelist(G)
# arrow_table = kg.to_arrow_edgelist(G)

# Label- and attribute-preserving persistence
G.save("network.kg")
loaded = kg.load("network.kg")
print(loaded.nodes["alice"]["role"])

# Typed graph interface
assert isinstance(loaded, kg.GraphProtocol)
```

---
## Installation

### Standard Install (`pip`)

```bash
pip install kerngraph
```

Install optional ecosystem integrations as needed:

```bash
pip install "kerngraph[pydata]"     # NumPy + SciPy Sparse + Pandas DataFrame interop
pip install "kerngraph[compat]"     # NetworkX conversion helpers
pip install "kerngraph[viz]"        # Interactive Plotly rendering
pip install "kerngraph[matplotlib]" # Static Matplotlib rendering
pip install "kerngraph[all]"        # All optional integrations
```

### Install Directly from GitHub or Prebuilt Wheels

If installing directly from GitHub source (requires [Rust](https://rustup.rs/) >= 1.78 + a C compiler):

```bash
pip install "git+https://github.com/cellrishi-code/KernGraph.git"
```

Or download a platform wheel (`.whl`) from [GitHub Releases](https://github.com/cellrishi-code/KernGraph/releases) and install it with:

```bash
pip install kerngraph-*.whl
```

Verify your installation and detected ecosystem packages in Python:

```python
import kerngraph as kg
print(kg.show_versions())
```

---

## Choosing the Right Graph Representation

| Class | Node Labels | Best For | Memory Profile |
| :--- | :--- | :--- | :--- |
| `kg.Graph` / `kg.DiGraph` | Arbitrary hashable Python objects | Day-to-day NetworkX-style workflows, attributes, queries | Rust topology + lazy Python attrs |
| `kg.IndexedGraph` | Contiguous integers (`0..N`) | Dynamic ETL, large graphs, batch NumPy array ingestion | Pure Rust, zero label dict overhead |
| `kg.CsrGraph` | Contiguous integers (`0..N`) | Read-heavy analytics, shortest paths, parallel centrality, SciPy | Immutable compact CSR arrays |
| `kg.MmapGraph` | Contiguous integers (`0..N`) | Instant multi-process / low-RAM analytics from disk | Zero-copy memory-mapped `.kg` file |

---

## Python Quickstart

### 1. Drop-In NetworkX-Style Workflows (`Graph` / `DiGraph`)

```python
import kerngraph as kg

G = kg.Graph()
G.add_node("alice", role="engineer")
G.add_edges_from([
    ("alice", "bob", 1.5),
    ("bob", "carol", 2.0),
    ("carol", "dave"),
    ("alice", "carol"),
])

# Lazy NetworkX-compatible views & indexing
print(len(G.nodes), len(G.edges))
print(G["alice"]["bob"])          # {'weight': 1.5}
print(G.nodes["alice"])           # {'role': 'engineer'}
print(G.degree("carol"))          # 3
print(G.edges(data=True))

# Functional algorithms in Rust
pr = kg.pagerank(G)
hubs, auth = kg.hits(G)
path = kg.shortest_path(G, "alice", "dave", weight="weight")
k_paths = kg.k_shortest_paths(G, "alice", "dave", k=2, weight="weight")
colors = kg.greedy_color(G, strategy="largest_first")
```

### 2. Directed Graphs, Flows, Matching & Link Prediction

```python
import kerngraph as kg

D = kg.DiGraph()
D.add_edges_from([("s", "a", 10.0), ("s", "b", 5.0), ("a", "b", 15.0), ("a", "t", 10.0), ("b", "t", 10.0)])

print("Predecessors of b:", D.predecessors("b"))
print("Is DAG:", kg.is_directed_acyclic_graph(D))
print("Topological order:", kg.topological_sort(D))

# Dinic max-flow & s-t min-cut
flow = kg.maximum_flow_value(D, "s", "t")
cut_val, (reach, non_reach) = kg.minimum_cut(D, "s", "t")

# Link prediction on undirected graphs
K = kg.karate_club_graph()
preds = kg.adamic_adar_index(K, [(0, 33), (2, 14)])
jaccard = kg.jaccard_coefficient(K, [(0, 33), (2, 14)])

# Bipartite Hopcroft-Karp maximum matching
B = kg.Graph()
B.add_edges_from([("u1", "v1"), ("u1", "v2"), ("u2", "v2"), ("u3", "v3")])
matching = kg.bipartite_maximum_matching(B)
```

### 3. High-Scale Indexed & CSR Analytics (`IndexedGraph` + `CsrGraph`)

Use `IndexedGraph`, `CsrGraph`, `as_labelled=False` generators, and `as_numpy=True` to bypass Python dictionaries completely at scale:

```python
import numpy as np
import kerngraph as kg

# O(n + m) Batagelj-Brandes Erdos-Renyi generation directly in Rust
G = kg.erdos_renyi_graph(100_000, 0.0001, seed=42, as_labelled=False)

# Or ingest NumPy edge arrays directly without Python tuples
srcs = np.arange(0, 99_999, dtype=np.uint32)
dsts = np.arange(1, 100_000, dtype=np.uint32)
G.add_edges_from_arrays(srcs, dsts)

C = G.to_csr()
pr = C.pagerank(parallel=True, as_numpy=True)
print("PageRank shape:", pr["scores"].shape, "converged:", pr["converged"])
print(C.memory_report())
```

### 4. Persistence, Memory Mapping & Standard File Formats

```python
import kerngraph as kg

G = kg.karate_club_graph()

# Versioned binary .kg snapshot with CRC32 verification + zero-copy mmap
G.save("karate.kg")
C_mmap = kg.load("karate.kg", mmap=True)

# Standard exchange formats (NetworkX / Gephi / igraph compatible)
kg.write_graphml(G, "karate.graphml")
G_xml = kg.read_graphml("karate.graphml")

kg.write_edgelist(G, "karate.edgelist", data=True)
G_el = kg.read_edgelist("karate.edgelist")

# Fast Rust CSV and JSON I/O
G.to_csv("karate.csv")
I_csv = kg.from_csv("karate.csv")
G.to_json("karate.json")
C_json = kg.from_json("karate.json")
```

### 5. Pandas, SciPy Sparse & NetworkX Interoperability

```python
import pandas as pd
import kerngraph as kg

df = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "weight": [2.0, 4.0]})
G = kg.from_pandas_edgelist(df, edge_attr="weight", create_using=kg.DiGraph)
df_out = kg.to_pandas_edgelist(G)

# Zero-loop SciPy CSR matrix bridge
A = kg.to_scipy_sparse_array(G.to_csr())
I_back = kg.from_scipy_sparse_array(A, directed=True)

# NetworkX conversion
nx_g = kg.compat.to_networkx(G)
kg_g = kg.compat.from_networkx(nx_g)
```

### 6. Declarative Rust Queries, Transactions & Visualization

```python
import kerngraph as kg

G = kg.karate_club_graph()

# Declarative query compiled and planned in Rust
res = (
    G.query()
     .nodes()
     .where(degree__gte=10)
     .select("id", "degree")
     .order_by("degree", descending=True)
     .limit(5)
     .execute()
)
print(res.to_dicts())

# Atomic transaction with optional Write-Ahead Log (WAL)
with G.transaction(wal_path="karate.wal") as tx:
    tx.add_edge(1, 33)

# Rust layout computation + adaptive large-graph visualization
layout = G.layout(algorithm="force", iterations=60)
G.visualize(layout="force", backend="auto", output_path="karate.html")
```

---

## Architecture Overview

KernGraph separates the pure-Rust computation and storage subsystems from Python bindings:

- **`kerngraph-core`**: Independent Rust graph engine (`NodeId(u32)`, `MutableGraph`, `CsrGraph`, `CompactBitset`, lazy `TypedPropertyStore`, reusable algorithm workspaces, `MemoryReport`, generators, and single-threaded + Rayon parallel algorithms). Zero Python dependencies.
- **`kerngraph-storage`**: Versioned `.kg` binary persistence with IEEE CRC32 validation, atomic writes, read-only memory-mapped CSR (`MmapCsrGraph`), atomic WAL transactions, and fast CSV / JSON / EdgeList / GraphML I/O.
- **`kerngraph-query`**: Declarative query AST, validator, planner (`IndexedNodeLookup`, `FullNodeScan`, `EarlyTermination`), and Rust execution engine.
- **`kerngraph-viz`**: Pure-Rust layouts (`force`, `spring`, `circular`, `spectral`, `hierarchical`, `community`) and large-graph preprocessing (sampling, community aggregation, LOD selection, edge bundling).
- **`kerngraph-python`**: PyO3 bindings releasing the GIL (`py.detach`) for construction, I/O, queries, layouts, and analytics.

See [docs/architecture.md](docs/architecture.md) and [docs/algorithms.md](docs/algorithms.md) for detailed internals.

---

## Continuous Integration

<badge pill color="success">Passing</badge>

The GitHub Actions CI workflow runs automatically on pushes to `main` and on pull requests. The current pipeline validates the Rust core and builds and tests the Python package across a cross-platform matrix.

| CI job | Coverage |
| :--- | :--- |
| Rust | Stable Rust toolchain; `cargo test --workspace --exclude kerngraph-python` |
| Python package | Python 3.10, 3.12, 3.13, and 3.14 |
| Operating systems | Ubuntu, Windows, and macOS |
| Wheel validation | Builds a release wheel, installs it, and verifies the installed package and native Rust extension |
| Functional checks | Graph construction, traversal, connected components, CSR operations, and NetworkX interoperability |
| Test suite and examples | Runs the Python test suite, quickstart, and NetworkX workflow examples |

The CI badge at the top of this README links to the workflow and reflects its latest GitHub Actions status. See the [workflow definition](.github/workflows/ci.yml) or [all CI runs](https://github.com/cellrishi-code/KernGraph/actions/workflows/ci.yml).

---

## Development & Building from Source

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate

# 2. Install build and test tools
pip install maturin pytest psutil numpy networkx scipy

# 3. Run Rust workspace tests
cargo test --workspace --exclude kerngraph-python

# 4. Build release Python extension locally
maturin develop --release

# 5. Run full Python test suite & examples
pytest -v
python examples/quickstart.py
python examples/networkx_workflow.py
```

Build distributable wheel & source archive locally:

```bash
maturin build --release --out dist
maturin sdist --out dist
```
