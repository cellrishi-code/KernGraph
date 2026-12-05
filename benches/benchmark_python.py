"""Reproducible benchmark suite comparing KernGraph against NetworkX and SciPy.

Measures construction, traversal, shortest paths, connected components, PageRank
(sequential and parallel), query filtering, persistence/mmap, visualization prep,
and memory footprint on identical datasets.
"""

from __future__ import annotations

import gc
import os
import platform
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np
import psutil
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components as sp_cc, dijkstra as sp_dijkstra

import kerngraph as kg


def rss_bytes() -> int:
    return int(psutil.Process(os.getpid()).memory_info().rss)


def generate_er_edges(num_nodes: int, num_edges: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    v = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    mask = u != v
    return np.column_stack([u[mask], v[mask]])


def main() -> None:
    num_nodes = 50_000
    num_edges = 250_000
    edges = generate_er_edges(num_nodes, num_edges)
    edge_tuples = [(int(u), int(v)) for u, v in edges]

    print(f"Hardware: {platform.processor() or platform.machine()}, Python {platform.python_version()}")
    print(f"Dataset: undirected graph, V={num_nodes:,}, raw edge list={len(edges):,}\n")

    # 1. NetworkX baseline
    gc.collect()
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    nxg = nx.Graph()
    nxg.add_nodes_from(range(num_nodes))
    nxg.add_edges_from(edge_tuples)
    nx_build = time.perf_counter() - t0
    nx_rss_delta = max(0, rss_bytes() - rss0)

    t0 = time.perf_counter()
    nx_cc = nx.number_connected_components(nxg)
    nx_cc_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    nx_bfs = len(list(nx.bfs_edges(nxg, 0)))
    nx_bfs_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    nx_pr = nx.pagerank(nxg, alpha=0.85, max_iter=50, tol=1e-5)
    nx_pr_t = time.perf_counter() - t0

    del nxg, nx_pr
    gc.collect()

    # 2. KernGraph IndexedGraph + CsrGraph
    rss1 = rss_bytes()
    t0 = time.perf_counter()
    kg_idx = kg.IndexedGraph(num_nodes=num_nodes, directed=False)
    kg_idx.add_edges_from(edges)
    kg_build = time.perf_counter() - t0
    kg_mut_mem = kg_idx.memory_usage()

    t0 = time.perf_counter()
    kg_csr = kg_idx.to_csr()
    csr_conv_t = time.perf_counter() - t0
    kg_csr_mem = kg_csr.memory_usage()
    kg_rss_delta = max(0, rss_bytes() - rss1)

    t0 = time.perf_counter()
    kg_cc = len(kg_csr.connected_components())
    kg_cc_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    kg_bfs = len(kg_csr.bfs(0)["order"])
    kg_bfs_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    kg_pr_seq = kg_csr.pagerank(alpha=0.85, max_iter=50, tol=1e-5, parallel=False)
    kg_pr_seq_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    kg_pr_par = kg_csr.pagerank(alpha=0.85, max_iter=50, tol=1e-5, parallel=True, workers=4)
    kg_pr_par_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    q_res = kg_csr.query().nodes().where(degree__gt=10).select("id", "degree").execute()
    q_t = time.perf_counter() - t0

    # 3. SciPy CSR comparison
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    sp_mat = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    t0 = time.perf_counter()
    sp_n_comp, _ = sp_cc(sp_mat, directed=False)
    sp_cc_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = breadth_first_order(sp_mat, 0, directed=False, return_predecessors=False)
    sp_bfs_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = sp_dijkstra(sp_mat, directed=False, indices=0)
    sp_dijk_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = kg_csr.dijkstra(0)
    kg_dijk_t = time.perf_counter() - t0

    # 4. Persistence & mmap
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bench.kg"
        t0 = time.perf_counter()
        kg_csr.save(p)
        save_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = kg.load(p, mmap=False)
        load_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        mm = kg.load(p, mmap=True)
        mmap_t = time.perf_counter() - t0
        del mm

    # 5. Visualization prep
    t0 = time.perf_counter()
    _ = kg_csr.sample_for_viz(max_nodes=1000, max_edges=3000) if hasattr(kg_csr, "sample_for_viz") else kg_csr._native.sample_for_viz(max_nodes=1000, max_edges=3000)
    viz_sample_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = kg_csr._native.layout(algorithm="force", iterations=20, approx_threshold=400)
    viz_layout_t = time.perf_counter() - t0

    print("=== Timing Comparison (seconds) ===")
    print(f"Construction (list/array): NetworkX={nx_build:.4f}s | KernGraph(Indexed)={kg_build:.4f}s | to_csr={csr_conv_t:.4f}s")
    print(f"Connected components:      NetworkX={nx_cc_t:.4f}s ({nx_cc}) | SciPy={sp_cc_t:.4f}s ({sp_n_comp}) | KernGraph={kg_cc_t:.4f}s ({kg_cc})")
    print(f"BFS from node 0:           NetworkX={nx_bfs_t:.4f}s (edges={nx_bfs}) | SciPy={sp_bfs_t:.4f}s | KernGraph={kg_bfs_t:.4f}s (visited={kg_bfs})")
    print(f"Dijkstra from node 0:      SciPy={sp_dijk_t:.4f}s | KernGraph={kg_dijk_t:.4f}s")
    print(f"PageRank (50 iters):       NetworkX={nx_pr_t:.4f}s | KernGraph(seq)={kg_pr_seq_t:.4f}s | KernGraph(4w)={kg_pr_par_t:.4f}s")
    print(f"Query (degree > 10):       KernGraph={q_t:.4f}s (matches={len(q_res)})")
    print(f"Persistence:               save={save_t:.4f}s | load={load_t:.4f}s | mmap_open={mmap_t:.4f}s")
    print(f"Visualization prep:        sample={viz_sample_t:.4f}s | approx_force_layout={viz_layout_t:.4f}s")
    print("\n=== Memory Comparison ===")
    print(f"NetworkX RSS delta:        {nx_rss_delta / (1024 * 1024):.2f} MiB")
    print(f"KernGraph Mutable owned:   {kg_mut_mem / (1024 * 1024):.2f} MiB")
    print(f"KernGraph CSR owned:       {kg_csr_mem / (1024 * 1024):.2f} MiB")
    print(f"KernGraph RSS delta:       {kg_rss_delta / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
