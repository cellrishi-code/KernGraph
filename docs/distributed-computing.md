# Distributed Computing Roadmap

Single-machine multicore execution uses Rayon (`parallel=True, workers=N`) for parallel PageRank, closeness centrality, and Brandes betweenness centrality. **Multicore execution is not distributed computing.**

`kerngraph-core` isolates `PartitionMetadata` (vertex ownership and edge-cut counting) from `MutableGraph` so a future `kerngraph-distributed` crate can introduce partitioned storage, cross-partition communication, and distributed algorithms once the single-machine API and benchmarks are fully stabilized.
