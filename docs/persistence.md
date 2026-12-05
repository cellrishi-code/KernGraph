# Persistence and Transactions

## `.kg` Binary Format (Version 1)

- 48-byte little-endian header: `KERNGRPH` magic, version (`u32`), feature flags (`directed`, `weighted`, `csr`, `has_labels`, `has_node_props`, `has_alive_mask`), node/edge counts, metadata length, payload CRC32, and header CRC32.
- 8-byte aligned CSR `offsets` (`u64`), `destinations` (`u32`), optional `weights` (`f64`), optional alive bitset, optional typed properties, and optional JSON label table.
- Full header and payload validation on load; corrupted or truncated files raise explicit errors.

## Memory Mapping (`mmap=True`)

- `MmapCsrGraph::open` maps `.kg` files read-only via `memmap2::Mmap`, validates bounds/monotonicity/checksums, and uses zero-copy aligned slices on little-endian platforms.
- **Limitations**: Read-only; intended for static topologies. Algorithm working arrays (`distances`, `visited`, etc.) still reside in RAM—memory mapping does not make algorithms out-of-core.

## Transactions and Guarantees

- `with G.transaction() as tx:` validates all mutations on a staged snapshot before committing atomically. Any failure leaves the graph untouched.
- Optional Write-Ahead Logging (`wal_path=...`) writes CRC32-checksummed frames and fsyncs on commit; `replay_wal` stops cleanly at interrupted or corrupted trailing frames.
- **Scope**: Single-process atomic in-memory commit + WAL recovery; KernGraph does not claim multi-process database ACID isolation.
