# Contributing to KernGraph

## Engineering Principles

1. Keep `kerngraph-core` independent of Python and optional subsystems.
2. Never execute core graph loops in Python.
3. Keep attributes lazy and avoid per-node/per-edge Python dictionary allocations.
4. Distinguish graph-owned memory (`MemoryReport`) from process RSS.
5. Every implemented feature must include automated Rust and/or Python tests.

## Running Checks

```bash
cargo test --workspace
maturin develop
pytest
```
