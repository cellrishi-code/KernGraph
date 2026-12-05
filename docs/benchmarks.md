# Benchmarks

Reproducible benchmarks are located in [benches/benchmark_python.py](../benches/benchmark_python.py) (comparing NetworkX, SciPy sparse, and KernGraph on equivalent datasets) and [benches/core_bench.rs](../crates/kerngraph-core/benches/core_bench.rs) (Criterion microbenchmarks for the Rust core).

Run them after building in release mode:

```bash
maturin develop --release
python benches/benchmark_python.py
cargo bench -p kerngraph-core
```
