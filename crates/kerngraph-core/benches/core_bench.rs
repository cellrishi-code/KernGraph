use criterion::{criterion_group, criterion_main, Criterion};
use kerngraph_core::algorithms::{bfs, connected_components, pagerank, pagerank_parallel};
use kerngraph_core::{CsrGraph, MutableGraph, NodeId};

fn sample_edges(n: usize, degree: usize) -> Vec<(NodeId, NodeId)> {
    let mut edges = Vec::with_capacity(n * degree);
    for u in 0..n {
        for d in 1..=degree {
            let v = (u + d * 7 + (u % 13)) % n;
            if u != v {
                edges.push((NodeId(u as u32), NodeId(v as u32)));
            }
        }
    }
    edges
}

fn bench_core(c: &mut Criterion) {
    let n = 20_000;
    let edges = sample_edges(n, 4);
    let csr = CsrGraph::from_edges(n, false, &edges, None).unwrap();

    c.bench_function("mutable_bulk_insert_20k", |b| {
        b.iter(|| {
            let mut g = MutableGraph::new(n, false).unwrap();
            g.add_edges_from(edges.iter().copied()).unwrap();
            g
        })
    });

    c.bench_function("csr_bfs_20k", |b| {
        b.iter(|| bfs(&csr, NodeId(0)).unwrap())
    });

    c.bench_function("csr_connected_components_20k", |b| {
        b.iter(|| connected_components(&csr))
    });

    c.bench_function("csr_pagerank_seq_20k", |b| {
        b.iter(|| pagerank(&csr, 0.85, 30, 1e-5))
    });

    c.bench_function("csr_pagerank_parallel_20k", |b| {
        b.iter(|| pagerank_parallel(&csr, 0.85, 30, 1e-5, Some(4)))
    });
}

criterion_group!(benches, bench_core);
criterion_main!(benches);
