# Declarative Query Engine

`kerngraph-query` provides a typed Rust query planner and executor exposed through `G.query()`:

- **Targets**: `.nodes()`, `.edges()`, `.neighbors(seed, hops=k)`, `.shortest_path(source, target)`.
- **Predicates**: `.where(field__op=value)` supporting `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`.
- **Operations**: `.select(...)`, `.order_by(...)`, `.limit(n)`, `.subgraph()`, `.aggregate(...)` (`count`, `sum`, `min`, `max`, `mean`).
- **Planner Optimizations**:
  - Uses `IndexedNodeLookup` when filtering on `id == x` or `id__in=[...]`.
  - Enables `early_stop_limit` when `limit` is set without `order_by`, `aggregate`, or `subgraph`.
  - Computes connected components lazily only when `component` is referenced.
  - Supports `.compile()` to reuse validated execution plans across runs.
