"""End-to-end KernGraph quickstart example."""

import kerngraph as kg


def main() -> None:
    g = kg.IndexedGraph(num_nodes=100_000, directed=False)
    edges = [(i, (i + 1) % 100_000) for i in range(100_000)]
    g.add_edges_from(edges)

    c = g.to_csr()
    print("Connected components:", len(c.connected_components()))
    print("Memory report:", c.memory_report())

    res = (
        c.query()
        .nodes()
        .where(degree__gte=2)
        .select("id", "degree")
        .limit(5)
        .execute()
    )
    print("Sample query rows:", res.to_dicts())


if __name__ == "__main__":
    main()
