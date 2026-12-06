"""Everyday NetworkX-style KernGraph workflow example."""

import kerngraph as kg


def main() -> None:
    print("Versions:", kg.show_versions())

    # 1. Generate Zachary's Karate Club graph in Rust
    k = kg.karate_club_graph()
    print(f"Karate club: {k.num_nodes} nodes, {k.num_edges} edges")

    # 2. Centrality, community detection & link prediction
    pr = kg.pagerank(k)
    hubs, _ = kg.hits(k)
    comms = kg.louvain_communities(k)
    top_node = max(pr, key=pr.get)
    print(f"Top PageRank node: {top_node} (PR={pr[top_node]:.4f}, hub={hubs[top_node]:.4f})")
    print(f"Louvain communities detected: {len(comms)}")

    aa = kg.adamic_adar_index(k, [(0, 33), (2, 14)])
    print("Adamic-Adar link prediction:", aa)

    # 3. Weighted shortest paths & k-shortest paths on labelled graph
    g = kg.Graph()
    g.add_edges_from(
        [
            ("home", "hub", 1.5),
            ("hub", "office", 2.0),
            ("home", "station", 2.0),
            ("station", "office", 2.0),
            ("hub", "station", 1.0),
        ]
    )
    print("Edge data home->hub:", g["home"]["hub"])
    print("Top 2 routes home->office:", kg.k_shortest_paths(g, "home", "office", k=2, weight="weight"))


if __name__ == "__main__":
    main()
