import kerngraph as kg


def test_layouts_and_large_graph_preprocessing(tmp_path):
    g = kg.IndexedGraph(num_nodes=600, directed=False)
    edges = [(i, i + 1) for i in range(599)] + [(0, i) for i in range(2, 40)]
    g.add_edges_from(edges)

    lay = g.layout(algorithm="force", iterations=15, approx_threshold=200)
    assert len(lay.positions) == 600
    assert lay.metadata["is_approximate"] is True

    circ = g.layout(algorithm="circular")
    assert circ.metadata["is_approximate"] is False

    html_out = tmp_path / "viz.html"
    res = g.visualize(
        layout="force",
        sampling=True,
        level_of_detail=True,
        max_nodes=80,
        max_edges=150,
        output_path=html_out,
    )
    assert html_out.exists()
    assert "KernGraph Explorer" in res

    agg_html = g.visualize(
        layout="community",
        aggregation="community",
        backend="html",
    )
    assert '"is_aggregated": true' in agg_html

    dot = g.draw(layout="circular", backend="graphviz", max_nodes=20, max_edges=30)
    assert dot.startswith("graph KernGraph")
