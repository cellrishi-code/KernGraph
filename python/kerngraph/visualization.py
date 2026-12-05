"""Visualization orchestration layer backed by the Rust kerngraph-viz engine.

Layout calculations, sampling, level-of-detail selection, and community aggregation
all execute in Rust. Rendering backends (Plotly, Matplotlib, Graphviz, HTML) are
strictly optional and imported lazily.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class LayoutResult:
    """2D layout coordinates computed by the Rust layout engine."""

    positions: Dict[Any, Tuple[float, float]]
    node_ids: List[Any]
    x: List[float]
    y: List[float]
    metadata: Dict[str, Any]


def compute_layout(
    graph: Any,
    algorithm: str = "force",
    iterations: int = 60,
    seed: int = 42,
    approx_threshold: int = 400,
) -> LayoutResult:
    """Computes a 2D graph layout in Rust and returns a ``LayoutResult``."""
    raw = graph._native.layout(
        algorithm=algorithm,
        iterations=iterations,
        seed=seed,
        approx_threshold=approx_threshold,
    )
    decode = getattr(graph, "_decode_id", lambda nid: nid)
    node_ids = [decode(nid) for nid in raw["node_ids"]]
    xs: List[float] = raw["x"]
    ys: List[float] = raw["y"]
    positions = {node_ids[i]: (xs[i], ys[i]) for i in range(len(node_ids))}
    return LayoutResult(
        positions=positions,
        node_ids=node_ids,
        x=xs,
        y=ys,
        metadata=raw["metadata"],
    )


def prepare_visualization_data(
    graph: Any,
    layout: str = "force",
    level_of_detail: bool = True,
    sampling: bool = True,
    aggregation: Optional[str] = None,
    max_nodes: int = 1500,
    max_edges: int = 4000,
    focus_node: Any = None,
    iterations: int = 60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prepares node coordinates, edges, and LOD/aggregation metadata in Rust."""
    from ._kerngraph import NativeCsrGraph

    native = graph._native
    decode = getattr(graph, "_decode_id", lambda nid: nid)
    encode = getattr(graph, "_encode_existing_id", lambda nid: int(nid))

    if aggregation == "community":
        agg = native.aggregate_communities()
        supernodes = agg["supernodes"]
        sizes = agg["supernode_sizes"]
        superedges = agg["superedges"]
        n_super = len(supernodes)
        edge_pairs = [(u, v, w) for (u, v, w) in superedges]
        sub_csr = NativeCsrGraph.from_edges(n_super, graph.directed, edge_pairs)
        lay = sub_csr.layout(algorithm=layout, iterations=iterations, seed=seed)
        return {
            "nodes": supernodes,
            "x": lay["x"],
            "y": lay["y"],
            "node_sizes": [float(s) for s in sizes],
            "edges": superedges[:max_edges],
            "is_sampled": False,
            "is_aggregated": True,
            "original_node_count": graph.num_nodes,
            "original_edge_count": graph.num_edges,
            "layout_metadata": lay["metadata"],
        }

    should_sample = (sampling or level_of_detail) and (
        graph.num_nodes > max_nodes or graph.num_edges > max_edges
    )
    if should_sample:
        if focus_node is not None and level_of_detail:
            prep = native.lod_select(
                max_nodes=max_nodes,
                max_edges=max_edges,
                focus_node=encode(focus_node),
            )
        else:
            prep = native.sample_for_viz(
                max_nodes=max_nodes, max_edges=max_edges, strategy="degree"
            )
        orig_nodes: List[int] = prep["nodes"]
        id_map = {orig_id: idx for idx, orig_id in enumerate(orig_nodes)}
        dense_edges = [
            (id_map[u], id_map[v], w)
            for (u, v, w) in prep["edges"]
            if u in id_map and v in id_map
        ]
        sub_csr = NativeCsrGraph.from_edges(len(orig_nodes), graph.directed, dense_edges)
        lay = sub_csr.layout(algorithm=layout, iterations=iterations, seed=seed)
        return {
            "nodes": [decode(nid) for nid in orig_nodes],
            "x": lay["x"],
            "y": lay["y"],
            "node_sizes": prep["node_weights"],
            "edges": [(id_map[u], id_map[v], w) for (u, v, w) in prep["edges"] if u in id_map and v in id_map],
            "is_sampled": True,
            "is_aggregated": False,
            "original_node_count": prep["original_node_count"],
            "original_edge_count": prep["original_edge_count"],
            "layout_metadata": lay["metadata"],
        }

    # Full graph fits within display budget
    lay = native.layout(algorithm=layout, iterations=iterations, seed=seed)
    orig_nodes = lay["node_ids"]
    id_map = {orig_id: idx for idx, orig_id in enumerate(orig_nodes)}
    raw_edges = native.edges(weights=True)
    dense_edges = [
        (id_map[u], id_map[v], w)
        for (u, v, w) in raw_edges
        if u in id_map and v in id_map
    ]
    return {
        "nodes": [decode(nid) for nid in orig_nodes],
        "x": lay["x"],
        "y": lay["y"],
        "node_sizes": [float(max(1, native.out_degree(u))) for u in orig_nodes],
        "edges": dense_edges,
        "is_sampled": False,
        "is_aggregated": False,
        "original_node_count": graph.num_nodes,
        "original_edge_count": graph.num_edges,
        "layout_metadata": lay["metadata"],
    }


def _render_html(data: Dict[str, Any], title: str = "KernGraph Visualization") -> str:
    payload = json.dumps(
        {
            "nodes": [str(n) for n in data["nodes"]],
            "x": data["x"],
            "y": data["y"],
            "sizes": data["node_sizes"],
            "edges": [[u, v] for (u, v, _) in data["edges"]],
            "meta": {
                "is_sampled": data["is_sampled"],
                "is_aggregated": data["is_aggregated"],
                "original_nodes": data["original_node_count"],
                "original_edges": data["original_edge_count"],
                "rendered_nodes": len(data["nodes"]),
                "rendered_edges": len(data["edges"]),
                "layout": data["layout_metadata"],
            },
        }
    )
    safe_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ margin: 0; font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; overflow: hidden; }}
  #hud {{ position: fixed; top: 12px; left: 12px; background: rgba(15,23,42,0.88); border: 1px solid #334155;
         border-radius: 8px; padding: 10px 14px; font-size: 13px; line-height: 1.5; z-index: 10; }}
  canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; }}
</style>
</head>
<body>
<div id="hud"></div>
<canvas id="canvas"></canvas>
<script>
const data = {payload};
const hud = document.getElementById('hud');
const m = data.meta;
hud.innerHTML = `<strong>KernGraph Explorer</strong><br/>` +
  `Rendered: ${{m.rendered_nodes}} / ${{m.original_nodes}} nodes, ${{m.rendered_edges}} / ${{m.original_edges}} edges<br/>` +
  `Layout: ${{m.layout.algorithm}} (approx=${{m.layout.is_approximate}}, sampled=${{m.is_sampled}}, aggregated=${{m.is_aggregated}})`;
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let scale = 280, ox = window.innerWidth / 2, oy = window.innerHeight / 2;
let dragging = false, lx = 0, ly = 0;
function resize() {{ canvas.width = window.innerWidth; canvas.height = window.innerHeight; draw(); }}
function draw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [u, v] of data.edges) {{
    ctx.moveTo(ox + data.x[u] * scale, oy - data.y[u] * scale);
    ctx.lineTo(ox + data.x[v] * scale, oy - data.y[v] * scale);
  }}
  ctx.stroke();
  ctx.fillStyle = '#38bdf8';
  for (let i = 0; i < data.nodes.length; i++) {{
    const r = Math.min(12, Math.max(2.5, Math.sqrt(data.sizes[i] || 1) * 1.4));
    ctx.beginPath();
    ctx.arc(ox + data.x[i] * scale, oy - data.y[i] * scale, r, 0, Math.PI * 2);
    ctx.fill();
  }}
}}
canvas.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{ if (dragging) {{ ox += e.clientX - lx; oy += e.clientY - ly; lx = e.clientX; ly = e.clientY; draw(); }} }});
canvas.addEventListener('wheel', e => {{ e.preventDefault(); scale *= e.deltaY < 0 ? 1.12 : 0.89; draw(); }}, {{ passive: false }});
window.addEventListener('resize', resize);
resize();
</script>
</body>
</html>
"""


def visualize_graph(
    graph: Any,
    layout: str = "force",
    interactive: bool = True,
    level_of_detail: bool = True,
    sampling: bool = True,
    aggregation: Optional[str] = None,
    max_nodes: int = 1500,
    max_edges: int = 4000,
    focus_node: Any = None,
    backend: str = "auto",
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Any:
    """Prepares and renders a graph using optional backends without requiring Matplotlib."""
    data = prepare_visualization_data(
        graph=graph,
        layout=layout,
        level_of_detail=level_of_detail,
        sampling=sampling,
        aggregation=aggregation,
        max_nodes=max_nodes,
        max_edges=max_edges,
        focus_node=focus_node,
    )

    chosen = backend.lower()
    if chosen == "auto":
        if output_path is not None and str(output_path).endswith(".html"):
            chosen = "html"
        elif interactive:
            try:
                import plotly  # noqa: F401

                chosen = "plotly"
            except ImportError:
                chosen = "html"
        else:
            try:
                import matplotlib  # noqa: F401

                chosen = "matplotlib"
            except ImportError:
                chosen = "html"

    if chosen == "plotly":
        try:
            import plotly.graph_objects as go  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Plotly is required for backend='plotly'. Install with `pip install plotly`."
            ) from exc

        edge_x: List[Optional[float]] = []
        edge_y: List[Optional[float]] = []
        xs, ys = data["x"], data["y"]
        for u, v, _ in data["edges"]:
            edge_x.extend([xs[u], xs[v], None])
            edge_y.extend([ys[u], ys[v], None])

        fig = go.Figure(
            data=[
                go.Scattergl(
                    x=edge_x,
                    y=edge_y,
                    mode="lines",
                    line=dict(width=0.7, color="rgba(120,130,150,0.45)"),
                    hoverinfo="none",
                ),
                go.Scattergl(
                    x=xs,
                    y=ys,
                    mode="markers",
                    text=[str(n) for n in data["nodes"]],
                    hoverinfo="text",
                    marker=dict(
                        size=[min(18.0, max(4.0, (s ** 0.5) * 2.0)) for s in data["node_sizes"]],
                        color=data["node_sizes"],
                        colorscale="Viridis",
                    ),
                ),
            ],
            layout=go.Layout(
                title=(
                    f"KernGraph ({len(data['nodes'])}/{data['original_node_count']} nodes, "
                    f"layout={data['layout_metadata']['algorithm']}, "
                    f"approx={data['layout_metadata']['is_approximate']})"
                ),
                showlegend=False,
                hovermode="closest",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            ),
        )
        if output_path is not None:
            fig.write_html(str(output_path))
        if show:
            fig.show()
        return fig

    if chosen == "matplotlib":
        try:
            import matplotlib.pyplot as plt  # type: ignore
            from matplotlib.collections import LineCollection  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Matplotlib is required for backend='matplotlib'. Install with `pip install matplotlib`."
            ) from exc

        xs, ys = data["x"], data["y"]
        fig, ax = plt.subplots(figsize=(8, 6))
        segments = [[(xs[u], ys[u]), (xs[v], ys[v])] for (u, v, _) in data["edges"]]
        if segments:
            lc = LineCollection(segments, linewidths=0.5, alpha=0.35, colors="#64748b")
            ax.add_collection(lc)
        ax.scatter(
            xs,
            ys,
            s=[min(120.0, max(10.0, s * 4.0)) for s in data["node_sizes"]],
            zorder=3,
        )
        ax.set_title(
            f"KernGraph ({len(data['nodes'])}/{data['original_node_count']} nodes)"
        )
        ax.set_axis_off()
        if output_path is not None:
            fig.savefig(str(output_path), bbox_inches="tight")
        if show:
            plt.show()
        return fig

    if chosen == "graphviz":
        lines = [f"{'digraph' if graph.directed else 'graph'} KernGraph {{"]
        op = "->" if graph.directed else "--"
        nodes = data["nodes"]
        for u, v, _ in data["edges"]:
            lines.append(f'  "{nodes[u]}" {op} "{nodes[v]}";')
        lines.append("}")
        dot = "\n".join(lines)
        if output_path is not None:
            Path(output_path).write_text(dot, encoding="utf-8")
        return dot

    html_doc = _render_html(data)
    if output_path is not None:
        Path(output_path).write_text(html_doc, encoding="utf-8")
    return html_doc
