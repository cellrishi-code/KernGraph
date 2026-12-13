"""Standard graph file format readers/writers and PyData (Pandas / SciPy) interop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from ._kerngraph import (
    import_edgelist_labelled_native,
    import_edgelist_native,
    import_graphml_native,
    import_pajek_native,
)
from .graphs import CsrGraph, DiGraph, Graph, IndexedGraph, MultiDiGraph, MultiGraph


def _from_labelled_native(
    native: Any, labels: List[str], coerce_int: bool = False
) -> Union[Graph, DiGraph]:
    cls = DiGraph if native.directed else Graph
    g = cls()
    parsed_labels: List[Any] = labels
    if coerce_int:
        try:
            parsed_labels = [int(x) for x in labels]
        except ValueError:
            parsed_labels = labels
    g._native = native
    g._id_to_label = parsed_labels
    g._label_to_id = {lbl: idx for idx, lbl in enumerate(parsed_labels)}
    g._free_ids = []
    return g


def read_edgelist(
    path: Union[str, Path],
    directed: bool = False,
    nodetype: Optional[type] = None,
    as_labelled: bool = True,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Reads a whitespace-delimited edge list (`u v [weight]`), skipping ``#`` comments."""
    p = str(path)
    if not as_labelled:
        return IndexedGraph._from_native(import_edgelist_native(p, directed=directed))
    native, raw_labels = import_edgelist_labelled_native(p, directed=directed)
    cls = DiGraph if native.directed else Graph
    g = cls()
    if nodetype is not None:
        labels: List[Any] = [nodetype(lbl) for lbl in raw_labels]
    else:
        try:
            labels = [int(lbl) for lbl in raw_labels]
        except ValueError:
            labels = list(raw_labels)
    g._native = native
    g._id_to_label = labels
    g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    g._free_ids = []
    return g


def write_edgelist(
    G: Any, path: Union[str, Path], data: bool = True
) -> None:
    """Writes a graph to whitespace-delimited edge list format."""
    G.to_edgelist(path, weights=bool(data))


def _parse_graphml_attr_value(raw: str, attr_type: str) -> Any:
    if attr_type in {"int", "long"}:
        try:
            return int(raw)
        except ValueError:
            return raw
    if attr_type in {"float", "double"}:
        try:
            return float(raw)
        except ValueError:
            return raw
    if attr_type == "boolean":
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return raw


def _coerce_label(raw: str, nodetype: Optional[type]) -> Any:
    if nodetype is not None:
        return nodetype(raw)
    try:
        return int(raw)
    except ValueError:
        return raw


def read_graphml(
    path: Union[str, Path], nodetype: Optional[type] = None
) -> Union[Graph, DiGraph]:
    """Reads a GraphML XML file into a KernGraph ``Graph`` or ``DiGraph``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    # Fast Rust path when there are no node/extra-edge <key> attribute declarations
    if 'for="node"' not in text and 'attr.name=' not in text.replace('attr.name="weight"', ""):
        native, raw_labels = import_graphml_native(str(p))
        labels: List[Any] = [_coerce_label(lbl, nodetype) for lbl in raw_labels]
        cls = DiGraph if native.directed else Graph
        g = cls()
        g._native = native
        g._id_to_label = labels
        g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
        g._free_ids = []
        return g

    import xml.etree.ElementTree as ET

    root = ET.fromstring(text)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag[: root.tag.index("}") + 1]

    keys: Dict[str, Tuple[str, str, str]] = {}
    for k_el in root.findall(f"{ns}key"):
        kid = k_el.attrib.get("id", "")
        kfor = k_el.attrib.get("for", "all")
        kname = k_el.attrib.get("attr.name", kid)
        ktype = k_el.attrib.get("attr.type", "string")
        keys[kid] = (kfor, kname, ktype)

    graph_el = root.find(f"{ns}graph")
    if graph_el is None:
        raise ValueError("GraphML file missing <graph> element")
    directed = graph_el.attrib.get("edgedefault", "undirected") == "directed"
    g = DiGraph() if directed else Graph()

    for n_el in graph_el.findall(f"{ns}node"):
        nid = _coerce_label(n_el.attrib["id"], nodetype)
        attrs: Dict[str, Any] = {}
        for d_el in n_el.findall(f"{ns}data"):
            kid = d_el.attrib.get("key", "")
            _, kname, ktype = keys.get(kid, ("node", kid, "string"))
            attrs[kname] = _parse_graphml_attr_value(d_el.text or "", ktype)
        g.add_node(nid, **attrs)

    for e_el in graph_el.findall(f"{ns}edge"):
        u = _coerce_label(e_el.attrib["source"], nodetype)
        v = _coerce_label(e_el.attrib["target"], nodetype)
        attrs = {}
        for d_el in e_el.findall(f"{ns}data"):
            kid = d_el.attrib.get("key", "")
            _, kname, ktype = keys.get(kid, ("edge", kid, "string"))
            attrs[kname] = _parse_graphml_attr_value(d_el.text or "", ktype)
        w = attrs.pop("weight", None)
        g.add_edge(u, v, weight=float(w) if w is not None else None, **attrs)

    return g


def write_graphml(G: Any, path: Union[str, Path]) -> None:
    """Writes a graph to GraphML XML format."""
    G.to_graphml(path)


def _edgelist_from_columns(
    src_col: Any,
    dst_col: Any,
    weights_arr: Any,
    extra_col_lists: Dict[str, List[Any]],
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    import numpy as np  # type: ignore

    g_cls = create_using if create_using is not None else Graph
    g = g_cls()

    if isinstance(g, IndexedGraph):
        g.add_edges_from_arrays(src_col, dst_col, weights=weights_arr)
        return g

    # Fast factorization in NumPy for integer labels, avoiding per-edge Python hashing
    if np.issubdtype(src_col.dtype, np.integer) and np.issubdtype(dst_col.dtype, np.integer):
        combined = np.concatenate([src_col, dst_col])
        uniques, inv = np.unique(combined, return_inverse=True)
        n_edges = len(src_col)
        src_ids = inv[:n_edges].astype(np.uint32, copy=False)
        dst_ids = inv[n_edges:].astype(np.uint32, copy=False)
        labels = uniques.tolist()
        for _ in range(len(labels)):
            g._native.add_node()
        g._id_to_label = labels
        g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
        g._native.add_edges_from_arrays(src_ids, dst_ids, weights=weights_arr)
    else:
        if weights_arr is not None:
            g.add_edges_from(zip(src_col.tolist(), dst_col.tolist(), weights_arr.tolist()))
        else:
            g.add_edges_from(zip(src_col.tolist(), dst_col.tolist()))

    if extra_col_lists:
        s_list = src_col.tolist()
        d_list = dst_col.tolist()
        extra_cols = list(extra_col_lists.keys())
        for idx in range(len(s_list)):
            attrs = {c: extra_col_lists[c][idx] for c in extra_cols}
            g.set_edge_attrs(s_list[idx], d_list[idx], **attrs)
    return g


def from_pandas_edgelist(
    df: Any,
    source: str = "source",
    target: str = "target",
    edge_attr: Optional[Union[str, bool, Sequence[str]]] = None,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Constructs a KernGraph graph from a Pandas DataFrame edge list."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError("NumPy is required for from_pandas_edgelist()") from exc

    src_col = df[source].to_numpy()
    dst_col = df[target].to_numpy()

    weights_arr = None
    extra_cols: List[str] = []
    if edge_attr is True:
        extra_cols = [c for c in df.columns if c not in (source, target)]
    elif isinstance(edge_attr, str):
        if edge_attr == "weight":
            weights_arr = df[edge_attr].to_numpy(dtype=np.float64)
        else:
            extra_cols = [edge_attr]
    elif edge_attr is not None:
        extra_cols = list(edge_attr)
        if "weight" in extra_cols:
            weights_arr = df["weight"].to_numpy(dtype=np.float64)
            extra_cols = [c for c in extra_cols if c != "weight"]

    extra_lists = {c: df[c].tolist() for c in extra_cols} if extra_cols else {}
    return _edgelist_from_columns(src_col, dst_col, weights_arr, extra_lists, create_using)


def _edgelist_columns_dict(
    G: Any, source: str = "source", target: str = "target"
) -> Dict[str, List[Any]]:
    edge_attrs_map = getattr(G, "_edge_attrs", None)
    if not edge_attrs_map:
        raw = G._raw_edges(weights=True)
        if not raw:
            return {source: [], target: []}
        has_non_unit = any(w != 1.0 for _, _, w in raw)
        cols: Dict[str, List[Any]] = {
            source: [u for u, _, _ in raw],
            target: [v for _, v, _ in raw],
        }
        if has_non_unit:
            cols["weight"] = [w for _, _, w in raw]
        return cols

    rows = []
    all_keys: List[str] = []
    seen_keys = set()
    for u, v, data in G.edges(data=True):
        row = {source: u, target: v}
        row.update(data)
        for k in data:
            if k not in seen_keys:
                seen_keys.add(k)
                all_keys.append(k)
        rows.append(row)
    if not rows:
        return {source: [], target: []}
    out: Dict[str, List[Any]] = {
        source: [r[source] for r in rows],
        target: [r[target] for r in rows],
    }
    for k in all_keys:
        out[k] = [r.get(k) for r in rows]
    return out


def to_pandas_edgelist(
    G: Any, source: str = "source", target: str = "target"
) -> Any:
    """Exports graph edges into a Pandas DataFrame."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pandas is required for to_pandas_edgelist(); install with `pip install pandas`."
        ) from exc

    return pd.DataFrame(_edgelist_columns_dict(G, source=source, target=target))


def from_polars_edgelist(
    df: Any,
    source: str = "source",
    target: str = "target",
    edge_attr: Optional[Union[str, bool, Sequence[str]]] = None,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Constructs a KernGraph graph from a Polars DataFrame edge list."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError("NumPy is required for from_polars_edgelist()") from exc

    src_col = df[source].to_numpy()
    dst_col = df[target].to_numpy()
    weights_arr = None
    extra_cols: List[str] = []
    if edge_attr is True:
        extra_cols = [c for c in df.columns if c not in (source, target)]
    elif isinstance(edge_attr, str):
        if edge_attr == "weight":
            weights_arr = df[edge_attr].to_numpy().astype(np.float64, copy=False)
        else:
            extra_cols = [edge_attr]
    elif edge_attr is not None:
        extra_cols = list(edge_attr)
        if "weight" in extra_cols:
            weights_arr = df["weight"].to_numpy().astype(np.float64, copy=False)
            extra_cols = [c for c in extra_cols if c != "weight"]

    extra_lists = {c: df[c].to_list() for c in extra_cols} if extra_cols else {}
    return _edgelist_from_columns(src_col, dst_col, weights_arr, extra_lists, create_using)


def to_polars_edgelist(
    G: Any, source: str = "source", target: str = "target"
) -> Any:
    """Exports graph edges into a Polars DataFrame."""
    try:
        import polars as pl  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "polars is required for to_polars_edgelist(); install with `pip install polars`."
        ) from exc

    return pl.DataFrame(_edgelist_columns_dict(G, source=source, target=target))


def from_arrow_edgelist(
    table: Any,
    source: str = "source",
    target: str = "target",
    edge_attr: Optional[Union[str, bool, Sequence[str]]] = None,
    create_using: Optional[Type[Any]] = None,
) -> Union[Graph, DiGraph, IndexedGraph]:
    """Constructs a KernGraph graph from a PyArrow Table edge list."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError("NumPy is required for from_arrow_edgelist()") from exc

    src_col = table[source].to_numpy(zero_copy_only=False)
    dst_col = table[target].to_numpy(zero_copy_only=False)
    col_names = list(table.column_names)
    weights_arr = None
    extra_cols: List[str] = []
    if edge_attr is True:
        extra_cols = [c for c in col_names if c not in (source, target)]
    elif isinstance(edge_attr, str):
        if edge_attr == "weight":
            weights_arr = table[edge_attr].to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False
            )
        else:
            extra_cols = [edge_attr]
    elif edge_attr is not None:
        extra_cols = list(edge_attr)
        if "weight" in extra_cols:
            weights_arr = table["weight"].to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False
            )
            extra_cols = [c for c in extra_cols if c != "weight"]

    extra_lists = {c: table[c].to_pylist() for c in extra_cols} if extra_cols else {}
    return _edgelist_from_columns(src_col, dst_col, weights_arr, extra_lists, create_using)


def to_arrow_edgelist(
    G: Any, source: str = "source", target: str = "target"
) -> Any:
    """Exports graph edges into a PyArrow Table."""
    try:
        import pyarrow as pa  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for to_arrow_edgelist(); install with `pip install pyarrow`."
        ) from exc

    return pa.table(_edgelist_columns_dict(G, source=source, target=target))


def from_scipy_sparse_array(
    A: Any, directed: Optional[bool] = None, as_csr: bool = False
) -> Union[CsrGraph, IndexedGraph]:
    """Builds a ``CsrGraph`` (or ``IndexedGraph``) directly from a SciPy sparse matrix."""
    try:
        import scipy.sparse as sp  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "scipy and numpy are required for from_scipy_sparse_array()"
        ) from exc

    mat = sp.csr_array(A) if hasattr(sp, "csr_array") else sp.csr_matrix(A)
    n_rows, n_cols = mat.shape
    if n_rows != n_cols:
        raise ValueError(f"Adjacency matrix must be square, got {mat.shape}")

    if directed is None:
        # Infer symmetry cleanly
        diff = (mat - mat.T).nnz if hasattr(mat - mat.T, "nnz") else 0
        directed = bool(diff != 0)

    offsets = np.asarray(mat.indptr, dtype=np.uintp)
    destinations = np.asarray(mat.indices, dtype=np.uint32)
    data = np.asarray(mat.data, dtype=np.float64)
    has_weights = bool(data.size > 0 and not np.all(data == 1.0))

    csr = CsrGraph.from_csr_arrays(
        n_rows,
        offsets=offsets,
        destinations=destinations,
        directed=directed,
        weights=data if has_weights else None,
    )
    if as_csr:
        return csr
    # Also support returning IndexedGraph cleanly via native CSR edges
    ig = IndexedGraph(num_nodes=n_rows, directed=directed)
    edges = csr.edges(weights=has_weights)
    if edges:
        ig.add_edges_from(edges)
    return ig


def to_scipy_sparse_array(
    G: Any, nodelist: Optional[Sequence[Any]] = None, weight: Optional[str] = "weight"
) -> Any:
    """Exports a graph as a SciPy ``csr_array`` (or ``csr_matrix``)."""
    try:
        import scipy.sparse as sp  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "scipy and numpy are required for to_scipy_sparse_array()"
        ) from exc

    n = G.num_nodes if nodelist is None else len(nodelist)
    if nodelist is None:
        csr_src: Optional[CsrGraph] = None
        if isinstance(G, CsrGraph):
            csr_src = G
        elif isinstance(G, IndexedGraph):
            csr_src = G.to_csr()
        elif hasattr(G, "_free_ids") and not G._free_ids and hasattr(G, "to_csr"):
            csr_src = G.to_csr()
        if csr_src is not None:
            offsets, dests, ws = csr_src.to_csr_arrays()
            vals = (
                ws
                if (ws is not None and weight is not None)
                else np.ones(len(dests), dtype=np.float64)
            )
            cls = sp.csr_array if hasattr(sp, "csr_array") else sp.csr_matrix
            return cls((vals, dests, offsets), shape=(n, n))

    node_order = list(G.nodes()) if nodelist is None else list(nodelist)
    idx = {u: i for i, u in enumerate(node_order)}
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    directed = G.directed
    for u, v, w in G.edges(weights=True):
        if u in idx and v in idx:
            iu, iv = idx[u], idx[v]
            val = float(w) if weight is not None else 1.0
            rows.append(iu)
            cols.append(iv)
            vals.append(val)
            if not directed and iu != iv:
                rows.append(iv)
                cols.append(iu)
                vals.append(val)
    cls = sp.csr_array if hasattr(sp, "csr_array") else sp.csr_matrix
    return cls((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def adjacency_matrix(
    G: Any, nodelist: Optional[Sequence[Any]] = None, weight: Optional[str] = "weight"
) -> Any:
    """Returns the SciPy sparse adjacency matrix of ``G``."""
    return to_scipy_sparse_array(G, nodelist=nodelist, weight=weight)


def laplacian_matrix(
    G: Any, nodelist: Optional[Sequence[Any]] = None, weight: Optional[str] = "weight"
) -> Any:
    """Returns the SciPy sparse Laplacian matrix of ``G``."""
    import scipy.sparse as sp  # type: ignore

    A = adjacency_matrix(G, nodelist=nodelist, weight=weight)
    return sp.csgraph.laplacian(A, normed=False)


def normalized_laplacian_matrix(
    G: Any, nodelist: Optional[Sequence[Any]] = None, weight: Optional[str] = "weight"
) -> Any:
    """Returns the SciPy sparse symmetric normalized Laplacian matrix of ``G``."""
    import scipy.sparse as sp  # type: ignore

    A = adjacency_matrix(G, nodelist=nodelist, weight=weight)
    return sp.csgraph.laplacian(A, normed=True)


def algebraic_connectivity(
    G: Any, weight: Optional[str] = "weight", normalized: bool = False
) -> float:
    """Computes the algebraic connectivity (second smallest Laplacian eigenvalue) of ``G``."""
    try:
        import numpy as np  # type: ignore
        import scipy.sparse.linalg as spla  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "numpy and scipy are required for algebraic_connectivity()"
        ) from exc

    if G.directed:
        raise ValueError("algebraic_connectivity is only defined for undirected graphs")
    n = G.num_nodes
    if n < 2:
        return 0.0
    L = (
        normalized_laplacian_matrix(G, weight=weight)
        if normalized
        else laplacian_matrix(G, weight=weight)
    )
    if n <= 128:
        evals = np.linalg.eigvalsh(L.toarray())
        evals.sort()
        return float(max(0.0, evals[1]))
    vals = spla.eigsh(L.astype(np.float64), k=2, which="SM", return_eigenvectors=False)
    vals.sort()
    return float(max(0.0, vals[1]))


# ---------------------------------------------------------------------------
# Phase 4: node_link_data, GEXF, GML, and Pajek I/O
# ---------------------------------------------------------------------------


def node_link_data(G: Any, edges: str = "links") -> Dict[str, Any]:
    """Serializes ``G`` into a NetworkX-compatible node-link JSON dictionary."""
    is_multi = bool(getattr(G, "is_multigraph", lambda: False)())
    nodes_list = []
    for n in G.nodes():
        entry: Dict[str, Any] = {"id": n}
        if hasattr(G, "node_attrs"):
            entry.update(G.node_attrs(n))
        nodes_list.append(entry)

    links_list = []
    if is_multi:
        for u, v, k, data in G.edges(keys=True, data=True):
            item: Dict[str, Any] = {"source": u, "target": v, "key": k}
            item.update(data)
            links_list.append(item)
    else:
        for u, v, data in G.edges(data=True):
            item = {"source": u, "target": v}
            item.update(data)
            links_list.append(item)

    return {
        "directed": bool(G.directed),
        "multigraph": is_multi,
        "graph": dict(getattr(G, "graph", {})),
        "nodes": nodes_list,
        edges: links_list,
    }


def node_link_graph(
    data: Dict[str, Any],
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
) -> Union[Graph, DiGraph, MultiGraph, MultiDiGraph]:
    """Constructs a KernGraph graph from a NetworkX-compatible node-link dictionary."""
    is_dir = bool(data.get("directed", False)) if directed is None else directed
    is_multi = bool(data.get("multigraph", False)) if multigraph is None else multigraph
    if is_multi:
        cls: Any = MultiDiGraph if is_dir else MultiGraph
    else:
        cls = DiGraph if is_dir else Graph

    g = cls(**dict(data.get("graph", {})))
    for n_item in data.get("nodes", []):
        if isinstance(n_item, dict):
            attrs = dict(n_item)
            nid = attrs.pop("id")
            g.add_node(nid, **attrs)
        else:
            g.add_node(n_item)

    raw_links = data.get("links", data.get("edges", []))
    for link in raw_links:
        attrs = dict(link)
        u = attrs.pop("source")
        v = attrs.pop("target")
        if is_multi:
            k = attrs.pop("key", None)
            g.add_edge(u, v, key=k, **attrs)
        else:
            g.add_edge(u, v, **attrs)
    return g


def write_gexf(G: Any, path: Union[str, Path]) -> None:
    """Writes a graph to GEXF 1.2 XML format."""
    from xml.sax.saxutils import escape as xml_escape

    is_multi = bool(getattr(G, "is_multigraph", lambda: False)())
    has_attrs = bool(getattr(G, "_node_attrs", None)) or bool(
        getattr(G, "_edge_attrs", None)
    ) or bool(getattr(G, "_multi_edge_attrs", None))
    if not is_multi and not has_attrs and hasattr(G, "_native"):
        labels = None
        if hasattr(G, "_id_to_label"):
            labels = ["" if x is None else str(x) for x in G._id_to_label]
        G._native.export_gexf(str(path), labels=labels)
        return

    edge_type = "directed" if G.directed else "undirected"
    node_keys: List[str] = []
    edge_keys: List[str] = []
    seen_nk: set = set()
    seen_ek: set = set()
    for _, attrs in G.nodes(data=True):
        for k in attrs:
            if k not in seen_nk:
                seen_nk.add(k)
                node_keys.append(str(k))
    edge_iter = G.edges(keys=True, data=True) if is_multi else G.edges(data=True)
    for item in edge_iter:
        attrs = item[-1]
        for k in attrs:
            if k != "weight" and k not in seen_ek:
                seen_ek.add(k)
                edge_keys.append(str(k))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gexf xmlns="http://www.gexf.net/1.2draft" version="1.2">',
        f'  <graph mode="static" defaultedgetype="{edge_type}">',
    ]
    if node_keys:
        lines.append('    <attributes class="node">')
        for idx, k in enumerate(node_keys):
            lines.append(f'      <attribute id="n{idx}" title="{xml_escape(k)}" type="string" />')
        lines.append("    </attributes>")
    if edge_keys:
        lines.append('    <attributes class="edge">')
        for idx, k in enumerate(edge_keys):
            lines.append(f'      <attribute id="e{idx}" title="{xml_escape(k)}" type="string" />')
        lines.append("    </attributes>")

    nk_idx = {k: f"n{i}" for i, k in enumerate(node_keys)}
    ek_idx = {k: f"e{i}" for i, k in enumerate(edge_keys)}
    quote_esc = {'"': "&quot;"}

    lines.append("    <nodes>")
    for n, attrs in G.nodes(data=True):
        sn = xml_escape(str(n), quote_esc)
        if attrs:
            lines.append(f'      <node id="{sn}" label="{sn}">')
            lines.append("        <attvalues>")
            for k, val in attrs.items():
                v_esc = xml_escape(str(val), quote_esc)
                lines.append(f'          <attvalue for="{nk_idx[str(k)]}" value="{v_esc}" />')
            lines.append("        </attvalues>")
            lines.append("      </node>")
        else:
            lines.append(f'      <node id="{sn}" label="{sn}" />')
    lines.append("    </nodes>")

    lines.append("    <edges>")
    for eid, item in enumerate(edge_iter):
        u, v = item[0], item[1]
        attrs = dict(item[-1])
        w = attrs.pop("weight", None)
        su = xml_escape(str(u), quote_esc)
        sv = xml_escape(str(v), quote_esc)
        w_attr = f' weight="{w}"' if w is not None else ""
        if attrs:
            lines.append(f'      <edge id="{eid}" source="{su}" target="{sv}"{w_attr}>')
            lines.append("        <attvalues>")
            for k, val in attrs.items():
                v_esc = xml_escape(str(val), quote_esc)
                lines.append(f'          <attvalue for="{ek_idx[str(k)]}" value="{v_esc}" />')
            lines.append("        </attvalues>")
            lines.append("      </edge>")
        else:
            lines.append(f'      <edge id="{eid}" source="{su}" target="{sv}"{w_attr} />')
    lines.append("    </edges>")
    lines.append("  </graph>")
    lines.append("</gexf>")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _coerce_attr_str(raw: str, ty: str) -> Any:
    if ty in {"integer", "long", "int"}:
        try:
            return int(raw)
        except ValueError:
            return raw
    if ty in {"float", "double"}:
        try:
            return float(raw)
        except ValueError:
            return raw
    if ty == "boolean":
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return raw


def read_gexf(
    path: Union[str, Path], nodetype: Optional[type] = None
) -> Union[Graph, DiGraph]:
    """Reads a GEXF XML file into a KernGraph ``Graph`` or ``DiGraph``."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(Path(path).read_text(encoding="utf-8"))
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    graph_el = root.find(f"{ns}graph")
    if graph_el is None:
        raise ValueError("GEXF file missing <graph> element")
    directed = graph_el.attrib.get("defaultedgetype", "undirected") == "directed"
    g: Union[Graph, DiGraph] = DiGraph() if directed else Graph()

    node_defs: Dict[str, Tuple[str, str]] = {}
    edge_defs: Dict[str, Tuple[str, str]] = {}
    for attrs_el in graph_el.findall(f"{ns}attributes"):
        cls_kind = attrs_el.attrib.get("class", "node")
        target_map = node_defs if cls_kind == "node" else edge_defs
        for attr_el in attrs_el.findall(f"{ns}attribute"):
            aid = attr_el.attrib.get("id", "")
            title = attr_el.attrib.get("title", aid)
            ty = attr_el.attrib.get("type", "string")
            target_map[aid] = (title, ty)

    nodes_el = graph_el.find(f"{ns}nodes")
    if nodes_el is not None:
        for n_el in nodes_el.findall(f"{ns}node"):
            nid = _coerce_label(n_el.attrib["id"], nodetype)
            n_attrs: Dict[str, Any] = {}
            attvals = n_el.find(f"{ns}attvalues")
            if attvals is not None:
                for av in attvals.findall(f"{ns}attvalue"):
                    aid = av.attrib.get("for", "")
                    title, ty = node_defs.get(aid, (aid, "string"))
                    n_attrs[title] = _coerce_attr_str(av.attrib.get("value", ""), ty)
            g.add_node(nid, **n_attrs)

    edges_el = graph_el.find(f"{ns}edges")
    if edges_el is not None:
        for e_el in edges_el.findall(f"{ns}edge"):
            u = _coerce_label(e_el.attrib["source"], nodetype)
            v = _coerce_label(e_el.attrib["target"], nodetype)
            e_attrs: Dict[str, Any] = {}
            if "weight" in e_el.attrib:
                e_attrs["weight"] = float(e_el.attrib["weight"])
            attvals = e_el.find(f"{ns}attvalues")
            if attvals is not None:
                for av in attvals.findall(f"{ns}attvalue"):
                    aid = av.attrib.get("for", "")
                    title, ty = edge_defs.get(aid, (aid, "string"))
                    e_attrs[title] = _coerce_attr_str(av.attrib.get("value", ""), ty)
            w = e_attrs.pop("weight", None)
            g.add_edge(u, v, weight=float(w) if w is not None else None, **e_attrs)

    return g


def _format_gml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return str(val)
    escaped = str(val).replace('"', "'")
    return f'"{escaped}"'


def write_gml(G: Any, path: Union[str, Path]) -> None:
    """Writes a graph to GML format."""
    is_multi = bool(getattr(G, "is_multigraph", lambda: False)())
    nodes = list(G.nodes())
    node_ids = {n: i for i, n in enumerate(nodes)}
    lines = ["graph [", f"  directed {1 if G.directed else 0}"]
    if is_multi:
        lines.append("  multigraph 1")
    for n in nodes:
        lines.append("  node [")
        lines.append(f"    id {node_ids[n]}")
        lines.append(f'    label "{str(n).replace(chr(34), chr(39))}"')
        if hasattr(G, "node_attrs"):
            for k, v in G.node_attrs(n).items():
                if k not in {"id", "label"}:
                    lines.append(f"    {k} {_format_gml_value(v)}")
        lines.append("  ]")

    edge_iter = G.edges(keys=True, data=True) if is_multi else G.edges(data=True)
    for item in edge_iter:
        u, v = item[0], item[1]
        attrs = item[-1]
        lines.append("  edge [")
        lines.append(f"    source {node_ids[u]}")
        lines.append(f"    target {node_ids[v]}")
        if is_multi:
            lines.append(f"    key {_format_gml_value(item[2])}")
        for k, val in attrs.items():
            lines.append(f"    {k} {_format_gml_value(val)}")
        lines.append("  ]")
    lines.append("]")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_gml(path: Union[str, Path], label: str = "label") -> Union[Graph, DiGraph, MultiGraph, MultiDiGraph]:
    """Reads a GML file into a KernGraph graph."""
    import re

    text = Path(path).read_text(encoding="utf-8")
    tokens = re.findall(r'"[^"]*"|\[|\]|[^\s\[\]]+', text)

    def parse_block(pos: int) -> Tuple[Dict[str, Any], int]:
        out: Dict[str, Any] = {}
        while pos < len(tokens):
            tok = tokens[pos]
            if tok == "]":
                return out, pos + 1
            key = tok
            pos += 1
            if pos >= len(tokens):
                break
            val_tok = tokens[pos]
            if val_tok == "[":
                sub, pos = parse_block(pos + 1)
                if key in out:
                    if isinstance(out[key], list):
                        out[key].append(sub)
                    else:
                        out[key] = [out[key], sub]
                else:
                    out[key] = sub
            else:
                pos += 1
                if val_tok.startswith('"') and val_tok.endswith('"'):
                    val: Any = val_tok[1:-1]
                else:
                    try:
                        val = int(val_tok)
                    except ValueError:
                        try:
                            val = float(val_tok)
                        except ValueError:
                            val = val_tok
                out[key] = val
        return out, pos

    parsed, _ = parse_block(0)
    gdata = parsed.get("graph", parsed)
    directed = bool(gdata.get("directed", 0))
    multi = bool(gdata.get("multigraph", 0))
    if multi:
        g: Any = MultiDiGraph() if directed else MultiGraph()
    else:
        g = DiGraph() if directed else Graph()

    raw_nodes = gdata.get("node", [])
    if isinstance(raw_nodes, dict):
        raw_nodes = [raw_nodes]
    id_to_lbl: Dict[Any, Any] = {}
    for nd in raw_nodes:
        nid = nd["id"]
        lbl = nd.get(label, nid) if label else nid
        try:
            if isinstance(lbl, str) and lbl.isdigit():
                lbl_coerced: Any = int(lbl)
            else:
                lbl_coerced = lbl
        except Exception:
            lbl_coerced = lbl
        id_to_lbl[nid] = lbl_coerced
        attrs = {k: v for k, v in nd.items() if k not in {"id", label}}
        g.add_node(lbl_coerced, **attrs)

    raw_edges = gdata.get("edge", [])
    if isinstance(raw_edges, dict):
        raw_edges = [raw_edges]
    for ed in raw_edges:
        u = id_to_lbl.get(ed["source"], ed["source"])
        v = id_to_lbl.get(ed["target"], ed["target"])
        attrs = {k: val for k, val in ed.items() if k not in {"source", "target", "key"}}
        if multi:
            g.add_edge(u, v, key=ed.get("key"), **attrs)
        else:
            g.add_edge(u, v, **attrs)
    return g


def write_pajek(G: Any, path: Union[str, Path]) -> None:
    """Writes a graph to Pajek ``.net`` format."""
    labels = None
    if hasattr(G, "_id_to_label"):
        labels = ["" if x is None else str(x) for x in G._id_to_label]
    G._native.export_pajek(str(path), labels=labels)


def read_pajek(path: Union[str, Path], nodetype: Optional[type] = None) -> Union[Graph, DiGraph]:
    """Reads a Pajek ``.net`` file into a KernGraph ``Graph`` or ``DiGraph``."""
    native, raw_labels = import_pajek_native(str(path))
    labels = [_coerce_label(lbl, nodetype) for lbl in raw_labels]
    cls = DiGraph if native.directed else Graph
    g = cls()
    g._native = native
    g._id_to_label = labels
    g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    g._free_ids = []
    return g
