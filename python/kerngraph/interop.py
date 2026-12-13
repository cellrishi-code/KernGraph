"""Standard graph file format readers/writers and PyData (Pandas / SciPy) interop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from ._kerngraph import (
    import_edgelist_labelled_native,
    import_edgelist_native,
    import_graphml_native,
)
from .graphs import CsrGraph, DiGraph, Graph, IndexedGraph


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
