"""Standard graph file format readers/writers and PyData (Pandas / SciPy) interop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Type, Union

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


def read_graphml(
    path: Union[str, Path], nodetype: Optional[type] = None
) -> Union[Graph, DiGraph]:
    """Reads a GraphML XML file into a KernGraph ``Graph`` or ``DiGraph``."""
    native, raw_labels = import_graphml_native(str(path))
    if nodetype is not None:
        labels: List[Any] = [nodetype(lbl) for lbl in raw_labels]
    else:
        try:
            labels = [int(lbl) for lbl in raw_labels]
        except ValueError:
            labels = list(raw_labels)
    cls = DiGraph if native.directed else Graph
    g = cls()
    g._native = native
    g._id_to_label = labels
    g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    g._free_ids = []
    return g


def write_graphml(G: Any, path: Union[str, Path]) -> None:
    """Writes a graph to GraphML XML format."""
    G.to_graphml(path)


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

    g_cls = create_using if create_using is not None else Graph
    g = g_cls()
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

    if isinstance(g, IndexedGraph):
        g.add_edges_from_arrays(src_col, dst_col, weights=weights_arr)
        return g

    # Fast factorization in NumPy/Pandas if available, avoiding per-edge label hashing
    if np.issubdtype(src_col.dtype, np.integer) and np.issubdtype(dst_col.dtype, np.integer):
        combined = np.concatenate([src_col, dst_col])
        uniques, inv = np.unique(combined, return_inverse=True)
        n_edges = len(src_col)
        src_ids = inv[:n_edges].astype(np.uint32, copy=False)
        dst_ids = inv[n_edges:].astype(np.uint32, copy=False)
        labels = uniques.tolist()
        for idx in range(len(labels)):
            g._native.add_node()
        g._id_to_label = labels
        g._label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
        g._native.add_edges_from_arrays(src_ids, dst_ids, weights=weights_arr)
    else:
        if weights_arr is not None:
            g.add_edges_from(zip(src_col.tolist(), dst_col.tolist(), weights_arr.tolist()))
        else:
            g.add_edges_from(zip(src_col.tolist(), dst_col.tolist()))

    if extra_cols:
        col_vals = {c: df[c].tolist() for c in extra_cols}
        s_list = src_col.tolist()
        d_list = dst_col.tolist()
        for idx in range(len(s_list)):
            attrs = {c: col_vals[c][idx] for c in extra_cols}
            g.set_edge_attrs(s_list[idx], d_list[idx], **attrs)
    return g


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

    rows = []
    for u, v, data in G.edges(data=True):
        row = {source: u, target: v}
        row.update(data)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=[source, target])
    return pd.DataFrame(rows)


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
    if isinstance(G, CsrGraph) and nodelist is None:
        offsets, dests, ws = G.to_csr_arrays()
        vals = ws if (ws is not None and weight is not None) else np.ones(len(dests), dtype=np.float64)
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
