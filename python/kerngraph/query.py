"""Declarative Python query builder executed in Rust via kerngraph-query."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union


@dataclass
class QueryResult:
    """Result returned by executing a KernGraph declarative query."""

    columns: List[str]
    rows: List[List[Any]]
    aggregates: Optional[Dict[str, float]]
    subgraph: Any
    plan_summary: str

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Converts tabular query rows into a list of column-keyed dictionaries."""
        return [dict(zip(self.columns, row)) for row in self.rows]

    def to_pandas(self) -> Any:
        """Converts tabular query rows into a Pandas DataFrame."""
        try:
            import pandas as pd  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pandas is required for QueryResult.to_pandas(); install with `pip install pandas`."
            ) from exc
        if not self.rows:
            return pd.DataFrame(columns=self.columns)
        return pd.DataFrame(self.rows, columns=self.columns)

    def to_polars(self) -> Any:
        """Converts tabular query rows into a Polars DataFrame."""
        try:
            import polars as pl  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "polars is required for QueryResult.to_polars(); install with `pip install polars`."
            ) from exc
        if not self.rows:
            return pl.DataFrame({col: [] for col in self.columns})
        return pl.DataFrame(self.rows, schema=self.columns, orient="row")

    def to_arrow(self) -> Any:
        """Converts tabular query rows into a PyArrow Table."""
        try:
            import pyarrow as pa  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pyarrow is required for QueryResult.to_arrow(); install with `pip install pyarrow`."
            ) from exc
        cols = {
            col: [row[idx] for row in self.rows]
            for idx, col in enumerate(self.columns)
        }
        return pa.table(cols)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


_VALID_OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "in"}


def _parse_kwarg_predicate(
    key: str,
    value: Any,
    label_mapper: Optional[Callable[[Any], int]] = None,
) -> Tuple[str, str, Any]:
    if "__" in key:
        field, op = key.rsplit("__", 1)
        if op not in _VALID_OPS:
            raise ValueError(
                f"Unsupported predicate operator '{op}' in '{key}'. "
                f"Supported operators: {sorted(_VALID_OPS)}"
            )
    else:
        field, op = key, "eq"

    if label_mapper is not None and field in {"id", "source", "target"}:
        if op == "in":
            value = [label_mapper(v) for v in value]
        else:
            value = label_mapper(value)

    return (field, op, value)


class CompiledQuery:
    """Reusable compiled query specification bound to a target graph."""

    def __init__(
        self,
        graph: Any,
        target: str,
        predicates: List[Tuple[str, str, Any]],
        select: List[str],
        order_by: Optional[Tuple[str, bool]],
        limit: Optional[int],
        extract_subgraph: bool,
        aggregations: List[Tuple[str, str, Optional[str]]],
        seed: Optional[int] = None,
        hops: Optional[int] = None,
        include_seed: bool = False,
        source: Optional[int] = None,
        dst_target: Optional[int] = None,
        weighted: bool = False,
    ) -> None:
        self._graph = graph
        self._target = target
        self._predicates = list(predicates)
        self._select = list(select)
        self._order_by = order_by
        self._limit = limit
        self._extract_subgraph = extract_subgraph
        self._aggregations = list(aggregations)
        self._seed = seed
        self._hops = hops
        self._include_seed = include_seed
        self._source = source
        self._dst_target = dst_target
        self._weighted = weighted

    def execute(self) -> QueryResult:
        """Executes the compiled query in the Rust query engine."""
        native = self._graph._native
        raw = native.execute_query(
            target=self._target,
            seed=self._seed,
            hops=self._hops,
            include_seed=self._include_seed,
            source=self._source,
            dst_target=self._dst_target,
            weighted=self._weighted,
            predicates=self._predicates,
            select=self._select,
            order_by=self._order_by,
            limit=self._limit,
            extract_subgraph=self._extract_subgraph,
            aggregations=self._aggregations,
        )

        columns: List[str] = raw["columns"]
        rows: List[List[Any]] = raw["rows"]

        # Map internal Rust NodeIds back to Python labels for labelled Graph/DiGraph
        decode_node = getattr(self._graph, "_decode_id", None)
        if decode_node is not None and rows:
            node_cols = [
                i for i, col in enumerate(columns) if col in {"id", "source", "target"}
            ]
            if node_cols:
                for row in rows:
                    for idx in node_cols:
                        if row[idx] is not None:
                            row[idx] = decode_node(row[idx])

        sub = raw["subgraph"]
        if sub is not None:
            from .graphs import CsrGraph

            sub = CsrGraph._from_native(
                sub,
                id_to_label=getattr(self._graph, "_id_to_label", None),
                label_to_id=getattr(self._graph, "_label_to_id", None),
            )

        return QueryResult(
            columns=columns,
            rows=rows,
            aggregates=raw["aggregates"],
            subgraph=sub,
            plan_summary=raw["plan_summary"],
        )


class QueryBuilder:
    """Fluent declarative query builder for KernGraph graphs.

    Example::

        result = (
            G.query()
             .nodes()
             .where(degree__gt=10)
             .select("id", "degree")
             .execute()
        )
    """

    def __init__(self, graph: Any) -> None:
        self._graph = graph
        self._target: str = "nodes"
        self._seed: Optional[int] = None
        self._hops: Optional[int] = None
        self._include_seed: bool = False
        self._source: Optional[int] = None
        self._dst_target: Optional[int] = None
        self._weighted: bool = False
        self._predicates: List[Tuple[str, str, Any]] = []
        self._select: List[str] = []
        self._order_by: Optional[Tuple[str, bool]] = None
        self._limit: Optional[int] = None
        self._extract_subgraph: bool = False
        self._aggregations: List[Tuple[str, str, Optional[str]]] = []

    def _clone(self) -> QueryBuilder:
        qb = QueryBuilder(self._graph)
        qb._target = self._target
        qb._seed = self._seed
        qb._hops = self._hops
        qb._include_seed = self._include_seed
        qb._source = self._source
        qb._dst_target = self._dst_target
        qb._weighted = self._weighted
        qb._predicates = list(self._predicates)
        qb._select = list(self._select)
        qb._order_by = self._order_by
        qb._limit = self._limit
        qb._extract_subgraph = self._extract_subgraph
        qb._aggregations = list(self._aggregations)
        return qb

    def _encode(self, node: Any) -> int:
        enc = getattr(self._graph, "_encode_existing_id", None)
        if enc is not None:
            return enc(node)
        return int(node)

    def nodes(self) -> QueryBuilder:
        """Selects graph nodes as the query target."""
        qb = self._clone()
        qb._target = "nodes"
        return qb

    def edges(self) -> QueryBuilder:
        """Selects graph edges as the query target."""
        qb = self._clone()
        qb._target = "edges"
        return qb

    def neighbors(
        self, seed: Any, hops: int = 1, include_seed: bool = False
    ) -> QueryBuilder:
        """Selects the k-hop neighborhood around ``seed``."""
        qb = self._clone()
        qb._target = "neighbors"
        qb._seed = qb._encode(seed)
        qb._hops = hops
        qb._include_seed = include_seed
        return qb

    def shortest_path(
        self, source: Any, target: Any, weighted: bool = False
    ) -> QueryBuilder:
        """Selects nodes along a shortest path from ``source`` to ``target``."""
        qb = self._clone()
        qb._target = "shortest_path"
        qb._source = qb._encode(source)
        qb._dst_target = qb._encode(target)
        qb._weighted = weighted
        return qb

    def where(self, **predicates: Any) -> QueryBuilder:
        """Adds field predicates (e.g., ``degree__gt=10``, ``id__in=[1, 2]``)."""
        qb = self._clone()
        mapper = (
            qb._encode
            if getattr(qb._graph, "_encode_existing_id", None) is not None
            else None
        )
        for key, value in predicates.items():
            qb._predicates.append(_parse_kwarg_predicate(key, value, mapper))
        return qb

    def select(self, *fields: str) -> QueryBuilder:
        """Projects only the specified columns."""
        qb = self._clone()
        qb._select = list(fields)
        return qb

    def order_by(self, field: str, descending: bool = False) -> QueryBuilder:
        """Orders result rows by ``field``."""
        qb = self._clone()
        qb._order_by = (field, descending)
        return qb

    def limit(self, n: int) -> QueryBuilder:
        """Limits the number of returned rows (enabling early termination when unordered)."""
        if n < 0:
            raise ValueError("limit must be non-negative")
        qb = self._clone()
        qb._limit = int(n)
        return qb

    def subgraph(self, extract: bool = True) -> QueryBuilder:
        """Extracts an induced CsrGraph over matched nodes or edges."""
        qb = self._clone()
        qb._extract_subgraph = extract
        return qb

    def aggregate(self, **aggs: Union[str, Tuple[str, str]]) -> QueryBuilder:
        """Adds Rust-computed aggregations (e.g., ``total="count"``, ``avg_deg=("mean", "degree")``)."""
        qb = self._clone()
        for alias, spec in aggs.items():
            if spec == "count":
                qb._aggregations.append((alias, "count", None))
            elif isinstance(spec, (tuple, list)) and len(spec) == 2:
                qb._aggregations.append((alias, str(spec[0]), str(spec[1])))
            else:
                raise ValueError(
                    f"Invalid aggregation '{alias}': expected 'count' or (op, field)"
                )
        return qb

    def compile(self) -> CompiledQuery:
        """Validates and returns a reusable ``CompiledQuery``."""
        return CompiledQuery(
            graph=self._graph,
            target=self._target,
            predicates=self._predicates,
            select=self._select,
            order_by=self._order_by,
            limit=self._limit,
            extract_subgraph=self._extract_subgraph,
            aggregations=self._aggregations,
            seed=self._seed,
            hops=self._hops,
            include_seed=self._include_seed,
            source=self._source,
            dst_target=self._dst_target,
            weighted=self._weighted,
        )

    def execute(self) -> QueryResult:
        """Compiles and executes the query immediately."""
        return self.compile().execute()
