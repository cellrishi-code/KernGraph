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

    def _encode(self, node: Any) -> int:
        enc = getattr(self._graph, "_encode_existing_id", None)
        if enc is not None:
            return enc(node)
        return int(node)

    def nodes(self) -> QueryBuilder:
        """Selects graph nodes as the query target."""
        self._target = "nodes"
        return self

    def edges(self) -> QueryBuilder:
        """Selects graph edges as the query target."""
        self._target = "edges"
        return self

    def neighbors(
        self, seed: Any, hops: int = 1, include_seed: bool = False
    ) -> QueryBuilder:
        """Selects the k-hop neighborhood around ``seed``."""
        self._target = "neighbors"
        self._seed = self._encode(seed)
        self._hops = hops
        self._include_seed = include_seed
        return self

    def shortest_path(
        self, source: Any, target: Any, weighted: bool = False
    ) -> QueryBuilder:
        """Selects nodes along a shortest path from ``source`` to ``target``."""
        self._target = "shortest_path"
        self._source = self._encode(source)
        self._dst_target = self._encode(target)
        self._weighted = weighted
        return self

    def where(self, **predicates: Any) -> QueryBuilder:
        """Adds field predicates (e.g., ``degree__gt=10``, ``id__in=[1, 2]``)."""
        mapper = (
            self._encode
            if getattr(self._graph, "_encode_existing_id", None) is not None
            else None
        )
        for key, value in predicates.items():
            self._predicates.append(_parse_kwarg_predicate(key, value, mapper))
        return self

    def select(self, *fields: str) -> QueryBuilder:
        """Projects only the specified columns."""
        self._select = list(fields)
        return self

    def order_by(self, field: str, descending: bool = False) -> QueryBuilder:
        """Orders result rows by ``field``."""
        self._order_by = (field, descending)
        return self

    def limit(self, n: int) -> QueryBuilder:
        """Limits the number of returned rows (enabling early termination when unordered)."""
        if n < 0:
            raise ValueError("limit must be non-negative")
        self._limit = int(n)
        return self

    def subgraph(self, extract: bool = True) -> QueryBuilder:
        """Extracts an induced CsrGraph over matched nodes or edges."""
        self._extract_subgraph = extract
        return self

    def aggregate(self, **aggs: Union[str, Tuple[str, str]]) -> QueryBuilder:
        """Adds Rust-computed aggregations (e.g., ``total="count"``, ``avg_deg=("mean", "degree")``)."""
        for alias, spec in aggs.items():
            if spec == "count":
                self._aggregations.append((alias, "count", None))
            elif isinstance(spec, (tuple, list)) and len(spec) == 2:
                self._aggregations.append((alias, str(spec[0]), str(spec[1])))
            else:
                raise ValueError(
                    f"Invalid aggregation '{alias}': expected 'count' or (op, field)"
                )
        return self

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
