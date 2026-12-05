use kerngraph_core::NodeId;

use crate::ast::{Aggregation, CompareOp, FieldRef, Predicate, QuerySpec, QueryTarget, QueryValue};
use crate::error::{QueryError, Result};

/// Node scan strategy selected by the query planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanStrategy {
    FullNodeScan,
    IndexedNodeLookup(Vec<NodeId>),
    EdgeScan,
    NeighborTraversal {
        seed: NodeId,
        hops: usize,
        include_seed: bool,
    },
    ShortestPathLookup {
        source: NodeId,
        target: NodeId,
        weighted: bool,
    },
}

/// Validated and optimized execution plan ready for reuse across queries.
#[derive(Clone, Debug)]
pub struct CompiledQuery {
    pub spec: QuerySpec,
    pub strategy: ScanStrategy,
    pub needs_components: bool,
    pub early_stop_limit: Option<usize>,
    pub select_fields: Vec<FieldRef>,
}

impl CompiledQuery {
    pub fn summary(&self) -> String {
        let strat = match &self.strategy {
            ScanStrategy::FullNodeScan => "FullNodeScan".to_string(),
            ScanStrategy::IndexedNodeLookup(ids) => {
                format!("IndexedNodeLookup(count={})", ids.len())
            }
            ScanStrategy::EdgeScan => "EdgeScan".to_string(),
            ScanStrategy::NeighborTraversal { seed, hops, .. } => {
                format!("NeighborTraversal(seed={}, hops={})", seed.0, hops)
            }
            ScanStrategy::ShortestPathLookup {
                source,
                target,
                weighted,
            } => format!(
                "ShortestPathLookup({}->{}, weighted={})",
                source.0, target.0, weighted
            ),
        };
        format!(
            "CompiledQuery(strategy={}, needs_components={}, early_stop={:?})",
            strat, self.needs_components, self.early_stop_limit
        )
    }
}

fn validate_field_for_target(field: &FieldRef, target: &QueryTarget) -> Result<()> {
    match target {
        QueryTarget::Nodes | QueryTarget::ShortestPath { .. } => match field {
            FieldRef::Id
            | FieldRef::Degree
            | FieldRef::InDegree
            | FieldRef::OutDegree
            | FieldRef::Component
            | FieldRef::Property(_) => Ok(()),
            _ => Err(QueryError::UnsupportedField {
                field: field.name(),
                target: "nodes".into(),
            }),
        },
        QueryTarget::Neighbors { .. } => match field {
            FieldRef::Id
            | FieldRef::Degree
            | FieldRef::InDegree
            | FieldRef::OutDegree
            | FieldRef::Component
            | FieldRef::Hop
            | FieldRef::Property(_) => Ok(()),
            _ => Err(QueryError::UnsupportedField {
                field: field.name(),
                target: "neighbors".into(),
            }),
        },
        QueryTarget::Edges => match field {
            FieldRef::Source | FieldRef::Target | FieldRef::Weight => Ok(()),
            _ => Err(QueryError::UnsupportedField {
                field: field.name(),
                target: "edges".into(),
            }),
        },
    }
}

fn validate_predicate(
    pred: &Predicate,
    target: &QueryTarget,
    needs_components: &mut bool,
) -> Result<()> {
    match pred {
        Predicate::Cmp { field, op, value } => {
            validate_field_for_target(field, target)?;
            if *field == FieldRef::Component {
                *needs_components = true;
            }
            if *op == CompareOp::In && !matches!(value, QueryValue::List(_)) {
                return Err(QueryError::InvalidPredicate {
                    field: field.name(),
                    reason: "'in' operator requires a list value".into(),
                });
            }
            if matches!(
                field,
                FieldRef::Id
                    | FieldRef::Degree
                    | FieldRef::InDegree
                    | FieldRef::OutDegree
                    | FieldRef::Component
                    | FieldRef::Source
                    | FieldRef::Target
                    | FieldRef::Weight
                    | FieldRef::Hop
            ) {
                match value {
                    QueryValue::Int(_) | QueryValue::Float(_) => {}
                    QueryValue::List(items) if *op == CompareOp::In => {
                        for item in items {
                            if item.as_f64().is_none() {
                                return Err(QueryError::InvalidPredicate {
                                    field: field.name(),
                                    reason: "numeric field requires numeric list items".into(),
                                });
                            }
                        }
                    }
                    _ => {
                        return Err(QueryError::InvalidPredicate {
                            field: field.name(),
                            reason: "numeric field requires numeric comparison value".into(),
                        });
                    }
                }
            }
            Ok(())
        }
        Predicate::And(ps) | Predicate::Or(ps) => {
            for p in ps {
                validate_predicate(p, target, needs_components)?;
            }
            Ok(())
        }
        Predicate::Not(p) => validate_predicate(p, target, needs_components),
    }
}

fn extract_id_lookup(predicates: &[Predicate]) -> Option<Vec<NodeId>> {
    for pred in predicates {
        if let Predicate::Cmp {
            field: FieldRef::Id,
            op,
            value,
        } = pred
        {
            match op {
                CompareOp::Eq => {
                    if let Some(id) = value.as_i64() {
                        if id >= 0 && (id as usize) < u32::MAX as usize {
                            return Some(vec![NodeId(id as u32)]);
                        }
                    }
                }
                CompareOp::In => {
                    if let QueryValue::List(items) = value {
                        let mut ids = Vec::with_capacity(items.len());
                        for item in items {
                            if let Some(id) = item.as_i64() {
                                if id >= 0 && (id as usize) < u32::MAX as usize {
                                    ids.push(NodeId(id as u32));
                                }
                            }
                        }
                        return Some(ids);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Validates and compiles a `QuerySpec` into an optimized `CompiledQuery`.
pub fn compile_query(spec: QuerySpec) -> Result<CompiledQuery> {
    if let QueryTarget::Neighbors { hops, .. } = spec.target {
        if hops == 0 {
            return Err(QueryError::InvalidQuery(
                "neighborhood hops must be >= 1".into(),
            ));
        }
    }

    let mut needs_components = false;
    for pred in &spec.predicates {
        validate_predicate(pred, &spec.target, &mut needs_components)?;
    }

    let select_fields = if spec.select.is_empty() {
        match &spec.target {
            QueryTarget::Nodes | QueryTarget::ShortestPath { .. } => vec![FieldRef::Id],
            QueryTarget::Neighbors { .. } => vec![FieldRef::Id, FieldRef::Hop],
            QueryTarget::Edges => vec![FieldRef::Source, FieldRef::Target, FieldRef::Weight],
        }
    } else {
        for f in &spec.select {
            validate_field_for_target(f, &spec.target)?;
            if *f == FieldRef::Component {
                needs_components = true;
            }
        }
        spec.select.clone()
    };

    if let Some((ref f, _)) = spec.order_by {
        validate_field_for_target(f, &spec.target)?;
        if *f == FieldRef::Component {
            needs_components = true;
        }
    }

    for (_, agg) in &spec.aggregations {
        match agg {
            Aggregation::Count => {}
            Aggregation::Sum(f)
            | Aggregation::Min(f)
            | Aggregation::Max(f)
            | Aggregation::Mean(f) => {
                validate_field_for_target(f, &spec.target)?;
                if *f == FieldRef::Component {
                    needs_components = true;
                }
            }
        }
    }

    let strategy = match &spec.target {
        QueryTarget::Nodes => {
            if let Some(ids) = extract_id_lookup(&spec.predicates) {
                ScanStrategy::IndexedNodeLookup(ids)
            } else {
                ScanStrategy::FullNodeScan
            }
        }
        QueryTarget::Edges => ScanStrategy::EdgeScan,
        QueryTarget::Neighbors {
            seed,
            hops,
            include_seed,
        } => ScanStrategy::NeighborTraversal {
            seed: *seed,
            hops: *hops,
            include_seed: *include_seed,
        },
        QueryTarget::ShortestPath {
            source,
            target,
            weighted,
        } => ScanStrategy::ShortestPathLookup {
            source: *source,
            target: *target,
            weighted: *weighted,
        },
    };

    let early_stop_limit =
        if spec.order_by.is_none() && spec.aggregations.is_empty() && !spec.extract_subgraph {
            spec.limit
        } else {
            None
        };

    Ok(CompiledQuery {
        spec,
        strategy,
        needs_components,
        early_stop_limit,
        select_fields,
    })
}
