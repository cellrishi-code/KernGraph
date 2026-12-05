use std::cmp::Ordering;
use std::collections::VecDeque;

use kerngraph_core::algorithms::{
    connected_components, dijkstra_path, unweighted_shortest_path,
};
use kerngraph_core::{CsrGraph, GraphError, GraphView, NodeId, TraversalWorkspace};

use crate::ast::{Aggregation, CompareOp, FieldRef, Predicate, QuerySpec, QueryValue};
use crate::error::Result;
use crate::planner::{compile_query, CompiledQuery, ScanStrategy};

/// Result produced by executing a `CompiledQuery` against a `GraphView`.
#[derive(Clone, Debug)]
pub struct QueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<QueryValue>>,
    pub aggregates: Option<Vec<(String, f64)>>,
    pub subgraph: Option<CsrGraph>,
    pub plan_summary: String,
}

fn compare_values(lhs: &QueryValue, op: CompareOp, rhs: &QueryValue) -> bool {
    if op == CompareOp::In {
        if let QueryValue::List(items) = rhs {
            return items.iter().any(|item| compare_values(lhs, CompareOp::Eq, item));
        }
        return false;
    }
    match (lhs, rhs) {
        (QueryValue::Int(a), QueryValue::Int(b)) => match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            CompareOp::Gt => a > b,
            CompareOp::Gte => a >= b,
            CompareOp::Lt => a < b,
            CompareOp::Lte => a <= b,
            CompareOp::In => false,
        },
        (a, b) if a.as_f64().is_some() && b.as_f64().is_some() => {
            let x = a.as_f64().unwrap();
            let y = b.as_f64().unwrap();
            match op {
                CompareOp::Eq => (x - y).abs() <= 1e-12,
                CompareOp::Ne => (x - y).abs() > 1e-12,
                CompareOp::Gt => x > y,
                CompareOp::Gte => x >= y,
                CompareOp::Lt => x < y,
                CompareOp::Lte => x <= y,
                CompareOp::In => false,
            }
        }
        (QueryValue::Bool(a), QueryValue::Bool(b)) => match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            _ => false,
        },
        (QueryValue::Str(a), QueryValue::Str(b)) => match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            CompareOp::Gt => a > b,
            CompareOp::Gte => a >= b,
            CompareOp::Lt => a < b,
            CompareOp::Lte => a <= b,
            CompareOp::In => false,
        },
        _ => false,
    }
}

fn eval_node_field<G: GraphView>(
    graph: &G,
    node: NodeId,
    hop: Option<usize>,
    comp_ids: Option<&[u32]>,
    field: &FieldRef,
) -> QueryValue {
    match field {
        FieldRef::Id => QueryValue::Int(node.as_u32() as i64),
        FieldRef::Degree => {
            let deg = if graph.is_directed() {
                graph.in_degree(node) + graph.out_degree(node)
            } else {
                graph.out_degree(node)
            };
            QueryValue::Int(deg as i64)
        }
        FieldRef::InDegree => QueryValue::Int(graph.in_degree(node) as i64),
        FieldRef::OutDegree => QueryValue::Int(graph.out_degree(node) as i64),
        FieldRef::Component => {
            let cid = comp_ids.map_or(0, |c| c[node.as_usize()]);
            QueryValue::Int(cid as i64)
        }
        FieldRef::Hop => hop.map_or(QueryValue::Null, |h| QueryValue::Int(h as i64)),
        FieldRef::Property(k) => graph
            .node_properties()
            .and_then(|p| p.get(k, node.as_usize()))
            .map(QueryValue::from)
            .unwrap_or(QueryValue::Null),
        _ => QueryValue::Null,
    }
}

fn eval_edge_field(u: NodeId, v: NodeId, w: f64, field: &FieldRef) -> QueryValue {
    match field {
        FieldRef::Source => QueryValue::Int(u.as_u32() as i64),
        FieldRef::Target => QueryValue::Int(v.as_u32() as i64),
        FieldRef::Weight => QueryValue::Float(w),
        _ => QueryValue::Null,
    }
}

fn eval_pred<F: Fn(&FieldRef) -> QueryValue>(pred: &Predicate, get_field: &F) -> bool {
    match pred {
        Predicate::Cmp { field, op, value } => {
            let lhs = get_field(field);
            compare_values(&lhs, *op, value)
        }
        Predicate::And(ps) => ps.iter().all(|p| eval_pred(p, get_field)),
        Predicate::Or(ps) => ps.iter().any(|p| eval_pred(p, get_field)),
        Predicate::Not(p) => !eval_pred(p, get_field),
    }
}

fn compare_query_values(a: &QueryValue, b: &QueryValue) -> Ordering {
    match (a, b) {
        (QueryValue::Int(x), QueryValue::Int(y)) => x.cmp(y),
        (x, y) if x.as_f64().is_some() && y.as_f64().is_some() => {
            x.as_f64().unwrap().total_cmp(&y.as_f64().unwrap())
        }
        (QueryValue::Str(x), QueryValue::Str(y)) => x.cmp(y),
        (QueryValue::Bool(x), QueryValue::Bool(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

/// Executes a declarative `QuerySpec` by compiling and running it in Rust.
pub fn execute_spec<G: GraphView>(graph: &G, spec: QuerySpec) -> Result<QueryResult> {
    let compiled = compile_query(spec)?;
    execute_compiled(graph, &compiled)
}

/// Executes a pre-compiled `CompiledQuery` against any `GraphView`.
pub fn execute_compiled<G: GraphView>(graph: &G, plan: &CompiledQuery) -> Result<QueryResult> {
    let comp_ids = if plan.needs_components {
        let comps = connected_components(graph);
        let mut map = vec![u32::MAX; graph.node_capacity()];
        for (cid, nodes) in comps.iter().enumerate() {
            for &nid in nodes {
                map[nid.as_usize()] = cid as u32;
            }
        }
        Some(map)
    } else {
        None
    };

    let columns: Vec<String> = plan.select_fields.iter().map(|f| f.name()).collect();
    let mut rows: Vec<Vec<QueryValue>> = Vec::new();
    let mut sort_keys: Vec<QueryValue> = Vec::new();
    let mut matched_nodes: Vec<NodeId> = Vec::new();
    let mut matched_edges: Vec<(NodeId, NodeId, f64)> = Vec::new();

    // Aggregation accumulators (streaming without storing unnecessary rows when no row fields needed)
    let mut agg_counts: Vec<usize> = vec![0; plan.spec.aggregations.len()];
    let mut agg_sums: Vec<f64> = vec![0.0; plan.spec.aggregations.len()];
    let mut agg_mins: Vec<f64> = vec![f64::INFINITY; plan.spec.aggregations.len()];
    let mut agg_maxs: Vec<f64> = vec![f64::NEG_INFINITY; plan.spec.aggregations.len()];

    let mut update_aggs = |get_field: &dyn Fn(&FieldRef) -> QueryValue| {
        for (idx, (_, agg)) in plan.spec.aggregations.iter().enumerate() {
            match agg {
                Aggregation::Count => agg_counts[idx] += 1,
                Aggregation::Sum(f) | Aggregation::Mean(f) => {
                    if let Some(v) = get_field(f).as_f64() {
                        agg_sums[idx] += v;
                        agg_counts[idx] += 1;
                    }
                }
                Aggregation::Min(f) => {
                    if let Some(v) = get_field(f).as_f64() {
                        agg_mins[idx] = agg_mins[idx].min(v);
                        agg_counts[idx] += 1;
                    }
                }
                Aggregation::Max(f) => {
                    if let Some(v) = get_field(f).as_f64() {
                        agg_maxs[idx] = agg_maxs[idx].max(v);
                        agg_counts[idx] += 1;
                    }
                }
            }
        }
    };

    let only_aggs = !plan.spec.aggregations.is_empty() && plan.spec.select.is_empty();

    match &plan.strategy {
        ScanStrategy::FullNodeScan => {
            for idx in 0..graph.node_capacity() {
                let u = NodeId(idx as u32);
                if !graph.has_node(u) {
                    continue;
                }
                let getter = |f: &FieldRef| eval_node_field(graph, u, None, comp_ids.as_deref(), f);
                if !plan.spec.predicates.iter().all(|p| eval_pred(p, &getter)) {
                    continue;
                }
                update_aggs(&getter);
                if plan.spec.extract_subgraph {
                    matched_nodes.push(u);
                }
                if !only_aggs {
                    rows.push(plan.select_fields.iter().map(&getter).collect());
                    if let Some((ref sf, _)) = plan.spec.order_by {
                        sort_keys.push(getter(sf));
                    }
                    if let Some(lim) = plan.early_stop_limit {
                        if rows.len() >= lim {
                            break;
                        }
                    }
                }
            }
        }
        ScanStrategy::IndexedNodeLookup(ids) => {
            for &u in ids {
                if !graph.has_node(u) {
                    continue;
                }
                let getter = |f: &FieldRef| eval_node_field(graph, u, None, comp_ids.as_deref(), f);
                if !plan.spec.predicates.iter().all(|p| eval_pred(p, &getter)) {
                    continue;
                }
                update_aggs(&getter);
                if plan.spec.extract_subgraph {
                    matched_nodes.push(u);
                }
                if !only_aggs {
                    rows.push(plan.select_fields.iter().map(&getter).collect());
                    if let Some((ref sf, _)) = plan.spec.order_by {
                        sort_keys.push(getter(sf));
                    }
                    if let Some(lim) = plan.early_stop_limit {
                        if rows.len() >= lim {
                            break;
                        }
                    }
                }
            }
        }
        ScanStrategy::NeighborTraversal {
            seed,
            hops,
            include_seed,
        } => {
            if !graph.has_node(*seed) {
                return Err(GraphError::NodeNotFound(*seed).into());
            }
            let mut visited = vec![false; graph.node_capacity()];
            let mut queue = VecDeque::new();
            visited[seed.as_usize()] = true;
            queue.push_back((*seed, 0usize));
            let mut reached: Vec<(NodeId, usize)> = Vec::new();

            while let Some((u, depth)) = queue.pop_front() {
                if depth > 0 || *include_seed {
                    reached.push((u, depth));
                }
                if depth >= *hops {
                    continue;
                }
                graph.visit_out_neighbors(u, |v, _| {
                    let vi = v.as_usize();
                    if !visited[vi] {
                        visited[vi] = true;
                        queue.push_back((v, depth + 1));
                    }
                });
            }

            for (u, hop) in reached {
                let getter =
                    |f: &FieldRef| eval_node_field(graph, u, Some(hop), comp_ids.as_deref(), f);
                if !plan.spec.predicates.iter().all(|p| eval_pred(p, &getter)) {
                    continue;
                }
                update_aggs(&getter);
                if plan.spec.extract_subgraph {
                    matched_nodes.push(u);
                }
                if !only_aggs {
                    rows.push(plan.select_fields.iter().map(&getter).collect());
                    if let Some((ref sf, _)) = plan.spec.order_by {
                        sort_keys.push(getter(sf));
                    }
                    if let Some(lim) = plan.early_stop_limit {
                        if rows.len() >= lim {
                            break;
                        }
                    }
                }
            }
        }
        ScanStrategy::ShortestPathLookup {
            source,
            target,
            weighted,
        } => {
            let path = if *weighted {
                dijkstra_path(graph, *source, *target)?.map(|(_, p)| p)
            } else {
                let mut ws = TraversalWorkspace::new();
                unweighted_shortest_path(graph, *source, *target, &mut ws)?
            };
            if let Some(nodes) = path {
                for u in nodes {
                    let getter =
                        |f: &FieldRef| eval_node_field(graph, u, None, comp_ids.as_deref(), f);
                    if !plan.spec.predicates.iter().all(|p| eval_pred(p, &getter)) {
                        continue;
                    }
                    update_aggs(&getter);
                    if plan.spec.extract_subgraph {
                        matched_nodes.push(u);
                    }
                    if !only_aggs {
                        rows.push(plan.select_fields.iter().map(&getter).collect());
                        if let Some((ref sf, _)) = plan.spec.order_by {
                            sort_keys.push(getter(sf));
                        }
                    }
                }
            }
        }
        ScanStrategy::EdgeScan => {
            let directed = graph.is_directed();
            'outer: for u_idx in 0..graph.node_capacity() {
                let u = NodeId(u_idx as u32);
                if !graph.has_node(u) {
                    continue;
                }
                let mut stop = false;
                graph.visit_out_neighbors(u, |v, w| {
                    if stop {
                        return;
                    }
                    if !directed && u.0 > v.0 {
                        return;
                    }
                    let getter = |f: &FieldRef| eval_edge_field(u, v, w, f);
                    if !plan.spec.predicates.iter().all(|p| eval_pred(p, &getter)) {
                        return;
                    }
                    update_aggs(&getter);
                    if plan.spec.extract_subgraph {
                        matched_edges.push((u, v, w));
                    }
                    if !only_aggs {
                        rows.push(plan.select_fields.iter().map(&getter).collect());
                        if let Some((ref sf, _)) = plan.spec.order_by {
                            sort_keys.push(getter(sf));
                        }
                        if let Some(lim) = plan.early_stop_limit {
                            if rows.len() >= lim {
                                stop = true;
                            }
                        }
                    }
                });
                if stop {
                    break 'outer;
                }
            }
        }
    }

    if let Some((_, desc)) = plan.spec.order_by {
        let mut indices: Vec<usize> = (0..rows.len()).collect();
        indices.sort_by(|&i, &j| {
            let ord = compare_query_values(&sort_keys[i], &sort_keys[j]);
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });
        let old_rows = std::mem::take(&mut rows);
        let mut opt_rows: Vec<Option<Vec<QueryValue>>> = old_rows.into_iter().map(Some).collect();
        for idx in indices {
            if let Some(r) = opt_rows[idx].take() {
                rows.push(r);
            }
        }
    }

    if let Some(lim) = plan.spec.limit {
        if rows.len() > lim {
            rows.truncate(lim);
        }
    }

    let aggregates = if plan.spec.aggregations.is_empty() {
        None
    } else {
        let mut out = Vec::with_capacity(plan.spec.aggregations.len());
        for (i, (alias, agg)) in plan.spec.aggregations.iter().enumerate() {
            let val = match agg {
                Aggregation::Count => agg_counts[i] as f64,
                Aggregation::Sum(_) => agg_sums[i],
                Aggregation::Min(_) => {
                    if agg_counts[i] == 0 {
                        0.0
                    } else {
                        agg_mins[i]
                    }
                }
                Aggregation::Max(_) => {
                    if agg_counts[i] == 0 {
                        0.0
                    } else {
                        agg_maxs[i]
                    }
                }
                Aggregation::Mean(_) => {
                    if agg_counts[i] == 0 {
                        0.0
                    } else {
                        agg_sums[i] / (agg_counts[i] as f64)
                    }
                }
            };
            out.push((alias.clone(), val));
        }
        Some(out)
    };

    let subgraph = if plan.spec.extract_subgraph {
        Some(build_subgraph(graph, &matched_nodes, &matched_edges)?)
    } else {
        None
    };

    Ok(QueryResult {
        columns,
        rows,
        aggregates,
        subgraph,
        plan_summary: plan.summary(),
    })
}

fn build_subgraph<G: GraphView>(
    graph: &G,
    nodes: &[NodeId],
    edges: &[(NodeId, NodeId, f64)],
) -> Result<CsrGraph> {
    if !edges.is_empty() {
        let mut edge_pairs = Vec::with_capacity(edges.len());
        let mut ws = Vec::with_capacity(edges.len());
        let mut max_node = 0usize;
        for &(u, v, w) in edges {
            max_node = max_node.max(u.as_usize() + 1).max(v.as_usize() + 1);
            edge_pairs.push((u, v));
            ws.push(w);
        }
        return Ok(CsrGraph::from_edges(
            max_node,
            graph.is_directed(),
            &edge_pairs,
            Some(&ws),
        )?);
    }

    let n = graph.node_capacity();
    let mut in_sub = vec![false; n];
    for &u in nodes {
        if u.as_usize() < n {
            in_sub[u.as_usize()] = true;
        }
    }
    let mut sub_edges = Vec::new();
    let mut sub_weights = Vec::new();
    for &u in nodes {
        graph.visit_out_neighbors(u, |v, w| {
            if in_sub[v.as_usize()] && (graph.is_directed() || u.0 <= v.0) {
                sub_edges.push((u, v));
                sub_weights.push(w);
            }
        });
    }
    Ok(CsrGraph::from_edges(
        n,
        graph.is_directed(),
        &sub_edges,
        Some(&sub_weights),
    )?)
}
