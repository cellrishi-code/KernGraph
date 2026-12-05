use kerngraph_core::{GraphView, MutableGraph, NodeId, PropertyValue};
use kerngraph_query::{
    compile_query, execute_compiled, execute_spec, Aggregation, CompareOp, FieldRef, Predicate,
    QueryError, QuerySpec, QueryTarget, QueryValue, ScanStrategy,
};

#[test]
fn query_nodes_with_degree_filter_projection_and_limit() {
    let mut g = MutableGraph::new(6, false).unwrap();
    g.add_edges_from([
        (NodeId(0), NodeId(1)),
        (NodeId(0), NodeId(2)),
        (NodeId(0), NodeId(3)),
        (NodeId(1), NodeId(2)),
        (NodeId(4), NodeId(5)),
    ])
    .unwrap();
    g.set_node_property(NodeId(0), "role", PropertyValue::Str("hub".into()))
        .unwrap();

    let spec = QuerySpec::new(QueryTarget::Nodes)
        .with_predicate(Predicate::Cmp {
            field: FieldRef::Degree,
            op: CompareOp::Gte,
            value: QueryValue::Int(2),
        })
        .with_select(vec![
            FieldRef::Id,
            FieldRef::Degree,
            FieldRef::Property("role".into()),
        ])
        .with_order_by(FieldRef::Degree, true)
        .with_limit(2);

    let res = execute_spec(&g, spec).unwrap();
    assert_eq!(res.columns, vec!["id", "degree", "role"]);
    assert_eq!(res.rows.len(), 2);
    assert_eq!(res.rows[0][0], QueryValue::Int(0));
    assert_eq!(res.rows[0][1], QueryValue::Int(3));
    assert_eq!(res.rows[0][2], QueryValue::Str("hub".into()));
}

#[test]
fn query_planner_uses_index_lookup_and_early_stop() {
    let g = MutableGraph::new(100, false).unwrap();
    let spec = QuerySpec::new(QueryTarget::Nodes)
        .with_predicate(Predicate::Cmp {
            field: FieldRef::Id,
            op: CompareOp::Eq,
            value: QueryValue::Int(42),
        })
        .with_limit(1);

    let compiled = compile_query(spec).unwrap();
    assert!(matches!(
        compiled.strategy,
        ScanStrategy::IndexedNodeLookup(_)
    ));
    assert_eq!(compiled.early_stop_limit, Some(1));

    let res = execute_compiled(&g, &compiled).unwrap();
    assert_eq!(res.rows, vec![vec![QueryValue::Int(42)]]);
}

#[test]
fn query_neighbors_components_aggregations_and_subgraph() {
    let mut g = MutableGraph::new(6, false).unwrap();
    g.add_edges_from([
        (NodeId(0), NodeId(1)),
        (NodeId(1), NodeId(2)),
        (NodeId(2), NodeId(3)),
        (NodeId(4), NodeId(5)),
    ])
    .unwrap();

    // 2-hop neighbors from 0 -> {1, 2}
    let nbr_spec = QuerySpec::new(QueryTarget::Neighbors {
        seed: NodeId(0),
        hops: 2,
        include_seed: false,
    })
    .with_select(vec![FieldRef::Id, FieldRef::Hop, FieldRef::Component])
    .with_subgraph(true);
    let nbr_res = execute_spec(&g, nbr_spec).unwrap();
    assert_eq!(nbr_res.rows.len(), 2);
    let sub = nbr_res.subgraph.unwrap();
    assert_eq!(sub.edge_count(), 1); // edge (1, 2)

    // Aggregation on edge weights
    let edge_spec = QuerySpec::new(QueryTarget::Edges)
        .with_aggregation("edge_count", Aggregation::Count)
        .with_aggregation("total_weight", Aggregation::Sum(FieldRef::Weight));
    let edge_res = execute_spec(&g, edge_spec).unwrap();
    let aggs = edge_res.aggregates.unwrap();
    assert_eq!(aggs[0], ("edge_count".to_string(), 4.0));
    assert_eq!(aggs[1], ("total_weight".to_string(), 4.0));
}

#[test]
fn query_validation_rejects_invalid_fields() {
    let bad = QuerySpec::new(QueryTarget::Edges).with_select(vec![FieldRef::Degree]);
    assert!(matches!(
        compile_query(bad),
        Err(QueryError::UnsupportedField { .. })
    ));
}
