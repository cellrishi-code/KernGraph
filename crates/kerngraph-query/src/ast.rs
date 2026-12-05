use kerngraph_core::{NodeId, PropertyValue};

/// Target entity set for a declarative KernGraph query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryTarget {
    Nodes,
    Edges,
    Neighbors {
        seed: NodeId,
        hops: usize,
        include_seed: bool,
    },
    ShortestPath {
        source: NodeId,
        target: NodeId,
        weighted: bool,
    },
}

/// Referencable column/attribute in predicates, projections, sorting, and aggregations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FieldRef {
    Id,
    Degree,
    InDegree,
    OutDegree,
    Component,
    Source,
    Target,
    Weight,
    Hop,
    Property(String),
}

impl FieldRef {
    pub fn name(&self) -> String {
        match self {
            FieldRef::Id => "id".to_string(),
            FieldRef::Degree => "degree".to_string(),
            FieldRef::InDegree => "in_degree".to_string(),
            FieldRef::OutDegree => "out_degree".to_string(),
            FieldRef::Component => "component".to_string(),
            FieldRef::Source => "source".to_string(),
            FieldRef::Target => "target".to_string(),
            FieldRef::Weight => "weight".to_string(),
            FieldRef::Hop => "hop".to_string(),
            FieldRef::Property(k) => k.clone(),
        }
    }
}

/// Scalar value in query predicates and projected results.
#[derive(Clone, Debug, PartialEq)]
pub enum QueryValue {
    Null,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<QueryValue>),
}

impl QueryValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            QueryValue::Int(x) => Some(*x as f64),
            QueryValue::Float(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            QueryValue::Int(x) => Some(*x),
            _ => None,
        }
    }
}

impl From<PropertyValue> for QueryValue {
    fn from(value: PropertyValue) -> Self {
        match value {
            PropertyValue::Int(x) => QueryValue::Int(x),
            PropertyValue::Float(x) => QueryValue::Float(x),
            PropertyValue::Bool(b) => QueryValue::Bool(b),
            PropertyValue::Str(s) => QueryValue::Str(s),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    In,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Predicate {
    Cmp {
        field: FieldRef,
        op: CompareOp,
        value: QueryValue,
    },
    And(Vec<Predicate>),
    Or(Vec<Predicate>),
    Not(Box<Predicate>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Aggregation {
    Count,
    Sum(FieldRef),
    Min(FieldRef),
    Max(FieldRef),
    Mean(FieldRef),
}

/// Declarative query specification built by Python or Rust callers before planning.
#[derive(Clone, Debug, PartialEq)]
pub struct QuerySpec {
    pub target: QueryTarget,
    pub predicates: Vec<Predicate>,
    pub select: Vec<FieldRef>,
    pub order_by: Option<(FieldRef, bool)>,
    pub limit: Option<usize>,
    pub extract_subgraph: bool,
    pub aggregations: Vec<(String, Aggregation)>,
}

impl QuerySpec {
    pub fn new(target: QueryTarget) -> Self {
        Self {
            target,
            predicates: Vec::new(),
            select: Vec::new(),
            order_by: None,
            limit: None,
            extract_subgraph: false,
            aggregations: Vec::new(),
        }
    }

    pub fn with_predicate(mut self, pred: Predicate) -> Self {
        self.predicates.push(pred);
        self
    }

    pub fn with_select(mut self, fields: Vec<FieldRef>) -> Self {
        self.select = fields;
        self
    }

    pub fn with_order_by(mut self, field: FieldRef, descending: bool) -> Self {
        self.order_by = Some((field, descending));
        self
    }

    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    pub fn with_subgraph(mut self, extract: bool) -> Self {
        self.extract_subgraph = extract;
        self
    }

    pub fn with_aggregation(mut self, alias: impl Into<String>, agg: Aggregation) -> Self {
        self.aggregations.push((alias.into(), agg));
        self
    }
}
