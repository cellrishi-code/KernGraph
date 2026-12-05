use crate::node::{EdgeId, NodeId};

/// An unweighted edge between two node IDs.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Edge {
    pub source: NodeId,
    pub target: NodeId,
}

impl Edge {
    #[inline]
    pub const fn new(source: NodeId, target: NodeId) -> Self {
        Self { source, target }
    }
}

/// A weighted edge between two node IDs.
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct WeightedEdge {
    pub source: NodeId,
    pub target: NodeId,
    pub weight: f64,
    pub id: Option<EdgeId>,
}

impl WeightedEdge {
    #[inline]
    pub const fn new(source: NodeId, target: NodeId, weight: f64) -> Self {
        Self {
            source,
            target,
            weight,
            id: None,
        }
    }
}
