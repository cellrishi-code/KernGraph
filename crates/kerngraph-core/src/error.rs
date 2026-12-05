use thiserror::Error;

use crate::node::NodeId;

/// Errors produced by `kerngraph-core` graph operations and algorithms.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum GraphError {
    #[error("node id {0:?} is out of bounds (num_nodes={1})")]
    NodeOutOfBounds(NodeId, usize),

    #[error("node id {0} exceeds maximum capacity of u32::MAX - 1")]
    NodeCapacityExceeded(usize),

    #[error("edge id {0} exceeds maximum capacity of u32::MAX - 1")]
    EdgeCapacityExceeded(usize),

    #[error("node {0:?} does not exist or has been removed")]
    NodeNotFound(NodeId),

    #[error("edge ({0:?}, {1:?}) does not exist")]
    EdgeNotFound(NodeId, NodeId),

    #[error("graph contains a negative-weight cycle reachable from source")]
    NegativeCycle,

    #[error("graph contains a cycle; topological sort is undefined")]
    CycleDetected,

    #[error("operation requires a directed graph")]
    RequiresDirected,

    #[error("operation requires an undirected graph")]
    RequiresUndirected,

    #[error("invalid CSR structure: {0}")]
    InvalidCsr(String),

    #[error("invalid partition configuration: {0}")]
    InvalidPartition(String),

    #[error("property error: {0}")]
    PropertyError(String),
}

pub type Result<T> = std::result::Result<T, GraphError>;
