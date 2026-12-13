//! # kerngraph-core
//!
//! Independent, memory-efficient Rust graph storage and algorithm engine for KernGraph.
//! Contains zero Python dependencies.

pub mod algorithms;
pub mod attributes;
pub mod edge;
pub mod error;
pub mod generators;
pub mod node;
pub mod storage;
pub mod workspace;

pub use attributes::{PropertyColumn, PropertyType, PropertyValue, TypedPropertyStore};
pub use edge::{Edge, WeightedEdge};
pub use error::{GraphError, Result};
pub use node::{EdgeId, NodeId};
pub use storage::{
    CompactionStats, CsrGraph, GraphView, MemoryReport, MultiEdgeEntry, MutableGraph,
    MutableMultiGraph, PartitionMetadata, ReverseIndex,
};
pub use workspace::{
    CentralityWorkspace, CompactBitset, ComponentWorkspace, ShortestPathWorkspace,
    TraversalWorkspace,
};
