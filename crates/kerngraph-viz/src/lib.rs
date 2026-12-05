//! # kerngraph-viz
//!
//! Pure-Rust graph layout algorithms and large-graph visualization preprocessing.
//! Independent of rendering backends (Plotly, Matplotlib, WebGL).

pub mod error;
pub mod layout;
pub mod preprocess;

pub use error::{Result, VizError};
pub use layout::{compute_layout, LayoutConfig, LayoutKind, LayoutMetadata, LayoutResult};
pub use preprocess::{
    aggregate_by_community, detect_communities, edge_bundle_controls, lod_select, sample_graph,
    CommunityAggregate, PreparedGraph, SamplingStrategy,
};
