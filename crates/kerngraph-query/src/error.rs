use kerngraph_core::GraphError;
use thiserror::Error;

/// Errors produced during query validation, planning, and execution.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum QueryError {
    #[error("graph error: {0}")]
    Graph(#[from] GraphError),

    #[error("unsupported field '{field}' for target {target}")]
    UnsupportedField { field: String, target: String },

    #[error("invalid predicate for field '{field}': {reason}")]
    InvalidPredicate { field: String, reason: String },

    #[error("invalid query configuration: {0}")]
    InvalidQuery(String),
}

pub type Result<T> = std::result::Result<T, QueryError>;
