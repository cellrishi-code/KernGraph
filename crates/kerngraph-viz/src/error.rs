use kerngraph_core::GraphError;
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum VizError {
    #[error("graph error: {0}")]
    Graph(#[from] GraphError),

    #[error("unsupported layout algorithm '{0}'")]
    UnsupportedLayout(String),

    #[error("invalid visualization parameter: {0}")]
    InvalidParameter(String),
}

pub type Result<T> = std::result::Result<T, VizError>;
