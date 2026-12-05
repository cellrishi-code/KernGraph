use kerngraph_core::GraphError;
use kerngraph_query::QueryError;
use kerngraph_storage::StorageError;
use kerngraph_viz::VizError;
use pyo3::exceptions::{PyIOError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::PyErr;

pub fn graph_err_to_py(err: GraphError) -> PyErr {
    match err {
        GraphError::NodeNotFound(_) | GraphError::EdgeNotFound(_, _) => {
            PyKeyError::new_err(err.to_string())
        }
        GraphError::NodeOutOfBounds(_, _)
        | GraphError::NodeCapacityExceeded(_)
        | GraphError::EdgeCapacityExceeded(_)
        | GraphError::RequiresDirected
        | GraphError::RequiresUndirected
        | GraphError::InvalidCsr(_)
        | GraphError::InvalidPartition(_)
        | GraphError::PropertyError(_) => PyValueError::new_err(err.to_string()),
        GraphError::NegativeCycle | GraphError::CycleDetected => {
            PyValueError::new_err(err.to_string())
        }
    }
}

pub fn storage_err_to_py(err: StorageError) -> PyErr {
    match err {
        StorageError::Io(e) => PyIOError::new_err(e.to_string()),
        StorageError::Graph(g) => graph_err_to_py(g),
        StorageError::InvalidMagic
        | StorageError::UnsupportedVersion(_)
        | StorageError::Corrupted(_)
        | StorageError::ChecksumMismatch { .. }
        | StorageError::Truncated(_)
        | StorageError::Policy(_) => PyValueError::new_err(err.to_string()),
        StorageError::Transaction(msg) => PyRuntimeError::new_err(msg),
    }
}

pub fn query_err_to_py(err: QueryError) -> PyErr {
    match err {
        QueryError::Graph(g) => graph_err_to_py(g),
        QueryError::UnsupportedField { .. }
        | QueryError::InvalidPredicate { .. }
        | QueryError::InvalidQuery(_) => PyValueError::new_err(err.to_string()),
    }
}

pub fn viz_err_to_py(err: VizError) -> PyErr {
    match err {
        VizError::Graph(g) => graph_err_to_py(g),
        VizError::UnsupportedLayout(_) | VizError::InvalidParameter(_) => {
            PyValueError::new_err(err.to_string())
        }
    }
}
