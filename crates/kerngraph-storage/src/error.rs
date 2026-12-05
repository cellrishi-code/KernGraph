use kerngraph_core::GraphError;
use thiserror::Error;

/// Errors returned by persistence, memory-mapping, and transaction operations.
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("graph error: {0}")]
    Graph(#[from] GraphError),

    #[error("invalid .kg file magic header")]
    InvalidMagic,

    #[error("unsupported .kg format version {0} (supported: 1)")]
    UnsupportedVersion(u32),

    #[error("corrupted .kg file: {0}")]
    Corrupted(String),

    #[error("checksum mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    ChecksumMismatch { expected: u32, actual: u32 },

    #[error("unexpected end of file while reading {0}")]
    Truncated(&'static str),

    #[error("serialization policy error: {0}")]
    Policy(String),

    #[error("transaction error: {0}")]
    Transaction(String),
}

pub type Result<T> = std::result::Result<T, StorageError>;
