//! # kerngraph-storage
//!
//! Native binary persistence (`.kg` format), read-only memory-mapped CSR storage,
//! and atomic transactional updates with optional write-ahead logging (WAL).

pub mod checksum;
pub mod error;
pub mod format;
pub mod formats_ext;
pub mod graphml;
pub mod mmap;
pub mod text_io;
pub mod transaction;

pub use error::{Result, StorageError};
pub use format::{
    decode_snapshot, encode_csr_snapshot, encode_multigraph_snapshot, encode_mutable_snapshot,
    load_snapshot, parse_header, save_csr, save_multigraph, save_mutable, LoadedGraph,
    SerializationPolicy, SnapshotHeader, KG_VERSION,
};
pub use formats_ext::{export_gexf, export_gml, export_pajek, import_pajek};
pub use graphml::{export_graphml, import_graphml};
pub use mmap::MmapCsrGraph;
pub use text_io::{
    export_csv, export_edgelist, export_json, import_csv, import_edgelist,
    import_edgelist_labelled, import_json,
};
pub use transaction::{replay_wal, snapshot_metadata_json, GraphOp, GraphTransaction};
