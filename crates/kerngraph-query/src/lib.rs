//! # kerngraph-query
//!
//! Declarative graph query planner and Rust execution engine.

pub mod ast;
pub mod error;
pub mod executor;
pub mod planner;

pub use ast::{
    Aggregation, CompareOp, FieldRef, Predicate, QuerySpec, QueryTarget, QueryValue,
};
pub use error::{QueryError, Result};
pub use executor::{execute_compiled, execute_spec, QueryResult};
pub use planner::{compile_query, CompiledQuery, ScanStrategy};
