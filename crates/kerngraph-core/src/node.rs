use std::fmt;

use crate::error::{GraphError, Result};

/// Compact 32-bit node identifier.
///
/// `u32::MAX` is reserved as a tombstone sentinel for mutable adjacency lists.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(transparent)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Sentinel value marking deleted/tombstoned adjacency entries.
    pub const TOMBSTONE: NodeId = NodeId(u32::MAX);

    #[inline]
    pub const fn new(id: u32) -> Option<Self> {
        if id == u32::MAX {
            None
        } else {
            Some(NodeId(id))
        }
    }

    #[inline]
    pub fn try_from_usize(id: usize) -> Result<Self> {
        if id >= u32::MAX as usize {
            Err(GraphError::NodeCapacityExceeded(id))
        } else {
            Ok(NodeId(id as u32))
        }
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn is_tombstone(self) -> bool {
        self.0 == u32::MAX
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for NodeId {
    #[inline]
    fn from(value: u32) -> Self {
        NodeId(value)
    }
}

/// Compact 32-bit edge identifier.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(transparent)]
pub struct EdgeId(pub u32);

impl EdgeId {
    pub const INVALID: EdgeId = EdgeId(u32::MAX);

    #[inline]
    pub fn try_from_usize(id: usize) -> Result<Self> {
        if id >= u32::MAX as usize {
            Err(GraphError::EdgeCapacityExceeded(id))
        } else {
            Ok(EdgeId(id as u32))
        }
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl fmt::Display for EdgeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
