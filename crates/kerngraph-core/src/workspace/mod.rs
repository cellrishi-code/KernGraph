use std::collections::VecDeque;
use std::mem::size_of;

use crate::node::NodeId;

/// Compact 64-bit word-packed bitset for node membership and visited sets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactBitset {
    words: Vec<u64>,
    len_bits: usize,
}

impl CompactBitset {
    /// Creates a bitset of `num_bits` initialized to `false` (0).
    pub fn new(num_bits: usize) -> Self {
        let num_words = (num_bits + 63) / 64;
        Self {
            words: vec![0u64; num_words],
            len_bits: num_bits,
        }
    }

    /// Creates a bitset of `num_bits` initialized to `true` (1) up to `num_bits`.
    pub fn all_ones(num_bits: usize) -> Self {
        let num_words = (num_bits + 63) / 64;
        let mut words = vec![u64::MAX; num_words];
        let rem = num_bits % 64;
        if rem != 0 && !words.is_empty() {
            let last = words.len() - 1;
            words[last] = (1u64 << rem) - 1;
        }
        Self {
            words,
            len_bits: num_bits,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len_bits
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_bits == 0
    }

    /// Resizes the bitset, initializing new bits to `default`.
    pub fn resize(&mut self, new_len: usize, default: bool) {
        let new_words = (new_len + 63) / 64;
        if new_len > self.len_bits {
            let fill = if default { u64::MAX } else { 0u64 };
            let old_len = self.len_bits;
            self.words.resize(new_words, fill);
            if default {
                // Ensure bits between old_len and next word boundary are set if needed
                let start_word = old_len / 64;
                let start_bit = old_len % 64;
                if start_bit != 0 && start_word < self.words.len() {
                    self.words[start_word] |= !((1u64 << start_bit) - 1);
                }
                let rem = new_len % 64;
                if rem != 0 && !self.words.is_empty() {
                    let last = self.words.len() - 1;
                    self.words[last] &= (1u64 << rem) - 1;
                }
            }
        } else {
            self.words.truncate(new_words);
            let rem = new_len % 64;
            if rem != 0 && !self.words.is_empty() {
                let last = self.words.len() - 1;
                self.words[last] &= (1u64 << rem) - 1;
            }
        }
        self.len_bits = new_len;
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        if idx >= self.len_bits {
            return false;
        }
        let word = self.words[idx >> 6];
        ((word >> (idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len_bits);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        if idx < self.len_bits {
            self.words[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    /// Sets bit `idx` and returns `true` if it was NOT previously set.
    #[inline]
    pub fn test_and_set(&mut self, idx: usize) -> bool {
        debug_assert!(idx < self.len_bits);
        let word = &mut self.words[idx >> 6];
        let mask = 1u64 << (idx & 63);
        let was_unset = (*word & mask) == 0;
        *word |= mask;
        was_unset
    }

    /// Clears all bits to zero without freeing backing memory.
    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    /// Counts the number of set bits.
    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Iterates over indices of set bits in ascending order.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(w_idx, &word)| {
            BitWordIter {
                word,
                base: w_idx << 6,
            }
        })
    }

    pub fn shrink_to_fit(&mut self) {
        self.words.shrink_to_fit();
    }

    pub fn memory_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    pub fn from_raw(words: Vec<u64>, len_bits: usize) -> Self {
        Self { words, len_bits }
    }
}

struct BitWordIter {
    word: u64,
    base: usize,
}

impl Iterator for BitWordIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + tz)
    }
}

/// Reusable workspace for BFS/DFS traversals and unweighted shortest paths.
#[derive(Clone, Debug, Default)]
pub struct TraversalWorkspace {
    pub visited: CompactBitset,
    pub queue: VecDeque<NodeId>,
    pub stack: Vec<NodeId>,
    pub parents: Vec<u32>,
    pub distances: Vec<u32>,
}

impl TraversalWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prepare(&mut self, num_nodes: usize) {
        if self.visited.len() != num_nodes {
            self.visited = CompactBitset::new(num_nodes);
        } else {
            self.visited.clear_all();
        }
        self.queue.clear();
        self.stack.clear();
        self.parents.resize(num_nodes, u32::MAX);
        self.parents.fill(u32::MAX);
        self.distances.resize(num_nodes, u32::MAX);
        self.distances.fill(u32::MAX);
    }

    pub fn memory_bytes(&self) -> usize {
        self.visited.memory_bytes()
            + self.queue.capacity() * size_of::<NodeId>()
            + self.stack.capacity() * size_of::<NodeId>()
            + self.parents.capacity() * size_of::<u32>()
            + self.distances.capacity() * size_of::<u32>()
    }
}

/// Reusable workspace for weighted shortest path algorithms (Dijkstra / Bellman-Ford).
#[derive(Clone, Debug, Default)]
pub struct ShortestPathWorkspace {
    pub distances: Vec<f64>,
    pub parents: Vec<u32>,
    pub settled: CompactBitset,
}

impl ShortestPathWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prepare(&mut self, num_nodes: usize) {
        self.distances.resize(num_nodes, f64::INFINITY);
        self.distances.fill(f64::INFINITY);
        self.parents.resize(num_nodes, u32::MAX);
        self.parents.fill(u32::MAX);
        if self.settled.len() != num_nodes {
            self.settled = CompactBitset::new(num_nodes);
        } else {
            self.settled.clear_all();
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.distances.capacity() * size_of::<f64>()
            + self.parents.capacity() * size_of::<u32>()
            + self.settled.memory_bytes()
    }
}

/// Reusable workspace for PageRank and centrality algorithms.
#[derive(Clone, Debug, Default)]
pub struct CentralityWorkspace {
    pub current: Vec<f64>,
    pub next: Vec<f64>,
}

impl CentralityWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prepare(&mut self, num_nodes: usize, init_val: f64) {
        self.current.resize(num_nodes, init_val);
        self.current.fill(init_val);
        self.next.resize(num_nodes, 0.0);
        self.next.fill(0.0);
    }

    pub fn memory_bytes(&self) -> usize {
        (self.current.capacity() + self.next.capacity()) * size_of::<f64>()
    }
}

/// Reusable workspace for component discovery.
#[derive(Clone, Debug, Default)]
pub struct ComponentWorkspace {
    pub visited: CompactBitset,
    pub queue: Vec<NodeId>,
}

impl ComponentWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prepare(&mut self, num_nodes: usize) {
        if self.visited.len() != num_nodes {
            self.visited = CompactBitset::new(num_nodes);
        } else {
            self.visited.clear_all();
        }
        self.queue.clear();
    }

    pub fn memory_bytes(&self) -> usize {
        self.visited.memory_bytes() + self.queue.capacity() * size_of::<NodeId>()
    }
}
