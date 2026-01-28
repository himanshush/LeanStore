//! B-tree implementation with optimistic lock coupling.
//!
//! # Optimistic Lock Coupling
//!
//! Traditional B-tree traversal uses lock coupling (crabbing):
//! 1. Lock parent node
//! 2. Find child pointer
//! 3. Lock child node
//! 4. Release parent lock
//! 5. Repeat until leaf
//!
//! This creates contention at the root and upper levels, as every
//! traversal must pass through them.
//!
//! LeanStore's optimistic lock coupling:
//! 1. Read parent with optimistic latch (no lock)
//! 2. Find child pointer
//! 3. Read child with optimistic latch
//! 4. Validate parent version (no writes occurred)
//! 5. If valid, continue; if not, restart
//!
//! Readers never block each other, and most operations succeed without
//! retries because writes are rare compared to reads.
//!
//! # Node Layout
//!
//! ```text
//! ┌────────────────────────────────────────────────────────────────┐
//! │                      Node Header                               │
//! │ ┌─────────┬──────────┬───────────┬─────────┬────────────────┐ │
//! │ │ is_leaf │ key_count│ free_space│ level   │ (reserved)     │ │
//! │ └─────────┴──────────┴───────────┴─────────┴────────────────┘ │
//! ├────────────────────────────────────────────────────────────────┤
//! │                      Fence Keys                                │
//! │ ┌──────────────────────┬──────────────────────┐               │
//! │ │ lower_fence (prefix) │ upper_fence (prefix) │               │
//! │ └──────────────────────┴──────────────────────┘               │
//! ├────────────────────────────────────────────────────────────────┤
//! │                      Slot Array                                │
//! │ ┌────────┬────────┬────────┬────────┐                         │
//! │ │ Slot 0 │ Slot 1 │ Slot 2 │  ...   │  (grows downward)       │
//! │ └────────┴────────┴────────┴────────┘                         │
//! │                        │                                       │
//! │                        │ (free space)                          │
//! │                        ▼                                       │
//! │ ┌────────┬────────┬────────┬────────┐                         │
//! │ │ Value N│ Value 2│ Value 1│ Value 0│  (grows upward)         │
//! │ └────────┴────────┴────────┴────────┘                         │
//! │                      Data Area                                 │
//! └────────────────────────────────────────────────────────────────┘
//! ```

mod node;
mod tree;

pub use node::{BTreeNode, NodeHeader};
pub use tree::BTree;
