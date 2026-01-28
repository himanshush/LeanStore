//! Buffer Manager - The heart of LeanStore.
//!
//! The buffer manager is responsible for:
//! - Managing buffer frames (memory allocated for pages)
//! - Pointer swizzling and unswizzling
//! - Page eviction with the cooling stage
//! - Coordinating page loads from storage
//!
//! # Key Design Decisions
//!
//! ## Pointer Swizzling
//!
//! Traditional buffer pools use a hash table to map page IDs to buffer frames.
//! Every page access requires a hash lookup, which becomes a bottleneck.
//!
//! LeanStore eliminates this by "swizzling" page references. When a page is loaded:
//! 1. Allocate a buffer frame
//! 2. Find all page ID references in parent pages
//! 3. Replace those page IDs with direct memory pointers (swizzled)
//!
//! Now traversals use direct pointer dereferencing - no hash lookups needed.
//!
//! ## The Cooling Stage
//!
//! The challenge with swizzling: when we want to evict a page, there might be
//! swizzled pointers to it somewhere in the buffer pool. We can't just evict it.
//!
//! Solution: The cooling stage.
//! 1. Mark the page as "cooling" (candidate for eviction)
//! 2. Find and unswizzle all pointers to this page
//! 3. Now the page can be safely evicted
//!
//! ## Buffer Frame States
//!
//! ```text
//!                    load page
//!     ┌──────────────────────────────┐
//!     │                              ▼
//! ┌───┴───┐   access    ┌─────────────────┐
//! │ COLD  │ ◄────────── │      HOT        │
//! │(disk) │             │ (in memory,     │
//! └───────┘             │  actively used) │
//!     ▲                 └────────┬────────┘
//!     │                          │ eviction candidate
//!     │                          ▼
//!     │                 ┌─────────────────┐
//!     │    evict        │    COOLING      │
//!     └─────────────────│ (in memory,     │
//!                       │  being evicted) │
//!                       └─────────────────┘
//! ```

mod frame;
mod manager;
mod swip;

pub use frame::{BufferFrame, FrameState};
pub use manager::{BufferManager, BufferManagerConfig};
pub use swip::Swip;
