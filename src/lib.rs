//! # LeanStore
//!
//! A high-performance storage engine implementation in Rust, based on the LeanStore
//! paper by Viktor Leis, Michael Haubenschild, Alfons Kemper, and Thomas Neumann.
//!
//! ## Key Concepts
//!
//! ### Pointer Swizzling
//! LeanStore uses pointer swizzling to eliminate the overhead of page ID lookups
//! in the buffer pool. When a page is loaded into memory, all page ID references
//! within that page are "swizzled" - converted to direct memory pointers. This
//! allows traversals (e.g., B-tree lookups) to use direct pointer dereferencing
//! instead of hash table lookups.
//!
//! A swizzled pointer has its MSB (most significant bit) set to distinguish it
//! from an unswizzled page ID.
//!
//! ### Optimistic Latching
//! Instead of traditional read-write locks, LeanStore uses optimistic latches
//! with version counters. Readers don't acquire locks; they read a version,
//! perform their operation, then validate the version hasn't changed. This
//! dramatically reduces contention on read-heavy workloads.
//!
//! ### Buffer Frame States
//! Each buffer frame can be in one of these states:
//! - **Hot**: In memory, actively being accessed
//! - **Cooling**: In memory but a candidate for eviction
//! - **Cold**: Only on disk, not in memory
//!
//! ### Cooling Stage
//! Before evicting a page, LeanStore moves it to a "cooling" stage. This gives
//! the system time to "unswizzle" any pointers to this page in parent pages.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                        Application                          │
//! └─────────────────────────────────────────────────────────────┘
//!                               │
//!                               ▼
//! ┌─────────────────────────────────────────────────────────────┐
//! │                      B-tree Index                           │
//! │  (Optimistic Lock Coupling for concurrent traversals)       │
//! └─────────────────────────────────────────────────────────────┘
//!                               │
//!                               ▼
//! ┌─────────────────────────────────────────────────────────────┐
//! │                    Buffer Manager                           │
//! │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
//! │  │ Buffer Pool │  │  Swizzling  │  │  Cooling/Eviction   │ │
//! │  │  (Frames)   │  │   Engine    │  │      Manager        │ │
//! │  └─────────────┘  └─────────────┘  └─────────────────────┘ │
//! └─────────────────────────────────────────────────────────────┘
//!                               │
//!                               ▼
//! ┌─────────────────────────────────────────────────────────────┐
//! │                     Storage Layer                           │
//! │            (File I/O, Page Allocation)                      │
//! └─────────────────────────────────────────────────────────────┘
//! ```

#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::new_without_default)]

pub mod buffer;
pub mod btree;
pub mod error;
pub mod storage;
pub mod sync;
pub mod wal;

pub use error::{Error, Result};

/// Page size in bytes (16 KB - common for modern SSDs)
pub const PAGE_SIZE: usize = 16 * 1024;

/// Page ID type - uniquely identifies a page on disk
pub type PageId = u64;

/// Marker value for an invalid/null page ID
pub const INVALID_PAGE_ID: PageId = 0;

/// The MSB is used to distinguish swizzled pointers from page IDs
/// If MSB is set, the value is a swizzled pointer; otherwise it's a page ID
pub const SWIZZLE_BIT: u64 = 1 << 63;

/// Check if a value represents a swizzled pointer
#[inline]
pub fn is_swizzled(value: u64) -> bool {
    value & SWIZZLE_BIT != 0
}

/// Convert a memory address to a swizzled pointer value
#[inline]
pub fn swizzle(ptr: *const u8) -> u64 {
    (ptr as u64) | SWIZZLE_BIT
}

/// Extract the memory address from a swizzled pointer value
#[inline]
pub fn unswizzle(value: u64) -> *const u8 {
    (value & !SWIZZLE_BIT) as *const u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swizzle_roundtrip() {
        let addr = 0x7fff_dead_beef_u64;
        let ptr = addr as *const u8;
        let swizzled = swizzle(ptr);

        assert!(is_swizzled(swizzled));
        assert_eq!(unswizzle(swizzled), ptr);
    }

    #[test]
    fn test_page_id_not_swizzled() {
        let page_id: PageId = 12345;
        assert!(!is_swizzled(page_id));
    }
}
