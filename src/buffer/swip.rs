//! Swip (Swizzled Page Pointer) implementation.
//!
//! A Swip is the core abstraction for pointer swizzling in LeanStore.
//! It can represent either:
//! - An unswizzled page ID (for pages not in memory)
//! - A swizzled pointer (direct memory address for pages in memory)
//!
//! The MSB (most significant bit) distinguishes between the two:
//! - MSB = 0: Page ID
//! - MSB = 1: Swizzled pointer
//!
//! # Why Swizzling?
//!
//! Traditional buffer pools require a hash table lookup for every page access:
//! ```text
//! page_id → hash(page_id) → bucket → linear search → frame pointer
//! ```
//!
//! With swizzling, traversals use direct pointer dereferencing:
//! ```text
//! swizzled_pointer → frame pointer (single dereference!)
//! ```
//!
//! This eliminates hash table contention and cache misses for hot paths.

use crate::buffer::BufferFrame;
use crate::{is_swizzled, swizzle, unswizzle, PageId, SWIZZLE_BIT};
use std::sync::atomic::{AtomicU64, Ordering};

/// A Swizzled Page Pointer.
///
/// This is a 64-bit value that can represent either a page ID or a
/// direct pointer to a buffer frame. The MSB indicates which form it's in.
///
/// # Thread Safety
///
/// Swip uses atomic operations and can be safely shared between threads.
/// However, the actual swizzling/unswizzling operations must be coordinated
/// with the buffer manager.
#[derive(Debug)]
#[repr(transparent)]
pub struct Swip {
    value: AtomicU64,
}

impl Swip {
    /// Create a new Swip from a page ID (unswizzled).
    #[inline]
    pub fn from_page_id(page_id: PageId) -> Self {
        debug_assert!(
            page_id & SWIZZLE_BIT == 0,
            "page ID must not have MSB set"
        );
        Self {
            value: AtomicU64::new(page_id),
        }
    }

    /// Create a new Swip from a buffer frame pointer (swizzled).
    ///
    /// # Safety
    ///
    /// The frame pointer must be valid and must remain valid for as long
    /// as this Swip exists in swizzled form.
    #[inline]
    pub fn from_frame(frame: &BufferFrame) -> Self {
        Self {
            value: AtomicU64::new(swizzle(frame as *const BufferFrame as *const u8)),
        }
    }

    /// Create an empty/null Swip.
    #[inline]
    pub fn null() -> Self {
        Self {
            value: AtomicU64::new(0),
        }
    }

    /// Check if this Swip is null.
    #[inline]
    pub fn is_null(&self) -> bool {
        self.value.load(Ordering::Acquire) == 0
    }

    /// Check if this Swip is swizzled (points to memory).
    #[inline]
    pub fn is_swizzled(&self) -> bool {
        is_swizzled(self.value.load(Ordering::Acquire))
    }

    /// Get the raw value of this Swip.
    #[inline]
    pub fn raw(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }

    /// Get the page ID (only valid if not swizzled).
    ///
    /// # Panics
    ///
    /// Panics in debug mode if the Swip is swizzled.
    #[inline]
    pub fn page_id(&self) -> PageId {
        let v = self.value.load(Ordering::Acquire);
        debug_assert!(!is_swizzled(v), "cannot get page_id from swizzled Swip");
        v
    }

    /// Get the buffer frame pointer (only valid if swizzled).
    ///
    /// # Safety
    ///
    /// The caller must ensure the Swip is swizzled and the frame is still valid.
    ///
    /// # Panics
    ///
    /// Panics in debug mode if the Swip is not swizzled.
    #[inline]
    pub unsafe fn frame(&self) -> &BufferFrame {
        let v = self.value.load(Ordering::Acquire);
        debug_assert!(is_swizzled(v), "cannot get frame from unswizzled Swip");
        &*(unswizzle(v) as *const BufferFrame)
    }

    /// Swizzle this Swip to point to a buffer frame.
    ///
    /// # Safety
    ///
    /// The frame must remain valid for as long as the Swip is swizzled.
    /// This operation should be coordinated with the buffer manager.
    #[inline]
    pub unsafe fn swizzle(&self, frame: &BufferFrame) {
        let ptr = swizzle(frame as *const BufferFrame as *const u8);
        self.value.store(ptr, Ordering::Release);
    }

    /// Unswizzle this Swip back to a page ID.
    ///
    /// This stores the given page ID, clearing the swizzle bit.
    #[inline]
    pub fn unswizzle(&self, page_id: PageId) {
        debug_assert!(page_id & SWIZZLE_BIT == 0, "page ID must not have MSB set");
        self.value.store(page_id, Ordering::Release);
    }

    /// Atomically compare and swap the Swip value.
    ///
    /// Returns `Ok(())` if the swap succeeded, `Err(current)` otherwise.
    #[inline]
    pub fn compare_exchange(
        &self,
        expected: u64,
        new: u64,
    ) -> Result<(), u64> {
        self.value
            .compare_exchange(expected, new, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
    }
}

impl Clone for Swip {
    fn clone(&self) -> Self {
        Self {
            value: AtomicU64::new(self.value.load(Ordering::Acquire)),
        }
    }
}

impl Default for Swip {
    fn default() -> Self {
        Self::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swip_page_id() {
        let swip = Swip::from_page_id(42);
        assert!(!swip.is_swizzled());
        assert!(!swip.is_null());
        assert_eq!(swip.page_id(), 42);
    }

    #[test]
    fn test_swip_null() {
        let swip = Swip::null();
        assert!(swip.is_null());
        assert!(!swip.is_swizzled());
    }

    #[test]
    fn test_swip_swizzle_unswizzle() {
        let frame = BufferFrame::new();
        let swip = Swip::from_page_id(42);

        unsafe {
            swip.swizzle(&frame);
        }
        assert!(swip.is_swizzled());

        swip.unswizzle(42);
        assert!(!swip.is_swizzled());
        assert_eq!(swip.page_id(), 42);
    }

    #[test]
    fn test_swip_from_frame() {
        let frame = BufferFrame::new();
        let swip = Swip::from_frame(&frame);

        assert!(swip.is_swizzled());
        unsafe {
            let frame_ref = swip.frame();
            assert_eq!(
                frame_ref as *const BufferFrame,
                &frame as *const BufferFrame
            );
        }
    }
}
