//! Buffer frame implementation.
//!
//! A buffer frame is a slot in the buffer pool that can hold one page.
//! Each frame has associated metadata for synchronization and state tracking.

use crate::sync::OptimisticLatch;
use crate::wal::LSN;
use crate::{PageId, PAGE_SIZE};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// State of a buffer frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameState {
    /// Frame is free and not holding any page
    Free = 0,
    /// Frame holds a page that is actively being accessed
    Hot = 1,
    /// Frame holds a page that is a candidate for eviction
    Cooling = 2,
    /// Frame is being loaded from disk
    Loading = 3,
    /// Frame is being written to disk
    Flushing = 4,
}

impl From<u8> for FrameState {
    fn from(v: u8) -> Self {
        match v {
            0 => FrameState::Free,
            1 => FrameState::Hot,
            2 => FrameState::Cooling,
            3 => FrameState::Loading,
            4 => FrameState::Flushing,
            _ => FrameState::Free,
        }
    }
}

/// A buffer frame holds a page in memory along with its metadata.
///
/// # Memory Layout
///
/// The frame contains:
/// - An optimistic latch for synchronization
/// - Metadata (page ID, state, dirty flag, LSN)
/// - The actual page data (PAGE_SIZE bytes)
///
/// # Safety
///
/// The page data is stored in an `UnsafeCell` because multiple threads may
/// need to access it concurrently. Access is synchronized through the
/// optimistic latch.
#[repr(C)]
pub struct BufferFrame {
    /// Optimistic latch for this frame
    latch: OptimisticLatch,

    /// The page ID this frame is holding (0 if free)
    page_id: AtomicU64,

    /// Current state of this frame
    state: AtomicU8,

    /// Whether the page has been modified since last flush
    dirty: AtomicU8,

    /// Page ID of the parent page (for unswizzling during eviction)
    /// This is needed to find and update the parent's swizzled pointer
    parent_page_id: AtomicU64,

    /// Offset within parent page where the swizzled pointer is stored
    parent_slot: AtomicU64,

    /// Log Sequence Number of the last modification to this page.
    /// Used for WAL recovery - we only redo operations with LSN > page_lsn.
    page_lsn: AtomicU64,

    /// Padding to align page data
    _padding: [u8; 8],

    /// The actual page data
    /// Using UnsafeCell because we need interior mutability with custom sync
    data: UnsafeCell<[u8; PAGE_SIZE]>,
}

// Safety: BufferFrame uses atomic operations and the optimistic latch for sync
unsafe impl Send for BufferFrame {}
unsafe impl Sync for BufferFrame {}

impl BufferFrame {
    /// Create a new empty buffer frame.
    pub fn new() -> Self {
        Self {
            latch: OptimisticLatch::new(),
            page_id: AtomicU64::new(0),
            state: AtomicU8::new(FrameState::Free as u8),
            dirty: AtomicU8::new(0),
            parent_page_id: AtomicU64::new(0),
            parent_slot: AtomicU64::new(0),
            page_lsn: AtomicU64::new(0),
            _padding: [0; 8],
            data: UnsafeCell::new([0; PAGE_SIZE]),
        }
    }

    /// Get the optimistic latch for this frame.
    #[inline]
    pub fn latch(&self) -> &OptimisticLatch {
        &self.latch
    }

    /// Get the page ID held by this frame.
    #[inline]
    pub fn page_id(&self) -> PageId {
        self.page_id.load(Ordering::Acquire)
    }

    /// Set the page ID for this frame.
    #[inline]
    pub fn set_page_id(&self, page_id: PageId) {
        self.page_id.store(page_id, Ordering::Release);
    }

    /// Get the current state of this frame.
    #[inline]
    pub fn state(&self) -> FrameState {
        FrameState::from(self.state.load(Ordering::Acquire))
    }

    /// Set the state of this frame.
    #[inline]
    pub fn set_state(&self, state: FrameState) {
        self.state.store(state as u8, Ordering::Release);
    }

    /// Check if this frame's page is dirty.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire) != 0
    }

    /// Mark this frame's page as dirty.
    #[inline]
    pub fn mark_dirty(&self) {
        self.dirty.store(1, Ordering::Release);
    }

    /// Clear the dirty flag.
    #[inline]
    pub fn clear_dirty(&self) {
        self.dirty.store(0, Ordering::Release);
    }

    /// Get the parent page ID (for unswizzling).
    #[inline]
    pub fn parent_page_id(&self) -> PageId {
        self.parent_page_id.load(Ordering::Acquire)
    }

    /// Set the parent page ID.
    #[inline]
    pub fn set_parent(&self, parent_page_id: PageId, slot: u64) {
        self.parent_page_id.store(parent_page_id, Ordering::Release);
        self.parent_slot.store(slot, Ordering::Release);
    }

    /// Get the slot offset in the parent page.
    #[inline]
    pub fn parent_slot(&self) -> u64 {
        self.parent_slot.load(Ordering::Acquire)
    }

    /// Get the page LSN (Log Sequence Number of last modification).
    #[inline]
    pub fn page_lsn(&self) -> LSN {
        self.page_lsn.load(Ordering::Acquire)
    }

    /// Set the page LSN after a modification.
    #[inline]
    pub fn set_page_lsn(&self, lsn: LSN) {
        self.page_lsn.store(lsn, Ordering::Release);
    }

    /// Get a pointer to the page data.
    ///
    /// # Safety
    ///
    /// The caller must ensure proper synchronization through the latch.
    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        self.data.get() as *const u8
    }

    /// Get a mutable pointer to the page data.
    ///
    /// # Safety
    ///
    /// The caller must hold an exclusive write lock on the latch.
    #[inline]
    pub fn data_ptr_mut(&self) -> *mut u8 {
        self.data.get() as *mut u8
    }

    /// Get the page data as a slice.
    ///
    /// # Safety
    ///
    /// The caller must ensure proper synchronization through the latch.
    #[inline]
    pub unsafe fn data(&self) -> &[u8] {
        &*self.data.get()
    }

    /// Get the page data as a mutable slice.
    ///
    /// # Safety
    ///
    /// The caller must hold an exclusive write lock on the latch.
    #[inline]
    pub unsafe fn data_mut(&self) -> &mut [u8] {
        &mut *self.data.get()
    }

    /// Reset this frame to its initial state.
    pub fn reset(&self) {
        self.page_id.store(0, Ordering::Release);
        self.state.store(FrameState::Free as u8, Ordering::Release);
        self.dirty.store(0, Ordering::Release);
        self.parent_page_id.store(0, Ordering::Release);
        self.parent_slot.store(0, Ordering::Release);
        self.page_lsn.store(0, Ordering::Release);
    }
}

impl Default for BufferFrame {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frame_state_transitions() {
        let frame = BufferFrame::new();

        assert_eq!(frame.state(), FrameState::Free);
        assert_eq!(frame.page_id(), 0);
        assert!(!frame.is_dirty());

        frame.set_page_id(42);
        frame.set_state(FrameState::Hot);
        frame.mark_dirty();

        assert_eq!(frame.state(), FrameState::Hot);
        assert_eq!(frame.page_id(), 42);
        assert!(frame.is_dirty());

        frame.reset();
        assert_eq!(frame.state(), FrameState::Free);
        assert_eq!(frame.page_id(), 0);
        assert!(!frame.is_dirty());
    }

    #[test]
    fn test_frame_parent_tracking() {
        let frame = BufferFrame::new();

        frame.set_parent(100, 5);
        assert_eq!(frame.parent_page_id(), 100);
        assert_eq!(frame.parent_slot(), 5);
    }
}
