//! Buffer Manager implementation.
//!
//! The buffer manager coordinates all buffer pool operations:
//! - Allocating and freeing buffer frames
//! - Loading pages from storage
//! - Evicting pages using the cooling stage
//! - Managing the swizzling of page references

use crate::buffer::{BufferFrame, FrameState, Swip};
use crate::error::{Error, Result};
use crate::storage::StorageManager;
use crate::sync::OptimisticLatch;
use crate::{PageId, INVALID_PAGE_ID};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Configuration for the buffer manager.
#[derive(Debug, Clone)]
pub struct BufferManagerConfig {
    /// Total number of buffer frames in the pool
    pub pool_size: usize,
    /// Number of frames to keep in the free list before triggering eviction
    pub free_list_target: usize,
    /// Maximum number of frames in the cooling stage
    pub cooling_stage_size: usize,
}

impl Default for BufferManagerConfig {
    fn default() -> Self {
        Self {
            pool_size: 1024,              // 16 MB with 16 KB pages
            free_list_target: 64,         // Keep 64 frames ready
            cooling_stage_size: 128,      // Up to 128 frames cooling
        }
    }
}

/// The buffer manager manages all buffer frames and page access.
///
/// # Architecture
///
/// ```text
/// ┌─────────────────────────────────────────────────────────────────┐
/// │                       Buffer Manager                            │
/// │  ┌──────────────────────────────────────────────────────────┐  │
/// │  │                    Buffer Pool                            │  │
/// │  │  ┌─────────┐ ┌─────────┐ ┌─────────┐     ┌─────────┐    │  │
/// │  │  │ Frame 0 │ │ Frame 1 │ │ Frame 2 │ ... │ Frame N │    │  │
/// │  │  └─────────┘ └─────────┘ └─────────┘     └─────────┘    │  │
/// │  └──────────────────────────────────────────────────────────┘  │
/// │                                                                 │
/// │  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐ │
/// │  │  Free List   │  │ Cooling FIFO  │  │    Page ID → Frame   │ │
/// │  │  (available  │  │ (eviction     │  │    Hash Table        │ │
/// │  │   frames)    │  │  candidates)  │  │    (for unswizzled)  │ │
/// │  └──────────────┘  └───────────────┘  └──────────────────────┘ │
/// └─────────────────────────────────────────────────────────────────┘
/// ```
pub struct BufferManager {
    /// Configuration
    config: BufferManagerConfig,

    /// The buffer pool - array of buffer frames
    frames: Box<[BufferFrame]>,

    /// Free list of available frame indices
    free_list: Mutex<VecDeque<usize>>,

    /// Cooling stage - frames that are candidates for eviction
    cooling_fifo: Mutex<VecDeque<usize>>,

    /// Page ID to frame index mapping (for unswizzled access)
    /// This is the "slow path" - swizzled pointers bypass this entirely
    page_table: parking_lot::RwLock<std::collections::HashMap<PageId, usize>>,

    /// Latch for page table modifications
    page_table_latch: OptimisticLatch,

    /// Storage manager for disk I/O
    storage: Arc<StorageManager>,

    /// Next page ID to allocate
    next_page_id: AtomicU64,

    /// Statistics
    stats: BufferStats,
}

/// Statistics for buffer manager operations.
#[derive(Debug, Default)]
pub struct BufferStats {
    /// Number of page hits (found in buffer pool)
    pub hits: AtomicU64,
    /// Number of page misses (had to load from disk)
    pub misses: AtomicU64,
    /// Number of pages evicted
    pub evictions: AtomicU64,
    /// Number of dirty pages written back
    pub writebacks: AtomicU64,
}

impl BufferManager {
    /// Create a new buffer manager with the given configuration.
    pub fn new(config: BufferManagerConfig, storage: Arc<StorageManager>) -> Self {
        let pool_size = config.pool_size;

        // Allocate buffer frames
        let frames: Vec<BufferFrame> = (0..pool_size).map(|_| BufferFrame::new()).collect();
        let frames = frames.into_boxed_slice();

        // Initialize free list with all frame indices
        let free_list: VecDeque<usize> = (0..pool_size).collect();

        Self {
            config,
            frames,
            free_list: Mutex::new(free_list),
            cooling_fifo: Mutex::new(VecDeque::new()),
            page_table: parking_lot::RwLock::new(std::collections::HashMap::new()),
            page_table_latch: OptimisticLatch::new(),
            storage,
            next_page_id: AtomicU64::new(1), // 0 is invalid
            stats: BufferStats::default(),
        }
    }

    /// Create a buffer manager with default configuration.
    pub fn with_storage(storage: Arc<StorageManager>) -> Self {
        Self::new(BufferManagerConfig::default(), storage)
    }

    /// Get a reference to a buffer frame by index.
    #[inline]
    pub fn frame(&self, index: usize) -> &BufferFrame {
        &self.frames[index]
    }

    /// Allocate a new page and return its ID.
    pub fn allocate_page(&self) -> Result<PageId> {
        let page_id = self.next_page_id.fetch_add(1, Ordering::Relaxed);
        Ok(page_id)
    }

    /// Fix a page in the buffer pool (pin it in memory).
    ///
    /// This is the main entry point for accessing pages. It:
    /// 1. Checks if the page is already in the buffer pool
    /// 2. If not, loads it from storage
    /// 3. Returns a reference to the buffer frame
    ///
    /// The term "fix" comes from traditional buffer pool terminology,
    /// meaning to pin the page in memory so it won't be evicted.
    pub fn fix_page(&self, page_id: PageId) -> Result<&BufferFrame> {
        if page_id == INVALID_PAGE_ID {
            return Err(Error::InvalidPageId(page_id));
        }

        // Fast path: check if page is already in buffer pool
        if let Some(frame_idx) = self.lookup_page(page_id) {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            let frame = &self.frames[frame_idx];

            // Move from cooling back to hot if needed
            if frame.state() == FrameState::Cooling {
                frame.set_state(FrameState::Hot);
            }

            return Ok(frame);
        }

        // Slow path: load from storage
        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        self.load_page(page_id)
    }

    /// Fix a page using a Swip (handles both swizzled and unswizzled).
    ///
    /// This is the preferred method when traversing data structures.
    /// If the Swip is swizzled, it directly returns the frame.
    /// If unswizzled, it loads the page and optionally swizzles the Swip.
    ///
    /// # Safety
    ///
    /// The returned frame reference is valid only while the frame is pinned.
    /// The caller must ensure the Swip's swizzled pointer remains valid.
    pub fn fix_page_swip<'a>(&'a self, swip: &'a Swip) -> Result<&'a BufferFrame> {
        if swip.is_swizzled() {
            // Fast path: already swizzled, just dereference
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            unsafe { Ok(swip.frame()) }
        } else {
            // Slow path: need to load and potentially swizzle
            let page_id = swip.page_id();
            self.fix_page(page_id)
        }
    }

    /// Unfix a page (unpin it from memory).
    ///
    /// This marks the page as a candidate for eviction. In LeanStore,
    /// unfixed pages enter the cooling stage before being evicted.
    pub fn unfix_page(&self, frame: &BufferFrame) {
        // In a full implementation, this would:
        // 1. Decrement pin count
        // 2. Potentially move to cooling stage
        // For simplicity, we just change state if no longer pinned
        if frame.state() == FrameState::Hot {
            // Could move to cooling here based on policy
        }
    }

    /// Look up a page in the page table.
    fn lookup_page(&self, page_id: PageId) -> Option<usize> {
        let table = self.page_table.read();
        table.get(&page_id).copied()
    }

    /// Load a page from storage into the buffer pool.
    fn load_page(&self, page_id: PageId) -> Result<&BufferFrame> {
        // Get a free frame
        let frame_idx = self.get_free_frame()?;
        let frame = &self.frames[frame_idx];

        // Set up the frame
        frame.set_page_id(page_id);
        frame.set_state(FrameState::Loading);

        // Load data from storage
        {
            let _guard = frame.latch().write();
            unsafe {
                self.storage.read_page(page_id, frame.data_mut())?;
            }
        }

        frame.set_state(FrameState::Hot);

        // Add to page table
        {
            let mut table = self.page_table.write();
            table.insert(page_id, frame_idx);
        }

        Ok(frame)
    }

    /// Get a free frame, evicting if necessary.
    fn get_free_frame(&self) -> Result<usize> {
        // Try to get from free list
        {
            let mut free_list = self.free_list.lock();
            if let Some(idx) = free_list.pop_front() {
                return Ok(idx);
            }
        }

        // No free frames, need to evict
        self.evict_frame()
    }

    /// Evict a frame from the cooling stage.
    fn evict_frame(&self) -> Result<usize> {
        // First, try to get a frame from cooling stage
        let frame_idx = {
            let mut cooling = self.cooling_fifo.lock();
            cooling.pop_front()
        };

        if let Some(idx) = frame_idx {
            let frame = &self.frames[idx];

            // If dirty, write back to storage
            if frame.is_dirty() {
                let page_id = frame.page_id();
                let _guard = frame.latch().write();
                unsafe {
                    self.storage.write_page(page_id, frame.data())?;
                }
                frame.clear_dirty();
                self.stats.writebacks.fetch_add(1, Ordering::Relaxed);
            }

            // Remove from page table
            {
                let mut table = self.page_table.write();
                table.remove(&frame.page_id());
            }

            frame.reset();
            self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            return Ok(idx);
        }

        // No frames in cooling stage, need to move some there
        // This is where we'd implement clock/LRU etc.
        // For now, just fail
        Err(Error::BufferPoolExhausted)
    }

    /// Move a frame to the cooling stage.
    ///
    /// This is the first step of eviction. The frame remains in memory
    /// but is marked as a candidate for eviction.
    pub fn cool_frame(&self, frame_idx: usize) {
        let frame = &self.frames[frame_idx];
        if frame.state() == FrameState::Hot {
            frame.set_state(FrameState::Cooling);
            let mut cooling = self.cooling_fifo.lock();
            cooling.push_back(frame_idx);
        }
    }

    /// Swizzle a Swip to point directly to a buffer frame.
    ///
    /// This converts an unswizzled page ID reference to a direct pointer,
    /// enabling fast traversals.
    ///
    /// # Safety
    ///
    /// The frame must be pinned (fixed) and remain in memory.
    pub unsafe fn swizzle_swip(&self, swip: &Swip, frame: &BufferFrame) {
        swip.swizzle(frame);
    }

    /// Unswizzle a Swip back to a page ID.
    ///
    /// This is called during the cooling stage before eviction.
    pub fn unswizzle_swip(&self, swip: &Swip, page_id: PageId) {
        swip.unswizzle(page_id);
    }

    /// Get buffer pool statistics.
    pub fn stats(&self) -> &BufferStats {
        &self.stats
    }

    /// Get the number of free frames.
    pub fn free_frame_count(&self) -> usize {
        self.free_list.lock().len()
    }

    /// Get the number of frames in the cooling stage.
    pub fn cooling_frame_count(&self) -> usize {
        self.cooling_fifo.lock().len()
    }

    /// Flush all dirty pages to storage.
    pub fn flush_all(&self) -> Result<()> {
        for frame in self.frames.iter() {
            if frame.is_dirty() && frame.state() != FrameState::Free {
                let page_id = frame.page_id();
                let _guard = frame.latch().write();
                unsafe {
                    self.storage.write_page(page_id, frame.data())?;
                }
                frame.clear_dirty();
            }
        }
        self.storage.sync()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::StorageManager;
    use tempfile::tempdir;

    fn create_test_buffer_manager() -> BufferManager {
        let dir = tempdir().unwrap();
        let storage = Arc::new(StorageManager::new(dir.path().join("test.db")).unwrap());
        BufferManager::new(
            BufferManagerConfig {
                pool_size: 10,
                free_list_target: 2,
                cooling_stage_size: 4,
            },
            storage,
        )
    }

    #[test]
    fn test_allocate_page() {
        let bm = create_test_buffer_manager();

        let p1 = bm.allocate_page().unwrap();
        let p2 = bm.allocate_page().unwrap();
        let p3 = bm.allocate_page().unwrap();

        assert_eq!(p1, 1);
        assert_eq!(p2, 2);
        assert_eq!(p3, 3);
    }

    #[test]
    fn test_fix_page() {
        let bm = create_test_buffer_manager();

        let page_id = bm.allocate_page().unwrap();
        let frame = bm.fix_page(page_id).unwrap();

        assert_eq!(frame.page_id(), page_id);
        assert_eq!(frame.state(), FrameState::Hot);
    }

    #[test]
    fn test_invalid_page_id() {
        let bm = create_test_buffer_manager();
        let result = bm.fix_page(INVALID_PAGE_ID);
        assert!(result.is_err());
    }
}
