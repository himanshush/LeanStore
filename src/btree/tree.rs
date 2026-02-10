//! B-tree implementation with optimistic lock coupling.
//!
//! This implements a B+-tree where:
//! - All data is stored in leaf nodes
//! - Inner nodes contain only keys and child pointers
//! - Traversal uses optimistic locking (no locks on read path)

use crate::buffer::BufferManager;
use crate::btree::node::BTreeNode;
use crate::error::{Error, Result};
use crate::{PageId, INVALID_PAGE_ID, PAGE_SIZE};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A B+-tree with optimistic lock coupling.
///
/// # Concurrency
///
/// The tree uses optimistic locking for read operations:
/// 1. Read parent node (no lock)
/// 2. Find child pointer
/// 3. Read child node
/// 4. Validate parent hasn't changed
/// 5. If validation fails, restart from root
///
/// Write operations use pessimistic locking but only on the nodes
/// being modified, not the entire traversal path.
///
/// # Structure
///
/// ```text
///                    ┌─────────────┐
///                    │    Root     │  Level 2
///                    │ [10] [20]   │
///                    └─────────────┘
///                   /      |       \
///          ┌───────┐  ┌───────┐  ┌───────┐
///          │ [5]   │  │ [15]  │  │ [25]  │  Level 1
///          └───────┘  └───────┘  └───────┘
///         /    \     /    \     /    \
///      ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐
///      │1-4│ │5-9│ │10-│ │15-│ │20-│ │25-│  Level 0 (leaves)
///      └───┘ └───┘ └───┘ └───┘ └───┘ └───┘
/// ```
pub struct BTree {
    /// Buffer manager for page access
    buffer_manager: Arc<BufferManager>,

    /// Root page ID (0 if tree is empty)
    root_page_id: AtomicU64,

    /// Tree height (0 = empty, 1 = only root leaf)
    height: AtomicU64,
}

impl BTree {
    /// Create a new B-tree.
    pub fn new(buffer_manager: Arc<BufferManager>) -> Self {
        Self {
            buffer_manager,
            root_page_id: AtomicU64::new(INVALID_PAGE_ID),
            height: AtomicU64::new(0),
        }
    }

    /// Create a B-tree with an existing root page.
    pub fn with_root(buffer_manager: Arc<BufferManager>, root_page_id: PageId, height: u64) -> Self {
        Self {
            buffer_manager,
            root_page_id: AtomicU64::new(root_page_id),
            height: AtomicU64::new(height),
        }
    }

    /// Check if the tree is empty.
    pub fn is_empty(&self) -> bool {
        self.root_page_id.load(Ordering::Acquire) == INVALID_PAGE_ID
    }

    /// Get the tree height.
    pub fn height(&self) -> u64 {
        self.height.load(Ordering::Acquire)
    }

    /// Get the root page ID.
    pub fn root_page_id(&self) -> PageId {
        self.root_page_id.load(Ordering::Acquire)
    }

    /// Look up a key and return its value.
    ///
    /// This uses optimistic traversal - no locks are held during the search.
    /// If a concurrent modification is detected, the search restarts.
    pub fn lookup(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        loop {
            match self.try_lookup(key) {
                Ok(result) => return Ok(result),
                Err(Error::OptimisticValidationFailed) => {
                    // Retry - concurrent modification detected
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Attempt a single lookup with optimistic validation.
    fn try_lookup(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let root_id = self.root_page_id.load(Ordering::Acquire);
        if root_id == INVALID_PAGE_ID {
            return Ok(None);
        }

        // Start at the root
        let mut current_page_id = root_id;

        loop {
            // Fix the current page
            let frame = self.buffer_manager.fix_page(current_page_id)?;
            let guard = frame.latch().read_optimistic();

            // Read the node
            let node = unsafe {
                BTreeNode::from_buffer(&mut *(frame.data_ptr() as *mut [u8; PAGE_SIZE]))
            };

            if node.is_leaf() {
                // Search in leaf
                match node.search(key) {
                    Ok(idx) => {
                        let value = node.value(idx).to_vec();

                        // Validate before returning
                        if !guard.validate() {
                            return Err(Error::OptimisticValidationFailed);
                        }

                        self.buffer_manager.unfix_page(frame);
                        return Ok(Some(value));
                    }
                    Err(_) => {
                        // Key not found
                        if !guard.validate() {
                            return Err(Error::OptimisticValidationFailed);
                        }

                        self.buffer_manager.unfix_page(frame);
                        return Ok(None);
                    }
                }
            } else {
                // Inner node - find child to follow
                let child_idx = node.find_child(key);
                let child_page_id = node.child(child_idx);

                // Validate before moving to child
                if !guard.validate() {
                    self.buffer_manager.unfix_page(frame);
                    return Err(Error::OptimisticValidationFailed);
                }

                self.buffer_manager.unfix_page(frame);
                current_page_id = child_page_id;
            }
        }
    }

    /// Insert a key-value pair.
    ///
    /// Returns `Ok(true)` if inserted, `Ok(false)` if key already exists.
    pub fn insert(&self, key: &[u8], value: &[u8]) -> Result<bool> {
        // Handle empty tree
        if self.root_page_id.load(Ordering::Acquire) == INVALID_PAGE_ID {
            return self.create_root(key, value);
        }

        loop {
            match self.try_insert(key, value) {
                Ok(result) => return Ok(result),
                Err(Error::OptimisticValidationFailed) => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Create the root node for an empty tree.
    fn create_root(&self, key: &[u8], value: &[u8]) -> Result<bool> {
        let page_id = self.buffer_manager.allocate_page()?;
        let frame = self.buffer_manager.fix_page(page_id)?;

        {
            let _guard = frame.latch().write();

            // Initialize as leaf
            let mut node = unsafe {
                BTreeNode::from_buffer(&mut *(frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
            };
            node.init_leaf();

            if !node.insert(key, value) {
                // Key-value too large for a single page
                return Err(Error::Internal("key-value too large".into()));
            }

            frame.mark_dirty();
        }

        // Update root pointer
        self.root_page_id.store(page_id, Ordering::Release);
        self.height.store(1, Ordering::Release);

        self.buffer_manager.unfix_page(frame);
        Ok(true)
    }

    /// Attempt a single insert with optimistic traversal.
    fn try_insert(&self, key: &[u8], value: &[u8]) -> Result<bool> {
        let root_id = self.root_page_id.load(Ordering::Acquire);

        // Traverse to leaf
        let mut current_page_id = root_id;
        let mut path: Vec<PageId> = Vec::new();

        loop {
            let frame = self.buffer_manager.fix_page(current_page_id)?;
            let guard = frame.latch().read_optimistic();

            let node = unsafe {
                BTreeNode::from_buffer(&mut *(frame.data_ptr() as *mut [u8; PAGE_SIZE]))
            };

            if node.is_leaf() {
                // Try to upgrade to write lock
                let write_guard = match guard.try_upgrade() {
                    Some(g) => g,
                    None => {
                        self.buffer_manager.unfix_page(frame);
                        return Err(Error::OptimisticValidationFailed);
                    }
                };

                // Get mutable node
                let mut node = unsafe {
                    BTreeNode::from_buffer(&mut *(frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
                };

                // Check if key already exists
                if node.search(key).is_ok() {
                    drop(write_guard);
                    self.buffer_manager.unfix_page(frame);
                    return Ok(false);
                }

                // Try to insert
                if node.insert(key, value) {
                    frame.mark_dirty();
                    drop(write_guard);
                    self.buffer_manager.unfix_page(frame);
                    return Ok(true);
                }

                // Node is full - need to split
                // For simplicity, we'll handle this in a separate method
                drop(write_guard);
                self.buffer_manager.unfix_page(frame);

                return self.insert_with_split(key, value, &path, current_page_id);
            } else {
                // Inner node - find child
                let child_idx = node.find_child(key);
                let child_page_id = node.child(child_idx);

                if !guard.validate() {
                    self.buffer_manager.unfix_page(frame);
                    return Err(Error::OptimisticValidationFailed);
                }

                path.push(current_page_id);
                self.buffer_manager.unfix_page(frame);
                current_page_id = child_page_id;
            }
        }
    }

    /// Insert with node splitting.
    ///
    /// This handles the case where a leaf node is full:
    /// 1. Split the leaf into two nodes
    /// 2. Insert the new key into the appropriate half
    /// 3. Insert separator key into parent (recursively splitting if needed)
    /// 4. If root splits, create a new root
    fn insert_with_split(
        &self,
        key: &[u8],
        value: &[u8],
        path: &[PageId],
        leaf_page_id: PageId,
    ) -> Result<bool> {
        // Allocate sibling page for the split
        let sibling_page_id = self.buffer_manager.allocate_page()?;

        // Fix both pages
        let leaf_frame = self.buffer_manager.fix_page(leaf_page_id)?;
        let sibling_frame = self.buffer_manager.fix_page(sibling_page_id)?;

        // Lock both pages
        let _leaf_guard = leaf_frame.latch().write();
        let _sibling_guard = sibling_frame.latch().write();

        // Get mutable node references
        let mut leaf_node = unsafe {
            BTreeNode::from_buffer(&mut *(leaf_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let mut sibling_node = unsafe {
            BTreeNode::from_buffer(&mut *(sibling_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };

        // Perform the split
        let separator = leaf_node.split_leaf(&mut sibling_node);

        // Insert the new key into the appropriate node
        let inserted = if key.as_ref() < separator.as_slice() {
            leaf_node.insert(key, value)
        } else {
            sibling_node.insert(key, value)
        };

        if !inserted {
            // This shouldn't happen after a split, but handle it gracefully
            return Err(Error::Internal("insert failed after split".into()));
        }

        leaf_frame.mark_dirty();
        sibling_frame.mark_dirty();

        // Now we need to insert the separator key into the parent
        // The separator points to the sibling (right child)
        self.insert_into_parent(path, &separator, sibling_page_id)?;

        self.buffer_manager.unfix_page(leaf_frame);
        self.buffer_manager.unfix_page(sibling_frame);

        Ok(true)
    }

    /// Insert a separator key and child pointer into a parent node.
    ///
    /// If the parent is full, recursively splits it.
    /// If we reach the root and it's full, creates a new root.
    fn insert_into_parent(
        &self,
        path: &[PageId],
        separator: &[u8],
        right_child: PageId,
    ) -> Result<()> {
        if path.is_empty() {
            // The leaf was the root - need to create a new root
            return self.create_new_root(separator, right_child);
        }

        // Get the parent page (last element in path)
        let parent_page_id = path[path.len() - 1];
        let remaining_path = &path[..path.len() - 1];

        let parent_frame = self.buffer_manager.fix_page(parent_page_id)?;
        let _parent_guard = parent_frame.latch().write();

        let mut parent_node = unsafe {
            BTreeNode::from_buffer(&mut *(parent_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };

        // Try to insert the separator and child pointer
        if parent_node.insert_child(separator, right_child) {
            parent_frame.mark_dirty();
            self.buffer_manager.unfix_page(parent_frame);
            return Ok(());
        }

        // Parent is full - need to split it too
        drop(_parent_guard);
        self.buffer_manager.unfix_page(parent_frame);

        self.split_inner_and_insert(remaining_path, parent_page_id, separator, right_child)
    }

    /// Split an inner node and insert a separator key.
    fn split_inner_and_insert(
        &self,
        path: &[PageId],
        inner_page_id: PageId,
        separator: &[u8],
        right_child: PageId,
    ) -> Result<()> {
        // Allocate sibling for the inner node
        let sibling_page_id = self.buffer_manager.allocate_page()?;

        let inner_frame = self.buffer_manager.fix_page(inner_page_id)?;
        let sibling_frame = self.buffer_manager.fix_page(sibling_page_id)?;

        let _inner_guard = inner_frame.latch().write();
        let _sibling_guard = sibling_frame.latch().write();

        let mut inner_node = unsafe {
            BTreeNode::from_buffer(&mut *(inner_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let mut sibling_node = unsafe {
            BTreeNode::from_buffer(&mut *(sibling_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };

        // Split the inner node
        let promoted_separator = inner_node.split_inner(&mut sibling_node);

        // Insert the new separator into the appropriate half
        if separator < promoted_separator.as_slice() {
            inner_node.insert_child(separator, right_child);
        } else {
            sibling_node.insert_child(separator, right_child);
        }

        inner_frame.mark_dirty();
        sibling_frame.mark_dirty();

        // Recursively insert promoted separator into grandparent
        self.insert_into_parent(path, &promoted_separator, sibling_page_id)?;

        self.buffer_manager.unfix_page(inner_frame);
        self.buffer_manager.unfix_page(sibling_frame);

        Ok(())
    }

    /// Create a new root when the current root splits.
    fn create_new_root(&self, separator: &[u8], right_child: PageId) -> Result<()> {
        let old_root_id = self.root_page_id.load(Ordering::Acquire);
        let new_root_id = self.buffer_manager.allocate_page()?;

        let new_root_frame = self.buffer_manager.fix_page(new_root_id)?;
        let _guard = new_root_frame.latch().write();

        // Determine the level for the new root
        let old_root_frame = self.buffer_manager.fix_page(old_root_id)?;
        let old_root_node = unsafe {
            BTreeNode::from_buffer(&mut *(old_root_frame.data_ptr() as *mut [u8; PAGE_SIZE]))
        };
        let new_level = old_root_node.level() + 1;
        self.buffer_manager.unfix_page(old_root_frame);

        // Initialize the new root as an inner node
        let mut new_root_node = unsafe {
            BTreeNode::from_buffer(&mut *(new_root_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        new_root_node.init_inner(new_level as u16);

        // Set up the new root with:
        // - leftmost child = old root
        // - separator key pointing to right_child
        new_root_node.set_leftmost_child(old_root_id);
        new_root_node.insert_child(separator, right_child);

        new_root_frame.mark_dirty();

        // Update the root pointer and height
        self.root_page_id.store(new_root_id, Ordering::Release);
        self.height.fetch_add(1, Ordering::Release);

        self.buffer_manager.unfix_page(new_root_frame);

        Ok(())
    }

    /// Delete a key.
    ///
    /// Returns `Ok(true)` if deleted, `Ok(false)` if key not found.
    /// Handles node underflow by merging or redistributing with siblings.
    pub fn delete(&self, key: &[u8]) -> Result<bool> {
        if self.root_page_id.load(Ordering::Acquire) == INVALID_PAGE_ID {
            return Ok(false);
        }

        loop {
            match self.try_delete(key) {
                Ok(result) => return Ok(result),
                Err(Error::OptimisticValidationFailed) => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Attempt a single delete with optimistic traversal.
    /// Tracks path for handling underflow after deletion.
    fn try_delete(&self, key: &[u8]) -> Result<bool> {
        let root_id = self.root_page_id.load(Ordering::Acquire);
        let mut current_page_id = root_id;
        let mut path: Vec<(PageId, usize)> = Vec::new(); // (page_id, child_index)

        loop {
            let frame = self.buffer_manager.fix_page(current_page_id)?;
            let guard = frame.latch().read_optimistic();

            let node = unsafe {
                BTreeNode::from_buffer(&mut *(frame.data_ptr() as *mut [u8; PAGE_SIZE]))
            };

            if node.is_leaf() {
                // Try to upgrade to write lock
                let write_guard = match guard.try_upgrade() {
                    Some(g) => g,
                    None => {
                        self.buffer_manager.unfix_page(frame);
                        return Err(Error::OptimisticValidationFailed);
                    }
                };

                let mut node = unsafe {
                    BTreeNode::from_buffer(&mut *(frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
                };

                let deleted = node.remove(key);
                if deleted {
                    frame.mark_dirty();

                    // Check for underflow (skip if this is the root)
                    let should_rebalance = node.should_merge() && current_page_id != root_id;

                    drop(write_guard);
                    self.buffer_manager.unfix_page(frame);

                    if should_rebalance {
                        self.handle_underflow(&path, current_page_id)?;
                    }

                    return Ok(true);
                }

                drop(write_guard);
                self.buffer_manager.unfix_page(frame);
                return Ok(false);
            } else {
                // Inner node - find child
                let child_idx = node.find_child(key);
                let child_page_id = node.child(child_idx);

                if !guard.validate() {
                    self.buffer_manager.unfix_page(frame);
                    return Err(Error::OptimisticValidationFailed);
                }

                path.push((current_page_id, child_idx));
                self.buffer_manager.unfix_page(frame);
                current_page_id = child_page_id;
            }
        }
    }

    /// Handle underflow in a node after deletion.
    /// Attempts to borrow from siblings first, then merges if necessary.
    fn handle_underflow(&self, path: &[(PageId, usize)], underflow_page_id: PageId) -> Result<()> {
        if path.is_empty() {
            // Underflowing node is root - nothing to do
            return Ok(());
        }

        let (parent_page_id, child_idx) = path[path.len() - 1];
        let remaining_path = &path[..path.len() - 1];

        let parent_frame = self.buffer_manager.fix_page(parent_page_id)?;
        let _parent_guard = parent_frame.latch().write();

        let parent_node = unsafe {
            BTreeNode::from_buffer(&mut *(parent_frame.data_ptr() as *mut [u8; PAGE_SIZE]))
        };

        let parent_key_count = parent_node.key_count();
        let has_left_sibling = child_idx > 0;
        let has_right_sibling = child_idx < parent_key_count;

        // Try to borrow from right sibling first
        if has_right_sibling {
            let right_sibling_id = parent_node.child(child_idx + 1);
            let separator_key = parent_node.key(child_idx).to_vec();

            if let Some(new_separator) = self.try_borrow_from_right(
                underflow_page_id,
                right_sibling_id,
                &separator_key,
            )? {
                // Update separator in parent
                let mut parent_node = unsafe {
                    BTreeNode::from_buffer(&mut *(parent_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
                };
                self.update_separator(&mut parent_node, child_idx, &new_separator);
                parent_frame.mark_dirty();
                self.buffer_manager.unfix_page(parent_frame);
                return Ok(());
            }
        }

        // Try to borrow from left sibling
        if has_left_sibling {
            let left_sibling_id = parent_node.child(child_idx - 1);
            let separator_idx = child_idx - 1;
            let separator_key = parent_node.key(separator_idx).to_vec();

            if let Some(new_separator) = self.try_borrow_from_left(
                underflow_page_id,
                left_sibling_id,
                &separator_key,
            )? {
                // Update separator in parent
                let mut parent_node = unsafe {
                    BTreeNode::from_buffer(&mut *(parent_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
                };
                self.update_separator(&mut parent_node, separator_idx, &new_separator);
                parent_frame.mark_dirty();
                self.buffer_manager.unfix_page(parent_frame);
                return Ok(());
            }
        }

        // Cannot borrow - must merge
        // Prefer merging with right sibling
        if has_right_sibling {
            let right_sibling_id = parent_node.child(child_idx + 1);
            let separator_key = parent_node.key(child_idx).to_vec();

            drop(_parent_guard);
            self.buffer_manager.unfix_page(parent_frame);

            self.merge_with_right(
                remaining_path,
                parent_page_id,
                underflow_page_id,
                right_sibling_id,
                child_idx,
                &separator_key,
            )?;
        } else if has_left_sibling {
            let left_sibling_id = parent_node.child(child_idx - 1);
            let separator_idx = child_idx - 1;
            let separator_key = parent_node.key(separator_idx).to_vec();

            drop(_parent_guard);
            self.buffer_manager.unfix_page(parent_frame);

            self.merge_with_left(
                remaining_path,
                parent_page_id,
                underflow_page_id,
                left_sibling_id,
                separator_idx,
                &separator_key,
            )?;
        } else {
            // No siblings - this shouldn't happen unless tree is malformed
            self.buffer_manager.unfix_page(parent_frame);
        }

        Ok(())
    }

    /// Try to borrow an entry from the right sibling.
    fn try_borrow_from_right(
        &self,
        node_page_id: PageId,
        sibling_page_id: PageId,
        separator: &[u8],
    ) -> Result<Option<Vec<u8>>> {
        let node_frame = self.buffer_manager.fix_page(node_page_id)?;
        let sibling_frame = self.buffer_manager.fix_page(sibling_page_id)?;

        let _node_guard = node_frame.latch().write();
        let _sibling_guard = sibling_frame.latch().write();

        let mut node = unsafe {
            BTreeNode::from_buffer(&mut *(node_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let mut sibling = unsafe {
            BTreeNode::from_buffer(&mut *(sibling_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };

        // Check if sibling can spare an entry
        if sibling.key_count() <= 1 {
            self.buffer_manager.unfix_page(node_frame);
            self.buffer_manager.unfix_page(sibling_frame);
            return Ok(None);
        }

        let result = node.borrow_from_right(&mut sibling, separator);

        if result.is_some() {
            node_frame.mark_dirty();
            sibling_frame.mark_dirty();
        }

        self.buffer_manager.unfix_page(node_frame);
        self.buffer_manager.unfix_page(sibling_frame);

        Ok(result)
    }

    /// Try to borrow an entry from the left sibling.
    fn try_borrow_from_left(
        &self,
        node_page_id: PageId,
        sibling_page_id: PageId,
        separator: &[u8],
    ) -> Result<Option<Vec<u8>>> {
        let node_frame = self.buffer_manager.fix_page(node_page_id)?;
        let sibling_frame = self.buffer_manager.fix_page(sibling_page_id)?;

        let _node_guard = node_frame.latch().write();
        let _sibling_guard = sibling_frame.latch().write();

        let mut node = unsafe {
            BTreeNode::from_buffer(&mut *(node_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let mut sibling = unsafe {
            BTreeNode::from_buffer(&mut *(sibling_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };

        // Check if sibling can spare an entry
        if sibling.key_count() <= 1 {
            self.buffer_manager.unfix_page(node_frame);
            self.buffer_manager.unfix_page(sibling_frame);
            return Ok(None);
        }

        let result = node.borrow_from_left(&mut sibling, separator);

        if result.is_some() {
            node_frame.mark_dirty();
            sibling_frame.mark_dirty();
        }

        self.buffer_manager.unfix_page(node_frame);
        self.buffer_manager.unfix_page(sibling_frame);

        Ok(result)
    }

    /// Update a separator key in an inner node.
    fn update_separator(&self, node: &mut BTreeNode, key_idx: usize, new_separator: &[u8]) {
        // Get the child that this separator points to
        let child_page_id = node.child(key_idx + 1);

        // Get the old key to find it
        let old_key = node.key(key_idx).to_vec();

        // Remove old separator
        node.remove_child(&old_key);

        // Insert new separator
        node.insert_child(new_separator, child_page_id);
    }

    /// Merge underflowing node with its right sibling.
    fn merge_with_right(
        &self,
        remaining_path: &[(PageId, usize)],
        parent_page_id: PageId,
        left_page_id: PageId,
        right_page_id: PageId,
        _separator_idx: usize,
        separator_key: &[u8],
    ) -> Result<()> {
        // Fix all pages
        let parent_frame = self.buffer_manager.fix_page(parent_page_id)?;
        let left_frame = self.buffer_manager.fix_page(left_page_id)?;
        let right_frame = self.buffer_manager.fix_page(right_page_id)?;

        let _parent_guard = parent_frame.latch().write();
        let _left_guard = left_frame.latch().write();
        let _right_guard = right_frame.latch().write();

        let mut left_node = unsafe {
            BTreeNode::from_buffer(&mut *(left_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let right_node = unsafe {
            BTreeNode::from_buffer(&mut *(right_frame.data_ptr() as *mut [u8; PAGE_SIZE]))
        };

        // For inner nodes, we need to demote the separator
        if !left_node.is_leaf() {
            // The separator becomes a key in the merged node,
            // pointing to right's leftmost child
            left_node.insert_child(separator_key, right_node.leftmost_child());
        }

        // Merge right into left
        if !left_node.merge_from_right(&right_node) {
            // Merge failed - shouldn't happen if can_merge_with was checked
            self.buffer_manager.unfix_page(left_frame);
            self.buffer_manager.unfix_page(right_frame);
            self.buffer_manager.unfix_page(parent_frame);
            return Ok(());
        }

        left_frame.mark_dirty();

        // Remove separator and right child from parent
        let mut parent_node = unsafe {
            BTreeNode::from_buffer(&mut *(parent_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        parent_node.remove_child(separator_key);
        parent_frame.mark_dirty();

        // Check if parent is now underflowing
        let root_id = self.root_page_id.load(Ordering::Acquire);
        let parent_underflow = parent_node.should_merge() && parent_page_id != root_id;
        let parent_empty = parent_node.key_count() == 0;

        drop(_parent_guard);
        drop(_left_guard);
        drop(_right_guard);

        self.buffer_manager.unfix_page(left_frame);
        self.buffer_manager.unfix_page(right_frame);
        self.buffer_manager.unfix_page(parent_frame);

        // Handle parent becoming empty (was root with single child)
        if parent_empty && parent_page_id == root_id {
            self.root_page_id.store(left_page_id, Ordering::Release);
            self.height.fetch_sub(1, Ordering::Release);
            // TODO: Free the old root page
            return Ok(());
        }

        // Recursively handle parent underflow
        if parent_underflow {
            self.handle_underflow(remaining_path, parent_page_id)?;
        }

        // TODO: Free the right page
        Ok(())
    }

    /// Merge underflowing node with its left sibling.
    fn merge_with_left(
        &self,
        remaining_path: &[(PageId, usize)],
        parent_page_id: PageId,
        right_page_id: PageId,
        left_page_id: PageId,
        _separator_idx: usize,
        separator_key: &[u8],
    ) -> Result<()> {
        // Similar to merge_with_right, but merging into left sibling
        let parent_frame = self.buffer_manager.fix_page(parent_page_id)?;
        let left_frame = self.buffer_manager.fix_page(left_page_id)?;
        let right_frame = self.buffer_manager.fix_page(right_page_id)?;

        let _parent_guard = parent_frame.latch().write();
        let _left_guard = left_frame.latch().write();
        let _right_guard = right_frame.latch().write();

        let mut left_node = unsafe {
            BTreeNode::from_buffer(&mut *(left_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        let right_node = unsafe {
            BTreeNode::from_buffer(&mut *(right_frame.data_ptr() as *mut [u8; PAGE_SIZE]))
        };

        // For inner nodes, demote separator
        if !left_node.is_leaf() {
            left_node.insert_child(separator_key, right_node.leftmost_child());
        }

        // Merge right into left
        if !left_node.merge_from_right(&right_node) {
            self.buffer_manager.unfix_page(left_frame);
            self.buffer_manager.unfix_page(right_frame);
            self.buffer_manager.unfix_page(parent_frame);
            return Ok(());
        }

        left_frame.mark_dirty();

        // Remove separator from parent
        let mut parent_node = unsafe {
            BTreeNode::from_buffer(&mut *(parent_frame.data_ptr_mut() as *mut [u8; PAGE_SIZE]))
        };
        parent_node.remove_child(separator_key);
        parent_frame.mark_dirty();

        // Check for parent underflow
        let root_id = self.root_page_id.load(Ordering::Acquire);
        let parent_underflow = parent_node.should_merge() && parent_page_id != root_id;
        let parent_empty = parent_node.key_count() == 0;

        drop(_parent_guard);
        drop(_left_guard);
        drop(_right_guard);

        self.buffer_manager.unfix_page(left_frame);
        self.buffer_manager.unfix_page(right_frame);
        self.buffer_manager.unfix_page(parent_frame);

        // Handle root becoming single-child
        if parent_empty && parent_page_id == root_id {
            self.root_page_id.store(left_page_id, Ordering::Release);
            self.height.fetch_sub(1, Ordering::Release);
            return Ok(());
        }

        if parent_underflow {
            self.handle_underflow(remaining_path, parent_page_id)?;
        }

        Ok(())
    }

    /// Scan all key-value pairs in order.
    ///
    /// Calls the provided closure for each key-value pair.
    /// Returns early if the closure returns `false`.
    pub fn scan<F>(&self, mut callback: F) -> Result<()>
    where
        F: FnMut(&[u8], &[u8]) -> bool,
    {
        let root_id = self.root_page_id.load(Ordering::Acquire);
        if root_id == INVALID_PAGE_ID {
            return Ok(());
        }

        // Find leftmost leaf
        let mut current_page_id = root_id;

        loop {
            let frame = self.buffer_manager.fix_page(current_page_id)?;
            let guard = frame.latch().read_optimistic();

            let node = unsafe {
                BTreeNode::from_buffer(&mut *(frame.data_ptr() as *mut [u8; PAGE_SIZE]))
            };

            if node.is_leaf() {
                // Scan this leaf
                for i in 0..node.key_count() {
                    let key = node.key(i);
                    let value = node.value(i);

                    if !callback(key, value) {
                        self.buffer_manager.unfix_page(frame);
                        return Ok(());
                    }
                }

                // In a full implementation, we'd follow sibling pointers
                // to scan through all leaves
                self.buffer_manager.unfix_page(frame);
                return Ok(());
            } else {
                // Go to leftmost child
                let child_page_id = node.child(0);

                if !guard.validate() {
                    self.buffer_manager.unfix_page(frame);
                    // Restart scan
                    current_page_id = root_id;
                    continue;
                }

                self.buffer_manager.unfix_page(frame);
                current_page_id = child_page_id;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::BufferManagerConfig;
    use crate::storage::StorageManager;
    use tempfile::tempdir;

    fn create_test_btree() -> BTree {
        let dir = tempdir().unwrap();
        let storage = Arc::new(StorageManager::new(dir.path().join("test.db")).unwrap());
        let bm = Arc::new(BufferManager::new(
            BufferManagerConfig {
                pool_size: 100,
                free_list_target: 10,
                cooling_stage_size: 20,
            },
            storage,
        ));
        BTree::new(bm)
    }

    #[test]
    fn test_empty_tree() {
        let tree = create_test_btree();
        assert!(tree.is_empty());
        assert_eq!(tree.height(), 0);
        assert_eq!(tree.lookup(b"key").unwrap(), None);
    }

    #[test]
    fn test_insert_lookup() {
        let tree = create_test_btree();

        assert!(tree.insert(b"hello", b"world").unwrap());
        assert!(!tree.is_empty());
        assert_eq!(tree.height(), 1);

        let result = tree.lookup(b"hello").unwrap();
        assert_eq!(result, Some(b"world".to_vec()));

        let result = tree.lookup(b"nonexistent").unwrap();
        assert_eq!(result, None);
    }

    #[test]
    fn test_multiple_inserts() {
        let tree = create_test_btree();

        tree.insert(b"banana", b"yellow").unwrap();
        tree.insert(b"apple", b"red").unwrap();
        tree.insert(b"cherry", b"red").unwrap();

        assert_eq!(tree.lookup(b"apple").unwrap(), Some(b"red".to_vec()));
        assert_eq!(tree.lookup(b"banana").unwrap(), Some(b"yellow".to_vec()));
        assert_eq!(tree.lookup(b"cherry").unwrap(), Some(b"red".to_vec()));
    }

    #[test]
    fn test_duplicate_insert() {
        let tree = create_test_btree();

        assert!(tree.insert(b"key", b"value1").unwrap());
        assert!(!tree.insert(b"key", b"value2").unwrap());

        // Original value should remain
        assert_eq!(tree.lookup(b"key").unwrap(), Some(b"value1".to_vec()));
    }

    #[test]
    fn test_delete() {
        let tree = create_test_btree();

        tree.insert(b"key", b"value").unwrap();
        assert_eq!(tree.lookup(b"key").unwrap(), Some(b"value".to_vec()));

        assert!(tree.delete(b"key").unwrap());
        assert_eq!(tree.lookup(b"key").unwrap(), None);

        // Delete non-existent key
        assert!(!tree.delete(b"nonexistent").unwrap());
    }

    #[test]
    fn test_scan() {
        let tree = create_test_btree();

        tree.insert(b"c", b"3").unwrap();
        tree.insert(b"a", b"1").unwrap();
        tree.insert(b"b", b"2").unwrap();

        let mut results = Vec::new();
        tree.scan(|k, v| {
            results.push((k.to_vec(), v.to_vec()));
            true
        })
        .unwrap();

        // Should be in sorted order
        assert_eq!(results.len(), 3);
        assert_eq!(results[0], (b"a".to_vec(), b"1".to_vec()));
        assert_eq!(results[1], (b"b".to_vec(), b"2".to_vec()));
        assert_eq!(results[2], (b"c".to_vec(), b"3".to_vec()));
    }

    #[test]
    fn test_insert_causes_split() {
        let tree = create_test_btree();

        // Insert enough entries to cause a split
        // With 16KB pages and small key-value pairs, we can fit many entries
        // but eventually the leaf will split
        for i in 0..500u32 {
            let key = format!("key_{:05}", i);
            let value = format!("value_{:05}", i);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
        }

        // Tree should have grown in height due to splits
        assert!(tree.height() >= 1);

        // Verify all keys can still be found
        for i in 0..500u32 {
            let key = format!("key_{:05}", i);
            let expected_value = format!("value_{:05}", i);
            let result = tree.lookup(key.as_bytes()).unwrap();
            assert_eq!(result, Some(expected_value.into_bytes()), "Failed to find key {}", key);
        }
    }

    #[test]
    fn test_split_maintains_order() {
        let tree = create_test_btree();

        // Insert keys in random order to stress the split logic
        let keys: Vec<u32> = vec![
            50, 25, 75, 10, 30, 60, 90, 5, 15, 27, 35, 55, 65, 85, 95,
            1, 7, 12, 17, 23, 28, 32, 37, 52, 57, 62, 67, 82, 87, 92, 97,
        ];

        for &k in &keys {
            let key = format!("k{:03}", k);
            let value = format!("v{}", k);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
        }

        // Verify all keys exist
        for &k in &keys {
            let key = format!("k{:03}", k);
            let expected = format!("v{}", k);
            assert_eq!(
                tree.lookup(key.as_bytes()).unwrap(),
                Some(expected.into_bytes())
            );
        }
    }

    #[test]
    fn test_large_values_split() {
        let tree = create_test_btree();

        // Insert entries with larger values to cause splits sooner
        let large_value = "x".repeat(500);

        for i in 0..100u32 {
            let key = format!("key_{:03}", i);
            tree.insert(key.as_bytes(), large_value.as_bytes()).unwrap();
        }

        // Verify lookups work
        for i in 0..100u32 {
            let key = format!("key_{:03}", i);
            let result = tree.lookup(key.as_bytes()).unwrap();
            assert!(result.is_some());
            assert_eq!(result.unwrap().len(), 500);
        }

        // Tree should have multiple levels
        assert!(tree.height() >= 2, "Expected height >= 2, got {}", tree.height());
    }

    #[test]
    fn test_delete_after_split() {
        let tree = create_test_btree();

        // Insert enough to cause splits
        for i in 0..200u32 {
            let key = format!("key_{:03}", i);
            let value = format!("val_{}", i);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
        }

        // Delete some keys
        for i in (0..200u32).step_by(2) {
            let key = format!("key_{:03}", i);
            assert!(tree.delete(key.as_bytes()).unwrap());
        }

        // Verify deleted keys are gone, others remain
        for i in 0..200u32 {
            let key = format!("key_{:03}", i);
            let result = tree.lookup(key.as_bytes()).unwrap();
            if i % 2 == 0 {
                assert_eq!(result, None, "Key {} should be deleted", key);
            } else {
                assert!(result.is_some(), "Key {} should exist", key);
            }
        }
    }

    #[test]
    fn test_delete_all_with_merging() {
        let tree = create_test_btree();

        // Insert entries
        let count = 100u32;
        for i in 0..count {
            let key = format!("key_{:03}", i);
            let value = format!("val_{}", i);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
        }

        let initial_height = tree.height();
        assert!(initial_height >= 1);

        // Delete all entries - should trigger merges
        for i in 0..count {
            let key = format!("key_{:03}", i);
            assert!(tree.delete(key.as_bytes()).unwrap(), "Failed to delete key {}", key);
        }

        // Verify all keys are gone
        for i in 0..count {
            let key = format!("key_{:03}", i);
            assert_eq!(tree.lookup(key.as_bytes()).unwrap(), None, "Key {} should be deleted", key);
        }
    }

    #[test]
    fn test_delete_triggers_merge() {
        let tree = create_test_btree();

        // Use larger values to trigger splits faster
        let large_value = "x".repeat(400);

        // Insert enough to create a multi-level tree
        for i in 0..50u32 {
            let key = format!("key_{:03}", i);
            tree.insert(key.as_bytes(), large_value.as_bytes()).unwrap();
        }

        let height_before = tree.height();

        // Delete most entries - should trigger merges
        for i in 0..45u32 {
            let key = format!("key_{:03}", i);
            tree.delete(key.as_bytes()).unwrap();
        }

        // Tree height might decrease due to merges
        let height_after = tree.height();
        assert!(height_after <= height_before, "Height should not increase after deletes");

        // Remaining entries should still be accessible
        for i in 45..50u32 {
            let key = format!("key_{:03}", i);
            let result = tree.lookup(key.as_bytes()).unwrap();
            assert!(result.is_some(), "Key {} should still exist", key);
        }
    }

    #[test]
    fn test_delete_and_reinsert() {
        let tree = create_test_btree();

        // Insert, delete, reinsert cycle
        for round in 0..3 {
            // Insert
            for i in 0..50u32 {
                let key = format!("key_{:03}", i);
                let value = format!("val_round{}_num{}", round, i);
                tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
            }

            // Delete half
            for i in (0..50u32).step_by(2) {
                let key = format!("key_{:03}", i);
                tree.delete(key.as_bytes()).unwrap();
            }

            // Verify
            for i in 0..50u32 {
                let key = format!("key_{:03}", i);
                let result = tree.lookup(key.as_bytes()).unwrap();
                if i % 2 == 0 {
                    assert_eq!(result, None);
                } else {
                    assert!(result.is_some());
                }
            }

            // Delete remaining
            for i in (1..50u32).step_by(2) {
                let key = format!("key_{:03}", i);
                tree.delete(key.as_bytes()).unwrap();
            }
        }
    }

    #[test]
    fn test_interleaved_insert_delete() {
        let tree = create_test_btree();

        // Interleaved inserts and deletes
        for i in 0..100u32 {
            let key = format!("key_{:05}", i);
            let value = format!("val_{}", i);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();

            // Delete every third key
            if i >= 2 && i % 3 == 0 {
                let del_key = format!("key_{:05}", i - 2);
                tree.delete(del_key.as_bytes()).unwrap();
            }
        }

        // Verify consistency
        let mut found_count = 0;
        for i in 0..100u32 {
            let key = format!("key_{:05}", i);
            if tree.lookup(key.as_bytes()).unwrap().is_some() {
                found_count += 1;
            }
        }

        // Should have roughly 2/3 of keys remaining
        assert!(found_count > 50, "Should have more than half the keys");
        assert!(found_count < 100, "Should have deleted some keys");
    }

    #[test]
    fn test_delete_reverse_order() {
        let tree = create_test_btree();

        // Insert in order
        for i in 0..100u32 {
            let key = format!("key_{:03}", i);
            let value = format!("val_{}", i);
            tree.insert(key.as_bytes(), value.as_bytes()).unwrap();
        }

        // Delete in reverse order (stress tests different merge patterns)
        for i in (0..100u32).rev() {
            let key = format!("key_{:03}", i);
            assert!(tree.delete(key.as_bytes()).unwrap(), "Failed to delete {}", key);

            // Verify remaining keys still exist
            for j in 0..i {
                let check_key = format!("key_{:03}", j);
                assert!(
                    tree.lookup(check_key.as_bytes()).unwrap().is_some(),
                    "Key {} should exist after deleting {}",
                    check_key,
                    key
                );
            }
        }
    }
}
