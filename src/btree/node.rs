//! B-tree node implementation.
//!
//! Each node fits in a single page and uses a slotted page layout
//! for efficient space utilization with variable-length keys and values.

use crate::{PageId, PAGE_SIZE};
use bytemuck::{Pod, Zeroable};
use std::cmp::Ordering;
use std::mem;

/// Maximum key size (bytes)
pub const MAX_KEY_SIZE: usize = 1024;

/// Maximum value size (bytes)
pub const MAX_VALUE_SIZE: usize = 4096;

/// Header for a B-tree node.
///
/// This is stored at the beginning of each page that contains a B-tree node.
/// Total size: 32 bytes (aligned for u64 access)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NodeHeader {
    /// Leftmost child page ID (for inner nodes only, 0 for leaves)
    /// Placed first for 8-byte alignment
    pub leftmost_child: u64,

    /// Is this a leaf node? (1 = leaf, 0 = inner)
    pub is_leaf: u8,

    /// Reserved for alignment
    pub _reserved1: u8,

    /// Number of keys in this node (for inner nodes, there are key_count+1 children)
    pub key_count: u16,

    /// Offset to the start of free space (from slots growing down)
    pub data_offset: u16,

    /// Offset to the end of free space (from data growing up)
    pub free_offset: u16,

    /// Level in the tree (0 = leaf, increases toward root)
    pub level: u16,

    /// Lower fence key length (0 = negative infinity)
    pub lower_fence_len: u16,

    /// Upper fence key length (0 = positive infinity)
    pub upper_fence_len: u16,

    /// Prefix length (common prefix of all keys)
    pub prefix_len: u16,

    /// Reserved for alignment to 32 bytes total (8+8+8+8=32)
    pub _reserved2: [u8; 8],
}

const HEADER_SIZE: usize = mem::size_of::<NodeHeader>();

/// A slot in the slot array, pointing to key-value data.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Slot {
    /// Offset from start of page to the key data
    pub key_offset: u16,

    /// Length of the key
    pub key_len: u16,

    /// Offset from start of page to the value/child pointer
    pub value_offset: u16,

    /// Length of the value (for leaf nodes)
    pub value_len: u16,
}

const SLOT_SIZE: usize = mem::size_of::<Slot>();

/// A B-tree node stored in a page.
///
/// This provides methods to manipulate the slotted page layout.
pub struct BTreeNode<'a> {
    /// Raw page data
    data: &'a mut [u8],
}

impl<'a> BTreeNode<'a> {
    /// Interpret a page buffer as a B-tree node.
    ///
    /// # Safety
    ///
    /// The buffer must be PAGE_SIZE bytes and properly aligned.
    pub fn from_buffer(data: &'a mut [u8]) -> Self {
        debug_assert_eq!(data.len(), PAGE_SIZE);
        Self { data }
    }

    /// Initialize a new leaf node.
    pub fn init_leaf(&mut self) {
        self.data.fill(0);
        let header = self.header_mut();
        header.is_leaf = 1;
        header.key_count = 0;
        header.data_offset = HEADER_SIZE as u16;
        header.free_offset = PAGE_SIZE as u16;
        header.level = 0;
    }

    /// Initialize a new inner node.
    pub fn init_inner(&mut self, level: u16) {
        self.data.fill(0);
        let header = self.header_mut();
        header.is_leaf = 0;
        header.key_count = 0;
        header.data_offset = HEADER_SIZE as u16;
        header.free_offset = PAGE_SIZE as u16;
        header.level = level;
    }

    /// Get the node header.
    #[inline]
    pub fn header(&self) -> &NodeHeader {
        bytemuck::from_bytes(&self.data[..HEADER_SIZE])
    }

    /// Get the node header mutably.
    #[inline]
    pub fn header_mut(&mut self) -> &mut NodeHeader {
        bytemuck::from_bytes_mut(&mut self.data[..HEADER_SIZE])
    }

    /// Check if this is a leaf node.
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.header().is_leaf != 0
    }

    /// Get the number of keys in this node.
    #[inline]
    pub fn key_count(&self) -> usize {
        self.header().key_count as usize
    }

    /// Get the level of this node (0 = leaf).
    #[inline]
    pub fn level(&self) -> usize {
        self.header().level as usize
    }

    /// Calculate free space available for new entries.
    #[inline]
    pub fn free_space(&self) -> usize {
        let header = self.header();
        if header.free_offset < header.data_offset {
            0
        } else {
            (header.free_offset - header.data_offset) as usize
        }
    }

    /// Get a slot by index.
    fn slot(&self, index: usize) -> &Slot {
        let offset = HEADER_SIZE + index * SLOT_SIZE;
        bytemuck::from_bytes(&self.data[offset..offset + SLOT_SIZE])
    }

    /// Get a slot mutably by index.
    fn slot_mut(&mut self, index: usize) -> &mut Slot {
        let offset = HEADER_SIZE + index * SLOT_SIZE;
        bytemuck::from_bytes_mut(&mut self.data[offset..offset + SLOT_SIZE])
    }

    /// Get the key at the given slot index.
    pub fn key(&self, index: usize) -> &[u8] {
        let slot = self.slot(index);
        let start = slot.key_offset as usize;
        let end = start + slot.key_len as usize;
        &self.data[start..end]
    }

    /// Get the value at the given slot index (leaf nodes only).
    pub fn value(&self, index: usize) -> &[u8] {
        debug_assert!(self.is_leaf());
        let slot = self.slot(index);
        let start = slot.value_offset as usize;
        let end = start + slot.value_len as usize;
        &self.data[start..end]
    }

    /// Get the child page ID at the given index (inner nodes only).
    ///
    /// For inner nodes with N keys, there are N+1 children:
    /// - child(0): leftmost child (keys < key[0])
    /// - child(i) for i > 0: child for keys >= key[i-1] and < key[i]
    /// - child(N): rightmost child (keys >= key[N-1])
    pub fn child(&self, index: usize) -> PageId {
        debug_assert!(!self.is_leaf());
        if index == 0 {
            // Leftmost child is stored in header
            self.header().leftmost_child
        } else {
            // Other children are stored with their separator keys
            let slot = self.slot(index - 1);
            let offset = slot.value_offset as usize;
            let bytes: [u8; 8] = self.data[offset..offset + 8].try_into().unwrap();
            u64::from_le_bytes(bytes)
        }
    }

    /// Binary search for a key, returning the slot index.
    ///
    /// Returns `Ok(index)` if found, `Err(index)` if not found (index is insertion point).
    pub fn search(&self, key: &[u8]) -> Result<usize, usize> {
        let count = self.key_count();
        if count == 0 {
            return Err(0);
        }

        let mut low = 0;
        let mut high = count;

        while low < high {
            let mid = low + (high - low) / 2;
            let mid_key = self.key(mid);

            match mid_key.cmp(key) {
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
                Ordering::Equal => return Ok(mid),
            }
        }

        Err(low)
    }

    /// Find the child to follow for the given key (inner nodes only).
    ///
    /// Returns the child index (0 to key_count inclusive).
    /// - Returns 0 if key < all keys (go to leftmost child)
    /// - Returns i if key[i-1] <= key < key[i]
    /// - Returns key_count if key >= all keys (go to rightmost child)
    pub fn find_child(&self, key: &[u8]) -> usize {
        debug_assert!(!self.is_leaf());

        match self.search(key) {
            Ok(index) => index + 1, // Exact match at index, go to right child
            Err(index) => index,    // key < key[index], go to child at index
        }
    }

    /// Insert a key-value pair into a leaf node.
    ///
    /// Returns `true` if successful, `false` if not enough space.
    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> bool {
        debug_assert!(self.is_leaf());

        let needed_space = SLOT_SIZE + key.len() + value.len();
        if self.free_space() < needed_space {
            return false;
        }

        // Find insertion position
        let pos = match self.search(key) {
            Ok(_) => return false, // Key already exists
            Err(pos) => pos,
        };

        let count = self.key_count();

        // Allocate space for key and value (grow from end)
        let header = self.header_mut();
        header.free_offset -= (key.len() + value.len()) as u16;
        let data_start = header.free_offset as usize;

        // Copy key
        let key_offset = data_start;
        self.data[key_offset..key_offset + key.len()].copy_from_slice(key);

        // Copy value
        let value_offset = key_offset + key.len();
        self.data[value_offset..value_offset + value.len()].copy_from_slice(value);

        // Shift slots to make room
        if pos < count {
            let src_offset = HEADER_SIZE + pos * SLOT_SIZE;
            let dst_offset = HEADER_SIZE + (pos + 1) * SLOT_SIZE;
            let shift_len = (count - pos) * SLOT_SIZE;
            self.data.copy_within(src_offset..src_offset + shift_len, dst_offset);
        }

        // Insert new slot
        let slot = self.slot_mut(pos);
        slot.key_offset = key_offset as u16;
        slot.key_len = key.len() as u16;
        slot.value_offset = value_offset as u16;
        slot.value_len = value.len() as u16;

        // Update header
        let header = self.header_mut();
        header.key_count += 1;
        header.data_offset += SLOT_SIZE as u16;

        true
    }

    /// Remove a key from a leaf node.
    ///
    /// Returns `true` if the key was found and removed.
    pub fn remove(&mut self, key: &[u8]) -> bool {
        debug_assert!(self.is_leaf());

        let pos = match self.search(key) {
            Ok(pos) => pos,
            Err(_) => return false,
        };

        let count = self.key_count();

        // Shift slots to fill the gap
        if pos < count - 1 {
            let src_offset = HEADER_SIZE + (pos + 1) * SLOT_SIZE;
            let dst_offset = HEADER_SIZE + pos * SLOT_SIZE;
            let shift_len = (count - pos - 1) * SLOT_SIZE;
            self.data.copy_within(src_offset..src_offset + shift_len, dst_offset);
        }

        // Update header
        let header = self.header_mut();
        header.key_count -= 1;
        header.data_offset -= SLOT_SIZE as u16;

        // Note: We don't reclaim the space used by the key-value data.
        // This would require compaction, which we skip for simplicity.

        true
    }

    /// Update the value for an existing key.
    ///
    /// Returns `true` if successful. If the new value is larger and doesn't fit,
    /// returns `false`.
    pub fn update(&mut self, key: &[u8], value: &[u8]) -> bool {
        debug_assert!(self.is_leaf());

        let pos = match self.search(key) {
            Ok(pos) => pos,
            Err(_) => return false,
        };

        let slot = self.slot(pos);
        let old_value_len = slot.value_len as usize;

        if value.len() <= old_value_len {
            // New value fits in existing space
            let offset = slot.value_offset as usize;
            self.data[offset..offset + value.len()].copy_from_slice(value);
            self.slot_mut(pos).value_len = value.len() as u16;
            true
        } else {
            // Need more space - allocate new and update slot
            let extra_needed = value.len() - old_value_len;
            if self.free_space() < extra_needed {
                return false;
            }

            let header = self.header_mut();
            header.free_offset -= value.len() as u16;
            let new_offset = header.free_offset as usize;

            self.data[new_offset..new_offset + value.len()].copy_from_slice(value);

            let slot = self.slot_mut(pos);
            slot.value_offset = new_offset as u16;
            slot.value_len = value.len() as u16;

            true
        }
    }

    /// Check if the node should be split (more than half full).
    pub fn should_split(&self) -> bool {
        self.free_space() < PAGE_SIZE / 4
    }

    /// Check if the node can be merged with a sibling.
    /// Returns true if the node is underflowing (less than 1/4 full).
    pub fn should_merge(&self) -> bool {
        // Merge if less than 1/4 full
        self.free_space() > PAGE_SIZE * 3 / 4
    }

    /// Check if this node can be merged with the given sibling.
    /// Returns true if combined entries will fit in a single node.
    pub fn can_merge_with(&self, sibling: &BTreeNode) -> bool {
        // Calculate space used by both nodes
        let self_used = PAGE_SIZE - self.free_space();
        let sibling_used = PAGE_SIZE - sibling.free_space();

        // Account for header (only need one)
        let combined = self_used + sibling_used - HEADER_SIZE;

        // Leave some margin for safety
        combined < PAGE_SIZE - 100
    }

    /// Merge all entries from the sibling into this node.
    /// The sibling should be the RIGHT sibling (has larger keys).
    /// Returns true if merge was successful.
    pub fn merge_from_right(&mut self, sibling: &BTreeNode) -> bool {
        debug_assert!(self.is_leaf() == sibling.is_leaf());

        if !self.can_merge_with(sibling) {
            return false;
        }

        if self.is_leaf() {
            // Copy all entries from sibling
            for i in 0..sibling.key_count() {
                let key = sibling.key(i).to_vec();
                let value = sibling.value(i).to_vec();
                if !self.insert(&key, &value) {
                    return false;
                }
            }
        } else {
            // For inner nodes, we also need to handle the leftmost child
            // The separator key from parent becomes a key in the merged node
            for i in 0..sibling.key_count() {
                let key = sibling.key(i).to_vec();
                let child = sibling.child(i + 1);
                if !self.insert_child(&key, child) {
                    return false;
                }
            }
        }

        true
    }

    /// Merge all entries from the sibling into this node.
    /// The sibling should be the LEFT sibling (has smaller keys).
    /// Returns true if merge was successful.
    pub fn merge_from_left(&mut self, sibling: &BTreeNode) -> bool {
        debug_assert!(self.is_leaf() == sibling.is_leaf());

        if !self.can_merge_with(sibling) {
            return false;
        }

        if self.is_leaf() {
            // We need to insert sibling's entries, which are smaller
            // Collect our entries first
            let my_entries: Vec<_> = (0..self.key_count())
                .map(|i| (self.key(i).to_vec(), self.value(i).to_vec()))
                .collect();

            // Re-initialize and insert sibling's entries first
            self.init_leaf();

            for i in 0..sibling.key_count() {
                let key = sibling.key(i).to_vec();
                let value = sibling.value(i).to_vec();
                if !self.insert(&key, &value) {
                    return false;
                }
            }

            // Then insert our entries
            for (key, value) in my_entries {
                if !self.insert(&key, &value) {
                    return false;
                }
            }
        } else {
            // Similar for inner nodes
            let my_entries: Vec<_> = (0..self.key_count())
                .map(|i| (self.key(i).to_vec(), self.child(i + 1)))
                .collect();
            let my_leftmost = self.leftmost_child();

            let level = self.level();
            self.init_inner(level as u16);

            // Set leftmost to sibling's leftmost
            self.set_leftmost_child(sibling.leftmost_child());

            // Insert sibling's entries
            for i in 0..sibling.key_count() {
                let key = sibling.key(i).to_vec();
                let child = sibling.child(i + 1);
                if !self.insert_child(&key, child) {
                    return false;
                }
            }

            // Insert our entries (need separator key from parent for leftmost)
            // The caller must handle inserting the separator
            for (key, child) in my_entries {
                if !self.insert_child(&key, child) {
                    return false;
                }
            }

            // Note: my_leftmost should become a child via the parent's separator
            let _ = my_leftmost; // Will be handled by caller
        }

        true
    }

    /// Remove a key and its associated child pointer from an inner node.
    /// The child removed is the one to the RIGHT of the key.
    /// Returns true if the key was found and removed.
    pub fn remove_child(&mut self, key: &[u8]) -> bool {
        debug_assert!(!self.is_leaf());

        let pos = match self.search(key) {
            Ok(pos) => pos,
            Err(_) => return false,
        };

        let count = self.key_count();

        // Shift slots to fill the gap
        if pos < count - 1 {
            let src_offset = HEADER_SIZE + (pos + 1) * SLOT_SIZE;
            let dst_offset = HEADER_SIZE + pos * SLOT_SIZE;
            let shift_len = (count - pos - 1) * SLOT_SIZE;
            self.data.copy_within(src_offset..src_offset + shift_len, dst_offset);
        }

        // Update header
        let header = self.header_mut();
        header.key_count -= 1;
        header.data_offset -= SLOT_SIZE as u16;

        true
    }

    /// Remove the leftmost child and the first separator key.
    /// Returns the removed separator key and makes child(1) the new leftmost.
    /// Used when merging with left sibling.
    pub fn remove_leftmost_separator(&mut self) -> Option<Vec<u8>> {
        debug_assert!(!self.is_leaf());

        if self.key_count() == 0 {
            return None;
        }

        // Get the first separator key
        let separator = self.key(0).to_vec();

        // The new leftmost child is child(1) = the child after the first separator
        let new_leftmost = self.child(1);

        // Remove the first slot
        let count = self.key_count();
        if count > 1 {
            let src_offset = HEADER_SIZE + SLOT_SIZE;
            let dst_offset = HEADER_SIZE;
            let shift_len = (count - 1) * SLOT_SIZE;
            self.data.copy_within(src_offset..src_offset + shift_len, dst_offset);
        }

        // Update header
        let header = self.header_mut();
        header.key_count -= 1;
        header.data_offset -= SLOT_SIZE as u16;
        header.leftmost_child = new_leftmost;

        Some(separator)
    }

    /// Try to borrow a key from the right sibling to balance.
    /// Returns the new separator key if successful.
    pub fn borrow_from_right(&mut self, sibling: &mut BTreeNode, old_separator: &[u8]) -> Option<Vec<u8>> {
        debug_assert!(self.is_leaf() == sibling.is_leaf());

        // Can only borrow if sibling has enough entries
        if sibling.key_count() <= 1 {
            return None;
        }

        if self.is_leaf() {
            // Borrow the first entry from sibling
            let key = sibling.key(0).to_vec();
            let value = sibling.value(0).to_vec();

            // Insert into self
            if !self.insert(&key, &value) {
                return None;
            }

            // Remove from sibling
            sibling.remove(&key);

            // New separator is sibling's new first key
            Some(sibling.key(0).to_vec())
        } else {
            // For inner nodes: move first child of sibling to self
            let borrowed_key = sibling.key(0).to_vec();
            let _borrowed_child = sibling.child(1);

            // Insert old separator and borrowed child into self
            if !self.insert_child(old_separator, sibling.leftmost_child()) {
                return None;
            }

            // Update sibling's leftmost child
            sibling.remove_leftmost_separator();

            Some(borrowed_key)
        }
    }

    /// Try to borrow a key from the left sibling to balance.
    /// Returns the new separator key if successful.
    pub fn borrow_from_left(&mut self, sibling: &mut BTreeNode, old_separator: &[u8]) -> Option<Vec<u8>> {
        debug_assert!(self.is_leaf() == sibling.is_leaf());

        // Can only borrow if sibling has enough entries
        let sibling_count = sibling.key_count();
        if sibling_count <= 1 {
            return None;
        }

        if self.is_leaf() {
            // Borrow the last entry from sibling
            let last_idx = sibling_count - 1;
            let key = sibling.key(last_idx).to_vec();
            let value = sibling.value(last_idx).to_vec();

            // Insert into self
            if !self.insert(&key, &value) {
                return None;
            }

            // Remove from sibling
            sibling.remove(&key);

            // New separator is the borrowed key
            Some(key)
        } else {
            // For inner nodes
            let last_idx = sibling_count - 1;
            let borrowed_key = sibling.key(last_idx).to_vec();
            let borrowed_child = sibling.child(last_idx + 1);

            // Our old leftmost becomes a child with old_separator as key
            let old_leftmost = self.leftmost_child();

            // Insert old separator pointing to old leftmost
            // But we need to prepend, so collect entries first
            let my_entries: Vec<_> = (0..self.key_count())
                .map(|i| (self.key(i).to_vec(), self.child(i + 1)))
                .collect();

            let level = self.level();
            self.init_inner(level as u16);
            self.set_leftmost_child(borrowed_child);

            // Insert old separator with old leftmost as child
            self.insert_child(old_separator, old_leftmost);

            // Restore our entries
            for (k, c) in my_entries {
                self.insert_child(&k, c);
            }

            // Remove last entry from sibling
            sibling.remove_child(&borrowed_key);

            // New separator is the borrowed key
            Some(borrowed_key)
        }
    }

    /// Split a leaf node, moving the upper half of entries to the sibling.
    ///
    /// Returns the separator key (first key of the sibling / right node).
    /// After split:
    /// - `self` contains entries [0, split_point)
    /// - `sibling` contains entries [split_point, count)
    ///
    /// The separator key should be inserted into the parent to point to the sibling.
    pub fn split_leaf(&mut self, sibling: &mut BTreeNode) -> Vec<u8> {
        debug_assert!(self.is_leaf());

        let count = self.key_count();
        let split_point = count / 2;

        // Initialize sibling as leaf
        sibling.init_leaf();

        // Copy upper half to sibling
        for i in split_point..count {
            let key = self.key(i).to_vec();
            let value = self.value(i).to_vec();
            sibling.insert(&key, &value);
        }

        // Get separator key (first key of sibling)
        let separator = sibling.key(0).to_vec();

        // Remove upper half from self by adjusting key count
        // Note: We don't reclaim space, but that's fine for correctness
        let header = self.header_mut();
        header.key_count = split_point as u16;
        header.data_offset = (HEADER_SIZE + split_point * SLOT_SIZE) as u16;

        separator
    }

    /// Split an inner node, moving the upper half of entries to the sibling.
    ///
    /// Returns the separator key that should be promoted to the parent.
    /// The separator key is NOT included in either node after the split.
    ///
    /// After split:
    /// - `self` contains keys [0, split_point) and children [0, split_point]
    /// - `sibling` contains keys [split_point+1, count) and children [split_point+1, count]
    /// - The returned separator key (key at split_point) goes to the parent
    pub fn split_inner(&mut self, sibling: &mut BTreeNode) -> Vec<u8> {
        debug_assert!(!self.is_leaf());

        let count = self.key_count();
        let split_point = count / 2;

        // Get the separator key that will be promoted
        let separator = self.key(split_point).to_vec();

        // Initialize sibling as inner node at same level
        sibling.init_inner(self.level() as u16);

        // Copy keys and children from [split_point+1, count) to sibling
        // The first child of sibling is the right child of the separator
        for i in (split_point + 1)..count {
            let key = self.key(i).to_vec();
            let child = self.child(i);
            sibling.insert_child(&key, child);
        }

        // Copy the rightmost child pointer
        // In our layout, child[i] is stored with key[i], so we need the last child
        // which would be at index `count` conceptually

        // Shrink self to contain only [0, split_point)
        let header = self.header_mut();
        header.key_count = split_point as u16;
        header.data_offset = (HEADER_SIZE + split_point * SLOT_SIZE) as u16;

        separator
    }

    /// Insert a separator key and child pointer into an inner node.
    ///
    /// This inserts at the correct sorted position. The child pointer is for
    /// the subtree containing keys >= the separator key.
    ///
    /// Returns `true` if successful, `false` if not enough space.
    pub fn insert_child(&mut self, key: &[u8], child_page_id: PageId) -> bool {
        debug_assert!(!self.is_leaf());

        let child_bytes = child_page_id.to_le_bytes();
        let needed_space = SLOT_SIZE + key.len() + 8; // 8 bytes for PageId

        if self.free_space() < needed_space {
            return false;
        }

        // Find insertion position
        let pos = match self.search(key) {
            Ok(_) => return false, // Key already exists (shouldn't happen in B-tree)
            Err(pos) => pos,
        };

        let count = self.key_count();

        // Allocate space for key and child pointer
        let header = self.header_mut();
        header.free_offset -= (key.len() + 8) as u16;
        let data_start = header.free_offset as usize;

        // Copy key
        let key_offset = data_start;
        self.data[key_offset..key_offset + key.len()].copy_from_slice(key);

        // Copy child page ID
        let value_offset = key_offset + key.len();
        self.data[value_offset..value_offset + 8].copy_from_slice(&child_bytes);

        // Shift slots to make room
        if pos < count {
            let src_offset = HEADER_SIZE + pos * SLOT_SIZE;
            let dst_offset = HEADER_SIZE + (pos + 1) * SLOT_SIZE;
            let shift_len = (count - pos) * SLOT_SIZE;
            self.data.copy_within(src_offset..src_offset + shift_len, dst_offset);
        }

        // Insert new slot
        let slot = self.slot_mut(pos);
        slot.key_offset = key_offset as u16;
        slot.key_len = key.len() as u16;
        slot.value_offset = value_offset as u16;
        slot.value_len = 8;

        // Update header
        let header = self.header_mut();
        header.key_count += 1;
        header.data_offset += SLOT_SIZE as u16;

        true
    }

    /// Set the leftmost child pointer (for inner nodes).
    ///
    /// This is the child for keys less than all separator keys.
    pub fn set_leftmost_child(&mut self, child_page_id: PageId) {
        debug_assert!(!self.is_leaf());
        self.header_mut().leftmost_child = child_page_id;
    }

    /// Get the leftmost child (for inner nodes).
    pub fn leftmost_child(&self) -> PageId {
        debug_assert!(!self.is_leaf());
        self.header().leftmost_child
    }

    /// Copy all entries from this node. Used for debugging and testing.
    pub fn entries(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut result = Vec::new();
        for i in 0..self.key_count() {
            let key = self.key(i).to_vec();
            let value = if self.is_leaf() {
                self.value(i).to_vec()
            } else {
                self.child(i).to_le_bytes().to_vec()
            };
            result.push((key, value));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_node() -> Vec<u8> {
        vec![0u8; PAGE_SIZE]
    }

    #[test]
    fn test_init_leaf() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        assert!(node.is_leaf());
        assert_eq!(node.key_count(), 0);
        assert_eq!(node.level(), 0);
        assert!(node.free_space() > PAGE_SIZE - 100); // Most space should be free
    }

    #[test]
    fn test_init_inner() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_inner(2);

        assert!(!node.is_leaf());
        assert_eq!(node.key_count(), 0);
        assert_eq!(node.level(), 2);
    }

    #[test]
    fn test_insert_and_search() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        // Insert some key-value pairs
        assert!(node.insert(b"banana", b"yellow"));
        assert!(node.insert(b"apple", b"red"));
        assert!(node.insert(b"cherry", b"red"));

        assert_eq!(node.key_count(), 3);

        // Search for keys
        assert_eq!(node.search(b"apple"), Ok(0));
        assert_eq!(node.search(b"banana"), Ok(1));
        assert_eq!(node.search(b"cherry"), Ok(2));
        assert_eq!(node.search(b"date"), Err(3));
        assert_eq!(node.search(b"aardvark"), Err(0));

        // Verify values
        assert_eq!(node.value(0), b"red");
        assert_eq!(node.value(1), b"yellow");
        assert_eq!(node.value(2), b"red");
    }

    #[test]
    fn test_duplicate_insert() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        assert!(node.insert(b"key", b"value1"));
        assert!(!node.insert(b"key", b"value2")); // Should fail - duplicate

        assert_eq!(node.key_count(), 1);
        assert_eq!(node.value(0), b"value1");
    }

    #[test]
    fn test_remove() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        node.insert(b"a", b"1");
        node.insert(b"b", b"2");
        node.insert(b"c", b"3");

        assert_eq!(node.key_count(), 3);

        assert!(node.remove(b"b"));
        assert_eq!(node.key_count(), 2);

        // Verify remaining keys
        assert_eq!(node.search(b"a"), Ok(0));
        assert_eq!(node.search(b"b"), Err(1));
        assert_eq!(node.search(b"c"), Ok(1));
    }

    #[test]
    fn test_update() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        node.insert(b"key", b"old_value");
        assert_eq!(node.value(0), b"old_value");

        assert!(node.update(b"key", b"new"));
        assert_eq!(node.value(0), b"new");

        assert!(node.update(b"key", b"much_longer_value"));
        assert_eq!(node.value(0), b"much_longer_value");
    }

    #[test]
    fn test_many_inserts() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        // Insert many small key-value pairs
        for i in 0..100u32 {
            let key = format!("key_{:05}", i);
            let value = format!("value_{}", i);
            if !node.insert(key.as_bytes(), value.as_bytes()) {
                break; // Node is full
            }
        }

        // Verify sorted order
        for i in 0..node.key_count().saturating_sub(1) {
            assert!(node.key(i) < node.key(i + 1));
        }
    }

    #[test]
    fn test_split_leaf() {
        let mut buffer1 = create_node();
        let mut buffer2 = create_node();

        let mut node = BTreeNode::from_buffer(&mut buffer1);
        node.init_leaf();

        // Insert entries
        for i in 0..10u32 {
            let key = format!("key_{:02}", i);
            let value = format!("val_{}", i);
            node.insert(key.as_bytes(), value.as_bytes());
        }

        assert_eq!(node.key_count(), 10);

        // Split
        let mut sibling = BTreeNode::from_buffer(&mut buffer2);
        let separator = node.split_leaf(&mut sibling);

        // Verify split
        assert_eq!(node.key_count(), 5);
        assert_eq!(sibling.key_count(), 5);

        // Separator should be first key of sibling
        assert_eq!(separator.as_slice(), sibling.key(0));

        // All keys in node should be < separator
        for i in 0..node.key_count() {
            assert!(node.key(i) < separator.as_slice());
        }

        // All keys in sibling should be >= separator
        for i in 0..sibling.key_count() {
            assert!(sibling.key(i) >= separator.as_slice());
        }
    }

    #[test]
    fn test_insert_child() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_inner(1);

        // Set leftmost child
        node.set_leftmost_child(100);
        assert_eq!(node.leftmost_child(), 100);

        // Insert children with separator keys
        // Structure: leftmost(100) | key_a -> 150 | key_b -> 200 | key_c -> 250
        assert!(node.insert_child(b"key_b", 200));
        assert!(node.insert_child(b"key_a", 150));
        assert!(node.insert_child(b"key_c", 250));

        // key_count is the number of separator keys (not including leftmost)
        assert_eq!(node.key_count(), 3);

        // Find child for different keys
        // child(0) = leftmost = 100 (for keys < key_a)
        // child(1) = 150 (for key_a <= keys < key_b)
        // child(2) = 200 (for key_b <= keys < key_c)
        // child(3) = 250 (for keys >= key_c)
        assert_eq!(node.find_child(b"aaa"), 0); // Before key_a -> leftmost
        assert_eq!(node.find_child(b"key_a"), 1); // Equal to key_a -> child after key_a
        assert_eq!(node.find_child(b"key_ab"), 1); // Between key_a and key_b
        assert_eq!(node.find_child(b"key_b"), 2); // Equal to key_b
        assert_eq!(node.find_child(b"zzz"), 3); // After key_c

        // Verify children
        assert_eq!(node.child(0), 100); // leftmost
        assert_eq!(node.child(1), 150); // key_a's child
        assert_eq!(node.child(2), 200); // key_b's child
        assert_eq!(node.child(3), 250); // key_c's child
    }

    #[test]
    fn test_inner_node_children() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_inner(1);

        node.set_leftmost_child(10);
        node.insert_child(b"m", 20);
        node.insert_child(b"z", 30);

        // key_count is 2 (two separator keys: "m" and "z")
        assert_eq!(node.key_count(), 2);

        // Children: leftmost(10) | m -> 20 | z -> 30
        assert_eq!(node.child(0), 10); // leftmost
        assert_eq!(node.child(1), 20); // after "m"
        assert_eq!(node.child(2), 30); // after "z"
    }

    #[test]
    fn test_merge_leaf_from_right() {
        let mut buffer1 = create_node();
        let mut buffer2 = create_node();

        let mut left = BTreeNode::from_buffer(&mut buffer1);
        let mut right = BTreeNode::from_buffer(&mut buffer2);

        left.init_leaf();
        right.init_leaf();

        // Insert entries into left
        left.insert(b"a", b"1");
        left.insert(b"b", b"2");

        // Insert entries into right
        right.insert(b"c", b"3");
        right.insert(b"d", b"4");

        assert_eq!(left.key_count(), 2);
        assert_eq!(right.key_count(), 2);

        // Merge right into left
        assert!(left.merge_from_right(&right));

        // Verify merged result
        assert_eq!(left.key_count(), 4);
        assert_eq!(left.key(0), b"a");
        assert_eq!(left.key(1), b"b");
        assert_eq!(left.key(2), b"c");
        assert_eq!(left.key(3), b"d");

        assert_eq!(left.value(0), b"1");
        assert_eq!(left.value(1), b"2");
        assert_eq!(left.value(2), b"3");
        assert_eq!(left.value(3), b"4");
    }

    #[test]
    fn test_can_merge_with() {
        let mut buffer1 = create_node();
        let mut buffer2 = create_node();

        let mut node1 = BTreeNode::from_buffer(&mut buffer1);
        let mut node2 = BTreeNode::from_buffer(&mut buffer2);

        node1.init_leaf();
        node2.init_leaf();

        // Empty nodes can merge
        assert!(node1.can_merge_with(&node2));

        // Add some entries
        for i in 0..10 {
            let key = format!("key_{}", i);
            let value = format!("val_{}", i);
            node1.insert(key.as_bytes(), value.as_bytes());
        }

        // Still should be able to merge (nodes not very full)
        assert!(node1.can_merge_with(&node2));
    }

    #[test]
    fn test_remove_child() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_inner(1);

        node.set_leftmost_child(100);
        node.insert_child(b"key_a", 150);
        node.insert_child(b"key_b", 200);
        node.insert_child(b"key_c", 250);

        assert_eq!(node.key_count(), 3);

        // Remove key_b
        assert!(node.remove_child(b"key_b"));
        assert_eq!(node.key_count(), 2);

        // Verify remaining structure
        assert_eq!(node.child(0), 100); // leftmost
        assert_eq!(node.key(0), b"key_a");
        assert_eq!(node.child(1), 150);
        assert_eq!(node.key(1), b"key_c");
        assert_eq!(node.child(2), 250);

        // Remove non-existent key
        assert!(!node.remove_child(b"key_b"));
        assert_eq!(node.key_count(), 2);
    }

    #[test]
    fn test_borrow_from_right_leaf() {
        let mut buffer1 = create_node();
        let mut buffer2 = create_node();

        let mut left = BTreeNode::from_buffer(&mut buffer1);
        let mut right = BTreeNode::from_buffer(&mut buffer2);

        left.init_leaf();
        right.init_leaf();

        // Left has one entry
        left.insert(b"a", b"1");

        // Right has multiple entries
        right.insert(b"c", b"3");
        right.insert(b"d", b"4");
        right.insert(b"e", b"5");

        assert_eq!(left.key_count(), 1);
        assert_eq!(right.key_count(), 3);

        // Borrow from right
        let new_separator = left.borrow_from_right(&mut right, b"b");
        assert!(new_separator.is_some());

        // Left should now have 2 entries
        assert_eq!(left.key_count(), 2);
        assert_eq!(left.key(0), b"a");
        assert_eq!(left.key(1), b"c");

        // Right should have 2 entries
        assert_eq!(right.key_count(), 2);
        assert_eq!(right.key(0), b"d");

        // New separator should be first key of right
        assert_eq!(new_separator.unwrap(), b"d");
    }

    #[test]
    fn test_borrow_from_left_leaf() {
        let mut buffer1 = create_node();
        let mut buffer2 = create_node();

        let mut right = BTreeNode::from_buffer(&mut buffer1);
        let mut left = BTreeNode::from_buffer(&mut buffer2);

        left.init_leaf();
        right.init_leaf();

        // Left has multiple entries
        left.insert(b"a", b"1");
        left.insert(b"b", b"2");
        left.insert(b"c", b"3");

        // Right has one entry
        right.insert(b"e", b"5");

        assert_eq!(left.key_count(), 3);
        assert_eq!(right.key_count(), 1);

        // Borrow from left
        let new_separator = right.borrow_from_left(&mut left, b"d");
        assert!(new_separator.is_some());

        // Right should now have 2 entries
        assert_eq!(right.key_count(), 2);
        assert_eq!(right.key(0), b"c");
        assert_eq!(right.key(1), b"e");

        // Left should have 2 entries
        assert_eq!(left.key_count(), 2);

        // New separator should be the borrowed key
        assert_eq!(new_separator.unwrap(), b"c");
    }

    #[test]
    fn test_should_merge() {
        let mut buffer = create_node();
        let mut node = BTreeNode::from_buffer(&mut buffer);
        node.init_leaf();

        // Empty node should merge
        assert!(node.should_merge());

        // Add a few entries - should still want to merge (< 1/4 full)
        for i in 0..5 {
            let key = format!("key_{}", i);
            let value = format!("val_{}", i);
            node.insert(key.as_bytes(), value.as_bytes());
        }

        // Still mostly empty, should want to merge
        assert!(node.should_merge());

        // Fill up the node more
        for i in 5..200 {
            let key = format!("key_{:03}", i);
            let value = format!("value_{:03}", i);
            if !node.insert(key.as_bytes(), value.as_bytes()) {
                break;
            }
        }

        // Now should not want to merge (node is more full)
        assert!(!node.should_merge());
    }
}
