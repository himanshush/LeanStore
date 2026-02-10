# LeanStore

A Rust implementation of the LeanStore storage engine, based on the paper by Viktor Leis, Michael Haubenschild, Alfons Kemper, and Thomas Neumann.

## Overview

LeanStore is a high-performance storage engine designed for modern hardware (NVMe SSDs, large RAM). This implementation includes:

- **Pointer Swizzling**: Eliminates buffer pool hash table lookups by converting page IDs to direct memory pointers
- **Optimistic Latching**: Lock-free reads using version counters, dramatically reducing contention
- **Buffer Manager**: Manages in-memory pages with a cooling stage for safe eviction
- **B-tree**: Concurrent B+-tree with optimistic lock coupling

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Application                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      B-tree Index                           │
│  (Optimistic Lock Coupling for concurrent traversals)       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Buffer Manager                           │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ Buffer Pool │  │  Swizzling  │  │  Cooling/Eviction   │ │
│  │  (Frames)   │  │   Engine    │  │      Manager        │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Storage Layer                           │
│            (File I/O, Page Allocation)                      │
└─────────────────────────────────────────────────────────────┘
```

## Key Concepts

### Pointer Swizzling

Traditional buffer pools require a hash table lookup for every page access. LeanStore eliminates this by "swizzling" page references:

1. When a page is loaded into memory, allocate a buffer frame
2. Find all page ID references in parent pages
3. Replace those page IDs with direct memory pointers

Now traversals use direct pointer dereferencing - no hash lookups needed.

### Optimistic Latching

Instead of traditional read-write locks, LeanStore uses optimistic latches with version counters:

**Read Operations (Optimistic):**
1. Read the current version
2. Perform the read operation
3. Validate: check version hasn't changed
4. If validation fails, retry

**Write Operations (Pessimistic):**
1. Acquire exclusive lock (set lock bit)
2. Perform the write
3. Increment version and release lock

Readers never block each other!

### Buffer Frame States

```
                   load page
    ┌──────────────────────────────┐
    │                              ▼
┌───┴───┐   access    ┌─────────────────┐
│ COLD  │ ◄────────── │      HOT        │
│(disk) │             │ (in memory,     │
└───────┘             │  actively used) │
    ▲                 └────────┬────────┘
    │                          │ eviction candidate
    │                          ▼
    │                 ┌─────────────────┐
    │    evict        │    COOLING      │
    └─────────────────│ (in memory,     │
                      │  being evicted) │
                      └─────────────────┘
```

### Write-Ahead Logging (WAL)

WAL ensures durability by logging all modifications before they are applied to data pages. The write-ahead protocol guarantees that log records are written to stable storage before the corresponding data pages.

**Log Record Types:**
- `PageWrite`: Full page image for redo
- `BTreeInsert/Delete`: B-tree operations
- `Checkpoint`: Marks consistent state for recovery

**Recovery Process:**
1. **Analysis**: Find last checkpoint and dirty pages
2. **Redo**: Replay operations where `log_lsn > page_lsn`

Each page tracks its `page_lsn` - the LSN of its last modification. During recovery, operations are only redone if needed, ensuring idempotence.

## Usage

```rust
use leanstore::btree::BTree;
use leanstore::buffer::{BufferManager, BufferManagerConfig};
use leanstore::storage::StorageManager;
use std::sync::Arc;

// Create storage and buffer manager
let storage = Arc::new(StorageManager::new("data.db")?);
let buffer_manager = Arc::new(BufferManager::new(
    BufferManagerConfig::default(),
    storage,
));

// Create a B-tree
let tree = BTree::new(buffer_manager);

// Insert key-value pairs
tree.insert(b"hello", b"world")?;
tree.insert(b"foo", b"bar")?;

// Lookup
let value = tree.lookup(b"hello")?;
assert_eq!(value, Some(b"world".to_vec()));

// Delete
tree.delete(b"foo")?;

// Scan all entries
tree.scan(|key, value| {
    println!("{:?} = {:?}", key, value);
    true // continue scanning
})?;
```

## Building

```bash
cargo build --release
```

## Testing

```bash
cargo test
```

## Benchmarking

```bash
cargo bench
```

## Current Limitations

This is an educational implementation. Production use would require:

- [x] Node splitting for B-tree (leaf and inner node splitting implemented)
- [x] Write-ahead logging (WAL) for durability
- [x] Recovery after crash (redo-based recovery implemented)
- [x] Node merging/rebalancing on delete (borrow from siblings, merge when underflow)
- [ ] Undo logging for transaction rollback
- [ ] Range scans with sibling pointers
- [ ] Async I/O (io_uring on Linux)
- [ ] Direct I/O to bypass OS page cache
- [ ] More sophisticated eviction policy (clock, LRU)

## References

- Leis, V., Haubenschild, M., Kemper, A., & Neumann, T. (2018). "LeanStore: In-Memory Data Management Beyond Main Memory"
- [Original LeanStore Repository](https://github.com/leanstore/leanstore)

## License

MIT
