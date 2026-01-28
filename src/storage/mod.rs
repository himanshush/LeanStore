//! Storage layer for disk I/O operations.
//!
//! This module handles reading and writing pages to persistent storage.
//! LeanStore is designed for modern NVMe SSDs which have:
//! - Very low latency (microseconds)
//! - High parallelism (multiple queues)
//! - No seek penalty (unlike HDDs)
//!
//! The storage layer is intentionally simple - LeanStore's performance
//! comes from minimizing I/O through intelligent buffer management,
//! not from complex I/O optimizations.

mod file;

pub use file::StorageManager;
