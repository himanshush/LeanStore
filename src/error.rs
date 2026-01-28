//! Error types for LeanStore operations.

use thiserror::Error;

/// Result type alias for LeanStore operations
pub type Result<T> = std::result::Result<T, Error>;

/// Errors that can occur during LeanStore operations
#[derive(Error, Debug)]
pub enum Error {
    /// Buffer pool is full and no frames can be evicted
    #[error("buffer pool exhausted: no frames available for eviction")]
    BufferPoolExhausted,

    /// Attempted to access an invalid page ID
    #[error("invalid page id: {0}")]
    InvalidPageId(u64),

    /// Page not found in buffer pool or storage
    #[error("page not found: {0}")]
    PageNotFound(u64),

    /// Optimistic latch validation failed (version mismatch)
    #[error("optimistic latch validation failed")]
    OptimisticValidationFailed,

    /// I/O error during storage operations
    #[error("storage I/O error: {0}")]
    IoError(#[from] std::io::Error),

    /// Page is corrupted (checksum mismatch)
    #[error("page corruption detected: page {page_id}, expected checksum {expected}, got {actual}")]
    PageCorruption {
        /// The page that was corrupted
        page_id: u64,
        /// Expected checksum value
        expected: u64,
        /// Actual checksum value
        actual: u64,
    },

    /// B-tree key not found
    #[error("key not found")]
    KeyNotFound,

    /// B-tree key already exists (for unique indexes)
    #[error("duplicate key")]
    DuplicateKey,

    /// Page size mismatch
    #[error("page size mismatch: expected {expected}, got {actual}")]
    PageSizeMismatch {
        /// Expected page size
        expected: usize,
        /// Actual page size
        actual: usize,
    },

    /// Internal error that should not occur
    #[error("internal error: {0}")]
    Internal(String),
}
