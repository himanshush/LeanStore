//! Write-Ahead Logging (WAL) for durability.
//!
//! WAL ensures durability by logging all modifications before they are applied
//! to data pages. This allows recovery after crashes by replaying the log.
//!
//! # Write-Ahead Protocol
//!
//! The fundamental rule: a log record describing a modification must be written
//! to stable storage BEFORE the modified data page is written.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                        WAL Architecture                         │
//! │                                                                 │
//! │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐ │
//! │  │ Transaction │───▶│ Log Buffer  │───▶│    Log File         │ │
//! │  │  (modify)   │    │ (in-memory) │    │ (on disk, append)   │ │
//! │  └─────────────┘    └─────────────┘    └─────────────────────┘ │
//! │         │                  │                     │              │
//! │         │                  │ flush               │ recovery     │
//! │         ▼                  ▼                     ▼              │
//! │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐ │
//! │  │ Buffer Pool │◀───│   Dirty     │◀───│   Checkpoint        │ │
//! │  │   (pages)   │    │   Pages     │    │   (consistent)      │ │
//! │  └─────────────┘    └─────────────┘    └─────────────────────┘ │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Log Record Types
//!
//! - **PageWrite**: Full page image (for redo)
//! - **Insert**: Key-value insertion into B-tree
//! - **Delete**: Key deletion from B-tree
//! - **Checkpoint**: Marks a consistent state
//! - **Commit/Abort**: Transaction boundaries
//!
//! # Recovery Process
//!
//! 1. **Analysis**: Scan log to find dirty pages and active transactions
//! 2. **Redo**: Replay all logged operations from last checkpoint
//! 3. **Undo**: Roll back uncommitted transactions (not implemented in this version)
//!
//! # Log Sequence Numbers (LSN)
//!
//! Each log record has a unique, monotonically increasing LSN. Pages track
//! their `page_lsn` - the LSN of the last modification. During recovery,
//! we only redo operations where `log_lsn > page_lsn`.

mod log_record;
mod log_buffer;
mod log_writer;
mod recovery;

pub use log_record::{LogRecord, LogRecordType, LSN};
pub use log_buffer::LogBuffer;
pub use log_writer::LogWriter;
pub use recovery::RecoveryManager;
