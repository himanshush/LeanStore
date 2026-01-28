//! In-memory log buffer for WAL.
//!
//! The log buffer accumulates log records in memory before flushing them
//! to disk. This improves performance by batching I/O operations.
//!
//! # Buffer Management
//!
//! ```text
//! ┌────────────────────────────────────────────────────────────────┐
//! │                        Log Buffer                              │
//! │  ┌─────┬─────┬─────┬─────┬─────┬─────────────────────────────┐│
//! │  │Rec 1│Rec 2│Rec 3│Rec 4│Rec 5│      (free space)           ││
//! │  └─────┴─────┴─────┴─────┴─────┴─────────────────────────────┘│
//! │  ▲                       ▲                                    ▲│
//! │  │                       │                                    ││
//! │  flush_offset      write_offset                          capacity│
//! │  (flushed to disk) (next write)                               │
//! └────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Thread Safety
//!
//! The log buffer is protected by a mutex. For high-concurrency workloads,
//! a more sophisticated approach (like group commit) would be beneficial.

use crate::error::{Error, Result};
use crate::wal::log_record::{LogRecord, LSN, INVALID_LSN};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default log buffer size (1 MB)
pub const DEFAULT_LOG_BUFFER_SIZE: usize = 1024 * 1024;

/// Log buffer for accumulating log records before flush.
pub struct LogBuffer {
    /// The buffer data
    buffer: Mutex<Vec<u8>>,

    /// Current write offset in the buffer
    write_offset: AtomicU64,

    /// Offset up to which data has been flushed to disk
    flush_offset: AtomicU64,

    /// Next LSN to assign
    next_lsn: AtomicU64,

    /// LSN up to which records have been flushed (durable)
    flushed_lsn: AtomicU64,

    /// Buffer capacity
    capacity: usize,
}

impl LogBuffer {
    /// Create a new log buffer with the specified capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: Mutex::new(vec![0u8; capacity]),
            write_offset: AtomicU64::new(0),
            flush_offset: AtomicU64::new(0),
            next_lsn: AtomicU64::new(1), // LSN 0 is invalid
            flushed_lsn: AtomicU64::new(INVALID_LSN),
            capacity,
        }
    }

    /// Create a log buffer with default capacity.
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_LOG_BUFFER_SIZE)
    }

    /// Get the next LSN without incrementing.
    pub fn current_lsn(&self) -> LSN {
        self.next_lsn.load(Ordering::Acquire)
    }

    /// Get the flushed (durable) LSN.
    pub fn flushed_lsn(&self) -> LSN {
        self.flushed_lsn.load(Ordering::Acquire)
    }

    /// Allocate an LSN for a new log record.
    pub fn allocate_lsn(&self) -> LSN {
        self.next_lsn.fetch_add(1, Ordering::AcqRel)
    }

    /// Append a log record to the buffer.
    ///
    /// Returns the LSN assigned to the record.
    /// If the buffer is full, this will block until space is available
    /// (after a flush).
    pub fn append(&self, mut record: LogRecord) -> Result<LSN> {
        // Assign LSN if not already set
        if record.lsn == INVALID_LSN {
            record.lsn = self.allocate_lsn();
        }

        let serialized = record.serialize();
        let record_size = serialized.len();

        if record_size > self.capacity {
            return Err(Error::Internal("log record too large for buffer".into()));
        }

        let mut buffer = self.buffer.lock();

        // Check if we have space
        let write_off = self.write_offset.load(Ordering::Acquire) as usize;
        let flush_off = self.flush_offset.load(Ordering::Acquire) as usize;

        // Calculate available space (handle wrap-around)
        let available = if write_off >= flush_off {
            self.capacity - write_off + flush_off
        } else {
            flush_off - write_off
        };

        if record_size > available {
            // Buffer is full - in a real implementation, we'd wait for flush
            // For simplicity, we return an error
            return Err(Error::Internal("log buffer full".into()));
        }

        // Write the record (handle wrap-around)
        let end_offset = write_off + record_size;
        if end_offset <= self.capacity {
            // No wrap-around
            buffer[write_off..end_offset].copy_from_slice(&serialized);
        } else {
            // Wrap around
            let first_part = self.capacity - write_off;
            buffer[write_off..].copy_from_slice(&serialized[..first_part]);
            buffer[..record_size - first_part].copy_from_slice(&serialized[first_part..]);
        }

        // Update write offset
        let new_offset = end_offset % self.capacity;
        self.write_offset.store(new_offset as u64, Ordering::Release);

        Ok(record.lsn)
    }

    /// Get data that needs to be flushed.
    ///
    /// Returns a slice of the buffer containing unflushed data and the
    /// LSN range covered.
    pub fn get_flush_data(&self) -> (Vec<u8>, LSN) {
        let buffer = self.buffer.lock();
        let write_off = self.write_offset.load(Ordering::Acquire) as usize;
        let flush_off = self.flush_offset.load(Ordering::Acquire) as usize;
        let current_lsn = self.current_lsn();

        if write_off == flush_off {
            // Nothing to flush
            return (Vec::new(), current_lsn);
        }

        let data = if write_off > flush_off {
            // No wrap-around
            buffer[flush_off..write_off].to_vec()
        } else {
            // Wrap around
            let mut data = buffer[flush_off..].to_vec();
            data.extend_from_slice(&buffer[..write_off]);
            data
        };

        (data, current_lsn)
    }

    /// Mark data as flushed up to the given LSN.
    pub fn mark_flushed(&self, bytes_flushed: usize, lsn: LSN) {
        let flush_off = self.flush_offset.load(Ordering::Acquire) as usize;
        let new_flush_off = (flush_off + bytes_flushed) % self.capacity;

        self.flush_offset.store(new_flush_off as u64, Ordering::Release);
        self.flushed_lsn.store(lsn, Ordering::Release);
    }

    /// Check if a given LSN has been flushed to disk.
    pub fn is_flushed(&self, lsn: LSN) -> bool {
        lsn <= self.flushed_lsn.load(Ordering::Acquire)
    }

    /// Get buffer statistics.
    pub fn stats(&self) -> LogBufferStats {
        let write_off = self.write_offset.load(Ordering::Acquire) as usize;
        let flush_off = self.flush_offset.load(Ordering::Acquire) as usize;

        let used = if write_off >= flush_off {
            write_off - flush_off
        } else {
            self.capacity - flush_off + write_off
        };

        LogBufferStats {
            capacity: self.capacity,
            used,
            flushed_lsn: self.flushed_lsn.load(Ordering::Acquire),
            current_lsn: self.current_lsn(),
        }
    }

    /// Reset the buffer (for testing or after recovery).
    pub fn reset(&self, start_lsn: LSN) {
        let mut _buffer = self.buffer.lock();
        self.write_offset.store(0, Ordering::Release);
        self.flush_offset.store(0, Ordering::Release);
        self.next_lsn.store(start_lsn, Ordering::Release);
        self.flushed_lsn.store(start_lsn.saturating_sub(1), Ordering::Release);
    }
}

/// Statistics about the log buffer.
#[derive(Debug, Clone)]
pub struct LogBufferStats {
    /// Total buffer capacity
    pub capacity: usize,
    /// Bytes currently used (unflushed)
    pub used: usize,
    /// Last flushed LSN
    pub flushed_lsn: LSN,
    /// Current (next) LSN
    pub current_lsn: LSN,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::log_record::LogRecordType;

    #[test]
    fn test_append_and_flush() {
        let buffer = LogBuffer::new(4096);

        // Append some records
        let lsn1 = buffer.append(LogRecord::page_alloc(0, 1)).unwrap();
        let lsn2 = buffer.append(LogRecord::page_alloc(0, 2)).unwrap();
        let lsn3 = buffer.append(LogRecord::page_alloc(0, 3)).unwrap();

        assert_eq!(lsn1, 1);
        assert_eq!(lsn2, 2);
        assert_eq!(lsn3, 3);

        // Get flush data
        let (data, lsn) = buffer.get_flush_data();
        assert!(!data.is_empty());
        assert_eq!(lsn, 4); // Next LSN

        // Mark as flushed
        buffer.mark_flushed(data.len(), lsn - 1);

        // Verify flushed
        assert!(buffer.is_flushed(lsn1));
        assert!(buffer.is_flushed(lsn2));
        assert!(buffer.is_flushed(lsn3));
    }

    #[test]
    fn test_lsn_allocation() {
        let buffer = LogBuffer::new(4096);

        let lsn1 = buffer.allocate_lsn();
        let lsn2 = buffer.allocate_lsn();
        let lsn3 = buffer.allocate_lsn();

        assert_eq!(lsn1, 1);
        assert_eq!(lsn2, 2);
        assert_eq!(lsn3, 3);
        assert_eq!(buffer.current_lsn(), 4);
    }

    #[test]
    fn test_buffer_stats() {
        let buffer = LogBuffer::new(4096);

        let stats = buffer.stats();
        assert_eq!(stats.capacity, 4096);
        assert_eq!(stats.used, 0);

        buffer.append(LogRecord::page_alloc(0, 1)).unwrap();
        let stats = buffer.stats();
        assert!(stats.used > 0);
    }
}
