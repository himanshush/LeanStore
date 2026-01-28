//! Log writer for persisting WAL records to disk.
//!
//! The log writer manages the log file and handles flushing log records
//! from the buffer to stable storage.

use crate::error::Result;
use crate::wal::log_buffer::LogBuffer;
use crate::wal::log_record::{LogRecord, LSN, INVALID_LSN};
use parking_lot::Mutex;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Log writer handles writing log records to the log file.
pub struct LogWriter {
    /// Path to the log file
    path: PathBuf,

    /// The log file
    file: Mutex<File>,

    /// Log buffer for in-memory accumulation
    buffer: Arc<LogBuffer>,

    /// Current file size / write position
    file_offset: Mutex<u64>,
}

impl LogWriter {
    /// Create a new log writer.
    ///
    /// Opens or creates the log file at the specified path.
    pub fn new<P: AsRef<Path>>(path: P, buffer: Arc<LogBuffer>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?;

        let file_offset = file.metadata()?.len();

        Ok(Self {
            path,
            file: Mutex::new(file),
            buffer,
            file_offset: Mutex::new(file_offset),
        })
    }

    /// Get the log file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Get a reference to the log buffer.
    pub fn buffer(&self) -> &Arc<LogBuffer> {
        &self.buffer
    }

    /// Append a log record.
    ///
    /// This adds the record to the buffer. Use `flush()` to persist to disk.
    pub fn append(&self, record: LogRecord) -> Result<LSN> {
        self.buffer.append(record)
    }

    /// Flush buffered log records to disk.
    ///
    /// This ensures all log records up to the current point are durable.
    pub fn flush(&self) -> Result<LSN> {
        let (data, up_to_lsn) = self.buffer.get_flush_data();

        if data.is_empty() {
            return Ok(self.buffer.flushed_lsn());
        }

        let mut file = self.file.lock();
        let mut offset = self.file_offset.lock();

        // Seek to end and write
        file.seek(SeekFrom::Start(*offset))?;
        file.write_all(&data)?;
        file.sync_all()?; // Ensure durability

        *offset += data.len() as u64;

        // Mark buffer as flushed
        let flushed_lsn = up_to_lsn.saturating_sub(1);
        self.buffer.mark_flushed(data.len(), flushed_lsn);

        Ok(flushed_lsn)
    }

    /// Flush if necessary to make a specific LSN durable.
    pub fn flush_to(&self, target_lsn: LSN) -> Result<()> {
        if self.buffer.is_flushed(target_lsn) {
            return Ok(());
        }

        self.flush()?;
        Ok(())
    }

    /// Read all log records from the file.
    ///
    /// This is used during recovery to replay the log.
    pub fn read_all(&self) -> Result<Vec<LogRecord>> {
        let mut file = self.file.lock();
        let file_len = file.metadata()?.len();

        if file_len == 0 {
            return Ok(Vec::new());
        }

        file.seek(SeekFrom::Start(0))?;

        let mut data = vec![0u8; file_len as usize];
        file.read_exact(&mut data)?;

        let mut records = Vec::new();
        let mut offset = 0;

        while offset < data.len() {
            match LogRecord::deserialize(&data[offset..]) {
                Some((record, len)) => {
                    records.push(record);
                    offset += len;
                }
                None => {
                    // Possibly incomplete record at end (crash during write)
                    break;
                }
            }
        }

        Ok(records)
    }

    /// Read log records starting from a specific LSN.
    pub fn read_from(&self, start_lsn: LSN) -> Result<Vec<LogRecord>> {
        let all_records = self.read_all()?;
        Ok(all_records
            .into_iter()
            .filter(|r| r.lsn >= start_lsn)
            .collect())
    }

    /// Find the last checkpoint in the log.
    ///
    /// Returns the LSN of the last CheckpointEnd record.
    pub fn find_last_checkpoint(&self) -> Result<Option<LSN>> {
        let records = self.read_all()?;

        let checkpoint_lsn = records
            .iter()
            .rev()
            .find(|r| r.record_type == crate::wal::log_record::LogRecordType::CheckpointEnd)
            .map(|r| r.lsn);

        Ok(checkpoint_lsn)
    }

    /// Get the highest LSN in the log file.
    pub fn get_max_lsn(&self) -> Result<LSN> {
        let records = self.read_all()?;
        Ok(records.last().map(|r| r.lsn).unwrap_or(INVALID_LSN))
    }

    /// Truncate the log file (for testing or after compaction).
    pub fn truncate(&self) -> Result<()> {
        let mut file = self.file.lock();
        let mut offset = self.file_offset.lock();

        file.set_len(0)?;
        file.sync_all()?;
        *offset = 0;

        self.buffer.reset(1);

        Ok(())
    }

    /// Get current log file size.
    pub fn file_size(&self) -> u64 {
        *self.file_offset.lock()
    }

    /// Sync the log file to disk without flushing buffer.
    pub fn sync(&self) -> Result<()> {
        let file = self.file.lock();
        file.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::log_record::LogRecordType;
    use tempfile::tempdir;

    fn create_test_writer() -> LogWriter {
        let dir = tempdir().unwrap();
        let buffer = Arc::new(LogBuffer::new(4096));
        LogWriter::new(dir.path().join("test.wal"), buffer).unwrap()
    }

    #[test]
    fn test_append_and_flush() {
        let writer = create_test_writer();

        // Append records
        let lsn1 = writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        let lsn2 = writer.append(LogRecord::page_alloc(0, 2)).unwrap();

        // Flush
        let flushed_lsn = writer.flush().unwrap();
        assert!(flushed_lsn >= lsn2);

        // Read back
        let records = writer.read_all().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].lsn, lsn1);
        assert_eq!(records[1].lsn, lsn2);
    }

    #[test]
    fn test_read_from_lsn() {
        let writer = create_test_writer();

        writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        writer.append(LogRecord::page_alloc(0, 2)).unwrap();
        let lsn3 = writer.append(LogRecord::page_alloc(0, 3)).unwrap();
        writer.flush().unwrap();

        let records = writer.read_from(lsn3).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].page_id, 3);
    }

    #[test]
    fn test_checkpoint() {
        let writer = create_test_writer();

        writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        writer.append(LogRecord::checkpoint_begin(0)).unwrap();
        let cp_lsn = writer
            .append(LogRecord::checkpoint_end(0, &[(1, 10), (2, 20)]))
            .unwrap();
        writer.flush().unwrap();

        let last_cp = writer.find_last_checkpoint().unwrap();
        assert_eq!(last_cp, Some(cp_lsn));
    }

    #[test]
    fn test_max_lsn() {
        let writer = create_test_writer();

        writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        writer.append(LogRecord::page_alloc(0, 2)).unwrap();
        let lsn3 = writer.append(LogRecord::page_alloc(0, 3)).unwrap();
        writer.flush().unwrap();

        let max_lsn = writer.get_max_lsn().unwrap();
        assert_eq!(max_lsn, lsn3);
    }

    #[test]
    fn test_persistence() {
        let dir = tempdir().unwrap();
        let log_path = dir.path().join("persist.wal");

        // Write with first writer
        {
            let buffer = Arc::new(LogBuffer::new(4096));
            let writer = LogWriter::new(&log_path, buffer).unwrap();
            writer.append(LogRecord::page_alloc(0, 100)).unwrap();
            writer.append(LogRecord::page_alloc(0, 200)).unwrap();
            writer.flush().unwrap();
        }

        // Read with new writer
        {
            let buffer = Arc::new(LogBuffer::new(4096));
            let writer = LogWriter::new(&log_path, buffer).unwrap();
            let records = writer.read_all().unwrap();
            assert_eq!(records.len(), 2);
            assert_eq!(records[0].page_id, 100);
            assert_eq!(records[1].page_id, 200);
        }
    }
}
