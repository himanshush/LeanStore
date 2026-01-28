//! Recovery manager for crash recovery using WAL.
//!
//! After a crash, the recovery manager replays the log to restore the
//! database to a consistent state.
//!
//! # Recovery Process
//!
//! 1. **Find last checkpoint**: Scan backward to find the most recent checkpoint
//! 2. **Redo phase**: Replay all operations from checkpoint to end of log
//! 3. **Undo phase**: Roll back uncommitted transactions (not implemented)
//!
//! # Redo Logic
//!
//! For each log record:
//! - If `page_lsn >= log_lsn`: Skip (already applied)
//! - If `page_lsn < log_lsn`: Apply the operation
//!
//! This ensures idempotence - recovery can be run multiple times safely.

use crate::error::Result;
use crate::wal::log_record::{LogRecord, LogRecordType, LSN, INVALID_LSN};
use crate::wal::log_writer::LogWriter;
use crate::PageId;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Recovery manager handles crash recovery.
pub struct RecoveryManager {
    /// Log writer for reading the log
    log_writer: Arc<LogWriter>,
}

/// Result of recovery analysis phase.
#[derive(Debug)]
pub struct RecoveryAnalysis {
    /// LSN to start redo from (checkpoint or beginning)
    pub redo_start_lsn: LSN,

    /// Dirty pages at checkpoint (page_id -> recovery_lsn)
    pub dirty_pages: HashMap<PageId, LSN>,

    /// Active transactions at checkpoint
    pub active_transactions: HashSet<u64>,

    /// Total log records found
    pub total_records: usize,

    /// Last LSN in the log
    pub last_lsn: LSN,
}

/// Callback for applying redo operations.
pub trait RedoCallback {
    /// Apply a page write (full page image).
    fn redo_page_write(&mut self, page_id: PageId, lsn: LSN, data: &[u8]) -> Result<()>;

    /// Apply a B-tree insert.
    fn redo_btree_insert(&mut self, page_id: PageId, lsn: LSN, key: &[u8], value: &[u8]) -> Result<()>;

    /// Apply a B-tree delete.
    fn redo_btree_delete(&mut self, page_id: PageId, lsn: LSN, key: &[u8]) -> Result<()>;

    /// Apply a page allocation.
    fn redo_page_alloc(&mut self, page_id: PageId, lsn: LSN) -> Result<()>;

    /// Get the current LSN of a page (to check if redo is needed).
    fn get_page_lsn(&self, page_id: PageId) -> Result<LSN>;
}

impl RecoveryManager {
    /// Create a new recovery manager.
    pub fn new(log_writer: Arc<LogWriter>) -> Self {
        Self { log_writer }
    }

    /// Analyze the log to prepare for recovery.
    ///
    /// This scans the log to find:
    /// - The last checkpoint
    /// - Dirty pages at the checkpoint
    /// - Active transactions
    pub fn analyze(&self) -> Result<RecoveryAnalysis> {
        let records = self.log_writer.read_all()?;

        let total_records = records.len();
        let last_lsn = records.last().map(|r| r.lsn).unwrap_or(INVALID_LSN);

        // Find the last checkpoint
        let mut checkpoint_lsn = INVALID_LSN;
        let mut dirty_pages: HashMap<PageId, LSN> = HashMap::new();
        let mut active_transactions: HashSet<u64> = HashSet::new();

        for record in records.iter().rev() {
            if record.record_type == LogRecordType::CheckpointEnd {
                checkpoint_lsn = record.lsn;

                // Parse dirty page list from checkpoint
                if record.payload.len() >= 4 {
                    let count = u32::from_le_bytes(
                        record.payload[0..4].try_into().unwrap_or([0; 4])
                    ) as usize;

                    for i in 0..count {
                        let offset = 4 + i * 16;
                        if record.payload.len() >= offset + 16 {
                            let page_id = u64::from_le_bytes(
                                record.payload[offset..offset + 8].try_into().unwrap_or([0; 8])
                            );
                            let page_lsn = u64::from_le_bytes(
                                record.payload[offset + 8..offset + 16].try_into().unwrap_or([0; 8])
                            );
                            dirty_pages.insert(page_id, page_lsn);
                        }
                    }
                }
                break;
            }
        }

        // Determine redo start point
        let redo_start_lsn = if checkpoint_lsn != INVALID_LSN {
            // Start from the minimum recovery LSN of dirty pages
            dirty_pages
                .values()
                .min()
                .copied()
                .unwrap_or(checkpoint_lsn)
        } else {
            // No checkpoint, start from beginning
            records.first().map(|r| r.lsn).unwrap_or(1)
        };

        Ok(RecoveryAnalysis {
            redo_start_lsn,
            dirty_pages,
            active_transactions,
            total_records,
            last_lsn,
        })
    }

    /// Perform recovery by replaying the log.
    ///
    /// Returns the number of operations redone.
    pub fn recover<C: RedoCallback>(&self, callback: &mut C) -> Result<RecoveryStats> {
        let analysis = self.analyze()?;

        info!(
            "Starting recovery: {} records, redo from LSN {}",
            analysis.total_records, analysis.redo_start_lsn
        );

        let records = self.log_writer.read_from(analysis.redo_start_lsn)?;

        let mut stats = RecoveryStats {
            records_scanned: 0,
            records_redone: 0,
            records_skipped: 0,
            pages_recovered: HashSet::new(),
        };

        for record in records {
            stats.records_scanned += 1;

            match record.record_type {
                LogRecordType::PageWrite => {
                    if self.should_redo(&record, callback)? {
                        debug!("Redo PageWrite: page={}, lsn={}", record.page_id, record.lsn);
                        callback.redo_page_write(record.page_id, record.lsn, &record.payload)?;
                        stats.records_redone += 1;
                        stats.pages_recovered.insert(record.page_id);
                    } else {
                        stats.records_skipped += 1;
                    }
                }

                LogRecordType::BTreeInsert => {
                    if self.should_redo(&record, callback)? {
                        if let Some((key, value)) = record.parse_btree_insert() {
                            debug!(
                                "Redo BTreeInsert: page={}, lsn={}, key_len={}",
                                record.page_id, record.lsn, key.len()
                            );
                            callback.redo_btree_insert(record.page_id, record.lsn, &key, &value)?;
                            stats.records_redone += 1;
                            stats.pages_recovered.insert(record.page_id);
                        }
                    } else {
                        stats.records_skipped += 1;
                    }
                }

                LogRecordType::BTreeDelete => {
                    if self.should_redo(&record, callback)? {
                        if let Some(key) = record.parse_btree_delete() {
                            debug!(
                                "Redo BTreeDelete: page={}, lsn={}, key_len={}",
                                record.page_id, record.lsn, key.len()
                            );
                            callback.redo_btree_delete(record.page_id, record.lsn, &key)?;
                            stats.records_redone += 1;
                            stats.pages_recovered.insert(record.page_id);
                        }
                    } else {
                        stats.records_skipped += 1;
                    }
                }

                LogRecordType::PageAlloc => {
                    if self.should_redo(&record, callback)? {
                        debug!("Redo PageAlloc: page={}, lsn={}", record.page_id, record.lsn);
                        callback.redo_page_alloc(record.page_id, record.lsn)?;
                        stats.records_redone += 1;
                    } else {
                        stats.records_skipped += 1;
                    }
                }

                LogRecordType::CheckpointBegin | LogRecordType::CheckpointEnd => {
                    // Checkpoints don't need redo
                    debug!("Skip checkpoint record: lsn={}", record.lsn);
                }

                LogRecordType::PageFree
                | LogRecordType::TxnCommit
                | LogRecordType::TxnAbort => {
                    // These are handled differently or not needed for redo-only recovery
                    debug!("Skip record type {:?}: lsn={}", record.record_type, record.lsn);
                }
            }
        }

        info!(
            "Recovery complete: scanned={}, redone={}, skipped={}, pages={}",
            stats.records_scanned,
            stats.records_redone,
            stats.records_skipped,
            stats.pages_recovered.len()
        );

        Ok(stats)
    }

    /// Check if a record should be redone.
    ///
    /// A record should be redone if its LSN is greater than the page's current LSN.
    fn should_redo<C: RedoCallback>(&self, record: &LogRecord, callback: &C) -> Result<bool> {
        if record.page_id == 0 {
            // Non-page operations
            return Ok(true);
        }

        let page_lsn = callback.get_page_lsn(record.page_id)?;
        Ok(record.lsn > page_lsn)
    }

    /// Get the LSN to start from after recovery.
    pub fn get_recovery_lsn(&self) -> Result<LSN> {
        let max_lsn = self.log_writer.get_max_lsn()?;
        Ok(max_lsn + 1)
    }
}

/// Statistics from recovery.
#[derive(Debug)]
pub struct RecoveryStats {
    /// Total records scanned
    pub records_scanned: usize,

    /// Records that were redone
    pub records_redone: usize,

    /// Records skipped (already applied)
    pub records_skipped: usize,

    /// Pages that were recovered
    pub pages_recovered: HashSet<PageId>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::log_buffer::LogBuffer;
    use std::collections::HashMap;
    use tempfile::tempdir;

    /// Simple in-memory redo callback for testing.
    struct TestRedoCallback {
        pages: HashMap<PageId, (LSN, Vec<u8>)>,
        inserts: Vec<(PageId, Vec<u8>, Vec<u8>)>,
        deletes: Vec<(PageId, Vec<u8>)>,
    }

    impl TestRedoCallback {
        fn new() -> Self {
            Self {
                pages: HashMap::new(),
                inserts: Vec::new(),
                deletes: Vec::new(),
            }
        }
    }

    impl RedoCallback for TestRedoCallback {
        fn redo_page_write(&mut self, page_id: PageId, lsn: LSN, data: &[u8]) -> Result<()> {
            self.pages.insert(page_id, (lsn, data.to_vec()));
            Ok(())
        }

        fn redo_btree_insert(&mut self, page_id: PageId, lsn: LSN, key: &[u8], value: &[u8]) -> Result<()> {
            self.inserts.push((page_id, key.to_vec(), value.to_vec()));
            self.pages.entry(page_id).or_insert((0, Vec::new())).0 = lsn;
            Ok(())
        }

        fn redo_btree_delete(&mut self, page_id: PageId, lsn: LSN, key: &[u8]) -> Result<()> {
            self.deletes.push((page_id, key.to_vec()));
            self.pages.entry(page_id).or_insert((0, Vec::new())).0 = lsn;
            Ok(())
        }

        fn redo_page_alloc(&mut self, page_id: PageId, lsn: LSN) -> Result<()> {
            self.pages.insert(page_id, (lsn, Vec::new()));
            Ok(())
        }

        fn get_page_lsn(&self, page_id: PageId) -> Result<LSN> {
            Ok(self.pages.get(&page_id).map(|(lsn, _)| *lsn).unwrap_or(0))
        }
    }

    #[test]
    fn test_recovery_analysis() {
        let dir = tempdir().unwrap();
        let buffer = Arc::new(LogBuffer::new(4096));
        let writer = Arc::new(LogWriter::new(dir.path().join("test.wal"), buffer).unwrap());

        // Write some records
        writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        writer.append(LogRecord::page_alloc(0, 2)).unwrap();
        writer.append(LogRecord::checkpoint_begin(0)).unwrap();
        writer.append(LogRecord::checkpoint_end(0, &[(1, 1), (2, 2)])).unwrap();
        writer.append(LogRecord::page_alloc(0, 3)).unwrap();
        writer.flush().unwrap();

        let recovery = RecoveryManager::new(writer);
        let analysis = recovery.analyze().unwrap();

        assert_eq!(analysis.total_records, 5);
        assert!(analysis.dirty_pages.contains_key(&1));
        assert!(analysis.dirty_pages.contains_key(&2));
    }

    #[test]
    fn test_recovery_redo() {
        let dir = tempdir().unwrap();
        let buffer = Arc::new(LogBuffer::new(4096));
        let writer = Arc::new(LogWriter::new(dir.path().join("test.wal"), buffer).unwrap());

        // Write records
        writer.append(LogRecord::page_alloc(0, 1)).unwrap();
        writer.append(LogRecord::btree_insert(0, 1, b"key1", b"value1")).unwrap();
        writer.append(LogRecord::btree_insert(0, 1, b"key2", b"value2")).unwrap();
        writer.append(LogRecord::btree_delete(0, 1, b"key1")).unwrap();
        writer.flush().unwrap();

        let recovery = RecoveryManager::new(writer);
        let mut callback = TestRedoCallback::new();

        let stats = recovery.recover(&mut callback).unwrap();

        assert_eq!(stats.records_scanned, 4);
        assert_eq!(stats.records_redone, 4);
        assert_eq!(callback.inserts.len(), 2);
        assert_eq!(callback.deletes.len(), 1);
    }

    #[test]
    fn test_recovery_idempotence() {
        let dir = tempdir().unwrap();
        let buffer = Arc::new(LogBuffer::new(4096));
        let writer = Arc::new(LogWriter::new(dir.path().join("test.wal"), buffer).unwrap());

        // Write records
        writer.append(LogRecord::btree_insert(0, 1, b"key", b"value")).unwrap();
        writer.flush().unwrap();

        let recovery = RecoveryManager::new(writer);

        // First recovery
        let mut callback = TestRedoCallback::new();
        let stats1 = recovery.recover(&mut callback).unwrap();
        assert_eq!(stats1.records_redone, 1);

        // Second recovery with same callback (simulating already-applied pages)
        let stats2 = recovery.recover(&mut callback).unwrap();
        assert_eq!(stats2.records_skipped, 1);
        assert_eq!(stats2.records_redone, 0);
    }
}
