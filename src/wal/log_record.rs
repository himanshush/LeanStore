//! Log record definitions for WAL.
//!
//! Each modification to the database is captured as a log record. Records
//! are written sequentially to the log file and used for recovery.

use crate::PageId;

/// Log Sequence Number - uniquely identifies a position in the log.
///
/// LSNs are monotonically increasing and never reused. They serve as
/// a logical timestamp for ordering operations.
pub type LSN = u64;

/// Invalid/uninitialized LSN value.
pub const INVALID_LSN: LSN = 0;

/// Type of log record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LogRecordType {
    /// Full page image - contains complete page data for redo
    PageWrite = 1,

    /// B-tree insert operation
    BTreeInsert = 2,

    /// B-tree delete operation
    BTreeDelete = 3,

    /// Page allocation
    PageAlloc = 4,

    /// Page deallocation
    PageFree = 5,

    /// Checkpoint begin marker
    CheckpointBegin = 10,

    /// Checkpoint end marker with dirty page list
    CheckpointEnd = 11,

    /// Transaction commit
    TxnCommit = 20,

    /// Transaction abort
    TxnAbort = 21,
}

impl TryFrom<u8> for LogRecordType {
    type Error = ();

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(LogRecordType::PageWrite),
            2 => Ok(LogRecordType::BTreeInsert),
            3 => Ok(LogRecordType::BTreeDelete),
            4 => Ok(LogRecordType::PageAlloc),
            5 => Ok(LogRecordType::PageFree),
            10 => Ok(LogRecordType::CheckpointBegin),
            11 => Ok(LogRecordType::CheckpointEnd),
            20 => Ok(LogRecordType::TxnCommit),
            21 => Ok(LogRecordType::TxnAbort),
            _ => Err(()),
        }
    }
}

/// A log record representing a single operation.
///
/// # Format on disk
///
/// ```text
/// ┌──────────┬──────────┬──────────┬──────────┬───────────┬──────────┐
/// │   LSN    │  Length  │   Type   │ Page ID  │  Payload  │   CRC    │
/// │ (8 bytes)│ (4 bytes)│ (1 byte) │ (8 bytes)│ (variable)│ (4 bytes)│
/// └──────────┴──────────┴──────────┴──────────┴───────────┴──────────┘
/// ```
#[derive(Debug, Clone)]
pub struct LogRecord {
    /// Log sequence number
    pub lsn: LSN,

    /// Type of operation
    pub record_type: LogRecordType,

    /// Page affected by this operation (0 for non-page operations)
    pub page_id: PageId,

    /// Transaction ID (0 for non-transactional operations)
    pub txn_id: u64,

    /// Previous LSN for this transaction (for undo chaining)
    pub prev_lsn: LSN,

    /// Operation-specific payload
    pub payload: Vec<u8>,
}

/// Header size in bytes (LSN + length + type + page_id + txn_id + prev_lsn)
pub const LOG_RECORD_HEADER_SIZE: usize = 8 + 4 + 1 + 8 + 8 + 8; // 37 bytes

/// CRC size in bytes
pub const LOG_RECORD_CRC_SIZE: usize = 4;

impl LogRecord {
    /// Create a new log record.
    pub fn new(
        lsn: LSN,
        record_type: LogRecordType,
        page_id: PageId,
        txn_id: u64,
        prev_lsn: LSN,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            lsn,
            record_type,
            page_id,
            txn_id,
            prev_lsn,
            payload,
        }
    }

    /// Create a page write log record (full page image).
    pub fn page_write(lsn: LSN, page_id: PageId, page_data: &[u8]) -> Self {
        Self::new(
            lsn,
            LogRecordType::PageWrite,
            page_id,
            0,
            INVALID_LSN,
            page_data.to_vec(),
        )
    }

    /// Create a B-tree insert log record.
    pub fn btree_insert(lsn: LSN, page_id: PageId, key: &[u8], value: &[u8]) -> Self {
        let mut payload = Vec::with_capacity(4 + key.len() + 4 + value.len());
        payload.extend_from_slice(&(key.len() as u32).to_le_bytes());
        payload.extend_from_slice(key);
        payload.extend_from_slice(&(value.len() as u32).to_le_bytes());
        payload.extend_from_slice(value);

        Self::new(lsn, LogRecordType::BTreeInsert, page_id, 0, INVALID_LSN, payload)
    }

    /// Create a B-tree delete log record.
    pub fn btree_delete(lsn: LSN, page_id: PageId, key: &[u8]) -> Self {
        let mut payload = Vec::with_capacity(4 + key.len());
        payload.extend_from_slice(&(key.len() as u32).to_le_bytes());
        payload.extend_from_slice(key);

        Self::new(lsn, LogRecordType::BTreeDelete, page_id, 0, INVALID_LSN, payload)
    }

    /// Create a page allocation log record.
    pub fn page_alloc(lsn: LSN, page_id: PageId) -> Self {
        Self::new(lsn, LogRecordType::PageAlloc, page_id, 0, INVALID_LSN, Vec::new())
    }

    /// Create a checkpoint begin marker.
    pub fn checkpoint_begin(lsn: LSN) -> Self {
        Self::new(lsn, LogRecordType::CheckpointBegin, 0, 0, INVALID_LSN, Vec::new())
    }

    /// Create a checkpoint end marker with dirty page info.
    pub fn checkpoint_end(lsn: LSN, dirty_pages: &[(PageId, LSN)]) -> Self {
        let mut payload = Vec::with_capacity(4 + dirty_pages.len() * 16);
        payload.extend_from_slice(&(dirty_pages.len() as u32).to_le_bytes());
        for (page_id, page_lsn) in dirty_pages {
            payload.extend_from_slice(&page_id.to_le_bytes());
            payload.extend_from_slice(&page_lsn.to_le_bytes());
        }

        Self::new(lsn, LogRecordType::CheckpointEnd, 0, 0, INVALID_LSN, payload)
    }

    /// Serialize the log record to bytes.
    pub fn serialize(&self) -> Vec<u8> {
        let total_len = LOG_RECORD_HEADER_SIZE + self.payload.len() + LOG_RECORD_CRC_SIZE;
        let mut buf = Vec::with_capacity(total_len);

        // LSN
        buf.extend_from_slice(&self.lsn.to_le_bytes());

        // Length (includes header, payload, and CRC)
        buf.extend_from_slice(&(total_len as u32).to_le_bytes());

        // Type
        buf.push(self.record_type as u8);

        // Page ID
        buf.extend_from_slice(&self.page_id.to_le_bytes());

        // Transaction ID
        buf.extend_from_slice(&self.txn_id.to_le_bytes());

        // Previous LSN
        buf.extend_from_slice(&self.prev_lsn.to_le_bytes());

        // Payload
        buf.extend_from_slice(&self.payload);

        // CRC32 of everything before CRC
        let crc = crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        buf
    }

    /// Deserialize a log record from bytes.
    ///
    /// Returns the record and the number of bytes consumed.
    pub fn deserialize(data: &[u8]) -> Option<(Self, usize)> {
        if data.len() < LOG_RECORD_HEADER_SIZE + LOG_RECORD_CRC_SIZE {
            return None;
        }

        let lsn = u64::from_le_bytes(data[0..8].try_into().ok()?);
        let total_len = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;

        if data.len() < total_len {
            return None;
        }

        let record_type = LogRecordType::try_from(data[12]).ok()?;
        let page_id = u64::from_le_bytes(data[13..21].try_into().ok()?);
        let txn_id = u64::from_le_bytes(data[21..29].try_into().ok()?);
        let prev_lsn = u64::from_le_bytes(data[29..37].try_into().ok()?);

        let payload_len = total_len - LOG_RECORD_HEADER_SIZE - LOG_RECORD_CRC_SIZE;
        let payload = data[LOG_RECORD_HEADER_SIZE..LOG_RECORD_HEADER_SIZE + payload_len].to_vec();

        // Verify CRC
        let stored_crc = u32::from_le_bytes(
            data[total_len - 4..total_len].try_into().ok()?
        );
        let computed_crc = crc32(&data[..total_len - 4]);

        if stored_crc != computed_crc {
            return None;
        }

        Some((
            Self {
                lsn,
                record_type,
                page_id,
                txn_id,
                prev_lsn,
                payload,
            },
            total_len,
        ))
    }

    /// Get the total serialized size of this record.
    pub fn serialized_size(&self) -> usize {
        LOG_RECORD_HEADER_SIZE + self.payload.len() + LOG_RECORD_CRC_SIZE
    }

    /// Parse key-value from a BTreeInsert payload.
    pub fn parse_btree_insert(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        if self.record_type != LogRecordType::BTreeInsert {
            return None;
        }
        if self.payload.len() < 8 {
            return None;
        }

        let key_len = u32::from_le_bytes(self.payload[0..4].try_into().ok()?) as usize;
        if self.payload.len() < 4 + key_len + 4 {
            return None;
        }

        let key = self.payload[4..4 + key_len].to_vec();
        let value_len = u32::from_le_bytes(
            self.payload[4 + key_len..8 + key_len].try_into().ok()?
        ) as usize;

        if self.payload.len() < 8 + key_len + value_len {
            return None;
        }

        let value = self.payload[8 + key_len..8 + key_len + value_len].to_vec();
        Some((key, value))
    }

    /// Parse key from a BTreeDelete payload.
    pub fn parse_btree_delete(&self) -> Option<Vec<u8>> {
        if self.record_type != LogRecordType::BTreeDelete {
            return None;
        }
        if self.payload.len() < 4 {
            return None;
        }

        let key_len = u32::from_le_bytes(self.payload[0..4].try_into().ok()?) as usize;
        if self.payload.len() < 4 + key_len {
            return None;
        }

        Some(self.payload[4..4 + key_len].to_vec())
    }
}

/// Simple CRC32 implementation (IEEE polynomial).
fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFFFFFF;

    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB88320;
            } else {
                crc >>= 1;
            }
        }
    }

    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serialize_deserialize() {
        let record = LogRecord::page_write(100, 42, &[1, 2, 3, 4, 5]);
        let bytes = record.serialize();

        let (deserialized, len) = LogRecord::deserialize(&bytes).unwrap();

        assert_eq!(len, bytes.len());
        assert_eq!(deserialized.lsn, 100);
        assert_eq!(deserialized.page_id, 42);
        assert_eq!(deserialized.record_type, LogRecordType::PageWrite);
        assert_eq!(deserialized.payload, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_btree_insert_record() {
        let record = LogRecord::btree_insert(200, 10, b"key", b"value");
        let bytes = record.serialize();

        let (deserialized, _) = LogRecord::deserialize(&bytes).unwrap();
        let (key, value) = deserialized.parse_btree_insert().unwrap();

        assert_eq!(key, b"key");
        assert_eq!(value, b"value");
    }

    #[test]
    fn test_btree_delete_record() {
        let record = LogRecord::btree_delete(300, 10, b"key_to_delete");
        let bytes = record.serialize();

        let (deserialized, _) = LogRecord::deserialize(&bytes).unwrap();
        let key = deserialized.parse_btree_delete().unwrap();

        assert_eq!(key, b"key_to_delete");
    }

    #[test]
    fn test_checkpoint_record() {
        let dirty_pages = vec![(1, 100), (2, 200), (5, 150)];
        let record = LogRecord::checkpoint_end(400, &dirty_pages);
        let bytes = record.serialize();

        let (deserialized, _) = LogRecord::deserialize(&bytes).unwrap();
        assert_eq!(deserialized.record_type, LogRecordType::CheckpointEnd);
    }

    #[test]
    fn test_crc_validation() {
        let record = LogRecord::page_write(100, 42, &[1, 2, 3]);
        let mut bytes = record.serialize();

        // Corrupt one byte
        bytes[20] ^= 0xFF;

        // Deserialization should fail due to CRC mismatch
        assert!(LogRecord::deserialize(&bytes).is_none());
    }
}
