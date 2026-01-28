//! File-based storage manager.
//!
//! This provides a simple synchronous file I/O implementation.
//! For production use, this could be extended with:
//! - io_uring for async I/O on Linux
//! - Direct I/O to bypass OS page cache
//! - Multiple files for parallelism

use crate::error::Result;
use crate::{PageId, PAGE_SIZE};
use parking_lot::Mutex;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Storage manager for page-level disk I/O.
///
/// Pages are stored in a single file with a simple layout:
/// ```text
/// ┌─────────────────────────────────────────────────┐
/// │ Page 1 (16 KB) │ Page 2 (16 KB) │ Page 3 ... │
/// └─────────────────────────────────────────────────┘
/// Offset:  0           16KB            32KB
/// ```
///
/// Page ID directly maps to file offset: `offset = (page_id - 1) * PAGE_SIZE`
/// (Page ID 0 is reserved as invalid)
pub struct StorageManager {
    /// Path to the data file
    path: PathBuf,

    /// The data file (protected by mutex for concurrent access)
    file: Mutex<File>,
}

impl StorageManager {
    /// Create a new storage manager, creating the file if it doesn't exist.
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?;

        Ok(Self {
            path,
            file: Mutex::new(file),
        })
    }

    /// Get the file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read a page from storage into the provided buffer.
    ///
    /// # Arguments
    ///
    /// * `page_id` - The page ID to read (must be > 0)
    /// * `buffer` - Buffer to read into (must be exactly PAGE_SIZE bytes)
    pub fn read_page(&self, page_id: PageId, buffer: &mut [u8]) -> Result<()> {
        debug_assert!(page_id > 0, "page_id 0 is reserved");
        debug_assert_eq!(buffer.len(), PAGE_SIZE, "buffer must be PAGE_SIZE");

        let offset = Self::page_offset(page_id);
        let mut file = self.file.lock();

        // Seek to page location
        let file_len = file.seek(SeekFrom::End(0))?;

        if offset >= file_len {
            // Page doesn't exist yet, return zeros
            buffer.fill(0);
            return Ok(());
        }

        file.seek(SeekFrom::Start(offset))?;

        // Read the page
        let bytes_read = file.read(buffer)?;

        // Zero-fill if we read less than a full page
        if bytes_read < PAGE_SIZE {
            buffer[bytes_read..].fill(0);
        }

        Ok(())
    }

    /// Write a page to storage from the provided buffer.
    ///
    /// # Arguments
    ///
    /// * `page_id` - The page ID to write (must be > 0)
    /// * `buffer` - Buffer to write from (must be exactly PAGE_SIZE bytes)
    pub fn write_page(&self, page_id: PageId, buffer: &[u8]) -> Result<()> {
        debug_assert!(page_id > 0, "page_id 0 is reserved");
        debug_assert_eq!(buffer.len(), PAGE_SIZE, "buffer must be PAGE_SIZE");

        let offset = Self::page_offset(page_id);
        let mut file = self.file.lock();

        // Extend file if necessary
        let file_len = file.seek(SeekFrom::End(0))?;
        if offset > file_len {
            // Fill gap with zeros
            let gap = offset - file_len;
            let zeros = vec![0u8; gap as usize];
            file.write_all(&zeros)?;
        }

        // Seek to page location and write
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(buffer)?;

        Ok(())
    }

    /// Sync all pending writes to disk.
    pub fn sync(&self) -> Result<()> {
        let file = self.file.lock();
        file.sync_all()?;
        Ok(())
    }

    /// Calculate the file offset for a given page ID.
    #[inline]
    fn page_offset(page_id: PageId) -> u64 {
        // Page IDs start at 1, so subtract 1 for offset
        debug_assert!(page_id > 0, "page_id 0 is reserved/invalid");
        page_id.saturating_sub(1).saturating_mul(PAGE_SIZE as u64)
    }

    /// Get the total number of pages in the file.
    pub fn page_count(&self) -> Result<u64> {
        let file = self.file.lock();
        let len = file.metadata()?.len();
        Ok((len + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64)
    }

    /// Truncate the file to the given number of pages.
    pub fn truncate(&self, page_count: u64) -> Result<()> {
        let file = self.file.lock();
        file.set_len(page_count * PAGE_SIZE as u64)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_read_write_page() {
        let dir = tempdir().unwrap();
        let storage = StorageManager::new(dir.path().join("test.db")).unwrap();

        // Write a page
        let mut data = [0u8; PAGE_SIZE];
        data[0] = 0xDE;
        data[1] = 0xAD;
        data[PAGE_SIZE - 1] = 0xBE;

        storage.write_page(1, &data).unwrap();

        // Read it back
        let mut read_data = [0u8; PAGE_SIZE];
        storage.read_page(1, &mut read_data).unwrap();

        assert_eq!(read_data[0], 0xDE);
        assert_eq!(read_data[1], 0xAD);
        assert_eq!(read_data[PAGE_SIZE - 1], 0xBE);
    }

    #[test]
    fn test_read_nonexistent_page() {
        let dir = tempdir().unwrap();
        let storage = StorageManager::new(dir.path().join("test.db")).unwrap();

        // Read a page that doesn't exist
        let mut data = [0xFFu8; PAGE_SIZE];
        storage.read_page(100, &mut data).unwrap();

        // Should be all zeros
        assert!(data.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_write_with_gap() {
        let dir = tempdir().unwrap();
        let storage = StorageManager::new(dir.path().join("test.db")).unwrap();

        // Write page 5 without writing pages 1-4
        let data = [0xABu8; PAGE_SIZE];
        storage.write_page(5, &data).unwrap();

        // Read page 5
        let mut read_data = [0u8; PAGE_SIZE];
        storage.read_page(5, &mut read_data).unwrap();
        assert!(read_data.iter().all(|&b| b == 0xAB));

        // Read page 1 (should be zeros due to gap fill)
        storage.read_page(1, &mut read_data).unwrap();
        assert!(read_data.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_page_count() {
        let dir = tempdir().unwrap();
        let storage = StorageManager::new(dir.path().join("test.db")).unwrap();

        assert_eq!(storage.page_count().unwrap(), 0);

        let data = [0u8; PAGE_SIZE];
        storage.write_page(1, &data).unwrap();
        assert_eq!(storage.page_count().unwrap(), 1);

        storage.write_page(3, &data).unwrap();
        assert_eq!(storage.page_count().unwrap(), 3);
    }
}
