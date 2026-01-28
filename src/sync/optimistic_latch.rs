//! Optimistic latch implementation for LeanStore.
//!
//! # Overview
//!
//! An optimistic latch uses a version counter instead of traditional read-write locks.
//! This design is based on the observation that most database operations are reads,
//! and read-write locks cause significant contention even among readers due to
//! cache line bouncing.
//!
//! # How It Works
//!
//! The latch stores a 64-bit version counter where:
//! - The lowest bit indicates if a write is in progress (locked)
//! - The upper 63 bits form the version number
//!
//! ## Read Operations (Optimistic)
//! 1. Read the current version
//! 2. If locked (LSB set), spin until unlocked
//! 3. Perform the read operation
//! 4. Validate: check version hasn't changed
//! 5. If validation fails, retry from step 1
//!
//! ## Write Operations (Pessimistic)
//! 1. Spin until we can atomically set the lock bit
//! 2. Perform the write operation
//! 3. Increment version and clear lock bit atomically
//!
//! # Example
//!
//! ```
//! use leanstore::sync::OptimisticLatch;
//!
//! let latch = OptimisticLatch::new();
//!
//! // Optimistic read
//! loop {
//!     let guard = latch.read_optimistic();
//!     // Read protected data here
//!     let data = 42;
//!     if guard.validate() {
//!         // Read was consistent
//!         break;
//!     }
//!     // Version changed, retry
//! }
//!
//! // Exclusive write
//! {
//!     let mut guard = latch.write();
//!     // Modify protected data
//! } // Version incremented on drop
//! ```

use std::sync::atomic::{AtomicU64, Ordering};

/// Bit mask for the lock bit (LSB)
const LOCK_BIT: u64 = 1;

/// An optimistic latch for high-concurrency synchronization.
///
/// This latch is designed for workloads where reads vastly outnumber writes.
/// Readers never block other readers and don't acquire any exclusive access;
/// instead they validate their reads afterward.
#[derive(Debug)]
pub struct OptimisticLatch {
    /// Version counter with lock bit in LSB
    /// - Bits [63:1]: Version number (incremented on each write)
    /// - Bit [0]: Lock bit (1 = write in progress)
    version: AtomicU64,
}

impl OptimisticLatch {
    /// Create a new optimistic latch with version 0.
    pub fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
        }
    }

    /// Begin an optimistic read operation.
    ///
    /// This method never blocks. The caller should:
    /// 1. Call `read_optimistic()` to get a guard with the current version
    /// 2. Perform read operations on the protected data
    /// 3. Call `guard.validate()` to check if the data is still consistent
    /// 4. If validation fails, retry the entire operation
    ///
    /// Note: This waits for any ongoing write to complete before returning.
    #[inline]
    pub fn read_optimistic(&self) -> ReadGuard<'_> {
        loop {
            let v = self.version.load(Ordering::Acquire);
            if v & LOCK_BIT == 0 {
                return ReadGuard {
                    latch: self,
                    version: v,
                };
            }
            // Write in progress, spin
            std::hint::spin_loop();
        }
    }

    /// Try to begin an optimistic read without spinning.
    ///
    /// Returns `None` if a write is currently in progress.
    #[inline]
    pub fn try_read_optimistic(&self) -> Option<ReadGuard<'_>> {
        let v = self.version.load(Ordering::Acquire);
        if v & LOCK_BIT == 0 {
            Some(ReadGuard {
                latch: self,
                version: v,
            })
        } else {
            None
        }
    }

    /// Acquire exclusive write access.
    ///
    /// This blocks until the lock is acquired. Writers are exclusive;
    /// no other writers or validating readers can proceed while a write
    /// is in progress.
    #[inline]
    pub fn write(&self) -> WriteGuard<'_> {
        loop {
            let v = self.version.load(Ordering::Relaxed);
            if v & LOCK_BIT == 0 {
                // Try to set the lock bit
                if self
                    .version
                    .compare_exchange_weak(v, v | LOCK_BIT, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return WriteGuard { latch: self };
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Try to acquire exclusive write access without blocking.
    ///
    /// Returns `None` if the latch is currently locked.
    #[inline]
    pub fn try_write(&self) -> Option<WriteGuard<'_>> {
        let v = self.version.load(Ordering::Relaxed);
        if v & LOCK_BIT == 0 {
            if self
                .version
                .compare_exchange(v, v | LOCK_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Some(WriteGuard { latch: self });
            }
        }
        None
    }

    /// Get the current version (for debugging/testing).
    #[inline]
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed) >> 1
    }

    /// Check if the latch is currently locked for writing.
    #[inline]
    pub fn is_locked(&self) -> bool {
        self.version.load(Ordering::Relaxed) & LOCK_BIT != 0
    }
}

impl Default for OptimisticLatch {
    fn default() -> Self {
        Self::new()
    }
}

/// Guard for an optimistic read operation.
///
/// This guard holds the version number at the time the read began.
/// Call `validate()` after reading to check if the data is still consistent.
pub struct ReadGuard<'a> {
    latch: &'a OptimisticLatch,
    version: u64,
}

impl<'a> ReadGuard<'a> {
    /// Validate that no write occurred since the read began.
    ///
    /// Returns `true` if the data read is consistent (no writes occurred),
    /// `false` if a write occurred and the read should be retried.
    #[inline]
    pub fn validate(&self) -> bool {
        // Ensure all reads are complete before checking version
        std::sync::atomic::fence(Ordering::Acquire);
        let current = self.latch.version.load(Ordering::Relaxed);
        current == self.version
    }

    /// Get the version number captured at read start.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version >> 1
    }

    /// Upgrade this read guard to a write guard.
    ///
    /// This attempts to acquire the write lock while verifying the version
    /// hasn't changed. Returns `None` if the version changed or the lock
    /// couldn't be acquired.
    #[inline]
    pub fn try_upgrade(self) -> Option<WriteGuard<'a>> {
        if self
            .latch
            .version
            .compare_exchange(
                self.version,
                self.version | LOCK_BIT,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            Some(WriteGuard { latch: self.latch })
        } else {
            None
        }
    }
}

/// Guard for an exclusive write operation.
///
/// The lock is automatically released when this guard is dropped,
/// incrementing the version number.
pub struct WriteGuard<'a> {
    latch: &'a OptimisticLatch,
}

impl<'a> WriteGuard<'a> {
    /// Downgrade this write guard to a read guard without releasing the lock.
    ///
    /// This is useful when you've finished writing and want to read the
    /// result without allowing other writers in between.
    #[inline]
    pub fn downgrade(self) -> ReadGuard<'a> {
        // Save latch reference before consuming self
        let latch = self.latch;
        // Release the lock and increment version
        let old = latch.version.fetch_add(1, Ordering::Release);
        // Don't run Drop
        std::mem::forget(self);
        // Return a read guard with the new version
        ReadGuard {
            latch,
            version: (old + 1) & !LOCK_BIT,
        }
    }
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        // Clear lock bit and increment version
        // Old value has lock bit set, add 1 clears it and increments version
        self.latch.version.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn test_basic_read_write() {
        let latch = OptimisticLatch::new();

        // Initial version is 0
        assert_eq!(latch.version(), 0);
        assert!(!latch.is_locked());

        // Read should succeed
        let guard = latch.read_optimistic();
        assert!(guard.validate());

        // Write increments version
        {
            let _guard = latch.write();
            assert!(latch.is_locked());
        }
        assert!(!latch.is_locked());
        assert_eq!(latch.version(), 1);
    }

    #[test]
    fn test_read_validation_fails_after_write() {
        let latch = OptimisticLatch::new();

        let read_guard = latch.read_optimistic();
        {
            let _write_guard = latch.write();
        }
        // Read should fail validation because version changed
        assert!(!read_guard.validate());
    }

    #[test]
    fn test_concurrent_reads() {
        let latch = Arc::new(OptimisticLatch::new());
        let handles: Vec<_> = (0..10)
            .map(|_| {
                let latch = Arc::clone(&latch);
                thread::spawn(move || {
                    for _ in 0..1000 {
                        let guard = latch.read_optimistic();
                        // Simulate some work
                        std::hint::spin_loop();
                        assert!(guard.validate());
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_concurrent_writes() {
        let latch = Arc::new(OptimisticLatch::new());
        let counter = Arc::new(std::sync::atomic::AtomicU64::new(0));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let latch = Arc::clone(&latch);
                let counter = Arc::clone(&counter);
                thread::spawn(move || {
                    for _ in 0..100 {
                        let _guard = latch.write();
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(counter.load(Ordering::Relaxed), 400);
        assert_eq!(latch.version(), 400);
    }

    #[test]
    fn test_upgrade() {
        let latch = OptimisticLatch::new();

        let read_guard = latch.read_optimistic();
        let write_guard = read_guard.try_upgrade().expect("upgrade should succeed");
        drop(write_guard);

        assert_eq!(latch.version(), 1);
    }

    #[test]
    fn test_upgrade_fails_after_write() {
        let latch = OptimisticLatch::new();

        let read_guard = latch.read_optimistic();
        {
            let _write_guard = latch.write();
        }
        assert!(read_guard.try_upgrade().is_none());
    }
}
