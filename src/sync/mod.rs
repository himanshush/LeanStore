//! Synchronization primitives for LeanStore.
//!
//! This module provides optimistic latches, a key innovation from the LeanStore paper.
//! Unlike traditional locks, optimistic latches allow readers to proceed without
//! blocking, validating their reads afterward.

mod optimistic_latch;

pub use optimistic_latch::{OptimisticLatch, ReadGuard, WriteGuard};
