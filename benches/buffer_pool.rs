//! Benchmarks for buffer pool operations.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use leanstore::buffer::{BufferManager, BufferManagerConfig};
use leanstore::storage::StorageManager;
use leanstore::sync::OptimisticLatch;
use std::sync::Arc;
use tempfile::tempdir;

fn bench_optimistic_latch(c: &mut Criterion) {
    let latch = OptimisticLatch::new();

    c.bench_function("optimistic_read", |b| {
        b.iter(|| {
            let guard = latch.read_optimistic();
            black_box(guard.validate())
        })
    });

    c.bench_function("optimistic_write", |b| {
        b.iter(|| {
            let _guard = latch.write();
        })
    });
}

fn bench_buffer_manager(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let storage = Arc::new(StorageManager::new(dir.path().join("bench.db")).unwrap());
    let bm = BufferManager::new(
        BufferManagerConfig {
            pool_size: 1000,
            free_list_target: 100,
            cooling_stage_size: 200,
        },
        storage,
    );

    // Allocate some pages first
    let page_ids: Vec<_> = (0..100).map(|_| bm.allocate_page().unwrap()).collect();

    c.bench_function("fix_page_hit", |b| {
        let mut i = 0;
        b.iter(|| {
            let page_id = page_ids[i % page_ids.len()];
            let frame = bm.fix_page(black_box(page_id)).unwrap();
            bm.unfix_page(frame);
            i += 1;
        })
    });

    c.bench_function("allocate_page", |b| {
        b.iter(|| {
            black_box(bm.allocate_page().unwrap())
        })
    });
}

criterion_group!(benches, bench_optimistic_latch, bench_buffer_manager);
criterion_main!(benches);
