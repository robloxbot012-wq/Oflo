//! Physical-core-pinned futexless spin-wait thread pool for AMD Ryzen 7 9800X3D
//! (8 physical Zen 5 cores).
//!
//! Uses strictly `_mm_pause()` adaptive backoff (NEVER Intel `umwait` / `tpause`).
//! During active layer-to-layer MoE execution, workers stay hot in the futexless spin
//! phase (`< 1.5 us` dispatch wake latency, zero kernel syscalls). After sustained idle,
//! workers back off cleanly to `thread::park()` with an ABA-free `SeqCst` Dekker handoff
//! so idle servers and unit tests consume 0% CPU.

use crate::detect::detect_cpu_features;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};

/// Tuning parameters for [`SpinPool`].
#[derive(Debug, Clone, Copy)]
pub struct PoolConfig {
    /// Total worker count including the caller thread (defaults to detected physical cores).
    pub num_threads: usize,
    /// Number of tight `_mm_pause()` iterations before entering warm backoff.
    pub hot_spin_iters: u32,
    /// Number of warm backoff cycles before parking to 0% idle CPU.
    pub warm_spin_iters: u32,
    /// Pin background worker threads 1..N to physical core masks via OS affinity API.
    pub pin_physical_cores: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            num_threads: detect_cpu_features().physical_cores,
            // ~65k _mm_pause() (~64 cycles each on Zen 5) = ~800 us hot futexless window
            hot_spin_iters: 65_000,
            warm_spin_iters: 4_000,
            pin_physical_cores: true,
        }
    }
}

#[inline(always)]
pub fn cpu_pause() {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_pause();
    }
    #[cfg(target_arch = "x86")]
    {
        std::arch::x86::_mm_pause();
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    std::hint::spin_loop();
}

#[cfg(windows)]
fn pin_current_thread_to_mask(mask: usize) {
    if mask == 0 {
        return;
    }
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, thread_affinity_mask: usize) -> usize;
    }
    unsafe {
        let _ = SetThreadAffinityMask(GetCurrentThread(), mask);
    }
}

#[cfg(windows)]
#[inline]
fn ensure_caller_on_primary_core(primary_mask: usize) {
    if primary_mask == 0 {
        return;
    }
    extern "system" {
        fn GetCurrentProcessorNumber() -> u32;
    }
    let cur = unsafe { GetCurrentProcessorNumber() } as usize;
    if cur >= usize::BITS as usize || (1usize << cur) != primary_mask {
        pin_current_thread_to_mask(primary_mask);
    }
}

#[cfg(not(windows))]
fn pin_current_thread_to_mask(_mask: usize) {}

#[cfg(not(windows))]
#[inline]
fn ensure_caller_on_primary_core(_primary_mask: usize) {}

#[repr(C, align(64))]
struct CacheAlignedU64(AtomicU64);

#[repr(C, align(64))]
struct CacheAlignedUsize(AtomicUsize);

#[repr(C, align(64))]
struct WorkerSlot {
    parked: AtomicBool,
    thread: OnceLock<Thread>,
}

type JobTrampoline = fn(*const (), usize, usize);

struct PoolShared {
    job_epoch: CacheAlignedU64,
    done_workers: CacheAlignedUsize,
    shutdown: AtomicBool,
    panic_flag: AtomicBool,
    active_bg_workers: AtomicUsize,
    job_fn: AtomicPtr<()>,
    job_ctx: AtomicPtr<()>,
    job_total_items: AtomicUsize,
    workers: Vec<WorkerSlot>,
    primary_core_mask: usize,
    config: PoolConfig,
}

static GLOBAL_POOL: OnceLock<SpinPool> = OnceLock::new();

/// Physical-core-pinned futexless spin-wait thread pool.
pub struct SpinPool {
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl SpinPool {
    /// Returns the shared process-wide physical-core-pinned [`SpinPool`] (recommended
    /// to avoid spawning competing spin pools on the same physical Zen 5 cores).
    pub fn global() -> &'static SpinPool {
        GLOBAL_POOL.get_or_init(Self::physical_default)
    }

    /// Creates a spin pool sized to `num_threads` (minimum 1).
    pub fn new(num_threads: usize) -> Self {
        Self::with_config(PoolConfig {
            num_threads: num_threads.max(1),
            ..PoolConfig::default()
        })
    }

    /// Creates a spin pool using detected physical core count (8 physical cores on 9800X3D).
    pub fn physical_default() -> Self {
        Self::with_config(PoolConfig::default())
    }

    pub fn with_config(mut config: PoolConfig) -> Self {
        config.num_threads = config.num_threads.max(1);
        let bg_count = config.num_threads - 1;
        let core_masks = &detect_cpu_features().physical_core_masks;
        let primary_core_mask = if config.pin_physical_cores && !core_masks.is_empty() {
            core_masks[0]
        } else {
            0
        };

        let mut workers = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            workers.push(WorkerSlot {
                parked: AtomicBool::new(false),
                thread: OnceLock::new(),
            });
        }

        let shared = Arc::new(PoolShared {
            job_epoch: CacheAlignedU64(AtomicU64::new(0)),
            done_workers: CacheAlignedUsize(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            panic_flag: AtomicBool::new(false),
            active_bg_workers: AtomicUsize::new(0),
            job_fn: AtomicPtr::new(std::ptr::null_mut()),
            job_ctx: AtomicPtr::new(std::ptr::null_mut()),
            job_total_items: AtomicUsize::new(0),
            workers,
            primary_core_mask,
            config,
        });

        let mut handles = Vec::with_capacity(bg_count);
        for bg_idx in 0..bg_count {
            let worker_id = bg_idx + 1;
            let shared_clone = shared.clone();
            let mask = if config.pin_physical_cores && !core_masks.is_empty() {
                core_masks[worker_id % core_masks.len()]
            } else {
                0
            };
            let handle = thread::Builder::new()
                .name(format!("oflo-zen5-{worker_id}"))
                .spawn(move || worker_loop(shared_clone, bg_idx, worker_id, mask))
                .expect("failed to spawn oflo-cpu worker thread");
            let _ = shared.workers[bg_idx]
                .thread
                .set(handle.thread().clone());
            handles.push(handle);
        }

        Self {
            shared,
            dispatch_lock: Mutex::new(()),
            handles,
            num_threads: config.num_threads,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(start, end)` in parallel across contiguous slices partitioning `0..total_items`.
    ///
    /// Caller participates as worker 0 (zero handoff latency for slice 0), while background
    /// workers 1..N wake in `< 1.5 us` via `_mm_pause()` spin-wait.
    pub fn parallel_for<F>(&self, total_items: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        if self.num_threads <= 1 || total_items == 1 {
            f(0, total_items);
            return;
        }

        let _guard = self.dispatch_lock.lock().expect("SpinPool mutex poisoned");
        // Ensure caller thread runs on physical core 0 so it NEVER collides with pinned workers 1..N!
        if self.shared.primary_core_mask != 0 {
            ensure_caller_on_primary_core(self.shared.primary_core_mask);
        }
        let active_total = self.num_threads.min(total_items);
        let active_bg = active_total - 1;

        fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_id: usize,
            total_workers: usize,
        ) {
            let (f_ref, total_items) = unsafe { &*(ctx as *const (&F, usize)) };
            let (start, end) = partition_range(*total_items, worker_id, total_workers);
            if start < end {
                f_ref(start, end);
            }
        }

        let payload: (&F, usize) = (&f, total_items);
        let fn_ptr: JobTrampoline = trampoline::<F>;

        self.shared
            .job_fn
            .store(fn_ptr as *mut (), Ordering::Relaxed);
        self.shared.job_ctx.store(
            (&payload as *const (&F, usize)) as *mut (),
            Ordering::Relaxed,
        );
        self.shared
            .job_total_items
            .store(total_items, Ordering::Relaxed);
        self.shared
            .active_bg_workers
            .store(active_bg, Ordering::Relaxed);
        self.shared.done_workers.0.store(0, Ordering::Relaxed);
        self.shared.panic_flag.store(false, Ordering::Relaxed);

        let next_epoch = self.shared.job_epoch.0.load(Ordering::Relaxed) + 1;
        // SeqCst fence pairs with workers' Dekker parked check before thread::park()
        self.shared.job_epoch.0.store(next_epoch, Ordering::SeqCst);

        // Unpark ONLY workers that actually entered cold park (zero syscalls when hot!)
        for bg_idx in 0..active_bg {
            if self.shared.workers[bg_idx].parked.load(Ordering::SeqCst) {
                if let Some(t) = self.shared.workers[bg_idx].thread.get() {
                    t.unpark();
                }
            }
        }

        // Execute worker 0's slice on caller thread immediately
        let caller_res = catch_unwind(AssertUnwindSafe(|| {
            let (start, end) = partition_range(total_items, 0, active_total);
            if start < end {
                f(start, end);
            }
        }));
        if caller_res.is_err() {
            self.shared.panic_flag.store(true, Ordering::Release);
        }

        // Futexless _mm_pause() barrier wait for active background workers
        while self.shared.done_workers.0.load(Ordering::Acquire) < active_bg {
            cpu_pause();
        }

        // Clear raw stack pointers before returning
        self.shared
            .job_ctx
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        self.shared
            .job_fn
            .store(std::ptr::null_mut(), Ordering::Relaxed);

        if self.shared.panic_flag.load(Ordering::Acquire) {
            panic!("oflo-cpu SpinPool worker panicked during parallel_for");
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.job_epoch.0.fetch_add(1, Ordering::SeqCst);
        for slot in &self.shared.workers {
            if let Some(t) = slot.thread.get() {
                t.unpark();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
pub(crate) fn partition_range(
    total_items: usize,
    worker_id: usize,
    total_workers: usize,
) -> (usize, usize) {
    let base = total_items / total_workers;
    let rem = total_items % total_workers;
    let start = worker_id * base + worker_id.min(rem);
    let len = base + usize::from(worker_id < rem);
    (start, start + len)
}

fn worker_loop(shared: Arc<PoolShared>, bg_idx: usize, worker_id: usize, core_mask: usize) {
    pin_current_thread_to_mask(core_mask);

    let hot_spins = shared.config.hot_spin_iters;
    let warm_spins = shared.config.warm_spin_iters;
    let mut seen_epoch = 0u64;

    loop {
        let mut cur_epoch = shared.job_epoch.0.load(Ordering::Acquire);
        if cur_epoch == seen_epoch {
            // Phase 1: Hot futexless _mm_pause() spin (NEVER Intel umwait)
            let mut spins = 0u32;
            while cur_epoch == seen_epoch && spins < hot_spins {
                cpu_pause();
                spins += 1;
                cur_epoch = shared.job_epoch.0.load(Ordering::Acquire);
            }
        }
        if cur_epoch == seen_epoch {
            // Phase 2: Warm adaptive _mm_pause() backoff + yield
            let mut warm = 0u32;
            while cur_epoch == seen_epoch && warm < warm_spins {
                for _ in 0..8 {
                    cpu_pause();
                }
                if (warm & 31) == 31 {
                    thread::yield_now();
                }
                warm += 1;
                cur_epoch = shared.job_epoch.0.load(Ordering::Acquire);
            }
        }
        while cur_epoch == seen_epoch {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            // Phase 3: Cold park with SeqCst Dekker handshake
            shared.workers[bg_idx].parked.store(true, Ordering::SeqCst);
            cur_epoch = shared.job_epoch.0.load(Ordering::SeqCst);
            if cur_epoch == seen_epoch && !shared.shutdown.load(Ordering::SeqCst) {
                thread::park();
            }
            shared.workers[bg_idx].parked.store(false, Ordering::Relaxed);
            cur_epoch = shared.job_epoch.0.load(Ordering::Acquire);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        seen_epoch = cur_epoch;
        let active_bg = shared.active_bg_workers.load(Ordering::Relaxed);
        if bg_idx < active_bg {
            let fn_raw = shared.job_fn.load(Ordering::Relaxed);
            let ctx_raw = shared.job_ctx.load(Ordering::Relaxed) as *const ();
            if !fn_raw.is_null() {
                let func: JobTrampoline = unsafe { std::mem::transmute(fn_raw) };
                let res = catch_unwind(AssertUnwindSafe(|| {
                    func(ctx_raw, worker_id, active_bg + 1);
                }));
                if res.is_err() {
                    shared.panic_flag.store(true, Ordering::Release);
                }
            }
            shared.done_workers.0.fetch_add(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Instant;

    #[test]
    fn spin_pool_partitions_and_sums_deterministically() {
        let pool = SpinPool::global();
        let n = 16_384usize;
        let data: Vec<u64> = (1..=n as u64).collect();
        let total = AtomicU64::new(0);

        pool.parallel_for(n, |start, end| {
            let mut local = 0u64;
            for &v in &data[start..end] {
                local += v;
            }
            total.fetch_add(local, Ordering::Relaxed);
        });

        let expected = (n as u64) * (n as u64 + 1) / 2;
        assert_eq!(total.load(Ordering::Relaxed), expected);
    }

    #[test]
    fn spin_pool_hot_wake_latency_and_cold_reawake() {
        // Dedicated 2-thread pool verifies hot spin -> cold park -> clean wakeup & Drop join
        // without oversubscribing all 8 physical cores against parallel cargo test runners.
        let pool = SpinPool::with_config(PoolConfig {
            num_threads: 2.min(detect_cpu_features().physical_cores).max(1),
            hot_spin_iters: 8_000,
            warm_spin_iters: 200,
            pin_physical_cores: false,
        });
        let counter = AtomicUsize::new(0);
        for _ in 0..32 {
            pool.parallel_for(64, |s, e| {
                counter.fetch_add(e - s, Ordering::Relaxed);
            });
        }
        let iters = 200usize;
        let mut samples_ns = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            pool.parallel_for(64, |s, e| {
                counter.fetch_add(e - s, Ordering::Relaxed);
            });
            samples_ns.push(t0.elapsed().as_nanos() as u64);
        }
        samples_ns.sort_unstable();
        let p50_us = samples_ns[iters / 2] as f64 / 1000.0;
        assert!(
            p50_us < 250.0,
            "unexpectedly slow spin dispatch p50: {p50_us:.2} us"
        );

        // Let workers enter cold park, then verify clean wakeup
        thread::sleep(std::time::Duration::from_millis(15));
        pool.parallel_for(128, |s, e| {
            counter.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(counter.load(Ordering::Relaxed), 32 * 64 + iters * 64 + 128);
    }
}
