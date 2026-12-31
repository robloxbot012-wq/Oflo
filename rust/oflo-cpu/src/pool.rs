//! Physical-core-pinned futexless spin-wait thread pool for AMD Ryzen 7 9800X3D
//! (8 physical Zen 5 cores) and heterogeneous x86_64/ARM LAN peers.
//!
//! # Wave 2 (`W2-S07`) Architecture
//! - **Exact Physical Core Pinning (Zero SMT Contention):** On Windows, queries
//!   `GetLogicalProcessorInformationEx(RelationProcessorCore)` to discover every
//!   physical core's exact `GROUP_AFFINITY` and `EfficiencyClass`, selecting strictly
//!   the primary logical thread (lowest set bit) of each physical core and pinning each
//!   worker via `SetThreadAffinityMask` (Group 0) / `SetThreadGroupAffinity` (Group > 0).
//! - **Sub-0.4 us Lock-Free Generation-Counter Dispatch:**
//!   - Packs `job_epoch`, `job_fn`, `job_ctx`, and `active_bg_workers` into a single
//!     64-byte `DispatchLine` so all workers fetch the entire dispatch descriptor in ONE
//!     L3 cacheline transfer.
//!   - Eliminates contended `done_workers.fetch_add(1)` `LOCK XADD` bouncing: each worker
//!     publishes completion with a plain `Release` store to its own cacheline-isolated
//!     `WorkerSlot::done_epoch`.
//!   - Uses a single 64-bit `parked_mask` Dekker handshake (zero per-worker cacheline
//!     scans and zero OS syscalls when workers are hot!) and a lock-free `AtomicBool`
//!     dispatch guard with thread-local re-entrancy fallback.
//!   - Uses strictly `_mm_pause()` adaptive backoff (NEVER Intel `umwait` / `tpause`).

use crate::detect::detect_cpu_features;
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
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
    /// Pin worker threads 0..N to distinct physical cores skipping SMT siblings.
    pub pin_physical_cores: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        let topo = query_physical_core_topology();
        let phys = if !topo.is_empty() {
            topo.len()
        } else {
            detect_cpu_features().physical_cores
        };
        Self {
            num_threads: phys.max(1),
            // ~80k _mm_pause() (~64 cycles each on Zen 5) = ~1.0 ms hot futexless window
            // bridging GPU layer-to-layer work without ever triggering OS thread::park().
            hot_spin_iters: 80_000,
            warm_spin_iters: 4_000,
            pin_physical_cores: true,
        }
    }
}

/// Physical CPU core affinity descriptor discovered via Windows
/// `GetLogicalProcessorInformationEx(RelationProcessorCore)` (or platform fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalCoreAffinity {
    /// Windows processor group index (0 on <= 64 logical-thread hosts like 9800X3D).
    pub group: u16,
    /// Single-bit affinity mask targeting strictly the primary logical thread of this
    /// physical core (SMT sibling bits stripped).
    pub mask: usize,
    /// Core efficiency class (higher = faster P-core on hybrid CPUs; uniform on Zen 5).
    pub efficiency_class: u8,
    /// Number of logical SMT threads sharing this physical core (2 on SMT-enabled Zen 5).
    pub smt_siblings: u32,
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
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinGroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

#[cfg(windows)]
extern "system" {
    fn GetLogicalProcessorInformationEx(
        relationship_type: u32,
        buffer: *mut u8,
        returned_length: *mut u32,
    ) -> i32;
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread: isize, thread_affinity_mask: usize) -> usize;
    fn SetThreadGroupAffinity(
        thread: isize,
        group_affinity: *const WinGroupAffinity,
        previous_group_affinity: *mut WinGroupAffinity,
    ) -> i32;
    fn GetCurrentProcessorNumberEx(proc_number: *mut WinProcessorNumber);
}

static PHYSICAL_CORE_TOPOLOGY: OnceLock<Vec<PhysicalCoreAffinity>> = OnceLock::new();

/// Discovers every distinct physical CPU core via Windows
/// `GetLogicalProcessorInformationEx(RelationProcessorCore)`, picking strictly the lowest
/// logical processor bit per physical core to eliminate SMT execution-port contention.
pub fn query_physical_core_topology() -> &'static [PhysicalCoreAffinity] {
    PHYSICAL_CORE_TOPOLOGY.get_or_init(probe_physical_core_topology)
}

#[cfg(windows)]
fn probe_physical_core_topology() -> Vec<PhysicalCoreAffinity> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    // Offset of GroupMask[0] inside SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX:
    //   0..4:  Relationship (u32)
    //   4..8:  Size (u32)
    //   8:     Processor.Flags (u8)
    //   9:     Processor.EfficiencyClass (u8)
    //   10..30: Processor.Reserved ([u8; 20])
    //   30..32: Processor.GroupCount (u16)
    //   32..:   Processor.GroupMask[GroupCount] (WinGroupAffinity)
    const GROUP_MASK_OFFSET: usize = 32;
    let ga_size = std::mem::size_of::<WinGroupAffinity>();

    let mut needed: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            std::ptr::null_mut(),
            &mut needed,
        );
    }

    if needed as usize >= GROUP_MASK_OFFSET + ga_size {
        // 8-byte aligned backing storage for safe GROUP_AFFINITY reads
        let words = (needed as usize).div_ceil(std::mem::size_of::<u64>());
        let mut aligned_buf = vec![0u64; words];
        let mut actual_bytes = (words * std::mem::size_of::<u64>()) as u32;
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                aligned_buf.as_mut_ptr() as *mut u8,
                &mut actual_bytes,
            )
        };
        if ok != 0 {
            let valid_bytes = (actual_bytes as usize).min(words * std::mem::size_of::<u64>());
            let bytes = unsafe {
                std::slice::from_raw_parts(aligned_buf.as_ptr() as *const u8, valid_bytes)
            };
            let mut cores = Vec::new();
            let mut offset = 0usize;
            while offset + 8 <= valid_bytes {
                let relationship = u32::from_ne_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ]);
                let rec_size = u32::from_ne_bytes([
                    bytes[offset + 4],
                    bytes[offset + 5],
                    bytes[offset + 6],
                    bytes[offset + 7],
                ]) as usize;
                if rec_size < 8 || offset + rec_size > valid_bytes {
                    break;
                }
                if relationship == RELATION_PROCESSOR_CORE
                    && rec_size >= GROUP_MASK_OFFSET + ga_size
                {
                    let efficiency_class = bytes[offset + 9];
                    let group_count =
                        u16::from_ne_bytes([bytes[offset + 30], bytes[offset + 31]]) as usize;
                    if group_count >= 1 {
                        let ga = unsafe {
                            std::ptr::read_unaligned(
                                bytes.as_ptr().add(offset + GROUP_MASK_OFFSET)
                                    as *const WinGroupAffinity,
                            )
                        };
                        if ga.mask != 0 {
                            // Strictly lowest logical bit -> skips SMT sibling(s)
                            let primary_bit = ga.mask & ga.mask.wrapping_neg();
                            cores.push(PhysicalCoreAffinity {
                                group: ga.group,
                                mask: primary_bit,
                                efficiency_class,
                                smt_siblings: ga.mask.count_ones().max(1),
                            });
                        }
                    }
                }
                offset += rec_size;
            }
            if !cores.is_empty() {
                // Prioritize highest EfficiencyClass (P-cores first on hybrid CPUs),
                // then ascending (group, mask) -> deterministic 0, 2, 4, ... on Zen 5!
                cores.sort_unstable_by(|a, b| {
                    b.efficiency_class
                        .cmp(&a.efficiency_class)
                        .then_with(|| a.group.cmp(&b.group))
                        .then_with(|| a.mask.cmp(&b.mask))
                });
                return cores;
            }
        }
    }

    fallback_physical_topology()
}

#[cfg(not(windows))]
fn probe_physical_core_topology() -> Vec<PhysicalCoreAffinity> {
    fallback_physical_topology()
}

fn fallback_physical_topology() -> Vec<PhysicalCoreAffinity> {
    let f = detect_cpu_features();
    if !f.physical_core_masks.is_empty() {
        f.physical_core_masks
            .iter()
            .copied()
            .map(|mask| PhysicalCoreAffinity {
                group: 0,
                mask,
                efficiency_class: 0,
                smt_siblings: 1,
            })
            .collect()
    } else {
        vec![PhysicalCoreAffinity {
            group: 0,
            mask: 1,
            efficiency_class: 0,
            smt_siblings: 1,
        }]
    }
}

/// Returns `(processor_group, logical_processor_number)` for the calling OS thread.
#[inline]
pub fn current_processor_id() -> (u16, u8) {
    #[cfg(windows)]
    {
        let mut pn = WinProcessorNumber::default();
        unsafe {
            GetCurrentProcessorNumberEx(&mut pn);
        }
        (pn.group, pn.number)
    }
    #[cfg(not(windows))]
    {
        (0, 0)
    }
}

/// Pins the calling thread strictly to the specified physical core (skipping SMT siblings).
#[cfg(windows)]
fn pin_current_thread_to_core(core: PhysicalCoreAffinity) -> bool {
    if core.mask == 0 {
        return false;
    }
    unsafe {
        let th = GetCurrentThread();
        if core.group == 0 {
            SetThreadAffinityMask(th, core.mask) != 0
        } else {
            let ga = WinGroupAffinity {
                mask: core.mask,
                group: core.group,
                reserved: [0; 3],
            };
            SetThreadGroupAffinity(th, &ga, std::ptr::null_mut()) != 0
        }
    }
}

#[cfg(not(windows))]
fn pin_current_thread_to_core(_core: PhysicalCoreAffinity) -> bool {
    false
}

thread_local! {
    static CALLER_PINNED_CORE: Cell<(u16, usize)> = const { Cell::new((u16::MAX, 0)) };
    static ACTIVE_POOL_ID: Cell<usize> = const { Cell::new(0) };
}

#[inline(always)]
fn ensure_caller_on_primary_core(core: PhysicalCoreAffinity) {
    if core.mask == 0 {
        return;
    }
    CALLER_PINNED_CORE.with(|cell| {
        let target = (core.group, core.mask);
        if cell.get() != target && pin_current_thread_to_core(core) {
            cell.set(target);
        }
    });
}

/// Single 64-byte cacheline broadcast to all workers on dispatch.
/// Keeping `job_epoch` alongside `job_fn`/`job_ctx`/`active_bg_workers` ensures each
/// worker pulls the entire dispatch descriptor in ONE L3 cacheline transfer.
#[repr(C, align(64))]
struct DispatchLine {
    job_epoch: AtomicU64,
    job_fn: AtomicPtr<()>,
    job_ctx: AtomicPtr<()>,
    active_bg_workers: AtomicUsize,
}

/// Separate 64-byte cacheline for dispatcher lock, cold-park bitmask, and lifecycle flags.
/// While workers stay hot, no worker writes this line, keeping it exclusive M-state in
/// the dispatcher's L1D cache.
#[repr(C, align(64))]
struct ControlLine {
    dispatch_lock: AtomicBool,
    parked_mask: AtomicU64,
    overflow_parked: AtomicUsize,
    shutdown: AtomicBool,
    panic_flag: AtomicBool,
}

/// Per-worker cacheline-isolated completion & cold-park slot.
/// Eliminates contended `LOCK XADD` cacheline bouncing across Zen 5 cores on barrier exit.
#[repr(C, align(64))]
struct WorkerSlot {
    done_epoch: AtomicU64,
    parked_overflow: AtomicBool,
    thread: OnceLock<Thread>,
}

type WorkerTrampoline = fn(*const (), usize, usize);

struct PoolShared {
    dispatch: DispatchLine,
    control: ControlLine,
    workers: Vec<WorkerSlot>,
    primary_core: PhysicalCoreAffinity,
    pinned_affinities: Vec<PhysicalCoreAffinity>,
    config: PoolConfig,
}

struct SpinLockGuard<'a>(&'a AtomicBool);

impl Drop for SpinLockGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct ActivePoolGuard {
    prev: usize,
}

impl Drop for ActivePoolGuard {
    #[inline(always)]
    fn drop(&mut self) {
        ACTIVE_POOL_ID.with(|c| c.set(self.prev));
    }
}

static GLOBAL_POOL: OnceLock<SpinPool> = OnceLock::new();

/// Physical-core-pinned futexless spin-wait thread pool.
pub struct SpinPool {
    shared: Arc<PoolShared>,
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
        let topo = query_physical_core_topology();

        let unpinned = PhysicalCoreAffinity {
            group: 0,
            mask: 0,
            efficiency_class: 0,
            smt_siblings: 1,
        };

        let mut pinned_affinities = Vec::with_capacity(config.num_threads);
        for worker_id in 0..config.num_threads {
            let aff = if config.pin_physical_cores && !topo.is_empty() {
                topo[worker_id % topo.len()]
            } else {
                unpinned
            };
            pinned_affinities.push(aff);
        }
        let primary_core = pinned_affinities[0];

        let mut workers = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            workers.push(WorkerSlot {
                done_epoch: AtomicU64::new(0),
                parked_overflow: AtomicBool::new(false),
                thread: OnceLock::new(),
            });
        }

        let shared = Arc::new(PoolShared {
            dispatch: DispatchLine {
                job_epoch: AtomicU64::new(0),
                job_fn: AtomicPtr::new(std::ptr::null_mut()),
                job_ctx: AtomicPtr::new(std::ptr::null_mut()),
                active_bg_workers: AtomicUsize::new(0),
            },
            control: ControlLine {
                dispatch_lock: AtomicBool::new(false),
                parked_mask: AtomicU64::new(0),
                overflow_parked: AtomicUsize::new(0),
                shutdown: AtomicBool::new(false),
                panic_flag: AtomicBool::new(false),
            },
            workers,
            primary_core,
            pinned_affinities,
            config,
        });

        let mut handles = Vec::with_capacity(bg_count);
        for bg_idx in 0..bg_count {
            let worker_id = bg_idx + 1;
            let shared_clone = shared.clone();
            let core_aff = shared.pinned_affinities[worker_id];
            match thread::Builder::new()
                .name(format!("oflo-zen5-{worker_id}"))
                .spawn(move || worker_loop(shared_clone, bg_idx, worker_id, core_aff))
            {
                Ok(handle) => {
                    let _ = shared.workers[bg_idx]
                        .thread
                        .set(handle.thread().clone());
                    handles.push(handle);
                }
                Err(_) => {
                    // Gracefully degrade to the workers already spawned rather than panicking.
                    break;
                }
            }
        }

        let actual_threads = handles.len() + 1;
        Self {
            shared,
            handles,
            num_threads: actual_threads,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Physical core affinities assigned to workers `0..num_threads` (mask == 0 when unpinned).
    #[inline]
    pub fn pinned_core_affinities(&self) -> &[PhysicalCoreAffinity] {
        &self.shared.pinned_affinities
    }

    /// Invokes `f(worker_id, active_workers)` simultaneously across `1..=max_workers.min(num_threads)`
    /// physical cores with lock-free generation-counter dispatch and zero `LOCK XADD` barrier contention.
    ///
    /// Caller executes `worker_id == 0` inline on physical core 0; workers `1..active_workers`
    /// wake via `_mm_pause()` spin-wait in `<= 0.4 us` when hot.
    pub fn parallel_workers<F>(&self, max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if max_workers == 0 {
            return;
        }
        let active_total = self.num_threads.min(max_workers);
        if active_total <= 1 {
            f(0, 1);
            return;
        }

        // Prevent re-entrant deadlock if a nested call hits the same SpinPool from a worker.
        let pool_id = Arc::as_ptr(&self.shared) as usize;
        if ACTIVE_POOL_ID.with(|c| c.get()) == pool_id {
            f(0, 1);
            return;
        }

        // Lock-free spin-acquire of single-dispatcher guard (L1-hot uncontended path).
        while self
            .shared
            .control
            .dispatch_lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.shared.control.dispatch_lock.load(Ordering::Relaxed) {
                cpu_pause();
            }
        }
        let _lock_guard = SpinLockGuard(&self.shared.control.dispatch_lock);
        let prev_pool = ACTIVE_POOL_ID.with(|c| {
            let prev = c.get();
            c.set(pool_id);
            prev
        });
        let _active_guard = ActivePoolGuard { prev: prev_pool };

        // Pin caller thread once (thread-local cached -> zero syscalls on hot path).
        if self.shared.primary_core.mask != 0 {
            ensure_caller_on_primary_core(self.shared.primary_core);
        }

        let active_bg = active_total - 1;

        fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_id: usize,
            total_workers: usize,
        ) {
            let f_ref = unsafe { &*(ctx as *const F) };
            f_ref(worker_id, total_workers);
        }

        let fn_ptr: WorkerTrampoline = trampoline::<F>;
        let next_epoch = self.shared.dispatch.job_epoch.load(Ordering::Relaxed) + 1;

        // Write entire job descriptor into the single 64B DispatchLine before publishing epoch.
        self.shared
            .dispatch
            .job_fn
            .store(fn_ptr as *mut (), Ordering::Relaxed);
        self.shared
            .dispatch
            .job_ctx
            .store((&f as *const F) as *mut (), Ordering::Relaxed);
        self.shared
            .dispatch
            .active_bg_workers
            .store(active_bg, Ordering::Relaxed);

        // SeqCst store acts as both Release for DispatchLine and Dekker StoreLoad fence
        // prior to checking parked_mask!
        self.shared
            .dispatch
            .job_epoch
            .store(next_epoch, Ordering::SeqCst);

        // Fast path: when all workers are hot, parked_mask == 0 (single L1D MOV, zero syscalls).
        let pm = self.shared.control.parked_mask.load(Ordering::SeqCst);
        if pm != 0 {
            let active_mask = if active_bg >= 64 {
                u64::MAX
            } else {
                (1u64 << active_bg) - 1
            };
            let mut to_wake = pm & active_mask;
            while to_wake != 0 {
                let bg_idx = to_wake.trailing_zeros() as usize;
                to_wake &= to_wake - 1;
                if let Some(t) = self.shared.workers[bg_idx].thread.get() {
                    t.unpark();
                }
            }
        }
        if active_bg > 64 && self.shared.control.overflow_parked.load(Ordering::SeqCst) != 0 {
            for bg_idx in 64..active_bg {
                if self.shared.workers[bg_idx]
                    .parked_overflow
                    .load(Ordering::Acquire)
                {
                    if let Some(t) = self.shared.workers[bg_idx].thread.get() {
                        t.unpark();
                    }
                }
            }
        }

        // Execute worker 0 immediately on caller's dedicated physical core 0.
        let caller_res = catch_unwind(AssertUnwindSafe(|| {
            f(0, active_total);
        }));
        if caller_res.is_err() {
            self.shared.control.panic_flag.store(true, Ordering::Release);
        }

        // Futexless per-worker cacheline-isolated completion barrier (zero LOCK XADD!).
        for bg_idx in 0..active_bg {
            let slot = &self.shared.workers[bg_idx];
            while slot.done_epoch.load(Ordering::Acquire) < next_epoch {
                cpu_pause();
            }
        }

        if self.shared.control.panic_flag.load(Ordering::Acquire) {
            self.shared.control.panic_flag.store(false, Ordering::Relaxed);
            panic!("oflo-cpu SpinPool worker panicked during parallel dispatch");
        }
    }

    /// Executes `f(start, end)` in parallel across contiguous slices partitioning `0..total_items`.
    ///
    /// Caller participates as worker 0 (zero handoff latency for slice 0), while background
    /// workers 1..N wake via `_mm_pause()` spin-wait in `<= 0.4 us` when hot.
    #[inline]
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
        self.parallel_workers(total_items, |worker_id, active_workers| {
            let (start, end) = partition_range(total_items, worker_id, active_workers);
            if start < end {
                f(start, end);
            }
        });
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.control.shutdown.store(true, Ordering::SeqCst);
        self.shared.dispatch.job_epoch.fetch_add(1, Ordering::SeqCst);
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

fn worker_loop(
    shared: Arc<PoolShared>,
    bg_idx: usize,
    worker_id: usize,
    core_aff: PhysicalCoreAffinity,
) {
    if core_aff.mask != 0 {
        let _ = pin_current_thread_to_core(core_aff);
    }
    let pool_id = Arc::as_ptr(&shared) as usize;
    ACTIVE_POOL_ID.with(|c| c.set(pool_id));

    let hot_spins = shared.config.hot_spin_iters;
    let warm_spins = shared.config.warm_spin_iters;
    let mut seen_epoch = 0u64;

    loop {
        // Phase 1: Hot futexless _mm_pause() spin (strictly NEVER Intel umwait/tpause).
        let mut cur_epoch = shared.dispatch.job_epoch.load(Ordering::Acquire);
        if cur_epoch == seen_epoch {
            let mut spins = 0u32;
            while cur_epoch == seen_epoch && spins < hot_spins {
                cpu_pause();
                spins += 1;
                cur_epoch = shared.dispatch.job_epoch.load(Ordering::Acquire);
            }
        }

        // Phase 2: Warm adaptive _mm_pause() backoff + OS yield
        if cur_epoch == seen_epoch {
            let mut warm = 0u32;
            while cur_epoch == seen_epoch && warm < warm_spins {
                for _ in 0..8 {
                    cpu_pause();
                }
                if (warm & 31) == 31 {
                    thread::yield_now();
                }
                warm += 1;
                cur_epoch = shared.dispatch.job_epoch.load(Ordering::Acquire);
            }
        }

        // Phase 3: Cold park (0% idle CPU) with SeqCst Dekker handshake on parked_mask
        while cur_epoch == seen_epoch {
            if shared.control.shutdown.load(Ordering::Acquire) {
                return;
            }
            if bg_idx < 64 {
                shared
                    .control
                    .parked_mask
                    .fetch_or(1u64 << bg_idx, Ordering::SeqCst);
            } else {
                shared.workers[bg_idx]
                    .parked_overflow
                    .store(true, Ordering::Relaxed);
                shared.control.overflow_parked.fetch_add(1, Ordering::SeqCst);
            }

            cur_epoch = shared.dispatch.job_epoch.load(Ordering::SeqCst);
            if cur_epoch == seen_epoch && !shared.control.shutdown.load(Ordering::SeqCst) {
                thread::park();
            }

            if bg_idx < 64 {
                shared
                    .control
                    .parked_mask
                    .fetch_and(!(1u64 << bg_idx), Ordering::Relaxed);
            } else {
                shared.workers[bg_idx]
                    .parked_overflow
                    .store(false, Ordering::Relaxed);
                shared.control.overflow_parked.fetch_sub(1, Ordering::Relaxed);
            }
            cur_epoch = shared.dispatch.job_epoch.load(Ordering::Acquire);
        }

        if shared.control.shutdown.load(Ordering::Acquire) {
            return;
        }

        seen_epoch = cur_epoch;
        let active_bg = shared.dispatch.active_bg_workers.load(Ordering::Relaxed);
        if bg_idx < active_bg {
            let fn_raw = shared.dispatch.job_fn.load(Ordering::Relaxed);
            let ctx_raw = shared.dispatch.job_ctx.load(Ordering::Relaxed) as *const ();
            if !fn_raw.is_null() {
                let func: WorkerTrampoline = unsafe { std::mem::transmute(fn_raw) };
                let res = catch_unwind(AssertUnwindSafe(|| {
                    func(ctx_raw, worker_id, active_bg + 1);
                }));
                if res.is_err() {
                    shared.control.panic_flag.store(true, Ordering::Release);
                }
            }
            // Plain Release MOV to exclusive per-worker cacheline — zero LOCK XADD!
            shared.workers[bg_idx]
                .done_epoch
                .store(seen_epoch, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU32, AtomicU64};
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

        // Let workers enter cold park, then verify clean Dekker wakeup
        thread::sleep(std::time::Duration::from_millis(20));
        pool.parallel_for(128, |s, e| {
            counter.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(counter.load(Ordering::Relaxed), 32 * 64 + iters * 64 + 128);
    }

    #[test]
    fn spin_pool_physical_core_topology_skips_smt_and_pins_distinct_cores() {
        let topo = query_physical_core_topology();
        assert!(!topo.is_empty());

        // Every physical core entry must target a single distinct logical CPU bit.
        let mut seen = HashSet::new();
        for core in topo {
            assert_eq!(core.mask.count_ones(), 1, "expected single-bit physical core mask");
            assert!(
                seen.insert((core.group, core.mask)),
                "duplicate physical core mask discovered"
            );
        }

        let pool = SpinPool::global();
        let n_workers = pool.num_threads();
        assert_eq!(n_workers, topo.len());

        // Verify every worker executes on its assigned distinct physical core (no SMT overlap).
        let observed: Vec<AtomicU32> = (0..n_workers).map(|_| AtomicU32::new(u32::MAX)).collect();
        pool.parallel_workers(n_workers, |wid, _| {
            let (grp, cpu) = current_processor_id();
            let packed = ((grp as u32) << 16) | (cpu as u32);
            observed[wid].store(packed, Ordering::Relaxed);
        });

        #[cfg(windows)]
        {
            let mut active_cpus = HashSet::new();
            for (wid, atom) in observed.iter().enumerate() {
                let packed = atom.load(Ordering::Relaxed);
                assert_ne!(packed, u32::MAX, "worker {wid} did not run");
                let grp = (packed >> 16) as u16;
                let cpu = packed & 0xFFFF;
                let expected = pool.pinned_core_affinities()[wid];
                assert_eq!(grp, expected.group, "worker {wid} wrong processor group");
                assert_eq!(
                    1usize << cpu,
                    expected.mask,
                    "worker {wid} ran on cpu {cpu} != expected mask {:#x}",
                    expected.mask
                );
                assert!(
                    active_cpus.insert((grp, cpu)),
                    "two workers collided on logical cpu ({grp}, {cpu})"
                );
            }
        }

        // Measure hot all-core generation-counter dispatch latency (warmed)
        for _ in 0..256 {
            pool.parallel_workers(n_workers, |_, _| {});
        }
        let iters = 2_000usize;
        let mut samples_ns = Vec::with_capacity(iters);
        let batch_t0 = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            pool.parallel_workers(n_workers, |_, _| {});
            samples_ns.push(t0.elapsed().as_nanos() as u64);
        }
        let batch_avg_us = batch_t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        samples_ns.sort_unstable();
        let p50_us = samples_ns[iters / 2] as f64 / 1000.0;
        let p95_us = samples_ns[(iters * 95) / 100] as f64 / 1000.0;
        let min_us = samples_ns[0] as f64 / 1000.0;
        // Also measure pure amortized dispatch without per-iter QPC timer overhead
        let pure_iters = 4_000usize;
        let pure_t0 = Instant::now();
        for _ in 0..pure_iters {
            pool.parallel_workers(n_workers, |_, _| {});
        }
        let pure_avg_us = pure_t0.elapsed().as_secs_f64() * 1e6 / (pure_iters as f64);
        eprintln!(
            "[W2-S07 SpinPool] {n_workers} physical cores pinned (SMT skipped): hot wake pure_avg={pure_avg_us:.3} us batch_avg={batch_avg_us:.3} us min={min_us:.3} us p50={p50_us:.3} us p95={p95_us:.3} us"
        );
        assert!(
            p50_us < 50.0,
            "all-core spin dispatch p50 unexpectedly high: {p50_us:.3} us"
        );
    }

    #[test]
    fn spin_pool_reentrant_call_does_not_deadlock() {
        let pool = SpinPool::global();
        let sum = AtomicUsize::new(0);
        pool.parallel_for(4, |s, e| {
            for _ in s..e {
                pool.parallel_for(4, |is, ie| {
                    sum.fetch_add(ie - is, Ordering::Relaxed);
                });
            }
        });
        assert_eq!(sum.load(Ordering::Relaxed), 16);
    }
}
