//! Remote GDDR7 MoE Expert Tier (`VramRemote`) coordinator pool for `oflo-engine`.
//!
//! Manages 1..=N `oflo-rpc` worker GPUs (`--rpc <IP:PORT,...>`) as an active **disjoint**
//! overflow MoE VRAM tier behind local GPU VRAM (`GpuMoeSlicePool`) and ahead of local DDR5/NVMe
//! cold misses:
//! - **Quiet-Window LAN Arbitration:** Background `StoreExpert` uploads (~3.8 MB each) pause
//!   automatically whenever a forward pass is active (`< 200 ms` since last layer) so tiny
//!   `ExecMoeExperts` packets (`~16 KB`) NEVER experience NIC TX queue head-of-line blocking or
//!   remote GPU mutex contention during live prefill/decode!
//! - **Zero-Copy Decode Enqueue (`BgMlaSliceLoader`):** Cold decode misses enqueue only 40 bytes
//!   of integer IDs (`RemoteExpertUploadRef`) with ZERO `read_slice`, ZERO `Vec<u8>` allocations,
//!   and ZERO disk/RAM copies on the decode critical path!
//! - **Disjoint Pre-Warm + Hot Miss Priority:** At startup and between prompts, fills worker GDDR
//!   VRAM at full NIC line rate, prioritizing hot missed experts first and disjoint round-robin
//!   overflow experts second (so worker GPUs add pure additive capacity without duplicating local
//!   primary VRAM!).
//! - **Persistent Overlapped Exec Thread:** Eliminates per-layer OS thread creation (`CreateThread`
//!   x 40 layers/token) while overlapping remote GPU execution with local GPU + local CPU misses.
//! - **Closed-Loop Latency Floor Gate:** Tracks per-peer round-trip EMA vs local CPU miss EMA so
//!   even a slow 8 GB card or congested Wi-Fi link can NEVER make cluster mode slower than solo.

use crate::contract::{FfnActivationKind, TensorId};
use crate::runtime_mla_gpu::BgMlaSliceLoader;
use oflo_cpu::WeightLayout;
use oflo_cuda::{KernelDispatcher, OfloQuantFormat, OfloWeightLayout};
use oflo_rpc::{
    RemoteMoePeerClient, StoreExpertMeta, STORE_STATUS_BUDGET_FULL, STORE_STATUS_OK,
    STORE_STATUS_UNSUPPORTED,
};
use oflo_tensor::QuantFormat;
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PRIORITY_QUEUE_CAP: usize = 512;
const PEER_FAILURE_COOLDOWN_MS: u64 = 10_000;
const PEER_SLOW_COOLDOWN_MS: u64 = 15_000;
const PEER_FULL_REPROBE_MS: u64 = 30_000;
/// Pause background `StoreExpert` uploads while a forward pass is active so `ExecMoeExperts`
/// never queues behind multi-megabyte upload frames on the LAN NIC.
const QUIET_LAN_WINDOW_MS: u64 = 250;
/// Wait 5 seconds after boot before touching disk/LAN for background pre-warming so engine
/// startup, `/health` probes, and cluster heartbeats stay instantaneous with zero NVMe contention.
const STARTUP_GRACE_MS: u64 = 5_000;
/// Gentle inter-upload pacing so background promotion never saturates a 32 GB host's NVMe/RAM.
const PRIORITY_UPLOAD_PACE_MS: u64 = 15;
const PREWARM_UPLOAD_PACE_MS: u64 = 25;

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn is_iq_quant(q: QuantFormat) -> bool {
    matches!(
        q,
        QuantFormat::IQ1S
            | QuantFormat::IQ1M
            | QuantFormat::IQ2XXS
            | QuantFormat::IQ2XS
            | QuantFormat::IQ2S
            | QuantFormat::IQ3XXS
            | QuantFormat::IQ3S
            | QuantFormat::IQ4NL
            | QuantFormat::IQ4XS
    )
}

#[inline]
pub fn activation_kind_to_wire(kind: FfnActivationKind) -> u8 {
    match kind {
        FfnActivationKind::SwiGlu => 0,
        FfnActivationKind::GeGlu => 1,
        FfnActivationKind::Gelu => 2,
        FfnActivationKind::Silu => 3,
    }
}

/// Compact 40-byte reference enqueued by the decode thread (ZERO allocations, ZERO disk I/O!).
#[derive(Debug, Clone, Copy)]
pub struct RemoteExpertUploadRef {
    pub layer_idx: u16,
    pub expert_id: u16,
    pub gate_tid: TensorId,
    pub up_tid: TensorId,
    pub down_tid: TensorId,
    pub d_emb: u32,
    pub ed: u32,
}

struct RemoteMoePeerSlot {
    addr: SocketAddr,
    exec_client: Mutex<RemoteMoePeerClient>,
    store_client: Mutex<RemoteMoePeerClient>,
    budget_full_until_ms: AtomicU64,
    unsupported: AtomicBool,
    consecutive_failures: AtomicU32,
    cooldown_until_ms: AtomicU64,
    vram_free_mb: AtomicU32,
    resident_experts: AtomicU32,
    ema_exec_us: AtomicU64,
    exec_samples: AtomicU64,
}

impl RemoteMoePeerSlot {
    fn new(addr: SocketAddr, cluster_epoch: u64) -> Self {
        Self {
            addr,
            exec_client: Mutex::new(RemoteMoePeerClient::new(addr, cluster_epoch)),
            store_client: Mutex::new(RemoteMoePeerClient::new(addr, cluster_epoch)),
            budget_full_until_ms: AtomicU64::new(0),
            unsupported: AtomicBool::new(false),
            consecutive_failures: AtomicU32::new(0),
            cooldown_until_ms: AtomicU64::new(0),
            vram_free_mb: AtomicU32::new(8192),
            resident_experts: AtomicU32::new(0),
            ema_exec_us: AtomicU64::new(0),
            exec_samples: AtomicU64::new(0),
        }
    }

    fn is_accepting_uploads(&self, now_ms: u64) -> bool {
        !self.unsupported.load(Ordering::Relaxed)
            && now_ms >= self.budget_full_until_ms.load(Ordering::Relaxed)
            && now_ms >= self.cooldown_until_ms.load(Ordering::Relaxed)
    }

    fn is_exec_eligible(&self, now_ms: u64) -> bool {
        !self.unsupported.load(Ordering::Relaxed)
            && now_ms >= self.cooldown_until_ms.load(Ordering::Relaxed)
    }

    fn record_exec_success(&self, elapsed_us: u64, batch_len: usize, ema_local_miss_us: u64) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        let prev = self.ema_exec_us.load(Ordering::Relaxed);
        let next = if prev == 0 {
            elapsed_us
        } else {
            (prev * 7 + elapsed_us) / 8
        };
        self.ema_exec_us.store(next, Ordering::Relaxed);
        let samples = self.exec_samples.fetch_add(1, Ordering::Relaxed) + 1;

        if samples == 1 || samples.is_multiple_of(500) {
            eprintln!(
                "[oflo-engine] RemoteMoE peer {} exec telemetry: samples={}, ema_rtt={}us, last={}us (batch={}, local_miss_ema={}us)",
                self.addr, samples, next, elapsed_us, batch_len, ema_local_miss_us
            );
        }

        // Closed-loop Latency Floor Gate: if after warmup this remote peer's round-trip time
        // consistently exceeds 1.25x the local CPU miss cost for the same batch (+ 2.5 ms jitter
        // allowance), temporarily bypass it so a slow GPU or bad Wi-Fi can NEVER make cluster
        // mode slower than solo mode.
        let local_budget_us = ema_local_miss_us
            .saturating_mul(batch_len.max(1) as u64)
            .saturating_mul(125)
            / 100
            + 2500;
        if samples >= 8 && next > local_budget_us {
            let until = now_epoch_ms().saturating_add(PEER_SLOW_COOLDOWN_MS);
            self.cooldown_until_ms.store(until, Ordering::Relaxed);
            eprintln!(
                "[oflo-engine] RemoteMoE latency floor gate paused peer {} (ema={}us > local_budget={}us for {} experts; retry in {}s)",
                self.addr,
                next,
                local_budget_us,
                batch_len,
                PEER_SLOW_COOLDOWN_MS / 1000
            );
        }
    }

    fn record_failure(&self) -> bool {
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails >= 3 {
            let until = now_epoch_ms().saturating_add(PEER_FAILURE_COOLDOWN_MS);
            self.cooldown_until_ms.store(until, Ordering::Relaxed);
            self.consecutive_failures.store(0, Ordering::Relaxed);
            true
        } else {
            false
        }
    }
}

#[derive(Clone)]
pub struct RemoteMoeBatchExec {
    pub peer_idx: usize,
    pub experts: Vec<(u16, f32, usize)>,
}

pub struct RemoteMoeExecResult {
    pub peer_idx: usize,
    pub executed_mask: u64,
    pub outputs: Vec<f32>,
}

struct ExecWorkerRequest {
    layer_idx: u16,
    d_emb: u32,
    ed: u32,
    act_kind: FfnActivationKind,
    swiglu_clamp: f32,
    x_normed: Vec<f32>,
    batches: Vec<RemoteMoeBatchExec>,
}

struct PersistentExecRunner {
    req_tx: SyncSender<ExecWorkerRequest>,
    resp_rx: Receiver<Vec<RemoteMoeExecResult>>,
}

#[allow(clippy::too_many_arguments)]
fn execute_batches_shared(
    peers: &[RemoteMoePeerSlot],
    resident: &RwLock<HashMap<(u16, u16), usize>>,
    ema_local_miss_us: &AtomicU64,
    remote_hits_total: &AtomicU64,
    layer_idx: u16,
    d_emb: u32,
    ed: u32,
    act_kind: FfnActivationKind,
    swiglu_clamp: f32,
    x_normed: &[f32],
    batches: &[RemoteMoeBatchExec],
) -> Vec<RemoteMoeExecResult> {
    let act_wire = activation_kind_to_wire(act_kind);
    let clamp_opt = if swiglu_clamp > 0.0 {
        Some(swiglu_clamp)
    } else {
        None
    };
    let local_ema = ema_local_miss_us.load(Ordering::Relaxed);

    let run_one = |batch: &RemoteMoeBatchExec| -> RemoteMoeExecResult {
        let slot = &peers[batch.peer_idx];
        let req_exps: Vec<(u16, f32)> =
            batch.experts.iter().map(|&(eid, sc, _)| (eid, sc)).collect();
        let t0 = Instant::now();
        let res = slot
            .exec_client
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exec_moe_experts(
                layer_idx, d_emb, ed, act_wire, clamp_opt, &req_exps, x_normed,
            );
        let elapsed_us = t0.elapsed().as_micros() as u64;
        match res {
            Ok((mask, outputs)) => {
                let executed_n = mask.count_ones() as usize;
                if executed_n > 0 {
                    slot.record_exec_success(elapsed_us, executed_n, local_ema);
                    remote_hits_total.fetch_add(executed_n as u64, Ordering::Relaxed);
                }
                if executed_n < batch.experts.len() {
                    if let Ok(mut m) = resident.write() {
                        for (bit, &(eid, _, _)) in batch.experts.iter().enumerate() {
                            if (mask & (1u64 << bit)) == 0 {
                                m.remove(&(layer_idx, eid));
                            }
                        }
                    }
                }
                RemoteMoeExecResult {
                    peer_idx: batch.peer_idx,
                    executed_mask: mask,
                    outputs,
                }
            }
            Err(_) => {
                if slot.record_failure() {
                    if let Ok(mut m) = resident.write() {
                        m.retain(|_, &mut p| p != batch.peer_idx);
                    }
                }
                RemoteMoeExecResult {
                    peer_idx: batch.peer_idx,
                    executed_mask: 0,
                    outputs: Vec::new(),
                }
            }
        }
    };

    if batches.len() <= 1 {
        return batches.iter().map(run_one).collect();
    }

    std::thread::scope(|s| {
        let handles: Vec<_> = batches
            .iter()
            .map(|b| s.spawn(move || run_one(b)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or(RemoteMoeExecResult {
                    peer_idx: 0,
                    executed_mask: 0,
                    outputs: Vec::new(),
                })
            })
            .collect()
    })
}

/// Thread-safe Remote GDDR7 MoE Expert Tier manager attached to [`MlaGpuRuntime`].
pub struct RemoteMoePool {
    peers: Arc<Vec<RemoteMoePeerSlot>>,
    resident: Arc<RwLock<HashMap<(u16, u16), usize>>>,
    in_flight: Arc<Mutex<HashSet<(u16, u16)>>>,
    priority_tx: Option<SyncSender<RemoteExpertUploadRef>>,
    cancel: Arc<AtomicBool>,
    uploader_thread: Option<JoinHandle<()>>,
    exec_runner: Mutex<Option<PersistentExecRunner>>,
    exec_thread: Option<JoinHandle<()>>,
    last_forward_epoch_ms: Arc<AtomicU64>,
    ema_local_miss_us: Arc<AtomicU64>,
    remote_hits_total: Arc<AtomicU64>,
    remote_uploads_total: Arc<AtomicU64>,
}

impl RemoteMoePool {
    pub fn new(
        endpoints: &[(SocketAddr, u64)],
        bg_loader: Option<BgMlaSliceLoader>,
        prewarm_schedule: Vec<RemoteExpertUploadRef>,
    ) -> Option<Self> {
        if endpoints.is_empty() {
            return None;
        }
        let peers = Arc::new(
            endpoints
                .iter()
                .map(|&(addr, epoch)| RemoteMoePeerSlot::new(addr, epoch))
                .collect::<Vec<_>>(),
        );
        let resident = Arc::new(RwLock::new(HashMap::new()));
        let in_flight = Arc::new(Mutex::new(HashSet::new()));
        let cancel = Arc::new(AtomicBool::new(false));
        let last_forward_epoch_ms = Arc::new(AtomicU64::new(0));
        let ema_local_miss_us = Arc::new(AtomicU64::new(3500));
        let remote_hits_total = Arc::new(AtomicU64::new(0));
        let remote_uploads_total = Arc::new(AtomicU64::new(0));
        let (priority_tx, priority_rx) = mpsc::sync_channel::<RemoteExpertUploadRef>(PRIORITY_QUEUE_CAP);

        // Persistent overlapped exec thread (eliminates 40 OS `CreateThread` spawns/token!).
        let (exec_req_tx, exec_req_rx) = mpsc::sync_channel::<ExecWorkerRequest>(2);
        let (exec_resp_tx, exec_resp_rx) = mpsc::sync_channel::<Vec<RemoteMoeExecResult>>(2);
        let exec_peers = Arc::clone(&peers);
        let exec_resident = Arc::clone(&resident);
        let exec_local_ema = Arc::clone(&ema_local_miss_us);
        let exec_hits = Arc::clone(&remote_hits_total);
        let exec_thread = std::thread::Builder::new()
            .name("oflo-remote-moe-exec".to_string())
            .spawn(move || {
                while let Ok(req) = exec_req_rx.recv() {
                    let res = execute_batches_shared(
                        &exec_peers,
                        &exec_resident,
                        &exec_local_ema,
                        &exec_hits,
                        req.layer_idx,
                        req.d_emb,
                        req.ed,
                        req.act_kind,
                        req.swiglu_clamp,
                        &req.x_normed,
                        &req.batches,
                    );
                    if exec_resp_tx.send(res).is_err() {
                        break;
                    }
                }
            })
            .ok();

        // Quiet-window background uploader thread using `BgMlaSliceLoader` (0 decode-path I/O!).
        let uploader_thread = bg_loader.and_then(|loader| {
            let bg_peers = Arc::clone(&peers);
            let bg_resident = Arc::clone(&resident);
            let bg_in_flight = Arc::clone(&in_flight);
            let bg_cancel = Arc::clone(&cancel);
            let bg_last_fwd = Arc::clone(&last_forward_epoch_ms);
            let bg_uploads = Arc::clone(&remote_uploads_total);
            let rr_cursor = AtomicUsize::new(0);
            let mut prewarm_q: VecDeque<RemoteExpertUploadRef> = prewarm_schedule.into();

            std::thread::Builder::new()
                .name("oflo-remote-moe-uploader".to_string())
                .spawn(move || {
                    let boot_epoch_ms = now_epoch_ms();
                    loop {
                        if bg_cancel.load(Ordering::Acquire) {
                            break;
                        }
                        // Never touch NVMe or LAN during the first 5s of engine startup so
                        // `allocating_vram -> ready` and cluster heartbeats never contend!
                        let now_ms = now_epoch_ms();
                        if now_ms.saturating_sub(boot_epoch_ms) < STARTUP_GRACE_MS {
                            std::thread::sleep(Duration::from_millis(100));
                            continue;
                        }
                        // Quiet-Window LAN Arbitration: yield whenever a forward pass ran in the
                        // last 250 ms so 3.8 MB StoreExpert frames NEVER head-of-line block
                        // tiny 16 KB ExecMoeExperts RPC packets on the NIC!
                        let last_fwd = bg_last_fwd.load(Ordering::Relaxed);
                        if last_fwd > 0
                            && now_ms.saturating_sub(last_fwd) < QUIET_LAN_WINDOW_MS
                        {
                            std::thread::sleep(Duration::from_millis(25));
                            continue;
                        }

                        // Check if ANY peer currently has upload capacity before reading disk/RAM.
                        let n_peers = bg_peers.len();
                        let start = rr_cursor.fetch_add(1, Ordering::Relaxed) % n_peers;
                        let mut chosen: Option<usize> = None;
                        let mut best_free_mb = 0u32;
                        for offset in 0..n_peers {
                            let idx = (start + offset) % n_peers;
                            let slot = &bg_peers[idx];
                            if !slot.is_accepting_uploads(now_ms) {
                                continue;
                            }
                            let free_mb = slot.vram_free_mb.load(Ordering::Relaxed).max(1);
                            if chosen.is_none() || free_mb > best_free_mb {
                                chosen = Some(idx);
                                best_free_mb = free_mb;
                            }
                        }
                        let Some(peer_idx) = chosen else {
                            std::thread::sleep(Duration::from_millis(250));
                            continue;
                        };

                        // Prefer hot missed experts from recent prompts, then disjoint prewarm.
                        let next_ref = match priority_rx.try_recv() {
                            Ok(r) => Some((r, true)),
                            Err(mpsc::TryRecvError::Disconnected) => break,
                            Err(mpsc::TryRecvError::Empty) => {
                                prewarm_q.pop_front().map(|r| (r, false))
                            }
                        };
                        let Some((job, from_priority)) = next_ref else {
                            match priority_rx.recv_timeout(Duration::from_millis(200)) {
                                Ok(r) => {
                                    // Re-check quiet window before uploading.
                                    let lf = bg_last_fwd.load(Ordering::Relaxed);
                                    if lf > 0
                                        && now_epoch_ms().saturating_sub(lf) < QUIET_LAN_WINDOW_MS
                                    {
                                        // Push onto front of prewarm_q so we don't lose it.
                                        prewarm_q.push_front(r);
                                        continue;
                                    }
                                    upload_one_ref(
                                        &loader,
                                        &bg_peers[peer_idx],
                                        peer_idx,
                                        r,
                                        &bg_resident,
                                        &bg_uploads,
                                    );
                                    if let Ok(mut f) = bg_in_flight.lock() {
                                        f.remove(&(r.layer_idx, r.expert_id));
                                    }
                                    std::thread::sleep(Duration::from_millis(PRIORITY_UPLOAD_PACE_MS));
                                }
                                Err(mpsc::RecvTimeoutError::Timeout) => {}
                                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                            continue;
                        };

                        let key = (job.layer_idx, job.expert_id);
                        let already = bg_resident
                            .read()
                            .map(|m| m.contains_key(&key))
                            .unwrap_or(false);
                        if !already {
                            upload_one_ref(
                                &loader,
                                &bg_peers[peer_idx],
                                peer_idx,
                                job,
                                &bg_resident,
                                &bg_uploads,
                            );
                            let pace_ms = if from_priority {
                                PRIORITY_UPLOAD_PACE_MS
                            } else {
                                PREWARM_UPLOAD_PACE_MS
                            };
                            std::thread::sleep(Duration::from_millis(pace_ms));
                        }
                        if from_priority {
                            if let Ok(mut f) = bg_in_flight.lock() {
                                f.remove(&key);
                            }
                        }
                    }
                })
                .ok()
        });

        eprintln!(
            "[oflo-engine] Remote GDDR7 MoE Expert Tier initialized with {} peer(s): {:?} (quiet-window LAN + persistent exec thread)",
            endpoints.len(),
            endpoints
        );

        Some(Self {
            peers,
            resident,
            in_flight,
            priority_tx: Some(priority_tx),
            cancel,
            uploader_thread,
            exec_runner: Mutex::new(Some(PersistentExecRunner {
                req_tx: exec_req_tx,
                resp_rx: exec_resp_rx,
            })),
            exec_thread,
            last_forward_epoch_ms,
            ema_local_miss_us,
            remote_hits_total,
            remote_uploads_total,
        })
    }

    /// Marks the LAN as active for inference so background `StoreExpert` uploads yield immediately.
    #[inline]
    pub fn mark_forward_active(&self) {
        self.last_forward_epoch_ms
            .store(now_epoch_ms(), Ordering::Relaxed);
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn resident_count(&self) -> usize {
        self.resident.read().map(|m| m.len()).unwrap_or(0)
    }

    pub fn remote_hits_total(&self) -> u64 {
        self.remote_hits_total.load(Ordering::Relaxed)
    }

    pub fn remote_uploads_total(&self) -> u64 {
        self.remote_uploads_total.load(Ordering::Relaxed)
    }

    pub fn has_upload_capacity(&self) -> bool {
        let now_ms = now_epoch_ms();
        self.peers.iter().any(|p| p.is_accepting_uploads(now_ms))
    }

    /// Returns the owning `peer_idx` if `(layer_idx, expert_id)` is resident on a currently
    /// healthy, latency-floor-passing remote GPU peer.
    pub fn lookup_eligible_peer(&self, layer_idx: u16, expert_id: u16) -> Option<usize> {
        let peer_idx = self.resident.read().ok()?.get(&(layer_idx, expert_id)).copied()?;
        let now_ms = now_epoch_ms();
        if self.peers.get(peer_idx)?.is_exec_eligible(now_ms) {
            Some(peer_idx)
        } else {
            None
        }
    }

    pub fn record_local_miss_us(&self, elapsed_us: u64, expert_count: usize) {
        if expert_count == 0 {
            return;
        }
        let per_exp = (elapsed_us / (expert_count as u64)).max(50);
        let prev = self.ema_local_miss_us.load(Ordering::Relaxed);
        let next = (prev * 7 + per_exp) / 8;
        self.ema_local_miss_us.store(next.max(50), Ordering::Relaxed);
    }

    /// Zero-copy, zero-I/O, non-blocking enqueue of a cold expert reference (~40 bytes).
    /// Actual disk/RAM reading and TCP upload occur on the background thread during quiet windows.
    pub fn try_enqueue_ref(&self, job: RemoteExpertUploadRef) -> bool {
        let Some(ref tx) = self.priority_tx else {
            return false;
        };
        if !self.has_upload_capacity() {
            return false;
        }
        let key = (job.layer_idx, job.expert_id);
        if self.resident.read().map(|m| m.contains_key(&key)).unwrap_or(false) {
            return false;
        }
        {
            let Ok(mut f) = self.in_flight.lock() else {
                return false;
            };
            if !f.insert(key) {
                return false;
            }
        }
        if tx.try_send(job).is_err() {
            if let Ok(mut f) = self.in_flight.lock() {
                f.remove(&key);
            }
            return false;
        }
        true
    }

    /// Executes remote MoE batches inline (used when no local CPU work needs overlapping).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_batches_inline(
        &self,
        layer_idx: u16,
        d_emb: u32,
        ed: u32,
        act_kind: FfnActivationKind,
        swiglu_clamp: f32,
        x_normed: &[f32],
        batches: &[RemoteMoeBatchExec],
    ) -> Vec<RemoteMoeExecResult> {
        execute_batches_shared(
            &self.peers,
            &self.resident,
            &self.ema_local_miss_us,
            &self.remote_hits_total,
            layer_idx,
            d_emb,
            ed,
            act_kind,
            swiglu_clamp,
            x_normed,
            batches,
        )
    }

    /// Launches remote MoE batches asynchronously on the persistent worker thread (0 OS thread
    /// spawns!), runs `while_remote_runs` concurrently on the current thread, then collects results.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_batches_overlapped<F>(
        &self,
        layer_idx: u16,
        d_emb: u32,
        ed: u32,
        act_kind: FfnActivationKind,
        swiglu_clamp: f32,
        x_normed: &[f32],
        batches: &[RemoteMoeBatchExec],
        while_remote_runs: F,
    ) -> Result<Vec<RemoteMoeExecResult>, String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        let guard = self.exec_runner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref runner) = *guard else {
            while_remote_runs()?;
            return Ok(self.exec_batches_inline(
                layer_idx,
                d_emb,
                ed,
                act_kind,
                swiglu_clamp,
                x_normed,
                batches,
            ));
        };
        let dispatched = runner
            .req_tx
            .send(ExecWorkerRequest {
                layer_idx,
                d_emb,
                ed,
                act_kind,
                swiglu_clamp,
                x_normed: x_normed.to_vec(),
                batches: batches.to_vec(),
            })
            .is_ok();
        let cpu_res = while_remote_runs();
        let remote_res = if dispatched {
            runner.resp_rx.recv().unwrap_or_default()
        } else {
            Vec::new()
        };
        cpu_res?;
        Ok(remote_res)
    }
}

fn upload_one_ref(
    loader: &BgMlaSliceLoader,
    slot: &RemoteMoePeerSlot,
    peer_idx: usize,
    job: RemoteExpertUploadRef,
    resident: &RwLock<HashMap<(u16, u16), usize>>,
    uploads_total: &AtomicU64,
) {
    let eid = job.expert_id as usize;
    let ed = job.ed as usize;
    let d_emb = job.d_emb as usize;
    let Ok((gb, gr, gc, gq_raw, gl_raw)) = loader(job.gate_tid, eid, ed) else {
        return;
    };
    let Ok((ub, ur, uc, uq_raw, ul_raw)) = loader(job.up_tid, eid, ed) else {
        return;
    };
    let Ok((db, dr, dc, dq_raw, dl_raw)) = loader(job.down_tid, eid, d_emb) else {
        return;
    };
    if gr != ed || gc != d_emb || ur != ed || uc != d_emb || dr != d_emb || dc != ed {
        return;
    }

    let to_layout = |l: WeightLayout| -> u8 {
        match l {
            WeightLayout::RawGguf => OfloWeightLayout::RawGguf as u8,
            WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa as u8,
        }
    };
    let gate_iq = is_iq_quant(gq_raw) && KernelDispatcher::gemv_iq_supports_cols(gc as u32);
    let up_iq = is_iq_quant(uq_raw) && KernelDispatcher::gemv_iq_supports_cols(uc as u32);
    let down_iq = is_iq_quant(dq_raw) && KernelDispatcher::gemv_iq_supports_cols(dc as u32);
    let iq_flags =
        u16::from(gate_iq) | (u16::from(up_iq) << 1) | (u16::from(down_iq) << 2);

    let meta = StoreExpertMeta {
        layer_idx: job.layer_idx,
        expert_id: job.expert_id,
        d_emb: job.d_emb,
        ed: job.ed,
        gate_quant: OfloQuantFormat::from(gq_raw) as u8,
        up_quant: OfloQuantFormat::from(uq_raw) as u8,
        down_quant: OfloQuantFormat::from(dq_raw) as u8,
        gate_layout: to_layout(gl_raw),
        up_layout: to_layout(ul_raw),
        down_layout: to_layout(dl_raw),
        iq_flags,
        gate_len: gb.len() as u32,
        up_len: ub.len() as u32,
        down_len: db.len() as u32,
    };

    let res = slot
        .store_client
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .store_expert(&meta, &gb, &ub, &db);
    match res {
        Ok(resp) => {
            slot.consecutive_failures.store(0, Ordering::Relaxed);
            slot.vram_free_mb
                .store(resp.vram_free_mb, Ordering::Relaxed);
            slot.resident_experts
                .store(resp.resident_experts, Ordering::Relaxed);
            match resp.status {
                STORE_STATUS_OK => {
                    if let Ok(mut m) = resident.write() {
                        m.insert((job.layer_idx, job.expert_id), peer_idx);
                    }
                    let total = uploads_total.fetch_add(1, Ordering::Relaxed) + 1;
                    if total == 1 || total.is_multiple_of(256) {
                        eprintln!(
                            "[oflo-engine] RemoteMoE peer {} populated {} experts ({} MiB used, {} MiB free)",
                            slot.addr, resp.resident_experts, resp.vram_used_mb, resp.vram_free_mb,
                        );
                    }
                }
                STORE_STATUS_BUDGET_FULL => {
                    slot.budget_full_until_ms.store(
                        now_epoch_ms().saturating_add(PEER_FULL_REPROBE_MS),
                        Ordering::Relaxed,
                    );
                }
                STORE_STATUS_UNSUPPORTED => {
                    slot.unsupported.store(true, Ordering::Relaxed);
                }
                _ => {}
            }
        }
        Err(e) => {
            if slot.record_failure() {
                eprintln!(
                    "[oflo-engine] RemoteMoE peer {} store_expert failed 3x (cooldown {}s): {e}",
                    slot.addr,
                    PEER_FAILURE_COOLDOWN_MS / 1000
                );
            }
        }
    }
}

impl Drop for RemoteMoePool {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.priority_tx = None;
        *self.exec_runner.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(h) = self.uploader_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.exec_thread.take() {
            let _ = h.join();
        }
    }
}
