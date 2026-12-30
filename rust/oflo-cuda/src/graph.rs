//! Production Bucketed CUDA Graph Capture (`m in {1, 2, 4, 8}`), In-Place
//! `cuGraphExecKernelNodeSetParams` Dynamic Parameter Patching, and Bounded LRU Cache.
//!
//! Eliminates Windows WDDM per-op kernel launch and `cuStreamSynchronize` overhead by
//! capturing GPU-resident layer sequences once per `(plan_id, batch_bucket)` and replaying
//! in a single `cuGraphLaunch` (`< 0.5 ms/tok` across 40 layers) while patching per-step
//! decode parameters (`kv_len`, `start_pos`, `page_table_ptr`, `mailbox_seq`) in-place
//! without graph teardown or re-instantiation.

use crate::abi::{CudaDevicePtr, OfloFlashAttnDesc, OfloGemmDesc, OfloGemvDesc};
use crate::driver::{
    CuGraph, CuGraphExec, CuGraphNode, CudaContext, CudaError, CudaKernelNodeParams, CudaResult,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::module::CudaFunction;
use crate::streams::CudaStream;
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Canonical decode / speculative batch-size buckets for zero-recompilation graph replay.
pub const GRAPH_BATCH_BUCKETS: [u32; 4] = [1, 2, 4, 8];

/// Default maximum instantiated `CUgraphExec` entries kept in the LRU cache.
pub const DEFAULT_GRAPH_CACHE_CAPACITY: usize = 32;

/// Snaps an active decode/speculative batch size `m` (`1..=8`) to the smallest canonical
/// CUDA Graph bucket in `{1, 2, 4, 8}`. Returns `None` for `m == 0` or `m > 8` (prefill).
#[inline]
pub const fn snap_batch_bucket(m: u32) -> Option<u32> {
    match m {
        1 => Some(1),
        2 => Some(2),
        3..=4 => Some(4),
        5..=8 => Some(8),
        _ => None,
    }
}

/// Semantic role of a dynamically patchable kernel node recorded inside a [`CapturedGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PatchNodeRole {
    /// Paged FlashAttention Split-KV decode kernel (`OfloFlashAttnDesc`).
    FlashAttnDecodeSplitKv,
    /// Paged FlashAttention Split-KV reduction kernel (`OfloFlashAttnDesc`).
    FlashAttnSplitKvReduce,
    /// Paged FlashAttention prefill/single-CTA kernel (`OfloFlashAttnDesc`).
    FlashAttnPrefill,
    /// Mailbox wait-for-ack node (`expected_seq`).
    MailboxWaitAck,
    /// Mailbox canonical FP32 epilogue merge node (`expected_seq`).
    MailboxEpilogueMerge,
    /// GPU-persistent signal+wait mailbox node (`next_seq`).
    MailboxSignalWait,
    /// Generic `OfloGemvDesc` node whose activation/output pointer or scale can be patched.
    GemvDesc,
    /// Generic `OfloGemmDesc` node whose activation/output pointer or batch `m` can be patched.
    GemmDesc,
    /// Caller-defined custom role tag.
    Custom(u32),
}

/// Per-step dynamic parameters applied across all registered patchable nodes in a
/// [`CapturedGraph`] via `cuGraphExecKernelNodeSetParams` before `cuGraphLaunch`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeStepPatch {
    /// Updated total KV length (including current decode token(s)).
    pub kv_len: Option<u32>,
    /// Updated causal start position (`kv_len - q_len`).
    pub start_pos: Option<u32>,
    /// Optional updated device pointer to the sequence page table (`[max_pages] u32`).
    pub page_table_ptr: Option<CudaDevicePtr>,
    /// Optional updated Split-KV count for long-context decode.
    pub n_splits: Option<u32>,
    /// Base mailbox sequence number for this decode step; node with `seq_offset` receives
    /// `mailbox_base_seq + seq_offset` so multi-layer graphs advance monotonically with 0 sync.
    pub mailbox_base_seq: Option<u64>,
}

/// Owned, stable-address kernel argument payload backing `cuGraphExecKernelNodeSetParams`.
enum PatchPayload {
    FlashAttn {
        desc: Box<OfloFlashAttnDesc>,
    },
    Gemv {
        desc: Box<OfloGemvDesc>,
    },
    Gemm {
        desc: Box<OfloGemmDesc>,
    },
    MailboxWaitAck {
        mailbox: u64,
        expected_seq: u64,
        max_spin_iters: u32,
        seq_offset: u64,
    },
    MailboxEpilogueMerge {
        mailbox: u64,
        residual_f32: u64,
        gpu_hot_f32: u64,
        dma_staged_f32: u64,
        shared_f32: u64,
        cpu_partial_f32: u64,
        out_f32: u64,
        total_elems: u32,
        expected_seq: u64,
        wait_in_kernel: u32,
        seq_offset: u64,
    },
    MailboxSignalWait {
        mailbox: u64,
        layer_idx: u32,
        batch_tokens: u32,
        hidden_dim: u32,
        miss_count: u32,
        next_seq: u64,
        wait_for_ack: u32,
        max_spin_iters: u32,
        seq_offset: u64,
    },
}

/// Registered dynamically patchable kernel node inside a [`CapturedGraph`].
pub struct PatchableKernelNode {
    pub role: PatchNodeRole,
    pub layer_idx: u16,
    pub node_index: usize,
    func: CudaFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    payload: PatchPayload,
}

impl PatchableKernelNode {
    /// Registers a FlashAttention Split-KV or Prefill node (`OfloFlashAttnDesc` by value).
    pub fn flash_attn(
        role: PatchNodeRole,
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        desc: OfloFlashAttnDesc,
    ) -> Self {
        Self {
            role,
            layer_idx,
            node_index,
            func,
            grid,
            block,
            shared_mem_bytes: 0,
            payload: PatchPayload::FlashAttn {
                desc: Box::new(desc),
            },
        }
    }

    /// Registers a GEMV descriptor node (`OfloGemvDesc` by value).
    pub fn gemv(
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        desc: OfloGemvDesc,
    ) -> Self {
        Self {
            role: PatchNodeRole::GemvDesc,
            layer_idx,
            node_index,
            func,
            grid,
            block,
            shared_mem_bytes: 0,
            payload: PatchPayload::Gemv {
                desc: Box::new(desc),
            },
        }
    }

    /// Registers a GEMM / batched-GEMV descriptor node (`OfloGemmDesc` by value).
    pub fn gemm(
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        desc: OfloGemmDesc,
    ) -> Self {
        Self {
            role: PatchNodeRole::GemmDesc,
            layer_idx,
            node_index,
            func,
            grid,
            block,
            shared_mem_bytes: 0,
            payload: PatchPayload::Gemm {
                desc: Box::new(desc),
            },
        }
    }

    /// Registers an `oflo_mailbox_wait_ack` node whose `expected_seq` advances per step.
    pub fn mailbox_wait_ack(
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        mailbox: CudaDevicePtr,
        initial_seq: u64,
        max_spin_iters: u32,
        seq_offset: u64,
    ) -> Self {
        Self {
            role: PatchNodeRole::MailboxWaitAck,
            layer_idx,
            node_index,
            func,
            grid: (1, 1, 1),
            block: (1, 1, 1),
            shared_mem_bytes: 0,
            payload: PatchPayload::MailboxWaitAck {
                mailbox: mailbox.as_raw(),
                expected_seq: initial_seq,
                max_spin_iters,
                seq_offset,
            },
        }
    }

    /// Registers an `oflo_mailbox_epilogue_merge_f32` node whose `expected_seq` advances per step.
    #[allow(clippy::too_many_arguments)]
    pub fn mailbox_epilogue_merge(
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        mailbox: CudaDevicePtr,
        residual_f32: CudaDevicePtr,
        gpu_hot_f32: CudaDevicePtr,
        dma_staged_f32: CudaDevicePtr,
        shared_f32: CudaDevicePtr,
        cpu_partial_f32: CudaDevicePtr,
        out_f32: CudaDevicePtr,
        total_elems: u32,
        initial_seq: u64,
        wait_in_kernel: u32,
        seq_offset: u64,
    ) -> Self {
        Self {
            role: PatchNodeRole::MailboxEpilogueMerge,
            layer_idx,
            node_index,
            func,
            grid,
            block,
            shared_mem_bytes: 0,
            payload: PatchPayload::MailboxEpilogueMerge {
                mailbox: mailbox.as_raw(),
                residual_f32: residual_f32.as_raw(),
                gpu_hot_f32: gpu_hot_f32.as_raw(),
                dma_staged_f32: dma_staged_f32.as_raw(),
                shared_f32: shared_f32.as_raw(),
                cpu_partial_f32: cpu_partial_f32.as_raw(),
                out_f32: out_f32.as_raw(),
                total_elems,
                expected_seq: initial_seq,
                wait_in_kernel,
                seq_offset,
            },
        }
    }

    /// Registers an `oflo_mailbox_signal_wait_f32` persistent node whose `next_seq` advances per step.
    #[allow(clippy::too_many_arguments)]
    pub fn mailbox_signal_wait(
        layer_idx: u16,
        node_index: usize,
        func: CudaFunction,
        mailbox: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        miss_count: u32,
        initial_seq: u64,
        wait_for_ack: u32,
        max_spin_iters: u32,
        seq_offset: u64,
    ) -> Self {
        Self {
            role: PatchNodeRole::MailboxSignalWait,
            layer_idx,
            node_index,
            func,
            grid: (1, 1, 1),
            block: (1, 1, 1),
            shared_mem_bytes: 0,
            payload: PatchPayload::MailboxSignalWait {
                mailbox: mailbox.as_raw(),
                layer_idx: layer_idx as u32,
                batch_tokens,
                hidden_dim,
                miss_count,
                next_seq: initial_seq,
                wait_for_ack,
                max_spin_iters,
                seq_offset,
            },
        }
    }

    /// Mutates this node's internal descriptor/scalars according to `step` and returns `true`
    /// if any parameter changed and should be pushed via `cuGraphExecKernelNodeSetParams`.
    fn apply_step_patch(&mut self, step: &DecodeStepPatch) -> bool {
        match &mut self.payload {
            PatchPayload::FlashAttn { desc } => {
                let mut changed = false;
                if let Some(kv_len) = step.kv_len {
                    if desc.kv_len != kv_len {
                        desc.kv_len = kv_len;
                        changed = true;
                    }
                }
                if let Some(start_pos) = step.start_pos {
                    if desc.start_pos != start_pos {
                        desc.start_pos = start_pos;
                        changed = true;
                    }
                }
                if let Some(pt) = step.page_table_ptr {
                    if desc.page_table_ptr != pt.as_raw() {
                        desc.page_table_ptr = pt.as_raw();
                        changed = true;
                    }
                }
                if let Some(splits) = step.n_splits {
                    let s = splits.max(1);
                    if desc.n_splits != s {
                        desc.n_splits = s;
                        if self.role == PatchNodeRole::FlashAttnDecodeSplitKv {
                            self.grid.0 = s;
                        }
                        changed = true;
                    }
                }
                changed
            }
            PatchPayload::MailboxWaitAck {
                expected_seq,
                seq_offset,
                ..
            } => {
                if let Some(base) = step.mailbox_base_seq {
                    let target = base.saturating_add(*seq_offset);
                    if *expected_seq != target {
                        *expected_seq = target;
                        return true;
                    }
                }
                false
            }
            PatchPayload::MailboxEpilogueMerge {
                expected_seq,
                seq_offset,
                ..
            } => {
                if let Some(base) = step.mailbox_base_seq {
                    let target = base.saturating_add(*seq_offset);
                    if *expected_seq != target {
                        *expected_seq = target;
                        return true;
                    }
                }
                false
            }
            PatchPayload::MailboxSignalWait {
                next_seq,
                seq_offset,
                ..
            } => {
                if let Some(base) = step.mailbox_base_seq {
                    let target = base.saturating_add(*seq_offset);
                    if *next_seq != target {
                        *next_seq = target;
                        return true;
                    }
                }
                false
            }
            PatchPayload::Gemv { .. } | PatchPayload::Gemm { .. } => false,
        }
    }

    /// Invokes `f` with a stack-built `CudaKernelNodeParams` whose `kernel_params` pointer
    /// array stays valid for the duration of the `cuGraphExecKernelNodeSetParams` call.
    fn with_node_params<R>(&mut self, f: impl FnOnce(&CudaKernelNodeParams) -> R) -> R {
        let build = |params: &mut [*mut c_void]| -> R {
            let knp = CudaKernelNodeParams {
                func: self.func.raw(),
                grid_dim_x: self.grid.0,
                grid_dim_y: self.grid.1,
                grid_dim_z: self.grid.2,
                block_dim_x: self.block.0,
                block_dim_y: self.block.1,
                block_dim_z: self.block.2,
                shared_mem_bytes: self.shared_mem_bytes,
                kernel_params: params.as_mut_ptr(),
                extra: std::ptr::null_mut(),
            };
            f(&knp)
        };

        match &mut self.payload {
            PatchPayload::FlashAttn { desc } => {
                let mut arr = [desc.as_mut() as *mut OfloFlashAttnDesc as *mut c_void];
                build(&mut arr)
            }
            PatchPayload::Gemv { desc } => {
                let mut arr = [desc.as_mut() as *mut OfloGemvDesc as *mut c_void];
                build(&mut arr)
            }
            PatchPayload::Gemm { desc } => {
                let mut arr = [desc.as_mut() as *mut OfloGemmDesc as *mut c_void];
                build(&mut arr)
            }
            PatchPayload::MailboxWaitAck {
                mailbox,
                expected_seq,
                max_spin_iters,
                ..
            } => {
                let mut arr = [
                    mailbox as *mut u64 as *mut c_void,
                    expected_seq as *mut u64 as *mut c_void,
                    max_spin_iters as *mut u32 as *mut c_void,
                ];
                build(&mut arr)
            }
            PatchPayload::MailboxEpilogueMerge {
                mailbox,
                residual_f32,
                gpu_hot_f32,
                dma_staged_f32,
                shared_f32,
                cpu_partial_f32,
                out_f32,
                total_elems,
                expected_seq,
                wait_in_kernel,
                ..
            } => {
                let mut arr = [
                    mailbox as *mut u64 as *mut c_void,
                    residual_f32 as *mut u64 as *mut c_void,
                    gpu_hot_f32 as *mut u64 as *mut c_void,
                    dma_staged_f32 as *mut u64 as *mut c_void,
                    shared_f32 as *mut u64 as *mut c_void,
                    cpu_partial_f32 as *mut u64 as *mut c_void,
                    out_f32 as *mut u64 as *mut c_void,
                    total_elems as *mut u32 as *mut c_void,
                    expected_seq as *mut u64 as *mut c_void,
                    wait_in_kernel as *mut u32 as *mut c_void,
                ];
                build(&mut arr)
            }
            PatchPayload::MailboxSignalWait {
                mailbox,
                layer_idx,
                batch_tokens,
                hidden_dim,
                miss_count,
                next_seq,
                wait_for_ack,
                max_spin_iters,
                ..
            } => {
                let mut arr = [
                    mailbox as *mut u64 as *mut c_void,
                    layer_idx as *mut u32 as *mut c_void,
                    batch_tokens as *mut u32 as *mut c_void,
                    hidden_dim as *mut u32 as *mut c_void,
                    miss_count as *mut u32 as *mut c_void,
                    next_seq as *mut u64 as *mut c_void,
                    wait_for_ack as *mut u32 as *mut c_void,
                    max_spin_iters as *mut u32 as *mut c_void,
                ];
                build(&mut arr)
            }
        }
    }
}

/// Owned instantiated CUDA Graph (`CUgraph` + `CUgraphExec`) with optional dynamic
/// `cuGraphExecKernelNodeSetParams` patch bindings.
pub struct CapturedGraph {
    ctx: Arc<CudaContext>,
    graph: CuGraph,
    exec: CuGraphExec,
    nodes: Vec<CuGraphNode>,
    patch_nodes: Mutex<Vec<PatchableKernelNode>>,
    launch_count: AtomicU64,
    patch_count: AtomicU64,
}

unsafe impl Send for CapturedGraph {}
unsafe impl Sync for CapturedGraph {}

impl CapturedGraph {
    /// Captures all CUDA Driver API work enqueued on `stream` inside `record_fn` into an
    /// executable graph using `cuStreamBeginCapture_v2(THREAD_LOCAL)` + `cuGraphInstantiateWithFlags`.
    pub fn capture<F>(stream: &CudaStream, record_fn: F) -> CudaResult<Self>
    where
        F: FnOnce() -> CudaResult<()>,
    {
        Self::capture_with_patches(stream, || {
            record_fn()?;
            Ok(Vec::new())
        })
    }

    /// Captures a CUDA Graph and attaches a set of dynamically patchable kernel node bindings
    /// (for zero-reinstantiation `kv_len`, `start_pos`, `page_table_ptr`, and `mailbox_seq` updates).
    pub fn capture_with_patches<F>(stream: &CudaStream, record_fn: F) -> CudaResult<Self>
    where
        F: FnOnce() -> CudaResult<Vec<PatchableKernelNode>>,
    {
        let ctx = Arc::clone(stream.context());
        ctx.make_current()?;

        ctx.driver().check("cuStreamBeginCapture_v2", unsafe {
            (ctx.driver().cu_stream_begin_capture_v2)(
                stream.raw().as_raw(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })?;

        let record_res = record_fn();

        let mut graph: CuGraph = std::ptr::null_mut();
        let end_code =
            unsafe { (ctx.driver().cu_stream_end_capture)(stream.raw().as_raw(), &mut graph) };

        let patch_nodes = match record_res {
            Ok(p) => p,
            Err(err) => {
                if !graph.is_null() {
                    let _ = unsafe { (ctx.driver().cu_graph_destroy)(graph) };
                }
                return Err(err);
            }
        };
        ctx.driver().check("cuStreamEndCapture", end_code)?;

        let mut exec: CuGraphExec = std::ptr::null_mut();
        if let Err(e) = ctx.driver().check("cuGraphInstantiateWithFlags", unsafe {
            (ctx.driver().cu_graph_instantiate_with_flags)(&mut exec, graph, 0)
        }) {
            let _ = unsafe { (ctx.driver().cu_graph_destroy)(graph) };
            return Err(e);
        }

        // Enumerate captured graph nodes so parameter patching can target nodes by index.
        let mut num_nodes: usize = 0;
        let _ = unsafe {
            (ctx.driver().cu_graph_get_nodes)(graph, std::ptr::null_mut(), &mut num_nodes)
        };
        let mut nodes = vec![std::ptr::null_mut(); num_nodes];
        if num_nodes > 0 {
            let _ = unsafe {
                (ctx.driver().cu_graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut num_nodes)
            };
            nodes.truncate(num_nodes);
        }

        for p in &patch_nodes {
            if p.node_index >= nodes.len() {
                let _ = unsafe { (ctx.driver().cu_graph_exec_destroy)(exec) };
                let _ = unsafe { (ctx.driver().cu_graph_destroy)(graph) };
                return Err(CudaError::InvalidArgument(format!(
                    "patch node_index {} out of bounds for captured graph with {} nodes",
                    p.node_index,
                    nodes.len()
                )));
            }
        }

        Ok(Self {
            ctx,
            graph,
            exec,
            nodes,
            patch_nodes: Mutex::new(patch_nodes),
            launch_count: AtomicU64::new(0),
            patch_count: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn patchable_node_count(&self) -> usize {
        self.patch_nodes.lock().len()
    }

    #[inline]
    pub fn launch_count(&self) -> u64 {
        self.launch_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn patch_count(&self) -> u64 {
        self.patch_count.load(Ordering::Relaxed)
    }

    /// Registers an additional patchable kernel node after capture.
    pub fn register_patch_node(&self, patch_node: PatchableKernelNode) -> CudaResult<()> {
        if patch_node.node_index >= self.nodes.len() {
            return Err(CudaError::InvalidArgument(format!(
                "patch node_index {} out of bounds (len {})",
                patch_node.node_index,
                self.nodes.len()
            )));
        }
        self.patch_nodes.lock().push(patch_node);
        Ok(())
    }

    /// Replays the captured graph on `stream` with one single `cuGraphLaunch`.
    pub fn launch(&self, stream: &CudaStream) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuGraphLaunch", unsafe {
            (self.ctx.driver().cu_graph_launch)(self.exec, stream.raw().as_raw())
        })?;
        self.launch_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Applies per-step dynamic parameter patches (`kv_len`, `start_pos`, `page_table_ptr`,
    /// `n_splits`, `mailbox_base_seq`) to all matching registered kernel nodes via
    /// `cuGraphExecKernelNodeSetParams` (zero graph teardown or re-instantiation).
    /// Returns the number of kernel nodes updated.
    pub fn patch_step(&self, step: &DecodeStepPatch) -> CudaResult<usize> {
        let mut nodes = self.patch_nodes.lock();
        if nodes.is_empty() {
            return Ok(0);
        }
        self.ctx.make_current()?;
        let drv = self.ctx.driver();
        let mut updated = 0usize;
        for entry in nodes.iter_mut() {
            if !entry.apply_step_patch(step) {
                continue;
            }
            let raw_node = self.nodes[entry.node_index];
            let code = entry.with_node_params(|knp| unsafe {
                (drv.cu_graph_exec_kernel_node_set_params)(self.exec, raw_node, knp)
            });
            drv.check("cuGraphExecKernelNodeSetParams", code)?;
            updated += 1;
        }
        if updated > 0 {
            self.patch_count.fetch_add(updated as u64, Ordering::Relaxed);
        }
        Ok(updated)
    }

    /// Convenience helper: patches dynamic step parameters in-place and immediately launches
    /// the graph on `stream` in one call.
    pub fn patch_and_launch(&self, step: &DecodeStepPatch, stream: &CudaStream) -> CudaResult<usize> {
        let updated = self.patch_step(step)?;
        self.launch(stream)?;
        Ok(updated)
    }

    /// Updates a registered GEMV descriptor node's pointers/scale in-place.
    pub fn patch_gemv_node(
        &self,
        layer_idx: u16,
        node_index: usize,
        mutate_fn: impl FnOnce(&mut OfloGemvDesc),
    ) -> CudaResult<bool> {
        let mut nodes = self.patch_nodes.lock();
        let Some(entry) = nodes
            .iter_mut()
            .find(|n| n.layer_idx == layer_idx && n.node_index == node_index)
        else {
            return Ok(false);
        };
        if let PatchPayload::Gemv { desc } = &mut entry.payload {
            mutate_fn(desc);
        } else {
            return Err(CudaError::InvalidArgument(format!(
                "node_index {node_index} is not a GemvDesc patch node"
            )));
        }
        self.ctx.make_current()?;
        let drv = self.ctx.driver();
        let raw_node = self.nodes[entry.node_index];
        let code = entry.with_node_params(|knp| unsafe {
            (drv.cu_graph_exec_kernel_node_set_params)(self.exec, raw_node, knp)
        });
        drv.check("cuGraphExecKernelNodeSetParams(Gemv)", code)?;
        self.patch_count.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Updates a registered GEMM / batched-GEMV descriptor node in-place.
    pub fn patch_gemm_node(
        &self,
        layer_idx: u16,
        node_index: usize,
        mutate_fn: impl FnOnce(&mut OfloGemmDesc),
    ) -> CudaResult<bool> {
        let mut nodes = self.patch_nodes.lock();
        let Some(entry) = nodes
            .iter_mut()
            .find(|n| n.layer_idx == layer_idx && n.node_index == node_index)
        else {
            return Ok(false);
        };
        if let PatchPayload::Gemm { desc } = &mut entry.payload {
            mutate_fn(desc);
        } else {
            return Err(CudaError::InvalidArgument(format!(
                "node_index {node_index} is not a GemmDesc patch node"
            )));
        }
        self.ctx.make_current()?;
        let drv = self.ctx.driver();
        let raw_node = self.nodes[entry.node_index];
        let code = entry.with_node_params(|knp| unsafe {
            (drv.cu_graph_exec_kernel_node_set_params)(self.exec, raw_node, knp)
        });
        drv.check("cuGraphExecKernelNodeSetParams(Gemm)", code)?;
        self.patch_count.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Updates kernel launch parameters for captured kernel node `node_index` in-place
    /// without tearing down or re-instantiating the graph (`cuGraphExecKernelNodeSetParams`).
    ///
    /// # Safety
    /// `params` must match the exact parameter layout of the kernel node at `node_index`.
    pub unsafe fn update_kernel_node_params(
        &self,
        node_index: usize,
        params: &CudaKernelNodeParams,
    ) -> CudaResult<()> {
        let &node = self.nodes.get(node_index).ok_or_else(|| {
            CudaError::InvalidArgument(format!(
                "graph node_index {} out of bounds (len {})",
                node_index,
                self.nodes.len()
            ))
        })?;
        self.ctx.make_current()?;
        self.ctx.driver().check("cuGraphExecKernelNodeSetParams", {
            (self.ctx.driver().cu_graph_exec_kernel_node_set_params)(self.exec, node, params)
        })?;
        self.patch_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        if !self.exec.is_null() {
            let _ = unsafe { (self.ctx.driver().cu_graph_exec_destroy)(self.exec) };
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            let _ = unsafe { (self.ctx.driver().cu_graph_destroy)(self.graph) };
            self.graph = std::ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphBucketKey {
    pub plan_id: u64,
    pub batch_m: u32,
}

impl GraphBucketKey {
    /// Constructs a decode graph key snapping `batch_m` into `{1, 2, 4, 8}`.
    #[inline]
    pub const fn for_decode_step(plan_id: u64, batch_m: u32) -> Option<Self> {
        match snap_batch_bucket(batch_m) {
            Some(b) => Some(Self { plan_id, batch_m: b }),
            None => None,
        }
    }

    /// Mixes a layer/segment ID into a base `plan_id` to build a per-segment decode key.
    #[inline]
    pub const fn for_layer_segment(base_plan_id: u64, segment_idx: u16, batch_m: u32) -> Option<Self> {
        let mixed = base_plan_id ^ ((segment_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self::for_decode_step(mixed, batch_m)
    }
}

/// Snapshot telemetry for [`CudaGraphBucketCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphCacheStats {
    pub entries: usize,
    pub max_entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct LruGraphEntry {
    graph: Arc<CapturedGraph>,
    last_used_tick: AtomicU64,
}

/// Thread-safe bounded LRU CUDA Graph cache (`m in {1, 2, 4, 8}`).
///
/// Automatically evicts the least-recently-used `CUgraphExec` when capacity is reached,
/// preventing unbounded driver graph memory growth across MoE residency plan changes.
pub struct CudaGraphBucketCache {
    buckets: RwLock<HashMap<GraphBucketKey, LruGraphEntry>>,
    max_entries: usize,
    clock: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl CudaGraphBucketCache {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_GRAPH_CACHE_CAPACITY)
    }

    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            buckets: RwLock::new(HashMap::new()),
            max_entries: max_entries.max(1),
            clock: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    pub fn get(&self, key: GraphBucketKey) -> Option<Arc<CapturedGraph>> {
        let guard = self.buckets.read();
        if let Some(entry) = guard.get(&key) {
            entry.last_used_tick.store(self.next_tick(), Ordering::Relaxed);
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(Arc::clone(&entry.graph))
        } else {
            None
        }
    }

    pub fn get_or_capture<F>(
        &self,
        key: GraphBucketKey,
        stream: &CudaStream,
        record_fn: F,
    ) -> CudaResult<Arc<CapturedGraph>>
    where
        F: FnOnce() -> CudaResult<()>,
    {
        self.get_or_capture_with_patches(key, stream, || {
            record_fn()?;
            Ok(Vec::new())
        })
    }

    /// Looks up `key` (updating LRU recency on hit), or captures a new graph with dynamic
    /// patch bindings, inserting into the bounded LRU cache and evicting the oldest entry if full.
    pub fn get_or_capture_with_patches<F>(
        &self,
        key: GraphBucketKey,
        stream: &CudaStream,
        record_fn: F,
    ) -> CudaResult<Arc<CapturedGraph>>
    where
        F: FnOnce() -> CudaResult<Vec<PatchableKernelNode>>,
    {
        if let Some(existing) = self.get(key) {
            return Ok(existing);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let captured = Arc::new(CapturedGraph::capture_with_patches(stream, record_fn)?);
        let tick = self.next_tick();

        let mut map = self.buckets.write();
        if !map.contains_key(&key) && map.len() >= self.max_entries {
            if let Some((&victim_key, _)) = map
                .iter()
                .min_by_key(|(_, v)| v.last_used_tick.load(Ordering::Relaxed))
            {
                map.remove(&victim_key);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        map.insert(
            key,
            LruGraphEntry {
                graph: Arc::clone(&captured),
                last_used_tick: AtomicU64::new(tick),
            },
        );
        Ok(captured)
    }

    /// Convenience bucketed lookup/capture snapping `batch_m` into `{1, 2, 4, 8}`.
    pub fn get_or_capture_bucketed<F>(
        &self,
        plan_id: u64,
        batch_m: u32,
        stream: &CudaStream,
        record_fn: F,
    ) -> CudaResult<Arc<CapturedGraph>>
    where
        F: FnOnce(u32) -> CudaResult<Vec<PatchableKernelNode>>,
    {
        let key = GraphBucketKey::for_decode_step(plan_id, batch_m).ok_or_else(|| {
            CudaError::InvalidArgument(format!(
                "batch_m={batch_m} outside CUDA Graph decode buckets {:?}",
                GRAPH_BATCH_BUCKETS
            ))
        })?;
        self.get_or_capture_with_patches(key, stream, || record_fn(key.batch_m))
    }

    /// Evicts only cached graphs matching `plan_id` (leaving other residency plans hot).
    pub fn invalidate_plan(&self, plan_id: u64) -> usize {
        let mut map = self.buckets.write();
        let before = map.len();
        map.retain(|k, _| k.plan_id != plan_id);
        before - map.len()
    }

    pub fn invalidate_all(&self) {
        self.buckets.write().clear();
    }

    pub fn len(&self) -> usize {
        self.buckets.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn stats(&self) -> GraphCacheStats {
        GraphCacheStats {
            entries: self.buckets.read().len(),
            max_entries: self.max_entries,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

impl Default for CudaGraphBucketCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::OfloKvDtype;

    #[test]
    fn test_graph_batch_bucket_snapping() {
        assert_eq!(snap_batch_bucket(0), None);
        assert_eq!(snap_batch_bucket(1), Some(1));
        assert_eq!(snap_batch_bucket(2), Some(2));
        assert_eq!(snap_batch_bucket(3), Some(4));
        assert_eq!(snap_batch_bucket(4), Some(4));
        assert_eq!(snap_batch_bucket(5), Some(8));
        assert_eq!(snap_batch_bucket(8), Some(8));
        assert_eq!(snap_batch_bucket(9), None);

        let k1 = GraphBucketKey::for_decode_step(42, 3).unwrap();
        assert_eq!(k1, GraphBucketKey { plan_id: 42, batch_m: 4 });
        let s0 = GraphBucketKey::for_layer_segment(42, 0, 1).unwrap();
        let s1 = GraphBucketKey::for_layer_segment(42, 1, 1).unwrap();
        assert_ne!(s0.plan_id, s1.plan_id);
    }

    #[test]
    fn test_decode_step_patch_updates_flash_attn_and_mailbox_seq_in_place() {
        // Pure-CPU unit test of PatchableKernelNode descriptor mutation & param array assembly.
        let dummy_fn = unsafe { std::mem::transmute::<usize, CudaFunction>(0x1000usize) };
        let desc = OfloFlashAttnDesc {
            q_ptr: 0x100,
            k_cache_ptr: 0x200,
            v_cache_ptr: 0x300,
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: 0x400,
            out_ptr: 0x500,
            split_partial_o_ptr: 0x600,
            split_partial_lse_ptr: 0x700,
            q_len: 1,
            kv_len: 16,
            start_pos: 15,
            n_head: 16,
            n_kv: 2,
            head_dim: 256,
            page_tokens: 16,
            n_splits: 2,
            sliding_window: 0,
            scale: 0.0625,
            logit_softcap: 0.0,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        let mut fa = PatchableKernelNode::flash_attn(
            PatchNodeRole::FlashAttnDecodeSplitKv,
            3,
            0,
            dummy_fn,
            (2, 16, 1),
            (256, 1, 1),
            desc,
        );
        let mut mb = PatchableKernelNode::mailbox_wait_ack(
            3,
            1,
            dummy_fn,
            CudaDevicePtr(0x9000),
            1,
            0,
            7,
        );

        let step = DecodeStepPatch {
            kv_len: Some(1025),
            start_pos: Some(1024),
            page_table_ptr: Some(CudaDevicePtr(0x4400)),
            n_splits: Some(8),
            mailbox_base_seq: Some(100),
        };
        assert!(fa.apply_step_patch(&step));
        assert!(mb.apply_step_patch(&step));
        // Re-applying identical step is a zero-op (no redundant cuGraphExecKernelNodeSetParams!)
        assert!(!fa.apply_step_patch(&step));
        assert!(!mb.apply_step_patch(&step));

        assert_eq!(fa.grid.0, 8, "Split-KV grid.x must track n_splits");
        fa.with_node_params(|knp| {
            assert_eq!(knp.grid_dim_x, 8);
            assert!(!knp.kernel_params.is_null());
        });
        if let PatchPayload::MailboxWaitAck { expected_seq, .. } = mb.payload {
            assert_eq!(expected_seq, 107);
        } else {
            panic!("expected MailboxWaitAck");
        }
    }
}
