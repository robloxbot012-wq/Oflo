//! Bucketed CUDA Graph capture (`m in {1, 2, 4, 8}`) and zero-reinstantiation replay.
//!
//! Eliminates Windows WDDM ~4.2 ms/tok per-op kernel launch overhead by capturing whole
//! decode layers / steps via `cuStreamBeginCapture_v2` + `cuGraphInstantiateWithFlags`
//! and replaying via a single `cuGraphLaunch`.

use crate::driver::{
    CuGraph, CuGraphExec, CuGraphNode, CudaContext, CudaError, CudaKernelNodeParams, CudaResult,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::streams::CudaStream;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;

/// Owned instantiated CUDA Graph (`CUgraph` + `CUgraphExec`).
pub struct CapturedGraph {
    ctx: Arc<CudaContext>,
    graph: CuGraph,
    exec: CuGraphExec,
    nodes: Vec<CuGraphNode>,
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
        let end_code = unsafe { (ctx.driver().cu_stream_end_capture)(stream.raw().as_raw(), &mut graph) };

        if let Err(err) = record_res {
            if !graph.is_null() {
                let _ = unsafe { (ctx.driver().cu_graph_destroy)(graph) };
            }
            return Err(err);
        }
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
        let _ = unsafe { (ctx.driver().cu_graph_get_nodes)(graph, std::ptr::null_mut(), &mut num_nodes) };
        let mut nodes = vec![std::ptr::null_mut(); num_nodes];
        if num_nodes > 0 {
            let _ = unsafe { (ctx.driver().cu_graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut num_nodes) };
            nodes.truncate(num_nodes);
        }

        Ok(Self {
            ctx,
            graph,
            exec,
            nodes,
        })
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Replays the captured graph on `stream` with one single `cuGraphLaunch`.
    pub fn launch(&self, stream: &CudaStream) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuGraphLaunch", unsafe {
            (self.ctx.driver().cu_graph_launch)(self.exec, stream.raw().as_raw())
        })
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
        })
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

/// Thread-safe bucketed CUDA Graph cache (`m in {1, 2, 4, 8}`).
pub struct CudaGraphBucketCache {
    buckets: RwLock<HashMap<GraphBucketKey, Arc<CapturedGraph>>>,
}

impl CudaGraphBucketCache {
    pub fn new() -> Self {
        Self {
            buckets: RwLock::new(HashMap::new()),
        }
    }

    pub fn get(&self, key: GraphBucketKey) -> Option<Arc<CapturedGraph>> {
        self.buckets.read().get(&key).cloned()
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
        if let Some(existing) = self.get(key) {
            return Ok(existing);
        }
        let captured = Arc::new(CapturedGraph::capture(stream, record_fn)?);
        self.buckets.write().insert(key, Arc::clone(&captured));
        Ok(captured)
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
}

impl Default for CudaGraphBucketCache {
    fn default() -> Self {
        Self::new()
    }
}
