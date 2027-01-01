//! Dynamic CUDA Driver API loader (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux).
//!
//! Zero `cudart`, `cublas`, `llama`, or `ggml` linkage or runtime dependency.

use crate::abi::{CuStreamAttrValue, CudaDevicePtr, OfloArchFamily};
use crate::caps::{detect_host_cpu_track, ExecutionTrack};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use thiserror::Error;

pub type CuResult = i32;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuGraphNode = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: CuResult = 3;
pub const CUDA_ERROR_DEINITIALIZED: CuResult = 4;
pub const CUDA_ERROR_DEVICE_UNAVAILABLE: CuResult = 46;
pub const CUDA_ERROR_NO_DEVICE: CuResult = 100;
pub const CUDA_ERROR_INVALID_CONTEXT: CuResult = 201;
pub const CUDA_ERROR_ECC_UNCORRECTABLE: CuResult = 214;
pub const CUDA_ERROR_OPERATING_SYSTEM: CuResult = 304;
pub const CUDA_ERROR_NOT_READY: CuResult = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: CuResult = 700;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: CuResult = 702;
pub const CUDA_ERROR_CONTEXT_IS_DESTROYED: CuResult = 709;
pub const CUDA_ERROR_ASSERT: CuResult = 710;
pub const CUDA_ERROR_HARDWARE_STACK_ERROR: CuResult = 714;
pub const CUDA_ERROR_LAUNCH_FAILED: CuResult = 719;
pub const CUDA_ERROR_SYSTEM_NOT_READY: CuResult = 802;
pub const CUDA_ERROR_SYSTEM_DRIVER_MISMATCH: CuResult = 803;

// Context flags
pub const CU_CTX_SCHED_AUTO: c_uint = 0x00;
pub const CU_CTX_SCHED_SPIN: c_uint = 0x01;
pub const CU_CTX_SCHED_YIELD: c_uint = 0x02;
pub const CU_CTX_MAP_HOST: c_uint = 0x08;

// Host pinned memory allocation flags
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
/// FORBIDDEN for CudaMailboxControlBlock — AMD Ryzen 9800X3D spin-polls req_seq!
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;

// Stream & event flags
pub const CU_STREAM_DEFAULT: c_uint = 0x00;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_EVENT_DEFAULT: c_uint = 0x00;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;

// Function attributes (`cuFuncSetAttribute`)
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

// Device attributes
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: c_int = 41;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE: c_int = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;

// L2 cache persistence limits & stream access policy window
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: u32 = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: u32 = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: u32 = 2;

// Module JIT options (`cuModuleLoadDataEx`)
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

// Graph capture & instantiation
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH: u64 = 0x01;

/// Exact CUDA Driver API `CUDA_KERNEL_NODE_PARAMS` for `cuGraphExecKernelNodeSetParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaKernelNodeParams {
    pub func: CuFunction,
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
}

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("failed to load CUDA driver library ({lib_name}): {message}")]
    LibraryLoad { lib_name: String, message: String },

    #[error("missing CUDA Driver API symbol `{symbol}`: {message}")]
    MissingSymbol { symbol: String, message: String },

    #[error("CUDA Driver API `{op}` failed with code {code} ({name}): {detail}")]
    Driver {
        op: &'static str,
        code: CuResult,
        name: String,
        detail: String,
    },

    #[error("unsupported CUDA compute capability {major}.{minor} on device `{name}`")]
    UnsupportedArch {
        major: i32,
        minor: i32,
        name: String,
    },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("fatbin load error: {0}")]
    Fatbin(String),

    #[error("kernel `{0}` not found in loaded fatbin modules")]
    MissingKernel(String),

    #[error("VRAM budget exceeded: requested {requested} bytes, available {available} bytes")]
    BudgetExceeded { requested: usize, available: usize },
}

pub type CudaResult<T> = Result<T, CudaError>;

impl CudaError {
    /// Returns the raw CUDA Driver API `CUresult` code if this is a [`CudaError::Driver`].
    #[inline]
    pub const fn driver_code(&self) -> Option<CuResult> {
        match self {
            Self::Driver { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// True if the GPU context or hardware entered an unrecoverable device-lost / sticky fault state.
    #[inline]
    pub const fn is_device_lost(&self) -> bool {
        matches!(
            self.driver_code(),
            Some(
                CUDA_ERROR_DEINITIALIZED
                    | CUDA_ERROR_DEVICE_UNAVAILABLE
                    | CUDA_ERROR_INVALID_CONTEXT
                    | CUDA_ERROR_ECC_UNCORRECTABLE
                    | CUDA_ERROR_OPERATING_SYSTEM
                    | CUDA_ERROR_ILLEGAL_ADDRESS
                    | CUDA_ERROR_CONTEXT_IS_DESTROYED
                    | CUDA_ERROR_ASSERT
                    | CUDA_ERROR_HARDWARE_STACK_ERROR
                    | CUDA_ERROR_LAUNCH_FAILED
            )
        )
    }

    /// True if this error represents CUDA VRAM / pinned host memory exhaustion.
    #[inline]
    pub const fn is_oom(&self) -> bool {
        matches!(
            self,
            Self::BudgetExceeded { .. }
                | Self::Driver {
                    code: CUDA_ERROR_OUT_OF_MEMORY,
                    ..
                }
        )
    }

    /// True if the CUDA driver or device could not be initialized.
    #[inline]
    pub const fn is_driver_init_failure(&self) -> bool {
        matches!(
            self,
            Self::LibraryLoad { .. }
                | Self::MissingSymbol { .. }
                | Self::UnsupportedArch { .. }
                | Self::Driver {
                    code: CUDA_ERROR_NO_DEVICE
                        | CUDA_ERROR_NOT_INITIALIZED
                        | CUDA_ERROR_SYSTEM_DRIVER_MISMATCH
                        | CUDA_ERROR_SYSTEM_NOT_READY,
                    ..
                }
        )
    }

    /// True if the error may succeed on a bounded retry with backoff (e.g. transient WDDM/VRAM
    /// contention or stream/driver busy). Permanent and device-lost errors are NEVER retried.
    #[inline]
    pub const fn is_transient(&self) -> bool {
        matches!(
            self.driver_code(),
            Some(
                CUDA_ERROR_OUT_OF_MEMORY
                    | CUDA_ERROR_NOT_READY
                    | CUDA_ERROR_LAUNCH_TIMEOUT
                    | CUDA_ERROR_SYSTEM_NOT_READY
            )
        )
    }

    /// True if encountering this unrecovered error should trigger graceful CUDA-to-CPU fallback.
    #[inline]
    pub const fn requires_cpu_fallback(&self) -> bool {
        self.is_device_lost() || self.is_driver_init_failure() || self.is_oom()
    }
}

/// Bounded exponential-backoff retry policy for transient CUDA stream and allocation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaRetryPolicy {
    pub max_attempts: u32,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    pub backoff_multiplier: u32,
}

impl Default for CudaRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(160),
            backoff_multiplier: 2,
        }
    }
}

impl CudaRetryPolicy {
    /// Executes `op`, retrying ONLY transient [`CudaError`]s up to `max_attempts` with bounded
    /// exponential backoff. Zero overhead on the `Ok` fast path.
    pub fn retry<T, F>(&self, op_name: &'static str, mut op: F) -> CudaResult<T>
    where
        F: FnMut() -> CudaResult<T>,
    {
        let attempts = self.max_attempts.max(1);
        let mult = self.backoff_multiplier.max(1);
        let mut delay = self.initial_backoff;

        for attempt in 1..=attempts {
            match op() {
                Ok(val) => return Ok(val),
                Err(err) => {
                    if attempt >= attempts || !err.is_transient() {
                        return Err(err);
                    }
                    tracing::warn!(
                        op = op_name,
                        attempt,
                        max_attempts = attempts,
                        backoff_ms = delay.as_millis() as u64,
                        error = %err,
                        "transient CUDA error; retrying with bounded backoff"
                    );
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                    }
                    delay = delay.saturating_mul(mult).min(self.max_backoff);
                }
            }
        }
        unreachable!("attempts >= 1 always returns inside loop")
    }
}

/// Diagnostic snapshot of [`CudaHealthState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaHealthSnapshot {
    pub cuda_healthy: bool,
    pub fallback_track: ExecutionTrack,
    pub fallback_transitions: u64,
    pub last_fatal_code: Option<CuResult>,
    pub fallback_reason: Option<String>,
}

/// Thread-safe CUDA health monitor that gracefully degrades execution to CPU (`CpuAvx512`/`CpuAvx2`)
/// on device-lost, driver-init failure, or unrecoverable CUDA OOM without panicking.
pub struct CudaHealthState {
    cpu_fallback_active: AtomicBool,
    fallback_transitions: AtomicU64,
    last_fatal_code: AtomicI32,
    fallback_track: ExecutionTrack,
    fallback_reason: Mutex<Option<String>>,
}

impl Default for CudaHealthState {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaHealthState {
    pub fn new() -> Self {
        Self {
            cpu_fallback_active: AtomicBool::new(false),
            fallback_transitions: AtomicU64::new(0),
            last_fatal_code: AtomicI32::new(CUDA_SUCCESS),
            fallback_track: detect_host_cpu_track(),
            fallback_reason: Mutex::new(None),
        }
    }

    #[inline]
    pub fn is_cuda_healthy(&self) -> bool {
        !self.cpu_fallback_active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn fallback_track(&self) -> ExecutionTrack {
        self.fallback_track
    }

    /// Transitions this runtime into graceful CPU fallback mode (idempotent).
    pub fn trip_cpu_fallback(&self, reason: impl Into<String>, code: Option<CuResult>) {
        let reason_str = reason.into();
        let was_active = self.cpu_fallback_active.swap(true, Ordering::AcqRel);
        if let Some(c) = code {
            self.last_fatal_code.store(c, Ordering::Release);
        }
        if !was_active {
            self.fallback_transitions.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.fallback_reason.lock() {
                *guard = Some(reason_str.clone());
            }
            tracing::error!(
                fallback_track = self.fallback_track.as_str(),
                cuda_code = ?code,
                reason = %reason_str,
                "CUDA unrecoverable fault detected; degrading gracefully to CPU execution"
            );
        }
    }

    /// Observes a [`CudaResult`] and automatically trips CPU fallback if the error is fatal
    /// (device-lost, driver-init failure, or unrecoverable CUDA OOM).
    #[inline]
    pub fn observe_result<T>(&self, res: CudaResult<T>) -> CudaResult<T> {
        if let Err(ref err) = res {
            if err.requires_cpu_fallback() {
                self.trip_cpu_fallback(err.to_string(), err.driver_code());
            }
        }
        res
    }

    pub fn snapshot(&self) -> CudaHealthSnapshot {
        let code = self.last_fatal_code.load(Ordering::Acquire);
        let reason = self
            .fallback_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        CudaHealthSnapshot {
            cuda_healthy: self.is_cuda_healthy(),
            fallback_track: self.fallback_track,
            fallback_transitions: self.fallback_transitions.load(Ordering::Relaxed),
            last_fatal_code: if code == CUDA_SUCCESS { None } else { Some(code) },
            fallback_reason: reason,
        }
    }
}

// Raw function pointer signatures (exact CUDA Driver API C ABI)
type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuGetErrorName = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;

type FnCuCtxCreateV2 = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuCtxDestroyV2 = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;
type FnCuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CuResult;

type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type FnCuMemAllocV2 = unsafe extern "C" fn(*mut u64, usize) -> CuResult;
type FnCuMemFreeV2 = unsafe extern "C" fn(u64) -> CuResult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemHostGetDevicePointerV2 =
    unsafe extern "C" fn(*mut u64, *mut c_void, c_uint) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(u64, u8, usize, CuStream) -> CuResult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(u64, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, u64, usize) -> CuResult;
type FnCuMemcpyHtoDAsyncV2 = unsafe extern "C" fn(u64, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsyncV2 = unsafe extern "C" fn(*mut c_void, u64, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsyncV2 = unsafe extern "C" fn(u64, u64, usize, CuStream) -> CuResult;

type FnCuModuleLoad = unsafe extern "C" fn(*mut CuModule, *const c_char) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;

type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamCreateWithPriority = unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult;
type FnCuStreamDestroyV2 = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuStreamSetAttribute =
    unsafe extern "C" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult;

type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroyV2 = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventQuery = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;

type FnCuStreamBeginCaptureV2 = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphGetNodes =
    unsafe extern "C" fn(CuGraph, *mut CuGraphNode, *mut usize) -> CuResult;
type FnCuGraphExecKernelNodeSetParams =
    unsafe extern "C" fn(CuGraphExec, CuGraphNode, *const CudaKernelNodeParams) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;

/// Dynamically loaded CUDA Driver API table backed by `nvcuda.dll` / `libcuda.so.1`.
pub struct CudaDriver {
    _lib: Library,
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: FnCuDriverGetVersion,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_total_mem_v2: FnCuDeviceTotalMem,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_get_error_name: FnCuGetErrorName,
    pub cu_get_error_string: FnCuGetErrorString,

    pub cu_ctx_create_v2: FnCuCtxCreateV2,
    pub cu_ctx_destroy_v2: FnCuCtxDestroyV2,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
    pub cu_ctx_set_limit: FnCuCtxSetLimit,

    pub cu_mem_get_info_v2: FnCuMemGetInfoV2,
    pub cu_mem_alloc_v2: FnCuMemAllocV2,
    pub cu_mem_free_v2: FnCuMemFreeV2,
    pub cu_mem_host_alloc: FnCuMemHostAlloc,
    pub cu_mem_free_host: FnCuMemFreeHost,
    pub cu_mem_host_get_device_pointer_v2: FnCuMemHostGetDevicePointerV2,
    pub cu_memset_d8_async: FnCuMemsetD8Async,
    pub cu_memcpy_htod_v2: FnCuMemcpyHtoDV2,
    pub cu_memcpy_dtoh_v2: FnCuMemcpyDtoHV2,
    pub cu_memcpy_htod_async_v2: FnCuMemcpyHtoDAsyncV2,
    pub cu_memcpy_dtoh_async_v2: FnCuMemcpyDtoHAsyncV2,
    pub cu_memcpy_dtod_async_v2: FnCuMemcpyDtoDAsyncV2,

    pub cu_module_load: FnCuModuleLoad,
    pub cu_module_load_data_ex: FnCuModuleLoadDataEx,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_func_set_attribute: FnCuFuncSetAttribute,
    pub cu_launch_kernel: FnCuLaunchKernel,

    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_create_with_priority: FnCuStreamCreateWithPriority,
    pub cu_stream_destroy_v2: FnCuStreamDestroyV2,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_wait_event: FnCuStreamWaitEvent,
    pub cu_stream_set_attribute: FnCuStreamSetAttribute,

    pub cu_event_create: FnCuEventCreate,
    pub cu_event_destroy_v2: FnCuEventDestroyV2,
    pub cu_event_record: FnCuEventRecord,
    pub cu_event_synchronize: FnCuEventSynchronize,
    pub cu_event_query: FnCuEventQuery,
    pub cu_event_elapsed_time: FnCuEventElapsedTime,

    pub cu_stream_begin_capture_v2: FnCuStreamBeginCaptureV2,
    pub cu_stream_end_capture: FnCuStreamEndCapture,
    pub cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    pub cu_graph_launch: FnCuGraphLaunch,
    pub cu_graph_get_nodes: FnCuGraphGetNodes,
    pub cu_graph_exec_kernel_node_set_params: FnCuGraphExecKernelNodeSetParams,
    pub cu_graph_exec_destroy: FnCuGraphExecDestroy,
    pub cu_graph_destroy: FnCuGraphDestroy,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &'static [u8]) -> CudaResult<T> {
    let sym = lib.get::<T>(name).map_err(|e| CudaError::MissingSymbol {
        symbol: String::from_utf8_lossy(name).trim_end_matches('\0').to_string(),
        message: e.to_string(),
    })?;
    Ok(*sym)
}

fn open_driver_library() -> CudaResult<Library> {
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &["nvcuda.dll"];
    #[cfg(not(target_os = "windows"))]
    let candidates: &[&str] = &["libcuda.so.1", "libcuda.so"];

    let mut last_err = String::new();
    for &name in candidates {
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(CudaError::LibraryLoad {
        lib_name: candidates.join(", "),
        message: last_err,
    })
}

static GLOBAL_DRIVER: OnceLock<Result<Arc<CudaDriver>, String>> = OnceLock::new();

impl CudaDriver {
    /// Returns the process-wide dynamically loaded CUDA Driver API singleton (`cuInit(0)` called once).
    pub fn global() -> CudaResult<Arc<Self>> {
        let init_res = GLOBAL_DRIVER.get_or_init(|| Self::load_and_init().map_err(|e| e.to_string()));
        match init_res {
            Ok(drv) => Ok(Arc::clone(drv)),
            Err(msg) => Err(CudaError::LibraryLoad {
                lib_name: "nvcuda.dll / libcuda.so.1".to_string(),
                message: msg.clone(),
            }),
        }
    }

    fn load_and_init() -> CudaResult<Arc<Self>> {
        let lib = open_driver_library()?;
        let driver = unsafe {
            Self {
                cu_init: load_sym(&lib, b"cuInit\0")?,
                cu_driver_get_version: load_sym(&lib, b"cuDriverGetVersion\0")?,
                cu_device_get_count: load_sym(&lib, b"cuDeviceGetCount\0")?,
                cu_device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                cu_device_get_name: load_sym(&lib, b"cuDeviceGetName\0")?,
                cu_device_total_mem_v2: load_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                cu_device_get_attribute: load_sym(&lib, b"cuDeviceGetAttribute\0")?,
                cu_get_error_name: load_sym(&lib, b"cuGetErrorName\0")?,
                cu_get_error_string: load_sym(&lib, b"cuGetErrorString\0")?,

                cu_ctx_create_v2: load_sym(&lib, b"cuCtxCreate_v2\0")?,
                cu_ctx_destroy_v2: load_sym(&lib, b"cuCtxDestroy_v2\0")?,
                cu_ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0")?,
                cu_ctx_synchronize: load_sym(&lib, b"cuCtxSynchronize\0")?,
                cu_ctx_set_limit: load_sym(&lib, b"cuCtxSetLimit\0")?,

                cu_mem_get_info_v2: load_sym(&lib, b"cuMemGetInfo_v2\0")?,
                cu_mem_alloc_v2: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free_v2: load_sym(&lib, b"cuMemFree_v2\0")?,
                cu_mem_host_alloc: load_sym(&lib, b"cuMemHostAlloc\0")?,
                cu_mem_free_host: load_sym(&lib, b"cuMemFreeHost\0")?,
                cu_mem_host_get_device_pointer_v2: load_sym(&lib, b"cuMemHostGetDevicePointer_v2\0")?,
                cu_memset_d8_async: load_sym(&lib, b"cuMemsetD8Async\0")?,
                cu_memcpy_htod_v2: load_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                cu_memcpy_dtoh_v2: load_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                cu_memcpy_htod_async_v2: load_sym(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
                cu_memcpy_dtoh_async_v2: load_sym(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
                cu_memcpy_dtod_async_v2: load_sym(&lib, b"cuMemcpyDtoDAsync_v2\0")?,

                cu_module_load: load_sym(&lib, b"cuModuleLoad\0")?,
                cu_module_load_data_ex: load_sym(&lib, b"cuModuleLoadDataEx\0")?,
                cu_module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                cu_module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                cu_func_set_attribute: load_sym(&lib, b"cuFuncSetAttribute\0")?,
                cu_launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,

                cu_stream_create: load_sym(&lib, b"cuStreamCreate\0")?,
                cu_stream_create_with_priority: load_sym(&lib, b"cuStreamCreateWithPriority\0")?,
                cu_stream_destroy_v2: load_sym(&lib, b"cuStreamDestroy_v2\0")?,
                cu_stream_synchronize: load_sym(&lib, b"cuStreamSynchronize\0")?,
                cu_stream_wait_event: load_sym(&lib, b"cuStreamWaitEvent\0")?,
                cu_stream_set_attribute: load_sym(&lib, b"cuStreamSetAttribute\0")?,

                cu_event_create: load_sym(&lib, b"cuEventCreate\0")?,
                cu_event_destroy_v2: load_sym(&lib, b"cuEventDestroy_v2\0")?,
                cu_event_record: load_sym(&lib, b"cuEventRecord\0")?,
                cu_event_synchronize: load_sym(&lib, b"cuEventSynchronize\0")?,
                cu_event_query: load_sym(&lib, b"cuEventQuery\0")?,
                cu_event_elapsed_time: load_sym(&lib, b"cuEventElapsedTime\0")?,

                cu_stream_begin_capture_v2: load_sym(&lib, b"cuStreamBeginCapture_v2\0")?,
                cu_stream_end_capture: load_sym(&lib, b"cuStreamEndCapture\0")?,
                cu_graph_instantiate_with_flags: load_sym(&lib, b"cuGraphInstantiateWithFlags\0")?,
                cu_graph_launch: load_sym(&lib, b"cuGraphLaunch\0")?,
                cu_graph_get_nodes: load_sym(&lib, b"cuGraphGetNodes\0")?,
                cu_graph_exec_kernel_node_set_params: load_sym(
                    &lib,
                    b"cuGraphExecKernelNodeSetParams\0",
                )?,
                cu_graph_exec_destroy: load_sym(&lib, b"cuGraphExecDestroy\0")?,
                cu_graph_destroy: load_sym(&lib, b"cuGraphDestroy\0")?,
                _lib: lib,
            }
        };

        driver.check("cuInit", unsafe { (driver.cu_init)(0) })?;
        Ok(Arc::new(driver))
    }

    #[inline]
    pub fn check(&self, op: &'static str, code: CuResult) -> CudaResult<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut name_ptr: *const c_char = std::ptr::null();
        let mut desc_ptr: *const c_char = std::ptr::null();
        unsafe {
            let _ = (self.cu_get_error_name)(code, &mut name_ptr);
            let _ = (self.cu_get_error_string)(code, &mut desc_ptr);
        }
        let name = if name_ptr.is_null() {
            "UNKNOWN".to_string()
        } else {
            unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy().into_owned()
        };
        let detail = if desc_ptr.is_null() {
            "no driver description".to_string()
        } else {
            unsafe { CStr::from_ptr(desc_ptr) }.to_string_lossy().into_owned()
        };
        Err(CudaError::Driver {
            op,
            code,
            name,
            detail,
        })
    }

    pub fn driver_version(&self) -> CudaResult<i32> {
        let mut ver = 0;
        self.check("cuDriverGetVersion", unsafe { (self.cu_driver_get_version)(&mut ver) })?;
        Ok(ver)
    }

    pub fn device_count(&self) -> CudaResult<i32> {
        let mut count = 0;
        self.check("cuDeviceGetCount", unsafe { (self.cu_device_get_count)(&mut count) })?;
        Ok(count)
    }

    pub fn query_device_props(&self, ordinal: i32) -> CudaResult<CudaDeviceProps> {
        let mut dev: CuDevice = 0;
        self.check("cuDeviceGet", unsafe { (self.cu_device_get)(&mut dev, ordinal) })?;

        let mut name_buf = [0u8; 256];
        self.check("cuDeviceGetName", unsafe {
            (self.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int, dev)
        })?;
        let nul_pos = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned();

        let mut total_vram: usize = 0;
        self.check("cuDeviceTotalMem_v2", unsafe {
            (self.cu_device_total_mem_v2)(&mut total_vram, dev)
        })?;

        let get_attr = |attr: c_int| -> CudaResult<i32> {
            let mut val: c_int = 0;
            self.check("cuDeviceGetAttribute", unsafe {
                (self.cu_device_get_attribute)(&mut val, attr, dev)
            })?;
            Ok(val)
        };

        let cc_major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let cc_minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let sm_count = get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let is_integrated = get_attr(CU_DEVICE_ATTRIBUTE_INTEGRATED).unwrap_or(0) != 0;
        let max_shared_mem_optin =
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        let persisting_l2_max_bytes =
            get_attr(CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE).unwrap_or(0).max(0) as usize;
        let max_access_policy_window_bytes =
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE).unwrap_or(0).max(0) as usize;

        let arch = OfloArchFamily::from_compute_capability(cc_major, cc_minor).ok_or_else(|| {
            CudaError::UnsupportedArch {
                major: cc_major,
                minor: cc_minor,
                name: name.clone(),
            }
        })?;

        Ok(CudaDeviceProps {
            ordinal,
            cu_device: dev,
            name,
            total_vram_bytes: total_vram as u64,
            cc_major,
            cc_minor,
            sm_count,
            is_integrated,
            max_shared_mem_optin,
            persisting_l2_max_bytes,
            max_access_policy_window_bytes,
            arch,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CudaDeviceProps {
    pub ordinal: i32,
    pub cu_device: CuDevice,
    pub name: String,
    pub total_vram_bytes: u64,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: u32,
    pub is_integrated: bool,
    pub max_shared_mem_optin: u32,
    pub persisting_l2_max_bytes: usize,
    pub max_access_policy_window_bytes: usize,
    pub arch: OfloArchFamily,
}

/// Owned CUDA context bound to one physical GPU with `CU_CTX_MAP_HOST` enabled for
/// zero-copy cached bidirectional mailbox signaling.
pub struct CudaContext {
    driver: Arc<CudaDriver>,
    raw: CuContext,
    props: CudaDeviceProps,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> CudaResult<Arc<Self>> {
        let driver = CudaDriver::global()?;
        let props = driver.query_device_props(device_ordinal)?;
        let mut raw: CuContext = std::ptr::null_mut();
        let flags = CU_CTX_SCHED_AUTO | CU_CTX_MAP_HOST;
        driver.check("cuCtxCreate_v2", unsafe {
            (driver.cu_ctx_create_v2)(&mut raw, flags, props.cu_device)
        })?;
        tracing::info!(
            device = %props.name,
            cc = %format!("{}.{}", props.cc_major, props.cc_minor),
            arch = ?props.arch,
            vram_mib = props.total_vram_bytes / (1024 * 1024),
            sms = props.sm_count,
            "initialized Oflo v8 CUDA Driver API context (zero cudart)"
        );
        Ok(Arc::new(Self { driver, raw, props }))
    }

    #[inline]
    pub fn driver(&self) -> &Arc<CudaDriver> {
        &self.driver
    }

    #[inline]
    pub fn props(&self) -> &CudaDeviceProps {
        &self.props
    }

    #[inline]
    pub fn arch(&self) -> OfloArchFamily {
        self.props.arch
    }

    #[inline]
    pub fn raw(&self) -> CuContext {
        self.raw
    }

    /// Binds this CUDA context to the calling host thread.
    pub fn make_current(&self) -> CudaResult<()> {
        self.driver
            .check("cuCtxSetCurrent", unsafe { (self.driver.cu_ctx_set_current)(self.raw) })
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        self.make_current()?;
        self.driver
            .check("cuCtxSynchronize", unsafe { (self.driver.cu_ctx_synchronize)() })
    }

    /// Returns `(free_vram_bytes, total_vram_bytes)` directly from `cuMemGetInfo_v2`.
    pub fn mem_info(&self) -> CudaResult<(u64, u64)> {
        self.make_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.driver.check("cuMemGetInfo_v2", unsafe {
            (self.driver.cu_mem_get_info_v2)(&mut free, &mut total)
        })?;
        Ok((free as u64, total as u64))
    }

    /// Reserves up to `bytes` of Blackwell's persisting L2 cache capacity (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`).
    pub fn set_persisting_l2_cache_size(&self, bytes: usize) -> CudaResult<usize> {
        self.make_current()?;
        let clamped = bytes.min(self.props.persisting_l2_max_bytes);
        if clamped == 0 {
            return Ok(0);
        }
        self.driver.check("cuCtxSetLimit(PERSISTING_L2)", unsafe {
            (self.driver.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)
        })?;
        Ok(clamped)
    }

    /// Convenience synchronous H2D copy onto a raw device pointer.
    ///
    /// # Safety
    /// `dst` must point to at least `src.len()` bytes of valid device memory in this context.
    pub unsafe fn copy_htod_sync(&self, dst: CudaDevicePtr, src: &[u8]) -> CudaResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        self.driver.check("cuMemcpyHtoD_v2", {
            (self.driver.cu_memcpy_htod_v2)(dst.as_raw(), src.as_ptr() as *const c_void, src.len())
        })
    }

    /// Convenience synchronous D2H copy from a raw device pointer.
    ///
    /// # Safety
    /// `src` must point to at least `dst.len()` bytes of valid device memory in this context.
    pub unsafe fn copy_dtoh_sync(&self, src: CudaDevicePtr, dst: &mut [u8]) -> CudaResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        self.driver.check("cuMemcpyDtoH_v2", {
            (self.driver.cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr() as *mut c_void,
                src.as_raw(),
                dst.len(),
            )
        })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { (self.driver.cu_ctx_destroy_v2)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_driver_err(code: CuResult) -> CudaError {
        CudaError::Driver {
            op: "test_op",
            code,
            name: format!("CUDA_ERR_{code}"),
            detail: "synthetic test error".into(),
        }
    }

    #[test]
    fn classifies_cuda_errors_for_retry_and_cpu_fallback() {
        let oom = mk_driver_err(CUDA_ERROR_OUT_OF_MEMORY);
        assert!(oom.is_oom());
        assert!(oom.is_transient());
        assert!(oom.requires_cpu_fallback());
        assert!(!oom.is_device_lost());

        let lost = mk_driver_err(CUDA_ERROR_CONTEXT_IS_DESTROYED);
        assert!(lost.is_device_lost());
        assert!(!lost.is_transient());
        assert!(lost.requires_cpu_fallback());

        let illegal = mk_driver_err(CUDA_ERROR_ILLEGAL_ADDRESS);
        assert!(illegal.is_device_lost());
        assert!(!illegal.is_transient());
        assert!(illegal.requires_cpu_fallback());

        let lib_err = CudaError::LibraryLoad {
            lib_name: "nvcuda.dll".into(),
            message: "not found".into(),
        };
        assert!(lib_err.is_driver_init_failure());
        assert!(!lib_err.is_transient());
        assert!(lib_err.requires_cpu_fallback());

        let bad_arg = CudaError::InvalidArgument("bad shape".into());
        assert!(!bad_arg.is_transient());
        assert!(!bad_arg.requires_cpu_fallback());
    }

    #[test]
    fn bounded_retry_recovers_transient_error_and_aborts_immediately_on_device_lost() {
        let policy = CudaRetryPolicy {
            max_attempts: 3,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(4),
            backoff_multiplier: 2,
        };

        // 1. Succeeds on attempt 3 after 2 transient OOMs.
        let mut calls = 0u32;
        let res = policy.retry("cuMemAlloc_v2", || {
            calls += 1;
            if calls < 3 {
                Err(mk_driver_err(CUDA_ERROR_OUT_OF_MEMORY))
            } else {
                Ok(42usize)
            }
        });
        assert_eq!(res.unwrap(), 42);
        assert_eq!(calls, 3);

        // 2. Non-transient device-lost error aborts immediately on attempt 1 (zero spin).
        let mut lost_calls = 0u32;
        let lost_res: CudaResult<()> = policy.retry("cuStreamSynchronize", || {
            lost_calls += 1;
            Err(mk_driver_err(CUDA_ERROR_CONTEXT_IS_DESTROYED))
        });
        assert!(lost_res.unwrap_err().is_device_lost());
        assert_eq!(lost_calls, 1);

        // 3. Persistent transient error stops strictly at max_attempts.
        let mut exhaust_calls = 0u32;
        let exhaust_res: CudaResult<()> = policy.retry("cuMemAlloc_v2", || {
            exhaust_calls += 1;
            Err(mk_driver_err(CUDA_ERROR_OUT_OF_MEMORY))
        });
        assert!(exhaust_res.unwrap_err().is_oom());
        assert_eq!(exhaust_calls, 3);
    }

    #[test]
    fn health_state_degrades_gracefully_to_cpu_track_on_fatal_cuda_faults() {
        let health = CudaHealthState::new();
        assert!(health.is_cuda_healthy());
        assert!(health.fallback_track().is_cpu());

        // Non-fatal invalid argument does not trip CPU fallback.
        let _ = health.observe_result::<()>(Err(CudaError::InvalidArgument("x".into())));
        assert!(health.is_cuda_healthy());

        // Device-lost fault trips CPU fallback idempotently.
        let _ = health.observe_result::<()>(Err(mk_driver_err(CUDA_ERROR_LAUNCH_FAILED)));
        assert!(!health.is_cuda_healthy());
        let snap = health.snapshot();
        assert!(!snap.cuda_healthy);
        assert_eq!(snap.fallback_transitions, 1);
        assert_eq!(snap.last_fatal_code, Some(CUDA_ERROR_LAUNCH_FAILED));
        assert!(snap.fallback_reason.as_deref().unwrap_or("").contains("test_op"));

        // Second fault does not double-count transition.
        let _ = health.observe_result::<()>(Err(mk_driver_err(CUDA_ERROR_OUT_OF_MEMORY)));
        assert_eq!(health.snapshot().fallback_transitions, 1);
    }
}
