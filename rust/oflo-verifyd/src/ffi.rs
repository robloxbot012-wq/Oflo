#![allow(clippy::result_large_err)]

//! Runtime dynamic FFI loader for pinned upstream `llama.dll` / `libllama.so`
//! and the `ggml-rpc` backend plugin.
//!
//! Zero compile-time C++ headers, zero `cmake`, zero `nvcc`, and zero link-time
//! `llama.lib` dependencies. Symbols are resolved at runtime via Win32
//! `LoadLibraryW` / `GetProcAddress` on Windows and `dlopen` / `dlsym` on Unix.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};

pub type LlamaToken = i32;
pub type LlamaPos = i32;
pub type LlamaSeqId = i32;

/// Opaque C handles owned by upstream `llama.dll` / `libllama.so`.
#[repr(C)]
pub struct LlamaModel {
    _private: [u8; 0],
}

#[repr(C)]
pub struct LlamaContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct LlamaVocab {
    _private: [u8; 0],
}

#[repr(C)]
pub struct LlamaMemoryI {
    _private: [u8; 0],
}

pub type LlamaMemory = *mut LlamaMemoryI;
pub type GgmlBackendDev = *mut c_void;
pub type GgmlBackendReg = *mut c_void;
pub type GgmlBackendBufferType = *mut c_void;

/// Upstream `struct llama_model_tensor_buft_override` C-ABI layout (`pattern == NULL` terminates).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LlamaModelTensorBuftOverride {
    pub pattern: *const c_char,
    pub buft: GgmlBackendBufferType,
}

/// ABI-stable Strata placement options passed into `LlamaLibrary::load_model_session_with_strata`.
#[derive(Debug, Clone, Default)]
pub struct VerifydStrataOptions {
    pub device_order: Vec<String>,
    pub split_mode: Option<String>,
    pub tensor_split: Vec<f32>,
    pub load_mode: String,
    pub tensor_overrides: Vec<String>,
}

/// Stable upstream `struct llama_batch` C-ABI layout.
#[repr(C)]
pub struct LlamaBatch {
    pub n_tokens: i32,
    pub token: *mut LlamaToken,
    pub embd: *mut f32,
    pub pos: *mut LlamaPos,
    pub n_seq_id: *mut i32,
    pub seq_id: *mut *mut LlamaSeqId,
    pub logits: *mut i8,
}

/// Upstream `struct llama_model_params` C-ABI layout (modern `llama.cpp`).
/// Always initialized via `llama_model_default_params()`; trailing reserved
/// buffer prevents stack overruns across minor upstream additions while
/// `llama_build_rev` pins exact binary ABI parity.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LlamaModelParams {
    pub devices: *mut GgmlBackendDev,
    pub tensor_buft_overrides: *const c_void,
    pub n_gpu_layers: i32,
    pub split_mode: i32,
    pub main_gpu: i32,
    pub tensor_split: *const f32,
    pub progress_callback: *const c_void,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const c_void,
    pub vocab_only: bool,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub check_tensors: bool,
    pub use_extra_bufts: bool,
    pub _abi_reserved: [u8; 128],
}

/// Upstream `struct llama_context_params` C-ABI layout (modern `llama.cpp`).
/// Always initialized via `llama_context_default_params()`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LlamaContextParams {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub rope_scaling_type: i32,
    pub pooling_type: i32,
    pub attention_type: i32,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub defrag_thold: f32,
    pub cb_eval: *const c_void,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: i32,
    pub type_v: i32,
    pub abort_callback: *const c_void,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub flash_attn: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub _abi_reserved: [u8; 128],
}

/// Structured information returned when `llama.dll` / `libllama.so` is not staged
/// or fails build-revision validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnavailableInfo {
    pub code: String,
    pub reason: String,
    pub missing_library: String,
    pub searched_paths: Vec<String>,
    pub expected_build_rev: Option<String>,
    pub actual_build_rev: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfiError {
    Unavailable(UnavailableInfo),
    BuildRevMismatch {
        expected: String,
        actual: String,
        library_path: String,
    },
    Sha256Mismatch {
        expected: String,
        actual: String,
        library_path: String,
    },
    MissingSymbol {
        symbol: String,
        library_path: String,
    },
    RpcPluginError {
        reason: String,
        searched_paths: Vec<String>,
    },
    RuntimeCallFailed {
        call: &'static str,
        code: i32,
        detail: String,
    },
    InvalidArgument(String),
}

impl FfiError {
    pub fn to_unavailable_info(&self) -> UnavailableInfo {
        match self {
            FfiError::Unavailable(info) => info.clone(),
            FfiError::BuildRevMismatch {
                expected,
                actual,
                library_path,
            } => UnavailableInfo {
                code: "llama_build_rev_mismatch".to_string(),
                reason: format!(
                    "llama build revision mismatch for {library_path}: expected '{expected}', got '{actual}'"
                ),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: vec![library_path.clone()],
                expected_build_rev: Some(expected.clone()),
                actual_build_rev: Some(actual.clone()),
            },
            FfiError::Sha256Mismatch {
                expected,
                actual,
                library_path,
            } => UnavailableInfo {
                code: "llama_sha256_mismatch".to_string(),
                reason: format!(
                    "llama library SHA-256 mismatch for {library_path}: expected {expected}, got {actual}"
                ),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: vec![library_path.clone()],
                expected_build_rev: Some(expected.clone()),
                actual_build_rev: Some(actual.clone()),
            },
            FfiError::MissingSymbol {
                symbol,
                library_path,
            } => UnavailableInfo {
                code: "llama_missing_symbol".to_string(),
                reason: format!("required C-ABI symbol '{symbol}' not exported by {library_path}"),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: vec![library_path.clone()],
                expected_build_rev: None,
                actual_build_rev: None,
            },
            FfiError::RpcPluginError {
                reason,
                searched_paths,
            } => UnavailableInfo {
                code: "ggml_rpc_unavailable".to_string(),
                reason: reason.clone(),
                missing_library: expected_rpc_library_name().to_string(),
                searched_paths: searched_paths.clone(),
                expected_build_rev: None,
                actual_build_rev: None,
            },
            FfiError::RuntimeCallFailed { call, code, detail } => UnavailableInfo {
                code: "llama_runtime_error".to_string(),
                reason: format!("{call} failed (code {code}): {detail}"),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: Vec::new(),
                expected_build_rev: None,
                actual_build_rev: None,
            },
            FfiError::InvalidArgument(msg) => UnavailableInfo {
                code: "invalid_argument".to_string(),
                reason: msg.clone(),
                missing_library: String::new(),
                searched_paths: Vec::new(),
                expected_build_rev: None,
                actual_build_rev: None,
            },
        }
    }
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FfiError::Unavailable(info) => write!(
                f,
                "unavailable ({}): {} [searched: {}]",
                info.code,
                info.reason,
                info.searched_paths.join(", ")
            ),
            FfiError::BuildRevMismatch {
                expected,
                actual,
                library_path,
            } => write!(
                f,
                "llama_build_rev mismatch for {library_path}: expected '{expected}', got '{actual}'"
            ),
            FfiError::Sha256Mismatch {
                expected,
                actual,
                library_path,
            } => write!(
                f,
                "SHA-256 mismatch for {library_path}: expected '{expected}', got '{actual}'"
            ),
            FfiError::MissingSymbol {
                symbol,
                library_path,
            } => write!(f, "missing symbol '{symbol}' in {library_path}"),
            FfiError::RpcPluginError { reason, .. } => write!(f, "ggml-rpc plugin error: {reason}"),
            FfiError::RuntimeCallFailed { call, code, detail } => {
                write!(f, "{call} failed (code {code}): {detail}")
            }
            FfiError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for FfiError {}

#[derive(Debug, Clone, Default)]
pub struct LlamaLoadConfig {
    pub explicit_lib_path: Option<PathBuf>,
    pub lib_dir: Option<PathBuf>,
    pub expected_build_rev: Option<String>,
    pub expected_sha256: Option<String>,
    pub rpc_endpoints: Vec<String>,
    pub require_rpc_plugin: bool,
}

#[derive(Debug, Clone)]
pub struct LlamaRuntimeMetadata {
    pub library_path: PathBuf,
    pub library_sha256: String,
    pub llama_build_rev: String,
    pub system_info: Option<String>,
    pub kv_rollback_api: &'static str,
    pub vocab_api: &'static str,
    pub rpc_plugin_loaded: bool,
    pub rpc_plugin_path: Option<PathBuf>,
    pub rpc_endpoints_registered: Vec<String>,
}

pub fn expected_llama_library_name() -> &'static str {
    #[cfg(windows)]
    {
        "llama.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libllama.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libllama.so"
    }
}

pub fn expected_rpc_library_name() -> &'static str {
    #[cfg(windows)]
    {
        "ggml-rpc.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libggml-rpc.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libggml-rpc.so"
    }
}

fn expected_ggml_library_name() -> &'static str {
    #[cfg(windows)]
    {
        "ggml.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libggml.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libggml.so"
    }
}

// ============================================================================
// Platform dynamic library handle (Win32 LoadLibraryW / Unix dlopen)
// ============================================================================

struct DynamicLibrary {
    #[cfg(windows)]
    handle: windows_sys::Win32::Foundation::HMODULE,
    #[cfg(unix)]
    handle: *mut c_void,
    path: PathBuf,
}

// SAFETY: OS dynamic library handles (HMODULE / dlopen handle) are process-wide
// immutable handles safe to reference across threads until dropped.
unsafe impl Send for DynamicLibrary {}
unsafe impl Sync for DynamicLibrary {}

#[cfg(windows)]
static DLL_DIR_MUTEX: Mutex<()> = Mutex::new(());

/// RAII guard keeping the staged `llama.dll` directory in the Win32 DLL search order
/// across `llama.dll`, `ggml.dll`, `ggml-rpc.dll`, `ggml_backend_load_all_from_path`
/// (which loads `ggml-cuda.dll` + sibling `cudart64_12.dll`/`cublas64_12.dll`/`cublasLt64_12.dll`),
/// `llama_backend_init`, and model initialization — restoring the default search order on drop.
/// Serialized via `DLL_DIR_MUTEX` because Win32 `SetDllDirectoryW` mutates process-global state.
#[cfg(windows)]
struct DllDirectoryGuard {
    active: bool,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(windows)]
impl DllDirectoryGuard {
    fn enter(dir: Option<&Path>) -> Self {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;

        let _lock = DLL_DIR_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = dir {
            if d.is_dir() {
                let wide_dir: Vec<u16> = d
                    .as_os_str()
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                // SAFETY: `wide_dir` is a valid null-terminated UTF-16 directory path,
                // and `_lock` serializes process-global `SetDllDirectoryW` mutations.
                let ok = unsafe { SetDllDirectoryW(wide_dir.as_ptr()) };
                return Self {
                    active: ok != 0,
                    _lock,
                };
            }
        }
        Self {
            active: false,
            _lock,
        }
    }
}

#[cfg(windows)]
impl Drop for DllDirectoryGuard {
    fn drop(&mut self) {
        if self.active {
            use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;
            // SAFETY: Restores default Win32 DLL search order cleanly while `_lock` is still held
            // (Rust runs `Drop::drop` before dropping struct fields).
            unsafe {
                SetDllDirectoryW(ptr::null());
            }
        }
    }
}

#[cfg(not(windows))]
struct DllDirectoryGuard;

#[cfg(not(windows))]
impl DllDirectoryGuard {
    fn enter(_dir: Option<&Path>) -> Self {
        Self
    }
}

impl DynamicLibrary {
    #[cfg(windows)]
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::GetLastError;
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

        let wide_path: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide_path` is a valid null-terminated UTF-16 string.
        // Callers scope `DllDirectoryGuard` around sibling DLL + backend plugin loading.
        let handle = unsafe { LoadLibraryW(wide_path.as_ptr()) };
        if handle.is_null() {
            // SAFETY: Thread-local Win32 error query.
            let err_code = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryW failed for '{}' (Win32 error {})",
                path.display(),
                err_code
            ));
        }

        Ok(Self {
            handle,
            path: path.to_path_buf(),
        })
    }

    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("invalid NUL byte in path '{}'", path.display()))?;
        // SAFETY: `c_path` is valid NUL-terminated.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a static or thread-local C string or null.
            let err_ptr = unsafe { libc::dlerror() };
            let detail = if err_ptr.is_null() {
                "unknown dlopen error".to_string()
            } else {
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("dlopen failed for '{}': {detail}", path.display()));
        }

        Ok(Self {
            handle,
            path: path.to_path_buf(),
        })
    }

    #[cfg(windows)]
    fn raw_symbol(&self, name: &str) -> Option<*const c_void> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

        let c_name = CString::new(name).ok()?;
        // SAFETY: `self.handle` is a live HMODULE and `c_name` is NUL-terminated ASCII.
        let proc = unsafe { GetProcAddress(self.handle, c_name.as_ptr().cast::<u8>()) };
        proc.map(|f| f as usize as *const c_void)
    }

    #[cfg(unix)]
    fn raw_symbol(&self, name: &str) -> Option<*const c_void> {
        let c_name = CString::new(name).ok()?;
        // SAFETY: `self.handle` is a live dlopen handle and `c_name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(self.handle, c_name.as_ptr()) };
        if sym.is_null() {
            None
        } else {
            Some(sym as *const c_void)
        }
    }

    /// Resolves a function pointer symbol of type `T`.
    ///
    /// # Safety
    /// Caller must ensure `T` is a C function pointer matching the exact ABI
    /// signature of `name` exported by the loaded library.
    unsafe fn get_symbol<T: Copy>(&self, name: &str) -> Result<T, FfiError> {
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*const c_void>(),
            "FFI symbol target must be a thin pointer"
        );
        assert!(
            std::mem::align_of::<T>() <= std::mem::align_of::<*const c_void>(),
            "FFI symbol target alignment exceeds pointer alignment"
        );
        let ptr = self
            .raw_symbol(name)
            .ok_or_else(|| FfiError::MissingSymbol {
                symbol: name.to_string(),
                library_path: self.path.display().to_string(),
            })?;
        Ok(std::mem::transmute_copy::<*const c_void, T>(&ptr))
    }

    unsafe fn get_optional_symbol<T: Copy>(&self, name: &str) -> Option<T> {
        self.get_symbol::<T>(name).ok()
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::FreeLibrary;
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was acquired by `LoadLibraryW` and is freed once.
                unsafe {
                    FreeLibrary(self.handle);
                }
            }
        }
        #[cfg(unix)]
        {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was acquired by `dlopen` and is closed once.
                unsafe {
                    libc::dlclose(self.handle);
                }
            }
        }
    }
}

// ============================================================================
// Resolved C-ABI function pointer tables
// ============================================================================

type FnBackendInit = unsafe extern "C" fn();
type FnBackendFree = unsafe extern "C" fn();
type FnModelDefaultParams = unsafe extern "C" fn() -> LlamaModelParams;
type FnContextDefaultParams = unsafe extern "C" fn() -> LlamaContextParams;
type FnModelLoadFromFile =
    unsafe extern "C" fn(path_model: *const c_char, params: LlamaModelParams) -> *mut LlamaModel;
type FnModelFree = unsafe extern "C" fn(model: *mut LlamaModel);
type FnInitFromModel =
    unsafe extern "C" fn(model: *mut LlamaModel, params: LlamaContextParams) -> *mut LlamaContext;
type FnContextFree = unsafe extern "C" fn(ctx: *mut LlamaContext);
type FnDecode = unsafe extern "C" fn(ctx: *mut LlamaContext, batch: LlamaBatch) -> i32;
type FnGetLogitsIth = unsafe extern "C" fn(ctx: *mut LlamaContext, i: i32) -> *mut f32;
type FnGetMemory = unsafe extern "C" fn(ctx: *const LlamaContext) -> LlamaMemory;
type FnMemorySeqRm =
    unsafe extern "C" fn(mem: LlamaMemory, seq_id: LlamaSeqId, p0: LlamaPos, p1: LlamaPos) -> bool;
type FnMemorySeqCp = unsafe extern "C" fn(
    mem: LlamaMemory,
    seq_id_src: LlamaSeqId,
    seq_id_dst: LlamaSeqId,
    p0: LlamaPos,
    p1: LlamaPos,
);
type FnKvCacheSeqRm = unsafe extern "C" fn(
    ctx: *mut LlamaContext,
    seq_id: LlamaSeqId,
    p0: LlamaPos,
    p1: LlamaPos,
) -> bool;

#[repr(C)]
struct LlamaChatMessage {
    role: *const c_char,
    content: *const c_char,
}

type FnModelChatTemplate =
    unsafe extern "C" fn(model: *const LlamaModel, name: *const c_char) -> *const c_char;
type FnChatApplyTemplate = unsafe extern "C" fn(
    tmpl: *const c_char,
    chat: *const LlamaChatMessage,
    n_msg: usize,
    add_ass: bool,
    buf: *mut c_char,
    length: i32,
) -> i32;

type FnModelGetVocab = unsafe extern "C" fn(model: *const LlamaModel) -> *const LlamaVocab;
type FnVocabNTokens = unsafe extern "C" fn(vocab: *const LlamaVocab) -> i32;
type FnVocabEos = unsafe extern "C" fn(vocab: *const LlamaVocab) -> LlamaToken;
type FnVocabIsEog = unsafe extern "C" fn(vocab: *const LlamaVocab, token: LlamaToken) -> bool;
type FnVocabTokenize = unsafe extern "C" fn(
    vocab: *const LlamaVocab,
    text: *const c_char,
    text_len: i32,
    tokens: *mut LlamaToken,
    n_tokens_max: i32,
    add_special: bool,
    parse_special: bool,
) -> i32;
type FnVocabTokenToPiece = unsafe extern "C" fn(
    vocab: *const LlamaVocab,
    token: LlamaToken,
    buf: *mut c_char,
    length: i32,
    lstrip: i32,
    special: bool,
) -> i32;

// Legacy model-scoped vocab symbols (pre-vocab-split llama.cpp compat).
type FnModelNVocab = unsafe extern "C" fn(model: *const LlamaModel) -> i32;
type FnModelTokenEos = unsafe extern "C" fn(model: *const LlamaModel) -> LlamaToken;
type FnModelTokenIsEog = unsafe extern "C" fn(model: *const LlamaModel, token: LlamaToken) -> bool;
type FnModelTokenize = unsafe extern "C" fn(
    model: *const LlamaModel,
    text: *const c_char,
    text_len: i32,
    tokens: *mut LlamaToken,
    n_tokens_max: i32,
    add_special: bool,
    parse_special: bool,
) -> i32;
type FnModelTokenToPiece = unsafe extern "C" fn(
    model: *const LlamaModel,
    token: LlamaToken,
    buf: *mut c_char,
    length: i32,
    lstrip: i32,
    special: bool,
) -> i32;

type FnPrintSystemInfo = unsafe extern "C" fn() -> *const c_char;
type FnGgmlBackendLoadAllFromPath = unsafe extern "C" fn(dir_path: *const c_char);
type FnGgmlBackendLoad = unsafe extern "C" fn(path: *const c_char) -> GgmlBackendReg;
type FnGgmlBackendRpcAddServer = unsafe extern "C" fn(endpoint: *const c_char) -> GgmlBackendDev;
type FnGgmlBackendDevCount = unsafe extern "C" fn() -> usize;
type FnGgmlBackendDevGet = unsafe extern "C" fn(index: usize) -> GgmlBackendDev;
type FnGgmlBackendDevType = unsafe extern "C" fn(device: GgmlBackendDev) -> i32;
type FnGgmlBackendDevByName = unsafe extern "C" fn(name: *const c_char) -> GgmlBackendDev;
type FnGgmlBackendDevBufferType =
    unsafe extern "C" fn(device: GgmlBackendDev) -> GgmlBackendBufferType;
type FnGgmlBackendCpuBufferType = unsafe extern "C" fn() -> GgmlBackendBufferType;

#[derive(Clone, Copy)]
enum KvSeqRmApi {
    Memory {
        get_memory: FnGetMemory,
        seq_rm: FnMemorySeqRm,
        seq_cp: Option<FnMemorySeqCp>,
    },
    LegacyKvCache {
        seq_rm: FnKvCacheSeqRm,
    },
}

#[derive(Clone, Copy)]
enum VocabApi {
    Modern {
        model_get_vocab: FnModelGetVocab,
        n_tokens: FnVocabNTokens,
        eos: FnVocabEos,
        is_eog: FnVocabIsEog,
        tokenize: FnVocabTokenize,
        token_to_piece: Option<FnVocabTokenToPiece>,
    },
    Legacy {
        n_vocab: FnModelNVocab,
        eos: FnModelTokenEos,
        is_eog: Option<FnModelTokenIsEog>,
        tokenize: FnModelTokenize,
        token_to_piece: Option<FnModelTokenToPiece>,
    },
}

struct LlamaSymbols {
    backend_init: FnBackendInit,
    backend_free: Option<FnBackendFree>,
    model_default_params: FnModelDefaultParams,
    context_default_params: FnContextDefaultParams,
    model_load_from_file: FnModelLoadFromFile,
    model_free: FnModelFree,
    init_from_model: FnInitFromModel,
    context_free: FnContextFree,
    decode: FnDecode,
    get_logits_ith: FnGetLogitsIth,
    kv_seq_rm: KvSeqRmApi,
    vocab: VocabApi,
    model_chat_template: Option<FnModelChatTemplate>,
    chat_apply_template: Option<FnChatApplyTemplate>,
    print_system_info: Option<FnPrintSystemInfo>,
    rpc_add_server: Option<FnGgmlBackendRpcAddServer>,
    dev_count: Option<FnGgmlBackendDevCount>,
    dev_get: Option<FnGgmlBackendDevGet>,
    dev_type: Option<FnGgmlBackendDevType>,
    dev_by_name: Option<FnGgmlBackendDevByName>,
    dev_buffer_type: Option<FnGgmlBackendDevBufferType>,
    cpu_buffer_type: Option<FnGgmlBackendCpuBufferType>,
}

/// Process-wide reference count coordinating `llama_backend_init` / `llama_backend_free`
/// so multiple `LlamaLibrary` loads never double-init or prematurely free shared backend state.
static LLAMA_BACKEND_REFCOUNT: Mutex<usize> = Mutex::new(0);

/// Runtime-loaded `llama.dll` / `libllama.so` + optional `ggml-rpc` backend plugin.
///
/// Field declaration order is significant: Rust drops fields top-to-bottom after `Drop::drop`
/// runs `llama_backend_free`, so `_rpc_lib`, `_llama_lib`, `_ggml_lib` unload in strict
/// reverse load order (`ggml` loaded first -> unloaded last).
pub struct LlamaLibrary {
    symbols: LlamaSymbols,
    metadata: LlamaRuntimeMetadata,
    _rpc_lib: Option<DynamicLibrary>,
    _llama_lib: DynamicLibrary,
    _ggml_lib: Option<DynamicLibrary>,
}

impl LlamaLibrary {
    pub fn load(config: &LlamaLoadConfig) -> Result<Arc<Self>, FfiError> {
        let candidates = discover_llama_candidates(config);
        let searched_paths: Vec<String> = candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect();

        let existing = candidates.into_iter().find(|p| p.is_file());
        let Some(lib_path) = existing else {
            return Err(FfiError::Unavailable(UnavailableInfo {
                code: "llama_library_not_staged".to_string(),
                reason: format!(
                    "Pinned upstream {} is not staged in any configured directory; falling back to stock llama-server",
                    expected_llama_library_name()
                ),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths,
                expected_build_rev: config.expected_build_rev.clone(),
                actual_build_rev: None,
            }));
        };

        let lib_sha256 = sha256_file(&lib_path).map_err(|e| {
            FfiError::Unavailable(UnavailableInfo {
                code: "llama_library_unreadable".to_string(),
                reason: format!("failed to read '{}': {e}", lib_path.display()),
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: searched_paths.clone(),
                expected_build_rev: config.expected_build_rev.clone(),
                actual_build_rev: None,
            })
        })?;

        if let Some(expected_hash) = config.expected_sha256.as_deref() {
            if !expected_hash.trim().eq_ignore_ascii_case(&lib_sha256) {
                return Err(FfiError::Sha256Mismatch {
                    expected: expected_hash.trim().to_ascii_lowercase(),
                    actual: lib_sha256,
                    library_path: lib_path.display().to_string(),
                });
            }
        }

        let sidecar_build_rev = read_build_rev_metadata(&lib_path);
        validate_build_rev_metadata(
            config.expected_build_rev.as_deref(),
            sidecar_build_rev.as_deref(),
            &lib_path,
        )?;

        let lib_dir = lib_path.parent().map(Path::to_path_buf);

        // Keep `lib_dir` in the Win32 DLL search order across sibling DLL loads,
        // `ggml_backend_load_all_from_path` (`ggml-cuda.dll` -> `cudart64_12.dll` /
        // `cublas64_12.dll` / `cublasLt64_12.dll`), and `llama_backend_init`.
        let _dll_dir_guard = DllDirectoryGuard::enter(lib_dir.as_deref());

        // Pre-load sibling ggml library when staged next to llama.dll / libllama.so.
        let ggml_lib = lib_dir
            .as_ref()
            .map(|dir| dir.join(expected_ggml_library_name()))
            .filter(|p| p.is_file())
            .and_then(|p| DynamicLibrary::open(&p).ok());

        let llama_lib = DynamicLibrary::open(&lib_path).map_err(|err| {
            FfiError::Unavailable(UnavailableInfo {
                code: "llama_library_load_failed".to_string(),
                reason: err,
                missing_library: expected_llama_library_name().to_string(),
                searched_paths: searched_paths.clone(),
                expected_build_rev: config.expected_build_rev.clone(),
                actual_build_rev: sidecar_build_rev.clone(),
            })
        })?;

        // Resolve ggml-rpc backend plugin if present or required.
        let rpc_candidates = discover_rpc_candidates(lib_dir.as_deref(), config);
        let rpc_searched: Vec<String> = rpc_candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let rpc_existing = rpc_candidates.into_iter().find(|p| p.is_file());
        let (rpc_lib, rpc_plugin_path) = match rpc_existing {
            Some(path) => match DynamicLibrary::open(&path) {
                Ok(lib) => (Some(lib), Some(path)),
                Err(err) => {
                    if config.require_rpc_plugin || !config.rpc_endpoints.is_empty() {
                        return Err(FfiError::RpcPluginError {
                            reason: err,
                            searched_paths: rpc_searched,
                        });
                    }
                    (None, None)
                }
            },
            None => {
                if config.require_rpc_plugin {
                    return Err(FfiError::RpcPluginError {
                        reason: format!("{} is not staged", expected_rpc_library_name()),
                        searched_paths: rpc_searched,
                    });
                }
                (None, None)
            }
        };

        // SAFETY: Signatures match upstream llama.h; ABI pinned via `llama_build_rev`.
        let symbols = unsafe { resolve_llama_symbols(&llama_lib, ggml_lib.as_ref(), rpc_lib.as_ref())? };

        // Register dynamic ggml backend plugins from staging directory if symbol exists.
        if let Some(dir) = lib_dir.as_deref() {
            if let Some(loader) = ggml_lib
                .as_ref()
                .and_then(|g| unsafe {
                    g.get_optional_symbol::<FnGgmlBackendLoadAllFromPath>(
                        "ggml_backend_load_all_from_path",
                    )
                })
                .or_else(|| unsafe {
                    llama_lib.get_optional_symbol::<FnGgmlBackendLoadAllFromPath>(
                        "ggml_backend_load_all_from_path",
                    )
                })
            {
                if let Ok(c_dir) = CString::new(dir.to_string_lossy().as_bytes()) {
                    // SAFETY: `c_dir` is a valid NUL-terminated path.
                    unsafe { loader(c_dir.as_ptr()) };
                }
            } else if let Some(rpc_path) = rpc_plugin_path.as_deref() {
                if let Some(load_one) = ggml_lib
                    .as_ref()
                    .and_then(|g| unsafe {
                        g.get_optional_symbol::<FnGgmlBackendLoad>("ggml_backend_load")
                    })
                    .or_else(|| unsafe {
                        llama_lib.get_optional_symbol::<FnGgmlBackendLoad>("ggml_backend_load")
                    })
                {
                    if let Ok(c_rpc) = CString::new(rpc_path.to_string_lossy().as_bytes()) {
                        // SAFETY: `c_rpc` is a valid NUL-terminated path.
                        unsafe {
                            let _ = load_one(c_rpc.as_ptr());
                        }
                    }
                }
            }
        }

        // Refcounted `llama_backend_init`: runs once on 0 -> 1 transition across process lifetime.
        {
            let mut refcount = LLAMA_BACKEND_REFCOUNT
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *refcount == 0 {
                // SAFETY: Initialize llama backend once when refcount transitions 0 -> 1.
                unsafe {
                    (symbols.backend_init)();
                }
            }
            *refcount += 1;
        }

        let system_info = symbols.print_system_info.and_then(|f| {
            // SAFETY: Returns a static C string owned by llama.dll.
            let ptr = unsafe { f() };
            if ptr.is_null() {
                None
            } else {
                Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
            }
        });

        let resolved_build_rev = sidecar_build_rev.unwrap_or_else(|| {
            format!("sha256:{}", &lib_sha256[..16])
        });

        let kv_rollback_api = match symbols.kv_seq_rm {
            KvSeqRmApi::Memory { .. } => "llama_memory_seq_rm",
            KvSeqRmApi::LegacyKvCache { .. } => "llama_kv_cache_seq_rm",
        };
        let vocab_api = match symbols.vocab {
            VocabApi::Modern { .. } => "llama_vocab",
            VocabApi::Legacy { .. } => "llama_model_legacy",
        };

        let metadata = LlamaRuntimeMetadata {
            library_path: lib_path,
            library_sha256: lib_sha256,
            llama_build_rev: resolved_build_rev,
            system_info,
            kv_rollback_api,
            vocab_api,
            rpc_plugin_loaded: rpc_lib.is_some(),
            rpc_plugin_path,
            rpc_endpoints_registered: config.rpc_endpoints.clone(),
        };

        Ok(Arc::new(Self {
            symbols,
            metadata,
            _rpc_lib: rpc_lib,
            _llama_lib: llama_lib,
            _ggml_lib: ggml_lib,
        }))
    }

    pub fn metadata(&self) -> &LlamaRuntimeMetadata {
        &self.metadata
    }

    #[allow(dead_code)]
    pub fn load_model_session(
        self: &Arc<Self>,
        model_path: &Path,
        n_gpu_layers: i32,
        n_ctx: u32,
        n_batch: u32,
        n_seq_max: u32,
        rpc_endpoints: &[String],
    ) -> Result<LlamaSession, FfiError> {
        self.load_model_session_with_strata(
            model_path,
            n_gpu_layers,
            n_ctx,
            n_batch,
            n_seq_max,
            rpc_endpoints,
            &VerifydStrataOptions::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_model_session_with_strata(
        self: &Arc<Self>,
        model_path: &Path,
        n_gpu_layers: i32,
        n_ctx: u32,
        n_batch: u32,
        n_seq_max: u32,
        rpc_endpoints: &[String],
        strata_opts: &VerifydStrataOptions,
    ) -> Result<LlamaSession, FfiError> {
        if !model_path.is_file() {
            return Err(FfiError::InvalidArgument(format!(
                "GGUF model file not found: '{}'",
                model_path.display()
            )));
        }
        let c_model_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| FfiError::InvalidArgument("model path contains NUL byte".to_string()))?;

        // Keep staged DLL directory active during model/context init in case CUDA/cuBLAS
        // delay-loads sibling runtime DLLs (e.g. cublasLt64_12.dll) without PATH mutations.
        let _dll_dir_guard = DllDirectoryGuard::enter(self.metadata.library_path.parent());

        // SAFETY: Populates model params with upstream defaults (zero unverified offsets).
        let mut mparams = unsafe { (self.symbols.model_default_params)() };
        mparams.n_gpu_layers = n_gpu_layers;

        // Wire ABI-stable load_mode (`use_mmap` / `use_mlock`).
        // Note: C ABI lacks a dedicated `use_direct_io` bit; map `dio` to `use_mmap=true` so
        // oversized NVMe-streaming GGUFs never try to heap-allocate 200+ GB into host RAM.
        match strata_opts.load_mode.trim().to_ascii_lowercase().as_str() {
            "none" => {
                mparams.use_mmap = false;
                mparams.use_mlock = false;
            }
            "mmap+mlock" => {
                mparams.use_mmap = true;
                mparams.use_mlock = true;
            }
            "mmap" | "dio" => {
                mparams.use_mmap = true;
                mparams.use_mlock = false;
            }
            _ => {}
        }

        // Wire ABI-stable split_mode (`0 = none`, `1 = layer`, `2 = row`).
        if let Some(ref sm) = strata_opts.split_mode {
            mparams.split_mode = match sm.trim().to_ascii_lowercase().as_str() {
                "none" => 0,
                "row" => 2,
                _ => 1,
            };
        }

        let tensor_split_buf: Vec<f32> = strata_opts.tensor_split.clone();
        if !tensor_split_buf.is_empty() {
            mparams.tensor_split = tensor_split_buf.as_ptr();
        }

        // Register ggml-rpc remote devices AND always preserve local GPU (`CUDA0`) first
        // so Coordinator VRAM is never omitted when `--rpc` is active.
        let mut device_list: Vec<GgmlBackendDev> = Vec::new();
        let mut named_rpc_devs: HashMap<String, GgmlBackendDev> = HashMap::new();
        if !rpc_endpoints.is_empty() || !strata_opts.device_order.is_empty() {
            let mut registered_rpc: Vec<GgmlBackendDev> = Vec::new();
            if !rpc_endpoints.is_empty() {
                let add_server = self.symbols.rpc_add_server.ok_or_else(|| {
                    FfiError::RpcPluginError {
                        reason: "ggml_backend_rpc_add_server symbol not available in loaded plugins"
                            .to_string(),
                        searched_paths: self
                            .metadata
                            .rpc_plugin_path
                            .iter()
                            .map(|p| p.display().to_string())
                            .collect(),
                    }
                })?;
                for (idx, endpoint) in rpc_endpoints.iter().enumerate() {
                    let c_ep = CString::new(endpoint.as_str()).map_err(|_| {
                        FfiError::InvalidArgument(format!("invalid RPC endpoint '{endpoint}'"))
                    })?;
                    // SAFETY: `c_ep` is NUL-terminated ASCII `ip:port`.
                    let dev = unsafe { add_server(c_ep.as_ptr()) };
                    if dev.is_null() {
                        return Err(FfiError::RpcPluginError {
                            reason: format!("ggml_backend_rpc_add_server failed for '{endpoint}'"),
                            searched_paths: Vec::new(),
                        });
                    }
                    named_rpc_devs.insert(format!("RPC{idx}"), dev);
                    registered_rpc.push(dev);
                }
            }

            if !strata_opts.device_order.is_empty() {
                for name in &strata_opts.device_order {
                    let key = name.trim().to_ascii_uppercase();
                    if let Some(&rpc_dev) = named_rpc_devs.get(&key) {
                        device_list.push(rpc_dev);
                    } else if let Some(by_name) = self.symbols.dev_by_name {
                        if let Ok(c_name) = CString::new(name.trim()) {
                            let dev = unsafe { by_name(c_name.as_ptr()) };
                            if !dev.is_null() {
                                device_list.push(dev);
                            }
                        }
                    }
                }
            }

            // Guarantee local GPU device(s) appear before RPC devices when explicit lookup yielded none.
            if device_list.is_empty() && !registered_rpc.is_empty() {
                if let (Some(cnt_fn), Some(get_fn), Some(type_fn)) = (
                    self.symbols.dev_count,
                    self.symbols.dev_get,
                    self.symbols.dev_type,
                ) {
                    let count = unsafe { cnt_fn() };
                    for i in 0..count {
                        let dev = unsafe { get_fn(i) };
                        if !dev.is_null() {
                            // GGML_BACKEND_DEVICE_TYPE_GPU == 1
                            if unsafe { type_fn(dev) } == 1 && !registered_rpc.contains(&dev) {
                                device_list.push(dev);
                            }
                        }
                    }
                }
                device_list.extend_from_slice(&registered_rpc);
            }

            if !device_list.is_empty() {
                device_list.push(ptr::null_mut());
                mparams.devices = device_list.as_mut_ptr();
            }
        }

        // Wire ABI-stable `-ot pattern=device` tensor buffer type overrides.
        let mut override_patterns: Vec<CString> = Vec::new();
        let mut override_entries: Vec<LlamaModelTensorBuftOverride> = Vec::new();
        for rule in &strata_opts.tensor_overrides {
            let Some((pat_raw, dev_raw)) = rule.split_once('=') else {
                continue;
            };
            let pat = pat_raw.trim();
            let dev_name = dev_raw.trim().to_ascii_uppercase();
            if pat.is_empty() || dev_name.is_empty() {
                continue;
            }
            let buft = if dev_name == "CPU" {
                self.symbols.cpu_buffer_type.map(|f| unsafe { f() }).unwrap_or(ptr::null_mut())
            } else if let Some(&rpc_dev) = named_rpc_devs.get(&dev_name) {
                self.symbols
                    .dev_buffer_type
                    .map(|f| unsafe { f(rpc_dev) })
                    .unwrap_or(ptr::null_mut())
            } else if let (Some(by_name), Some(dev_bt)) =
                (self.symbols.dev_by_name, self.symbols.dev_buffer_type)
            {
                CString::new(dev_raw.trim())
                    .ok()
                    .map(|c| {
                        let d = unsafe { by_name(c.as_ptr()) };
                        if d.is_null() {
                            ptr::null_mut()
                        } else {
                            unsafe { dev_bt(d) }
                        }
                    })
                    .unwrap_or(ptr::null_mut())
            } else {
                ptr::null_mut()
            };
            if !buft.is_null() {
                if let Ok(c_pat) = CString::new(pat) {
                    override_patterns.push(c_pat);
                    override_entries.push(LlamaModelTensorBuftOverride {
                        pattern: override_patterns.last().unwrap().as_ptr(),
                        buft,
                    });
                }
            }
        }
        if !override_entries.is_empty() {
            override_entries.push(LlamaModelTensorBuftOverride {
                pattern: ptr::null(),
                buft: ptr::null_mut(),
            });
            mparams.tensor_buft_overrides = override_entries.as_ptr() as *const c_void;
        }

        // SAFETY: `c_model_path`, `device_list`, `tensor_split_buf`, `override_patterns`, and `override_entries` outlive this call.
        let model = unsafe { (self.symbols.model_load_from_file)(c_model_path.as_ptr(), mparams) };
        if model.is_null() {
            return Err(FfiError::RuntimeCallFailed {
                call: "llama_model_load_from_file",
                code: -1,
                detail: format!("failed to load model '{}'", model_path.display()),
            });
        }

        // SAFETY: Populates context params with upstream defaults.
        let mut cparams = unsafe { (self.symbols.context_default_params)() };
        if n_ctx > 0 {
            cparams.n_ctx = n_ctx;
        }
        let eff_batch = if n_batch > 0 {
            cparams.n_batch = n_batch;
            cparams.n_ubatch = n_batch.min(512);
            n_batch as usize
        } else {
            cparams.n_batch.max(512) as usize
        };
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(4, 16) as i32)
            .unwrap_or(8);
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        let logical_slots = n_seq_max.max(1) as usize;
        // Double physical sequences so every logical slot owns a GPU-side shadow sequence
        // for zero-copy hybrid SSM/DeltaNet rollback via llama_memory_seq_cp.
        cparams.n_seq_max = (logical_slots * 2) as u32;

        // SAFETY: `model` is valid and non-null.
        let ctx = unsafe { (self.symbols.init_from_model)(model, cparams) };
        if ctx.is_null() {
            // SAFETY: Clean up loaded model before returning error.
            unsafe { (self.symbols.model_free)(model) };
            return Err(FfiError::RuntimeCallFailed {
                call: "llama_init_from_model",
                code: -1,
                detail: "failed to initialize llama_context".to_string(),
            });
        }

        let (vocab_ptr, vocab_size, eos_token) = match self.symbols.vocab {
            VocabApi::Modern {
                model_get_vocab,
                n_tokens,
                eos,
                ..
            } => {
                // SAFETY: `model` is live and valid.
                let v = unsafe { model_get_vocab(model) };
                if v.is_null() {
                    unsafe {
                        (self.symbols.context_free)(ctx);
                        (self.symbols.model_free)(model);
                    }
                    return Err(FfiError::RuntimeCallFailed {
                        call: "llama_model_get_vocab",
                        code: -1,
                        detail: "returned null vocab handle".to_string(),
                    });
                }
                let n = unsafe { n_tokens(v) };
                let eos_tok = unsafe { eos(v) };
                (v, n.max(0) as usize, eos_tok)
            }
            VocabApi::Legacy { n_vocab, eos, .. } => {
                let n = unsafe { n_vocab(model) };
                let eos_tok = unsafe { eos(model) };
                (ptr::null(), n.max(0) as usize, eos_tok)
            }
        };

        if vocab_size == 0 {
            unsafe {
                (self.symbols.context_free)(ctx);
                (self.symbols.model_free)(model);
            }
            return Err(FfiError::RuntimeCallFailed {
                call: "llama_vocab_n_tokens",
                code: 0,
                detail: "vocabulary reported 0 tokens".to_string(),
            });
        }

        let tokenizer_sha256 = compute_tokenizer_fingerprint(self, model, vocab_ptr, vocab_size, eos_token);

        Ok(LlamaSession {
            lib: Arc::clone(self),
            model,
            ctx,
            vocab: vocab_ptr,
            vocab_size,
            eos_token,
            logical_slots,
            n_batch: eff_batch,
            tokenizer_sha256,
            slot_kv_lens: HashMap::new(),
            slot_histories: HashMap::new(),
            batch_scratch: LlamaBatchScratch::with_capacity(eff_batch),
            decode_calls: 0,
            rollbacks_executed: 0,
        })
    }
}

impl Drop for LlamaLibrary {
    fn drop(&mut self) {
        let mut refcount = LLAMA_BACKEND_REFCOUNT
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *refcount = refcount.saturating_sub(1);
        if *refcount == 0 {
            if let Some(free_fn) = self.symbols.backend_free {
                // SAFETY: Called once when the last live LlamaLibrary drops (1 -> 0)
                // while `_rpc_lib`, `_llama_lib`, and `_ggml_lib` are still loaded.
                unsafe {
                    free_fn();
                }
            }
        }
    }
}

unsafe fn resolve_llama_symbols(
    llama_lib: &DynamicLibrary,
    ggml_lib: Option<&DynamicLibrary>,
    rpc_lib: Option<&DynamicLibrary>,
) -> Result<LlamaSymbols, FfiError> {
    let backend_init = llama_lib.get_symbol::<FnBackendInit>("llama_backend_init")?;
    let backend_free = llama_lib.get_optional_symbol::<FnBackendFree>("llama_backend_free");
    let model_default_params =
        llama_lib.get_symbol::<FnModelDefaultParams>("llama_model_default_params")?;
    let context_default_params =
        llama_lib.get_symbol::<FnContextDefaultParams>("llama_context_default_params")?;

    let model_load_from_file = llama_lib
        .get_optional_symbol::<FnModelLoadFromFile>("llama_model_load_from_file")
        .or_else(|| llama_lib.get_optional_symbol::<FnModelLoadFromFile>("llama_load_model_from_file"))
        .ok_or_else(|| FfiError::MissingSymbol {
            symbol: "llama_model_load_from_file".to_string(),
            library_path: llama_lib.path.display().to_string(),
        })?;

    let model_free = llama_lib
        .get_optional_symbol::<FnModelFree>("llama_model_free")
        .or_else(|| llama_lib.get_optional_symbol::<FnModelFree>("llama_free_model"))
        .ok_or_else(|| FfiError::MissingSymbol {
            symbol: "llama_model_free".to_string(),
            library_path: llama_lib.path.display().to_string(),
        })?;

    let init_from_model = llama_lib
        .get_optional_symbol::<FnInitFromModel>("llama_init_from_model")
        .or_else(|| {
            llama_lib.get_optional_symbol::<FnInitFromModel>("llama_new_context_with_model")
        })
        .ok_or_else(|| FfiError::MissingSymbol {
            symbol: "llama_init_from_model".to_string(),
            library_path: llama_lib.path.display().to_string(),
        })?;

    let context_free = llama_lib.get_symbol::<FnContextFree>("llama_free")?;
    let decode = llama_lib.get_symbol::<FnDecode>("llama_decode")?;
    let get_logits_ith = llama_lib.get_symbol::<FnGetLogitsIth>("llama_get_logits_ith")?;

    // Resolve modern llama_memory_seq_rm (+ optional llama_memory_seq_cp for hybrid SSM rollback)
    // with automatic fallback to legacy llama_kv_cache_seq_rm.
    let kv_seq_rm = match (
        llama_lib.get_optional_symbol::<FnGetMemory>("llama_get_memory"),
        llama_lib.get_optional_symbol::<FnMemorySeqRm>("llama_memory_seq_rm"),
    ) {
        (Some(get_memory), Some(seq_rm)) => {
            let seq_cp = llama_lib.get_optional_symbol::<FnMemorySeqCp>("llama_memory_seq_cp");
            KvSeqRmApi::Memory {
                get_memory,
                seq_rm,
                seq_cp,
            }
        }
        _ => {
            let seq_rm = llama_lib.get_symbol::<FnKvCacheSeqRm>("llama_kv_cache_seq_rm")?;
            KvSeqRmApi::LegacyKvCache { seq_rm }
        }
    };

    // Resolve modern llama_vocab_* API with automatic fallback to legacy model-scoped API.
    let vocab = if let (Some(model_get_vocab), Some(n_tokens), Some(eos), Some(is_eog), Some(tokenize)) = (
        llama_lib.get_optional_symbol::<FnModelGetVocab>("llama_model_get_vocab"),
        llama_lib.get_optional_symbol::<FnVocabNTokens>("llama_vocab_n_tokens"),
        llama_lib.get_optional_symbol::<FnVocabEos>("llama_vocab_eos"),
        llama_lib.get_optional_symbol::<FnVocabIsEog>("llama_vocab_is_eog"),
        llama_lib.get_optional_symbol::<FnVocabTokenize>("llama_tokenize"),
    ) {
        let token_to_piece =
            llama_lib.get_optional_symbol::<FnVocabTokenToPiece>("llama_token_to_piece");
        VocabApi::Modern {
            model_get_vocab,
            n_tokens,
            eos,
            is_eog,
            tokenize,
            token_to_piece,
        }
    } else {
        let n_vocab = llama_lib.get_symbol::<FnModelNVocab>("llama_n_vocab")?;
        let eos = llama_lib.get_symbol::<FnModelTokenEos>("llama_token_eos")?;
        let is_eog = llama_lib.get_optional_symbol::<FnModelTokenIsEog>("llama_token_is_eog");
        let tokenize = llama_lib.get_symbol::<FnModelTokenize>("llama_tokenize")?;
        let token_to_piece =
            llama_lib.get_optional_symbol::<FnModelTokenToPiece>("llama_token_to_piece");
        VocabApi::Legacy {
            n_vocab,
            eos,
            is_eog,
            tokenize,
            token_to_piece,
        }
    };

    let model_chat_template =
        llama_lib.get_optional_symbol::<FnModelChatTemplate>("llama_model_chat_template");
    let chat_apply_template =
        llama_lib.get_optional_symbol::<FnChatApplyTemplate>("llama_chat_apply_template");
    let print_system_info =
        llama_lib.get_optional_symbol::<FnPrintSystemInfo>("llama_print_system_info");

    let rpc_add_server = rpc_lib
        .and_then(|r| r.get_optional_symbol::<FnGgmlBackendRpcAddServer>("ggml_backend_rpc_add_server"))
        .or_else(|| {
            ggml_lib.and_then(|g| {
                g.get_optional_symbol::<FnGgmlBackendRpcAddServer>("ggml_backend_rpc_add_server")
            })
        })
        .or_else(|| {
            llama_lib.get_optional_symbol::<FnGgmlBackendRpcAddServer>("ggml_backend_rpc_add_server")
        });

    let lookup_ggml = |name: &str| {
        ggml_lib
            .and_then(|g| g.raw_symbol(name))
            .or_else(|| llama_lib.raw_symbol(name))
    };
    let dev_count = lookup_ggml("ggml_backend_dev_count")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendDevCount>(p));
    let dev_get = lookup_ggml("ggml_backend_dev_get")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendDevGet>(p));
    let dev_type = lookup_ggml("ggml_backend_dev_type")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendDevType>(p));
    let dev_by_name = lookup_ggml("ggml_backend_dev_by_name")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendDevByName>(p));
    let dev_buffer_type = lookup_ggml("ggml_backend_dev_buffer_type")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendDevBufferType>(p));
    let cpu_buffer_type = lookup_ggml("ggml_backend_cpu_buffer_type")
        .map(|p| std::mem::transmute::<*const c_void, FnGgmlBackendCpuBufferType>(p));

    Ok(LlamaSymbols {
        backend_init,
        backend_free,
        model_default_params,
        context_default_params,
        model_load_from_file,
        model_free,
        init_from_model,
        context_free,
        decode,
        get_logits_ith,
        kv_seq_rm,
        vocab,
        model_chat_template,
        chat_apply_template,
        print_system_info,
        rpc_add_server,
        dev_count,
        dev_get,
        dev_type,
        dev_by_name,
        dev_buffer_type,
        cpu_buffer_type,
    })
}

/// Reusable per-session scratch buffers for `llama_decode` batches, avoiding
/// 7 transient `Vec` allocations per decode call.
struct LlamaBatchScratch {
    token_buf: Vec<LlamaToken>,
    pos_buf: Vec<LlamaPos>,
    n_seq_buf: Vec<i32>,
    seq_storage: Vec<LlamaSeqId>,
    seq_ptrs: Vec<*mut LlamaSeqId>,
    logits_flags: Vec<i8>,
}

// SAFETY: `seq_ptrs` is rebuilt from `seq_storage` inside every decode call and never
// dereferenced across calls; `LlamaSession` is always accessed exclusively behind a Mutex.
unsafe impl Send for LlamaBatchScratch {}

impl LlamaBatchScratch {
    fn with_capacity(cap: usize) -> Self {
        Self {
            token_buf: Vec::with_capacity(cap),
            pos_buf: Vec::with_capacity(cap),
            n_seq_buf: Vec::with_capacity(cap),
            seq_storage: Vec::with_capacity(cap),
            seq_ptrs: Vec::with_capacity(cap),
            logits_flags: Vec::with_capacity(cap),
        }
    }
}

/// Active loaded model + context backed by runtime-loaded `llama.dll` / `libllama.so`.
pub struct LlamaSession {
    lib: Arc<LlamaLibrary>,
    model: *mut LlamaModel,
    ctx: *mut LlamaContext,
    vocab: *const LlamaVocab,
    vocab_size: usize,
    eos_token: i32,
    logical_slots: usize,
    n_batch: usize,
    tokenizer_sha256: String,
    slot_kv_lens: HashMap<u32, usize>,
    slot_histories: HashMap<u32, Vec<i32>>,
    batch_scratch: LlamaBatchScratch,
    decode_calls: u64,
    rollbacks_executed: u64,
}

// SAFETY: `LlamaSession` is always accessed exclusively behind an async `Mutex`.
unsafe impl Send for LlamaSession {}

impl LlamaSession {
    pub fn metadata(&self) -> &LlamaRuntimeMetadata {
        self.lib.metadata()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn eos_token(&self) -> i32 {
        self.eos_token
    }

    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    pub fn decode_calls(&self) -> u64 {
        self.decode_calls
    }

    pub fn rollbacks_executed(&self) -> u64 {
        self.rollbacks_executed
    }

    pub fn is_eog(&self, token: i32) -> bool {
        match self.lib.symbols.vocab {
            VocabApi::Modern { is_eog, .. } => {
                // SAFETY: `self.vocab` is owned by live `self.model`.
                unsafe { is_eog(self.vocab, token) }
            }
            VocabApi::Legacy { is_eog, .. } => match is_eog {
                Some(f) => unsafe { f(self.model, token) },
                None => token == self.eos_token,
            },
        }
    }

    pub fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>, FfiError> {
        let bytes = text.as_bytes();
        let text_len = i32::try_from(bytes.len())
            .map_err(|_| FfiError::InvalidArgument("input text exceeds i32::MAX".to_string()))?;
        let mut capacity = bytes.len().saturating_add(16).max(32);
        let mut buf = vec![0i32; capacity];

        for _ in 0..2 {
            let cap_i32 = i32::try_from(buf.len()).unwrap_or(i32::MAX);
            // SAFETY: `bytes` and `buf` are valid buffers for `text_len` and `cap_i32`.
            let n = unsafe {
                match self.lib.symbols.vocab {
                    VocabApi::Modern { tokenize, .. } => tokenize(
                        self.vocab,
                        bytes.as_ptr().cast::<c_char>(),
                        text_len,
                        buf.as_mut_ptr(),
                        cap_i32,
                        add_special,
                        parse_special,
                    ),
                    VocabApi::Legacy { tokenize, .. } => tokenize(
                        self.model,
                        bytes.as_ptr().cast::<c_char>(),
                        text_len,
                        buf.as_mut_ptr(),
                        cap_i32,
                        add_special,
                        parse_special,
                    ),
                }
            };
            if n >= 0 {
                buf.truncate(n as usize);
                return Ok(buf);
            }
            if n == i32::MIN {
                return Err(FfiError::RuntimeCallFailed {
                    call: "llama_tokenize",
                    code: n,
                    detail: "tokenization overflowed i32 capacity".to_string(),
                });
            }
            capacity = n.unsigned_abs() as usize;
            buf.resize(capacity, 0);
        }

        Err(FfiError::RuntimeCallFailed {
            call: "llama_tokenize",
            code: -1,
            detail: "buffer resize retry did not converge".to_string(),
        })
    }

    pub fn token_to_piece(&self, token: i32) -> Option<String> {
        let mut buf = vec![0u8; 128];
        // SAFETY: `buf` is writable for `buf.len()` bytes.
        let n = unsafe {
            match self.lib.symbols.vocab {
                VocabApi::Modern {
                    token_to_piece: Some(f),
                    ..
                } => f(
                    self.vocab,
                    token,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len() as i32,
                    0,
                    false,
                ),
                VocabApi::Legacy {
                    token_to_piece: Some(f),
                    ..
                } => f(
                    self.model,
                    token,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len() as i32,
                    0,
                    false,
                ),
                _ => return None,
            }
        };
        if n < 0 {
            if n == i32::MIN {
                return None;
            }
            let needed = n.unsigned_abs() as usize;
            buf.resize(needed, 0);
            let n2 = unsafe {
                match self.lib.symbols.vocab {
                    VocabApi::Modern {
                        token_to_piece: Some(f),
                        ..
                    } => f(
                        self.vocab,
                        token,
                        buf.as_mut_ptr().cast::<c_char>(),
                        buf.len() as i32,
                        0,
                        false,
                    ),
                    VocabApi::Legacy {
                        token_to_piece: Some(f),
                        ..
                    } => f(
                        self.model,
                        token,
                        buf.as_mut_ptr().cast::<c_char>(),
                        buf.len() as i32,
                        0,
                        false,
                    ),
                    _ => return None,
                }
            };
            if n2 < 0 {
                return None;
            }
            buf.truncate(n2 as usize);
        } else {
            buf.truncate(n as usize);
        }
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn detokenize_tokens(&self, tokens: &[i32]) -> String {
        let mut out = String::new();
        for &tok in tokens {
            if let Some(piece) = self.token_to_piece(tok) {
                out.push_str(&piece);
            }
        }
        out
    }

    pub fn format_chat(&self, messages: &[(String, String)], add_generation_prompt: bool) -> String {
        if let (Some(get_tmpl), Some(apply_tmpl)) = (
            self.lib.symbols.model_chat_template,
            self.lib.symbols.chat_apply_template,
        ) {
            // SAFETY: `self.model` is live and valid.
            let tmpl_ptr = unsafe { get_tmpl(self.model, ptr::null()) };
            if !tmpl_ptr.is_null() {
                let c_roles: Vec<CString> = messages
                    .iter()
                    .map(|(r, _)| CString::new(r.as_str()).unwrap_or_else(|_| CString::new("user").unwrap()))
                    .collect();
                let c_contents: Vec<CString> = messages
                    .iter()
                    .map(|(_, c)| CString::new(c.replace('\0', "")).unwrap_or_default())
                    .collect();
                let c_msgs: Vec<LlamaChatMessage> = c_roles
                    .iter()
                    .zip(c_contents.iter())
                    .map(|(r, c)| LlamaChatMessage {
                        role: r.as_ptr(),
                        content: c.as_ptr(),
                    })
                    .collect();
                let mut buf = vec![0u8; 4096];
                let needed = unsafe {
                    apply_tmpl(
                        tmpl_ptr,
                        c_msgs.as_ptr(),
                        c_msgs.len(),
                        add_generation_prompt,
                        buf.as_mut_ptr() as *mut c_char,
                        buf.len() as i32,
                    )
                };
                if needed > 0 {
                    let needed_usize = needed as usize;
                    if needed_usize >= buf.len() {
                        buf.resize(needed_usize + 1, 0);
                        let n2 = unsafe {
                            apply_tmpl(
                                tmpl_ptr,
                                c_msgs.as_ptr(),
                                c_msgs.len(),
                                add_generation_prompt,
                                buf.as_mut_ptr() as *mut c_char,
                                buf.len() as i32,
                            )
                        };
                        if n2 > 0 {
                            buf.truncate(n2 as usize);
                            return String::from_utf8_lossy(&buf).into_owned();
                        }
                    } else {
                        buf.truncate(needed_usize);
                        return String::from_utf8_lossy(&buf).into_owned();
                    }
                }
            }
        }
        format_chatml_fallback(messages, add_generation_prompt)
    }

    #[inline]
    fn phys_seq_id(&self, slot_id: u32) -> i32 {
        (slot_id as usize % self.logical_slots.max(1)) as i32
    }

    #[inline]
    fn shadow_seq_id(&self, slot_id: u32) -> i32 {
        self.phys_seq_id(slot_id) + (self.logical_slots.max(1) as i32)
    }

    pub fn kv_len(&self, slot_id: u32) -> usize {
        self.slot_kv_lens.get(&slot_id).copied().unwrap_or(0)
    }

    pub fn slot_history(&self, slot_id: u32) -> Vec<i32> {
        self.slot_histories
            .get(&slot_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_slot_history(&mut self, slot_id: u32, history: Vec<i32>) {
        self.slot_histories.insert(slot_id, history);
    }

    pub fn append_slot_history(&mut self, slot_id: u32, tokens: &[i32]) {
        self.slot_histories
            .entry(slot_id)
            .or_default()
            .extend_from_slice(tokens);
    }

    /// Runs a single batched `llama_decode` pass over `tokens` starting at `kv_pos`.
    /// When `all_logits` is true, requests and extracts full-vocabulary logits for
    /// EVERY token in `tokens` (`batch.logits[0..n] = 1`); otherwise chunks prompts
    /// exceeding `n_batch` cleanly and extracts logits only for the final token.
    #[allow(dead_code)]
    pub fn decode_batch_logits(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>, FfiError> {
        self.decode_batch_with_logits(slot_id, kv_pos, tokens, all_logits, |_, slices| {
            slices.iter().map(|s| s.to_vec()).collect()
        })
    }

    /// Executes `llama_decode` over `tokens` using reusable batch scratch buffers and invokes `f`
    /// with borrowed `&[f32]` logits slices directly referencing `llama_get_logits_ith` memory
    /// (avoiding multi-MB `slice.to_vec()` copies).
    ///
    /// Safety invariant: `f` receives only `&Self`, preventing re-entrant `llama_decode` while
    /// borrowed logits pointers are live.
    pub fn decode_batch_with_logits<R, F>(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
        f: F,
    ) -> Result<R, FfiError>
    where
        F: FnOnce(&Self, &[&[f32]]) -> R,
    {
        if tokens.is_empty() {
            return Err(FfiError::InvalidArgument(
                "decode_batch_logits requires at least 1 token".to_string(),
            ));
        }
        let seq_id_i32 = self.phys_seq_id(slot_id);
        let chunk_limit = self.n_batch.max(1);

        let last_n_i32 = if !all_logits && tokens.len() > chunk_limit {
            let mut offset = 0usize;
            let mut final_n = 0i32;
            while offset < tokens.len() {
                let end = (offset + chunk_limit).min(tokens.len());
                let is_last = end == tokens.len();
                let slice = &tokens[offset..end];
                final_n = self.decode_single_chunk_into_ctx(
                    slot_id,
                    seq_id_i32,
                    kv_pos + offset,
                    slice,
                    false,
                    is_last,
                )?;
                offset = end;
            }
            final_n
        } else {
            self.decode_single_chunk_into_ctx(
                slot_id,
                seq_id_i32,
                kv_pos,
                tokens,
                all_logits,
                true,
            )?
        };

        let slice_count = if all_logits { last_n_i32 as usize } else { 1 };
        let mut borrowed: Vec<&[f32]> = Vec::with_capacity(slice_count);
        if all_logits {
            for idx in 0..last_n_i32 {
                // SAFETY: `llama_get_logits_ith` returns a pointer to `vocab_size` floats valid
                // until the next `llama_decode`; `&*self` prevents re-entrant decode while live.
                let ptr = unsafe { (self.lib.symbols.get_logits_ith)(self.ctx, idx) };
                if ptr.is_null() {
                    return Err(FfiError::RuntimeCallFailed {
                        call: "llama_get_logits_ith",
                        code: -1,
                        detail: format!("null logits pointer for batch index {idx}"),
                    });
                }
                borrowed.push(unsafe { std::slice::from_raw_parts(ptr, self.vocab_size) });
            }
        } else {
            let idx = last_n_i32 - 1;
            let ptr = unsafe { (self.lib.symbols.get_logits_ith)(self.ctx, idx) };
            if ptr.is_null() {
                return Err(FfiError::RuntimeCallFailed {
                    call: "llama_get_logits_ith",
                    code: -1,
                    detail: format!("null logits pointer for batch index {idx}"),
                });
            }
            borrowed.push(unsafe { std::slice::from_raw_parts(ptr, self.vocab_size) });
        }

        Ok(f(&*self, &borrowed))
    }

    fn decode_single_chunk_into_ctx(
        &mut self,
        slot_id: u32,
        seq_id_i32: i32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
        want_last_logit: bool,
    ) -> Result<i32, FfiError> {
        let n = tokens.len();
        let n_i32 = i32::try_from(n)
            .map_err(|_| FfiError::InvalidArgument("batch exceeds i32::MAX".to_string()))?;

        let scratch = &mut self.batch_scratch;
        scratch.token_buf.clear();
        scratch.token_buf.extend_from_slice(tokens);

        scratch.pos_buf.clear();
        for i in 0..n {
            let pos = i32::try_from(kv_pos + i)
                .map_err(|_| FfiError::InvalidArgument("kv_pos overflow".to_string()))?;
            scratch.pos_buf.push(pos);
        }

        scratch.n_seq_buf.clear();
        scratch.n_seq_buf.resize(n, 1);

        scratch.seq_storage.clear();
        scratch.seq_storage.resize(n, seq_id_i32);

        scratch.seq_ptrs.clear();
        scratch
            .seq_ptrs
            .extend(scratch.seq_storage.iter_mut().map(|s| s as *mut LlamaSeqId));

        scratch.logits_flags.clear();
        if all_logits {
            scratch.logits_flags.resize(n, 1);
        } else if want_last_logit {
            scratch.logits_flags.resize(n, 0);
            scratch.logits_flags[n - 1] = 1;
        } else {
            scratch.logits_flags.resize(n, 0);
        }

        let batch = LlamaBatch {
            n_tokens: n_i32,
            token: scratch.token_buf.as_mut_ptr(),
            embd: ptr::null_mut(),
            pos: scratch.pos_buf.as_mut_ptr(),
            n_seq_id: scratch.n_seq_buf.as_mut_ptr(),
            seq_id: scratch.seq_ptrs.as_mut_ptr(),
            logits: scratch.logits_flags.as_mut_ptr(),
        };

        // SAFETY: All batch scratch buffers stay alive and untouched for the duration of llama_decode.
        let rc = unsafe { (self.lib.symbols.decode)(self.ctx, batch) };
        if rc != 0 {
            return Err(FfiError::RuntimeCallFailed {
                call: "llama_decode",
                code: rc,
                detail: format!("batched decode failed for slot {slot_id} at kv_pos {kv_pos} (n={n})"),
            });
        }
        self.decode_calls += 1;
        self.slot_kv_lens.insert(slot_id, kv_pos + n);
        Ok(n_i32)
    }

    /// Snapshots `slot_id`'s KV + recurrent SSM state into its dedicated GPU shadow sequence
    /// before a speculative batch so hybrid recurrent architectures (Qwen3.5/Qwen4/Mamba)
    /// can roll back cleanly without touching host RAM.
    pub fn snapshot_slot_to_shadow(&self, slot_id: u32) -> bool {
        let phys = self.phys_seq_id(slot_id);
        let shadow = self.shadow_seq_id(slot_id);
        unsafe {
            if let KvSeqRmApi::Memory {
                get_memory,
                seq_rm,
                seq_cp: Some(seq_cp),
            } = self.lib.symbols.kv_seq_rm
            {
                let mem = get_memory(self.ctx);
                if mem.is_null() {
                    return false;
                }
                let _ = seq_rm(mem, shadow, -1, -1);
                seq_cp(mem, phys, shadow, -1, -1);
                return true;
            }
        }
        false
    }

    /// Releases the GPU shadow sequence after a speculative batch completes.
    pub fn clear_shadow_slot(&self, slot_id: u32) {
        let shadow = self.shadow_seq_id(slot_id);
        unsafe {
            if let KvSeqRmApi::Memory {
                get_memory, seq_rm, ..
            } = self.lib.symbols.kv_seq_rm
            {
                let mem = get_memory(self.ctx);
                if !mem.is_null() {
                    let _ = seq_rm(mem, shadow, -1, -1);
                }
            }
        }
    }

    /// Rolls back a speculative batch cleanly on BOTH pure attention transformers (O(1) seq_rm)
    /// and hybrid recurrent SSM/DeltaNet models (GPU shadow restore + accepted-prefix replay).
    pub fn rollback_speculative_batch(
        &mut self,
        slot_id: u32,
        pre_batch_kv_pos: usize,
        keep_len: usize,
        accepted_prefix: &[i32],
        has_shadow: bool,
    ) -> Result<usize, FfiError> {
        // 1. Fast path: O(1) partial KV truncation (succeeds immediately on all pure Transformers).
        if let Ok(prev) = self.kv_rollback(slot_id, keep_len) {
            if has_shadow {
                self.clear_shadow_slot(slot_id);
            }
            return Ok(prev);
        }

        // 2. Hybrid SSM / Gated DeltaNet fallback: restore GPU shadow state to pre_batch_kv_pos
        //    and replay ONLY the accepted prefix tokens without computing lm_head logits.
        if !has_shadow {
            return Err(FfiError::RuntimeCallFailed {
                call: self.lib.metadata.kv_rollback_api,
                code: -1,
                detail: format!(
                    "KV rollback failed for slot {slot_id} to keep_len {keep_len} and shadow snapshot unavailable"
                ),
            });
        }
        let prev = self.kv_len(slot_id);
        let phys = self.phys_seq_id(slot_id);
        let shadow = self.shadow_seq_id(slot_id);
        let restored = unsafe {
            if let KvSeqRmApi::Memory {
                get_memory,
                seq_rm,
                seq_cp: Some(seq_cp),
            } = self.lib.symbols.kv_seq_rm
            {
                let mem = get_memory(self.ctx);
                if mem.is_null() {
                    false
                } else {
                    let cleared = seq_rm(mem, phys, -1, -1);
                    if cleared {
                        seq_cp(mem, shadow, phys, -1, -1);
                    }
                    let _ = seq_rm(mem, shadow, -1, -1);
                    cleared
                }
            } else {
                false
            }
        };
        if !restored {
            return Err(FfiError::RuntimeCallFailed {
                call: "llama_memory_seq_cp",
                code: -1,
                detail: format!("hybrid shadow restore failed for slot {slot_id} at kv_pos {pre_batch_kv_pos}"),
            });
        }

        self.slot_kv_lens.insert(slot_id, pre_batch_kv_pos);
        if !accepted_prefix.is_empty() {
            let _ = self.decode_single_chunk_into_ctx(
                slot_id,
                phys,
                pre_batch_kv_pos,
                accepted_prefix,
                false,
                false,
            )?;
        }
        if keep_len < prev {
            self.rollbacks_executed += 1;
        }
        if keep_len == 0 {
            self.slot_histories.remove(&slot_id);
        } else if let Some(hist) = self.slot_histories.get_mut(&slot_id) {
            if hist.len() > keep_len + 1 {
                hist.truncate(keep_len + 1);
            }
        }
        Ok(prev)
    }

    /// Executes O(1) KV cache truncation for `slot_id` removing positions `[keep_len, inf)`.
    pub fn kv_rollback(&mut self, slot_id: u32, keep_len: usize) -> Result<usize, FfiError> {
        let prev = self.kv_len(slot_id);
        if keep_len > prev {
            return Err(FfiError::InvalidArgument(format!(
                "cannot roll back slot {slot_id} from kv_len {prev} to larger keep_len {keep_len}"
            )));
        }
        let seq_id_i32 = self.phys_seq_id(slot_id);
        let p0 = if keep_len == 0 {
            -1
        } else {
            i32::try_from(keep_len)
                .map_err(|_| FfiError::InvalidArgument("keep_len exceeds i32::MAX".to_string()))?
        };

        // SAFETY: `self.ctx` is live; `p1 = -1` deletes `[p0, inf)` (or all when `p0 = -1`).
        let ok = unsafe {
            match self.lib.symbols.kv_seq_rm {
                KvSeqRmApi::Memory {
                    get_memory, seq_rm, ..
                } => {
                    let mem = get_memory(self.ctx);
                    if mem.is_null() {
                        false
                    } else {
                        seq_rm(mem, seq_id_i32, p0, -1)
                    }
                }
                KvSeqRmApi::LegacyKvCache { seq_rm } => seq_rm(self.ctx, seq_id_i32, p0, -1),
            }
        };

        if !ok {
            return Err(FfiError::RuntimeCallFailed {
                call: self.lib.metadata.kv_rollback_api,
                code: -1,
                detail: format!("KV rollback failed for slot {slot_id} to keep_len {keep_len}"),
            });
        }

        self.slot_kv_lens.insert(slot_id, keep_len);
        if keep_len < prev {
            self.rollbacks_executed += 1;
        }
        if keep_len == 0 {
            self.slot_histories.remove(&slot_id);
        } else if let Some(hist) = self.slot_histories.get_mut(&slot_id) {
            if hist.len() > keep_len + 1 {
                hist.truncate(keep_len + 1);
            }
        }
        Ok(prev)
    }

    pub fn clear_slot(&mut self, slot_id: u32) -> Result<(), FfiError> {
        let _ = self.kv_rollback(slot_id, 0)?;
        self.slot_histories.remove(&slot_id);
        Ok(())
    }
}

impl Drop for LlamaSession {
    fn drop(&mut self) {
        // SAFETY: Context must be freed before model; both are live non-null pointers.
        unsafe {
            (self.lib.symbols.context_free)(self.ctx);
            (self.lib.symbols.model_free)(self.model);
        }
    }
}

// ============================================================================
// Discovery, SHA-256 & llama_build_rev metadata validation
// ============================================================================

pub fn format_chatml_fallback(
    messages: &[(String, String)],
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

pub fn discover_llama_candidates(config: &LlamaLoadConfig) -> Vec<PathBuf> {
    let lib_name = expected_llama_library_name();
    let mut out = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };

    if let Some(explicit) = config.explicit_lib_path.as_ref() {
        push_unique(explicit.clone());
        return out;
    }

    if let Some(dir) = config.lib_dir.as_ref() {
        push_unique(dir.join(lib_name));
        return out;
    }

    if let Ok(env_lib) = std::env::var("OFLO_LLAMA_LIB_PATH") {
        let trimmed = env_lib.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed));
        }
    }
    if let Ok(env_dir) = std::env::var("OFLO_LLAMA_LIB_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed).join(lib_name));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push_unique(dir.join(lib_name));
            push_unique(dir.join("llama").join(lib_name));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        push_unique(cwd.join(lib_name));
        push_unique(cwd.join("bin").join(lib_name));
    }

    out
}

fn discover_rpc_candidates(lib_dir: Option<&Path>, config: &LlamaLoadConfig) -> Vec<PathBuf> {
    let rpc_name = expected_rpc_library_name();
    let mut out = Vec::new();
    if let Some(dir) = lib_dir {
        out.push(dir.join(rpc_name));
    }
    if let Some(dir) = config.lib_dir.as_ref() {
        let p = dir.join(rpc_name);
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

pub fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let bytes = fs::read(path)?;
    Ok(sha256_bytes(&bytes))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    hex_encode(&digest)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Reads pinned `llama_build_rev` metadata from sibling sidecar manifest files
/// placed next to staged `llama.dll` / `libllama.so`.
pub fn read_build_rev_metadata(lib_path: &Path) -> Option<String> {
    let dir = lib_path.parent()?;
    for json_name in ["llama-build-rev.json", "manifest.json", "build-info.json"] {
        let p = dir.join(json_name);
        if let Ok(text) = fs::read_to_string(&p) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                for key in ["llama_build_rev", "llamaBuildRev", "build_rev", "buildRev", "tag"] {
                    if let Some(s) = val.get(key).and_then(|v| v.as_str()) {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            return Some(trimmed.to_string());
                        }
                    }
                }
            }
        }
    }
    for txt_name in ["llama_build_rev.txt", "llama-build-rev.txt"] {
        let p = dir.join(txt_name);
        if let Ok(text) = fs::read_to_string(&p) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

pub fn validate_build_rev_metadata(
    expected: Option<&str>,
    actual: Option<&str>,
    lib_path: &Path,
) -> Result<(), FfiError> {
    let Some(exp) = expected.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let act = actual.map(str::trim).unwrap_or("");
    if act.is_empty() || !act.eq_ignore_ascii_case(exp) {
        return Err(FfiError::BuildRevMismatch {
            expected: exp.to_string(),
            actual: if act.is_empty() {
                "<missing-metadata>".to_string()
            } else {
                act.to_string()
            },
            library_path: lib_path.display().to_string(),
        });
    }
    Ok(())
}

fn compute_tokenizer_fingerprint(
    lib: &LlamaLibrary,
    model: *mut LlamaModel,
    vocab: *const LlamaVocab,
    vocab_size: usize,
    eos_token: i32,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(vocab_size.to_le_bytes());
    hasher.update(eos_token.to_le_bytes());
    let sample_limit = vocab_size.min(256) as i32;
    let mut buf = [0u8; 64];
    for tok in 0..sample_limit {
        let n = unsafe {
            match lib.symbols.vocab {
                VocabApi::Modern {
                    token_to_piece: Some(f),
                    ..
                } => f(vocab, tok, buf.as_mut_ptr().cast::<c_char>(), buf.len() as i32, 0, true),
                VocabApi::Legacy {
                    token_to_piece: Some(f),
                    ..
                } => f(model, tok, buf.as_mut_ptr().cast::<c_char>(), buf.len() as i32, 0, true),
                _ => 0,
            }
        };
        if n > 0 {
            let take = (n as usize).min(buf.len());
            hasher.update(&buf[..take]);
        }
        hasher.update([0xff]);
    }
    hex_encode(&hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "oflo-verifyd-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn missing_llama_library_returns_clean_structured_unavailable() {
        let empty_dir = unique_temp_dir("missing-dll");
        let cfg = LlamaLoadConfig {
            lib_dir: Some(empty_dir.clone()),
            expected_build_rev: Some("b5200".to_string()),
            ..Default::default()
        };

        let err = LlamaLibrary::load(&cfg).err().expect("must fail cleanly");
        match &err {
            FfiError::Unavailable(info) => {
                assert_eq!(info.code, "llama_library_not_staged");
                assert_eq!(info.missing_library, expected_llama_library_name());
                assert!(!info.searched_paths.is_empty());
                assert_eq!(info.expected_build_rev.as_deref(), Some("b5200"));
                assert_eq!(info.actual_build_rev, None);
            }
            other => panic!("expected Unavailable error, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&empty_dir);
    }

    #[test]
    fn build_rev_metadata_reads_json_and_enforces_pin() {
        let dir = unique_temp_dir("build-rev");
        let fake_lib = dir.join(expected_llama_library_name());
        fs::write(&fake_lib, b"not-a-real-dll").expect("write dummy file");
        fs::write(
            dir.join("llama-build-rev.json"),
            r#"{"llamaBuildRev": "b5432-cuda12.4"}"#,
        )
        .expect("write manifest");

        let rev = read_build_rev_metadata(&fake_lib);
        assert_eq!(rev.as_deref(), Some("b5432-cuda12.4"));

        assert!(validate_build_rev_metadata(Some("b5432-cuda12.4"), rev.as_deref(), &fake_lib).is_ok());
        assert!(validate_build_rev_metadata(None, rev.as_deref(), &fake_lib).is_ok());

        let mismatch =
            validate_build_rev_metadata(Some("b5999"), rev.as_deref(), &fake_lib).unwrap_err();
        assert!(matches!(
            mismatch,
            FfiError::BuildRevMismatch { expected, actual, .. }
            if expected == "b5999" && actual == "b5432-cuda12.4"
        ));

        // Loading a mismatched revision fails BEFORE calling LoadLibraryW/dlopen.
        let cfg = LlamaLoadConfig {
            explicit_lib_path: Some(fake_lib.clone()),
            expected_build_rev: Some("b5999".to_string()),
            ..Default::default()
        };
        let load_err = LlamaLibrary::load(&cfg).err().expect("must fail on rev mismatch");
        assert!(matches!(load_err, FfiError::BuildRevMismatch { .. }));

        // SHA-256 pinning also fails cleanly before OS loader invocation.
        let cfg_sha = LlamaLoadConfig {
            explicit_lib_path: Some(fake_lib.clone()),
            expected_sha256: Some("0000000000000000000000000000000000000000000000000000000000000000".to_string()),
            ..Default::default()
        };
        let sha_err = LlamaLibrary::load(&cfg_sha).err().expect("must fail on sha256 mismatch");
        assert!(matches!(sha_err, FfiError::Sha256Mismatch { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_staged_dll_returns_structured_load_failure_not_panic() {
        let dir = unique_temp_dir("corrupt-dll");
        let fake_lib = dir.join(expected_llama_library_name());
        fs::write(&fake_lib, b"corrupt binary payload").expect("write corrupt dll");

        let cfg = LlamaLoadConfig {
            explicit_lib_path: Some(fake_lib),
            ..Default::default()
        };
        let err = LlamaLibrary::load(&cfg).err().expect("must return error");
        assert!(matches!(err, FfiError::Unavailable(info) if info.code == "llama_library_load_failed"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn dll_directory_guard_sets_and_restores_search_dir() {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::System::LibraryLoader::GetDllDirectoryW;

        let read_dll_dir = || -> String {
            let mut buf = vec![0u16; 1024];
            // SAFETY: `buf` has space for `buf.len()` UTF-16 code units.
            let n = unsafe { GetDllDirectoryW(buf.len() as u32, buf.as_mut_ptr()) } as usize;
            if n == 0 || n >= buf.len() {
                String::new()
            } else {
                OsString::from_wide(&buf[..n]).to_string_lossy().into_owned()
            }
        };

        let dir = unique_temp_dir("dll-dir-guard");
        {
            let guard = DllDirectoryGuard::enter(Some(&dir));
            assert!(guard.active);
            let active_dir = read_dll_dir();
            assert!(
                active_dir.eq_ignore_ascii_case(&dir.to_string_lossy()),
                "expected active DLL directory '{}', got '{}'",
                dir.display(),
                active_dir
            );
        }
        assert!(
            read_dll_dir().is_empty(),
            "DllDirectoryGuard Drop must restore default Win32 DLL search directory"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
