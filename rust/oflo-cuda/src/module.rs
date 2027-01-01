//! Dual-track AOT fatbin loader & immutable `KernelTable` bound once at device init.
//!
//! Dual-Track Blackwell Purity:
//! - On `sm_120` / `sm_121` (RTX 5080/5090/RTX PRO/GB10): loads ONLY `common` + `sm120`
//!   kernels; NEVER loads or binds `sm100` (`tcgen05`/TMEM) modules.
//! - On `sm_100` / `sm_103` (B100/B200/GB200/B300): loads `common` + `sm100`.
//! - On `sm_86` / `sm_89` (Ampere/Ada LAN peers): loads `common` + `sm8x`.

use crate::abi::{CudaStreamHandle, OfloArchFamily};
use crate::driver::{
    CuFunction, CuModule, CudaContext, CudaError, CudaResult,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
};
use std::collections::HashMap;
use std::ffi::{c_int, c_uint, c_void, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

include!(concat!(env!("OUT_DIR"), "/embedded_fatbins.rs"));

/// Owned CUDA module loaded from an AOT fatbin / cubin / PTX image via `cuModuleLoadDataEx`.
pub struct CudaModule {
    ctx: Arc<CudaContext>,
    raw: CuModule,
    label: String,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn load_data(ctx: Arc<CudaContext>, label: impl Into<String>, image: &[u8]) -> CudaResult<Self> {
        let label = label.into();
        if image.is_empty() {
            return Err(CudaError::Fatbin(format!("empty fatbin image `{label}`")));
        }
        ctx.make_current()?;

        let mut info_log = vec![0u8; 4096];
        let mut err_log = vec![0u8; 4096];
        let mut info_sz = info_log.len() as u32;
        let mut err_sz = err_log.len() as u32;

        let mut opts: [c_int; 4] = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut opt_vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr() as *mut c_void,
            info_sz as usize as *mut c_void,
            err_log.as_mut_ptr() as *mut c_void,
            err_sz as usize as *mut c_void,
        ];

        let mut raw: CuModule = std::ptr::null_mut();
        let code = unsafe {
            (ctx.driver().cu_module_load_data_ex)(
                &mut raw,
                image.as_ptr() as *const c_void,
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        let _ = (&mut info_sz, &mut err_sz);

        if code != crate::driver::CUDA_SUCCESS {
            let err_nul = err_log.iter().position(|&b| b == 0).unwrap_or(err_log.len());
            let err_text = String::from_utf8_lossy(&err_log[..err_nul]).trim().to_string();
            let base = ctx.driver().check("cuModuleLoadDataEx", code).unwrap_err();
            return Err(CudaError::Fatbin(format!(
                "module `{label}` failed to load: {base}; jit_log=`{err_text}`"
            )));
        }

        Ok(Self { ctx, raw, label })
    }

    pub fn load_file(ctx: Arc<CudaContext>, path: &Path) -> CudaResult<Self> {
        let bytes = fs::read(path).map_err(|e| {
            CudaError::Fatbin(format!("failed to read `{}`: {e}", path.display()))
        })?;
        Self::load_data(ctx, path.display().to_string(), &bytes)
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn try_get_function(&self, name: &str) -> CudaResult<Option<CudaFunction>> {
        self.ctx.make_current()?;
        let cname = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument(format!("interior NUL in symbol `{name}`")))?;
        let mut func: CuFunction = std::ptr::null_mut();
        let code = unsafe { (self.ctx.driver().cu_module_get_function)(&mut func, self.raw, cname.as_ptr()) };
        if code == crate::driver::CUDA_SUCCESS {
            Ok(Some(CudaFunction { raw: func }))
        } else if code == 500 {
            // CUDA_ERROR_NOT_FOUND
            Ok(None)
        } else {
            self.ctx.driver().check("cuModuleGetFunction", code)?;
            unreachable!()
        }
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver().cu_module_unload)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Lightweight copyable kernel function handle (`CUfunction`).
#[derive(Debug, Clone, Copy)]
pub struct CudaFunction {
    raw: CuFunction,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    #[inline]
    pub fn raw(self) -> CuFunction {
        self.raw
    }

    /// Opts this kernel into >48 KiB dynamic shared memory (e.g. up to 99 KiB on SM86/89/120).
    pub fn set_max_dynamic_shared_size(self, ctx: &CudaContext, bytes: i32) -> CudaResult<()> {
        ctx.make_current()?;
        ctx.driver().check("cuFuncSetAttribute", unsafe {
            (ctx.driver().cu_func_set_attribute)(
                self.raw,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })
    }

    /// Launches this kernel via `cuLaunchKernel` on `stream`.
    ///
    /// # Safety
    /// Every pointer inside `kernel_params` must point to a valid argument value matching the
    /// C/CUDA signature of the target `__global__` entry point, and any device addresses passed
    /// must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        self,
        ctx: &CudaContext,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CudaStreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> CudaResult<()> {
        ctx.make_current()?;
        ctx.driver().check("cuLaunchKernel", {
            (ctx.driver().cu_launch_kernel)(
                self.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream.as_raw(),
                kernel_params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}

/// Resolved dual-track kernel table bound ONCE at device initialization.
/// Zero runtime arch branching or symbol string lookups inside hot decode loops.
#[derive(Debug, Clone)]
pub struct KernelTable {
    pub arch: OfloArchFamily,
    // Common kernels
    pub smoke_vector_add: Option<CudaFunction>,
    pub rmsnorm_f32: Option<CudaFunction>,
    pub layernorm_f32: Option<CudaFunction>,
    pub qk_rmsnorm_rope_kv_write: Option<CudaFunction>,
    pub swiglu_f32: Option<CudaFunction>,
    pub gelu_tanh_f32: Option<CudaFunction>,
    pub geglu_f32: Option<CudaFunction>,
    pub hc_pre_mix_f32: Option<CudaFunction>,
    pub hc_post_merge_f32: Option<CudaFunction>,
    pub embed_lookup_f32: Option<CudaFunction>,
    pub deltanet_conv1d_silu: Option<CudaFunction>,
    pub deltanet_recurrent_decode: Option<CudaFunction>,
    pub deltanet_wy_prefill: Option<CudaFunction>,
    pub deltanet_fused_decode_step: Option<CudaFunction>,
    pub moe_router_mailbox: Option<CudaFunction>,
    pub moe_prefill_bucket_gpu: Option<CudaFunction>,
    pub mailbox_wait_ack: Option<CudaFunction>,
    pub mailbox_epilogue_merge: Option<CudaFunction>,
    pub ple_gather_iq4nl: Option<CudaFunction>,
    pub engram_gated_inject: Option<CudaFunction>,
    pub argmax_f32: Option<CudaFunction>,
    pub argmax_f32_pass1: Option<CudaFunction>,
    pub argmax_f32_pass2: Option<CudaFunction>,
    // Additive v8.2 multi-architecture common kernels
    pub attn_gate_sigmoid_f32: Option<CudaFunction>,
    pub moe_router_mailbox_v2: Option<CudaFunction>,
    pub swiglu_clamp_f32: Option<CudaFunction>,
    pub qk_norm_bias_rope_kv_write_v2: Option<CudaFunction>,
    pub rope_apply_v2_f32: Option<CudaFunction>,
    pub rmsnorm_residual_f32: Option<CudaFunction>,
    pub logit_scale_softcap_f32: Option<CudaFunction>,
    pub dsv41_hc_mix_f32: Option<CudaFunction>,
    pub dsv41_hc_pre_f32: Option<CudaFunction>,
    pub dsv41_hc_post_f32: Option<CudaFunction>,
    pub mla_head_absorb_q_f32: Option<CudaFunction>,
    pub mla_head_expand_v_f32: Option<CudaFunction>,
    // Track-specialized kernels (sm120 OR sm100 OR sm8x)
    pub gemv: Option<CudaFunction>,
    pub gemv_iq: Option<CudaFunction>,
    pub gemv_batch: Option<CudaFunction>,
    pub gemv_fused2: Option<CudaFunction>,
    pub dequant_to_f32: Option<CudaFunction>,
    pub gemm_bf16_mma: Option<CudaFunction>,
    pub gemm_fp8_mma: Option<CudaFunction>,
    pub gemm_mxfp4_native_mma: Option<CudaFunction>,
    pub gemm_nvfp4_native_mma: Option<CudaFunction>,
    pub moe_grouped_gate_up_swiglu: Option<CudaFunction>,
    pub moe_grouped_down_canonical: Option<CudaFunction>,
    pub moe_filter_dma_staged: Option<CudaFunction>,
    pub zero_f32: Option<CudaFunction>,
    pub flash_attn_prefill: Option<CudaFunction>,
    pub flash_attn_decode_splitkv: Option<CudaFunction>,
    pub flash_attn_decode_splitkv_posdev: Option<CudaFunction>,
    pub flash_attn_splitkv_reduce: Option<CudaFunction>,
    pub mla_decode: Option<CudaFunction>,
    pub mla_decode_splitkv: Option<CudaFunction>,
    pub mla_splitkv_reduce: Option<CudaFunction>,
    pub mla_prefill: Option<CudaFunction>,
    pub csa2_indexer_score: Option<CudaFunction>,
    pub csa2_select_topk: Option<CudaFunction>,
    pub l2_warm_persist: Option<CudaFunction>,
    pub d2d_copy_u128: Option<CudaFunction>,
}

/// Owns all loaded `CudaModule` objects for a context plus the resolved `KernelTable`.
pub struct KernelLibrary {
    _modules: Vec<CudaModule>,
    table: KernelTable,
    by_name: HashMap<String, CudaFunction>,
}

fn should_load_file_for_arch(path: &Path, arch: OfloArchFamily) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "fatbin" | "cubin" | "ptx") {
        return false;
    }
    let norm = path.to_string_lossy().to_ascii_lowercase().replace('\\', "/");

    // STRICT DUAL-TRACK GUARD: never load sm100 tcgen05 fatbins on sm120/sm8x, or vice versa!
    let is_sm100 = norm.contains("/sm100/") || norm.contains("_sm100") || norm.contains("sm100.");
    let is_sm120 = norm.contains("/sm120/") || norm.contains("_sm120") || norm.contains("sm120.");
    let is_sm8x = norm.contains("/sm8x/") || norm.contains("_sm8x") || norm.contains("sm8x.");

    match arch {
        OfloArchFamily::BlackwellSm120 | OfloArchFamily::BlackwellSm121 => !is_sm100 && !is_sm8x,
        OfloArchFamily::BlackwellSm100 | OfloArchFamily::BlackwellSm103 => !is_sm120 && !is_sm8x,
        OfloArchFamily::AdaSm89 | OfloArchFamily::AmpereSm86 => !is_sm100 && !is_sm120,
        OfloArchFamily::CpuAvx512 | OfloArchFamily::CpuAvx2 => false,
    }
}

fn collect_fatbin_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if p.file_name().and_then(|s| s.to_str()) == Some("CMakeFiles") {
                continue;
            }
            collect_fatbin_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Returns the ordered list of runtime fatbin search locations (with ZERO baked developer paths):
/// 1. `OFLO_FATBIN_DIR` (preferred environment override; file or directory)
/// 2. Legacy `OFLO_FATBIN_PATH` / `OFLO_CUDA_BUILD_DIR` (if explicitly set in environment)
/// 3. `<exe_dir>/fatbins`
/// 4. `<exe_dir>/../fatbins`
/// 5. `<exe_dir>`
pub fn discover_fatbin_search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };

    if let Ok(explicit_dir) = std::env::var("OFLO_FATBIN_DIR") {
        let trimmed = explicit_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            push_unique(p.clone());
            push_unique(p.join("fatbins"));
        }
    }
    if let Ok(explicit_path) = std::env::var("OFLO_FATBIN_PATH") {
        let trimmed = explicit_path.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed));
        }
    }
    if let Ok(build_dir) = std::env::var("OFLO_CUDA_BUILD_DIR") {
        let trimmed = build_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            push_unique(p.join("fatbins"));
            push_unique(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            push_unique(exe_dir.join("fatbins"));
            if let Some(parent) = exe_dir.parent() {
                push_unique(parent.join("fatbins"));
            }
            push_unique(exe_dir.to_path_buf());
        }
    }

    dirs
}

impl KernelLibrary {
    /// Auto-discovers and loads AOT fatbins strictly via:
    /// 1. `OFLO_FATBIN_DIR` (or legacy `OFLO_FATBIN_PATH` / `OFLO_CUDA_BUILD_DIR` if set)
    /// 2. `<exe_dir>/fatbins`
    /// 3. `<exe_dir>/../fatbins`
    /// 4. `<exe_dir>`
    /// 5. Embedded unified fatbin fallback (if compiled in)
    /// 6. Clean error enabling graceful CPU fallback (ZERO baked developer paths).
    pub fn load_default(ctx: Arc<CudaContext>) -> CudaResult<Arc<Self>> {
        for candidate in discover_fatbin_search_dirs() {
            if candidate.is_file() {
                return Self::load_single_file(ctx, &candidate);
            }
            if candidate.is_dir() {
                if let Ok(lib) = Self::load_from_dir(Arc::clone(&ctx), &candidate) {
                    return Ok(lib);
                }
            }
        }

        if let Some(embedded) = EMBEDDED_UNIFIED_FATBIN {
            let module =
                CudaModule::load_data(Arc::clone(&ctx), "embedded:oflo_kernels.fatbin", embedded)?;
            return Self::from_modules(ctx.arch(), vec![module]);
        }

        Err(CudaError::Fatbin(
            "no AOT fatbin found (checked OFLO_FATBIN_DIR, <exe_dir>/fatbins, <exe_dir>/../fatbins, and embedded fallback); fall back to CPU".to_string(),
        ))
    }

    pub fn load_single_file(ctx: Arc<CudaContext>, path: &Path) -> CudaResult<Arc<Self>> {
        let module = CudaModule::load_file(Arc::clone(&ctx), path)?;
        Self::from_modules(ctx.arch(), vec![module])
    }

    pub fn load_from_dir(ctx: Arc<CudaContext>, dir: &Path) -> CudaResult<Arc<Self>> {
        let arch = ctx.arch();
        // Prefer unified oflo_kernels.fatbin if present directly in `dir`
        let unified = dir.join("oflo_kernels.fatbin");
        if unified.is_file() {
            return Self::load_single_file(ctx, &unified);
        }

        let mut files = Vec::new();
        collect_fatbin_files(dir, &mut files);
        files.sort();
        files.retain(|p| should_load_file_for_arch(p, arch));

        if files.is_empty() {
            return Err(CudaError::Fatbin(format!(
                "no compatible .fatbin/.cubin/.ptx files found under `{}` for {:?}",
                dir.display(),
                arch
            )));
        }

        let mut modules = Vec::with_capacity(files.len());
        for path in files {
            modules.push(CudaModule::load_file(Arc::clone(&ctx), &path)?);
        }
        Self::from_modules(arch, modules)
    }

    pub fn from_modules(arch: OfloArchFamily, modules: Vec<CudaModule>) -> CudaResult<Arc<Self>> {
        let mut by_name = HashMap::new();
        let resolve = |modules: &[CudaModule],
                       by_name: &mut HashMap<String, CudaFunction>,
                       names: &[&str]|
         -> CudaResult<Option<CudaFunction>> {
            for &sym in names {
                if let Some(&f) = by_name.get(sym) {
                    return Ok(Some(f));
                }
                for m in modules {
                    if let Some(f) = m.try_get_function(sym)? {
                        by_name.insert(sym.to_string(), f);
                        return Ok(Some(f));
                    }
                }
            }
            Ok(None)
        };

        let table = match arch {
            OfloArchFamily::BlackwellSm120 | OfloArchFamily::BlackwellSm121 => KernelTable {
                arch,
                smoke_vector_add: resolve(&modules, &mut by_name, &["oflo_smoke_vector_add_f32"])?,
                rmsnorm_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_f32"])?,
                layernorm_f32: resolve(&modules, &mut by_name, &["oflo_layernorm_f32"])?,
                qk_rmsnorm_rope_kv_write: resolve(&modules, &mut by_name, &["oflo_qk_rmsnorm_rope_kv_write"])?,
                swiglu_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_f32"])?,
                gelu_tanh_f32: resolve(&modules, &mut by_name, &["oflo_gelu_tanh_f32"])?,
                geglu_f32: resolve(&modules, &mut by_name, &["oflo_geglu_f32"])?,
                hc_pre_mix_f32: resolve(&modules, &mut by_name, &["oflo_hc_pre_mix_f32"])?,
                hc_post_merge_f32: resolve(&modules, &mut by_name, &["oflo_hc_post_merge_f32"])?,
                embed_lookup_f32: resolve(&modules, &mut by_name, &["oflo_embed_lookup_f32"])?,
                deltanet_conv1d_silu: resolve(&modules, &mut by_name, &["oflo_deltanet_conv1d_silu_f32"])?,
                deltanet_recurrent_decode: resolve(&modules, &mut by_name, &["oflo_deltanet_recurrent_decode_f32"])?,
                deltanet_wy_prefill: resolve(&modules, &mut by_name, &["oflo_deltanet_wy_prefill_f32"])?,
                deltanet_fused_decode_step: resolve(&modules, &mut by_name, &["oflo_deltanet_fused_decode_step_f32"])?,
                moe_router_mailbox: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_f32"])?,
                moe_prefill_bucket_gpu: resolve(&modules, &mut by_name, &["oflo_moe_prefill_bucket_gpu"])?,
                mailbox_wait_ack: resolve(&modules, &mut by_name, &["oflo_mailbox_wait_ack"])?,
                mailbox_epilogue_merge: resolve(&modules, &mut by_name, &["oflo_mailbox_epilogue_merge_f32"])?,
                ple_gather_iq4nl: resolve(&modules, &mut by_name, &["oflo_ple_gather_iq4nl_f32"])?,
                engram_gated_inject: resolve(&modules, &mut by_name, &["oflo_engram_gated_inject_f32"])?,
                argmax_f32: resolve(&modules, &mut by_name, &["oflo_argmax_f32"])?,
                argmax_f32_pass1: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass1"])?,
                argmax_f32_pass2: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass2"])?,
                attn_gate_sigmoid_f32: resolve(&modules, &mut by_name, &["oflo_attn_gate_sigmoid_f32"])?,
                moe_router_mailbox_v2: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_v2_f32"])?,
                swiglu_clamp_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_clamp_f32"])?,
                qk_norm_bias_rope_kv_write_v2: resolve(&modules, &mut by_name, &["oflo_qk_norm_bias_rope_kv_write_v2"])?,
                rope_apply_v2_f32: resolve(&modules, &mut by_name, &["oflo_rope_apply_v2_f32"])?,
                rmsnorm_residual_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_residual_f32"])?,
                logit_scale_softcap_f32: resolve(&modules, &mut by_name, &["oflo_logit_scale_softcap_f32"])?,
                dsv41_hc_mix_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_mix_f32"])?,
                dsv41_hc_pre_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_pre_f32"])?,
                dsv41_hc_post_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_post_f32"])?,
                mla_head_absorb_q_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_absorb_q_f32"])?,
                mla_head_expand_v_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_expand_v_f32"])?,
                gemv: resolve(&modules, &mut by_name, &["oflo_gemv_sm120"])?,
                gemv_iq: resolve(&modules, &mut by_name, &["oflo_gemv_iq_sm120", "oflo_gemv_sm120"])?,
                gemv_batch: resolve(&modules, &mut by_name, &["oflo_gemv_batch_sm120"])?,
                gemv_fused2: resolve(&modules, &mut by_name, &["oflo_gemv_fused2_sm120"])?,
                dequant_to_f32: resolve(&modules, &mut by_name, &["oflo_dequant_to_f32_sm120", "oflo_dequant_to_f32"])?,
                gemm_bf16_mma: resolve(&modules, &mut by_name, &["oflo_gemm_bf16_mma_sm120"])?,
                gemm_fp8_mma: resolve(&modules, &mut by_name, &["oflo_gemm_fp8_mma_sm120"])?,
                gemm_mxfp4_native_mma: resolve(&modules, &mut by_name, &["oflo_gemm_mxfp4_native_mma_sm120"])?,
                gemm_nvfp4_native_mma: resolve(&modules, &mut by_name, &["oflo_gemm_nvfp4_native_mma_sm120"])?,
                moe_grouped_gate_up_swiglu: resolve(&modules, &mut by_name, &["oflo_moe_grouped_gate_up_swiglu_sm120"])?,
                moe_grouped_down_canonical: resolve(&modules, &mut by_name, &["oflo_moe_grouped_down_canonical_sm120"])?,
                moe_filter_dma_staged: resolve(&modules, &mut by_name, &["oflo_moe_filter_dma_staged_sm120", "oflo_moe_filter_dma_staged"])?,
                zero_f32: resolve(&modules, &mut by_name, &["oflo_zero_f32_sm120", "oflo_zero_f32"])?,
                flash_attn_prefill: resolve(&modules, &mut by_name, &["oflo_flash_attn_prefill_sm120"])?,
                flash_attn_decode_splitkv: resolve(&modules, &mut by_name, &["oflo_flash_attn_decode_splitkv_sm120"])?,
                flash_attn_decode_splitkv_posdev: resolve(&modules, &mut by_name, &["oflo_flash_attn_decode_splitkv_posdev_sm120"])?,
                flash_attn_splitkv_reduce: resolve(&modules, &mut by_name, &["oflo_flash_attn_splitkv_reduce_sm120"])?,
                mla_decode: resolve(&modules, &mut by_name, &["oflo_mla_decode_sm120", "oflo_mla_decode_common"])?,
                mla_decode_splitkv: resolve(&modules, &mut by_name, &["oflo_mla_decode_splitkv_sm120"])?,
                mla_splitkv_reduce: resolve(&modules, &mut by_name, &["oflo_mla_splitkv_reduce_sm120"])?,
                mla_prefill: resolve(&modules, &mut by_name, &["oflo_mla_prefill_sm120"])?,
                csa2_indexer_score: resolve(&modules, &mut by_name, &["oflo_csa2_indexer_score_sm120", "oflo_csa2_indexer_score_common"])?,
                csa2_select_topk: resolve(&modules, &mut by_name, &["oflo_csa2_select_topk_sm120"])?,
                l2_warm_persist: resolve(&modules, &mut by_name, &["oflo_l2_warm_persist_sm120"])?,
                d2d_copy_u128: resolve(&modules, &mut by_name, &["oflo_d2d_copy_u128_sm120", "oflo_d2d_copy_u128"])?,
            },
            OfloArchFamily::BlackwellSm100 | OfloArchFamily::BlackwellSm103 => KernelTable {
                arch,
                smoke_vector_add: resolve(&modules, &mut by_name, &["oflo_smoke_vector_add_f32"])?,
                rmsnorm_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_f32"])?,
                layernorm_f32: resolve(&modules, &mut by_name, &["oflo_layernorm_f32"])?,
                qk_rmsnorm_rope_kv_write: resolve(&modules, &mut by_name, &["oflo_qk_rmsnorm_rope_kv_write"])?,
                swiglu_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_f32"])?,
                gelu_tanh_f32: resolve(&modules, &mut by_name, &["oflo_gelu_tanh_f32"])?,
                geglu_f32: resolve(&modules, &mut by_name, &["oflo_geglu_f32"])?,
                hc_pre_mix_f32: resolve(&modules, &mut by_name, &["oflo_hc_pre_mix_f32"])?,
                hc_post_merge_f32: resolve(&modules, &mut by_name, &["oflo_hc_post_merge_f32"])?,
                embed_lookup_f32: resolve(&modules, &mut by_name, &["oflo_embed_lookup_f32"])?,
                deltanet_conv1d_silu: resolve(&modules, &mut by_name, &["oflo_deltanet_conv1d_silu_f32"])?,
                deltanet_recurrent_decode: resolve(&modules, &mut by_name, &["oflo_deltanet_recurrent_decode_f32"])?,
                deltanet_wy_prefill: resolve(&modules, &mut by_name, &["oflo_deltanet_wy_prefill_f32"])?,
                deltanet_fused_decode_step: resolve(&modules, &mut by_name, &["oflo_deltanet_fused_decode_step_f32"])?,
                moe_router_mailbox: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_f32"])?,
                moe_prefill_bucket_gpu: resolve(&modules, &mut by_name, &["oflo_moe_prefill_bucket_gpu"])?,
                mailbox_wait_ack: resolve(&modules, &mut by_name, &["oflo_mailbox_wait_ack"])?,
                mailbox_epilogue_merge: resolve(&modules, &mut by_name, &["oflo_mailbox_epilogue_merge_f32"])?,
                ple_gather_iq4nl: resolve(&modules, &mut by_name, &["oflo_ple_gather_iq4nl_f32"])?,
                engram_gated_inject: resolve(&modules, &mut by_name, &["oflo_engram_gated_inject_f32"])?,
                argmax_f32: resolve(&modules, &mut by_name, &["oflo_argmax_f32"])?,
                argmax_f32_pass1: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass1"])?,
                argmax_f32_pass2: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass2"])?,
                attn_gate_sigmoid_f32: resolve(&modules, &mut by_name, &["oflo_attn_gate_sigmoid_f32"])?,
                moe_router_mailbox_v2: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_v2_f32"])?,
                swiglu_clamp_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_clamp_f32"])?,
                qk_norm_bias_rope_kv_write_v2: resolve(&modules, &mut by_name, &["oflo_qk_norm_bias_rope_kv_write_v2"])?,
                rope_apply_v2_f32: resolve(&modules, &mut by_name, &["oflo_rope_apply_v2_f32"])?,
                rmsnorm_residual_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_residual_f32"])?,
                logit_scale_softcap_f32: resolve(&modules, &mut by_name, &["oflo_logit_scale_softcap_f32"])?,
                dsv41_hc_mix_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_mix_f32"])?,
                dsv41_hc_pre_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_pre_f32"])?,
                dsv41_hc_post_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_post_f32"])?,
                mla_head_absorb_q_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_absorb_q_f32"])?,
                mla_head_expand_v_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_expand_v_f32"])?,
                gemv: resolve(&modules, &mut by_name, &["oflo_gemv_sm100"])?,
                gemv_iq: resolve(&modules, &mut by_name, &["oflo_gemv_sm100"])?,
                gemv_batch: resolve(&modules, &mut by_name, &["oflo_gemm_tcgen05_sm100"])?,
                gemv_fused2: None,
                dequant_to_f32: resolve(&modules, &mut by_name, &["oflo_dequant_to_f32"])?,
                gemm_bf16_mma: resolve(&modules, &mut by_name, &["oflo_gemm_tcgen05_sm100"])?,
                gemm_fp8_mma: resolve(&modules, &mut by_name, &["oflo_gemm_tcgen05_sm100"])?,
                gemm_mxfp4_native_mma: None,
                gemm_nvfp4_native_mma: None,
                moe_grouped_gate_up_swiglu: resolve(&modules, &mut by_name, &["oflo_moe_grouped_gate_up_swiglu_sm100"])?,
                moe_grouped_down_canonical: resolve(&modules, &mut by_name, &["oflo_moe_grouped_down_canonical_sm100"])?,
                moe_filter_dma_staged: resolve(&modules, &mut by_name, &["oflo_moe_filter_dma_staged"])?,
                zero_f32: resolve(&modules, &mut by_name, &["oflo_zero_f32"])?,
                flash_attn_prefill: resolve(&modules, &mut by_name, &["oflo_flash_attn_prefill_sm100"])?,
                flash_attn_decode_splitkv: resolve(&modules, &mut by_name, &["oflo_flash_attn_decode_splitkv_sm100"])?,
                flash_attn_decode_splitkv_posdev: None,
                flash_attn_splitkv_reduce: resolve(&modules, &mut by_name, &["oflo_flash_attn_splitkv_reduce_sm100"])?,
                mla_decode: resolve(&modules, &mut by_name, &["oflo_mla_decode_common"])?,
                mla_decode_splitkv: None,
                mla_splitkv_reduce: None,
                mla_prefill: None,
                csa2_indexer_score: resolve(&modules, &mut by_name, &["oflo_csa2_indexer_score_common"])?,
                csa2_select_topk: None,
                l2_warm_persist: None,
                d2d_copy_u128: resolve(&modules, &mut by_name, &["oflo_d2d_copy_u128"])?,
            },
            _ => KernelTable {
                arch,
                smoke_vector_add: resolve(&modules, &mut by_name, &["oflo_smoke_vector_add_f32"])?,
                rmsnorm_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_f32"])?,
                layernorm_f32: resolve(&modules, &mut by_name, &["oflo_layernorm_f32"])?,
                qk_rmsnorm_rope_kv_write: resolve(&modules, &mut by_name, &["oflo_qk_rmsnorm_rope_kv_write"])?,
                swiglu_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_f32"])?,
                gelu_tanh_f32: resolve(&modules, &mut by_name, &["oflo_gelu_tanh_f32"])?,
                geglu_f32: resolve(&modules, &mut by_name, &["oflo_geglu_f32"])?,
                hc_pre_mix_f32: resolve(&modules, &mut by_name, &["oflo_hc_pre_mix_f32"])?,
                hc_post_merge_f32: resolve(&modules, &mut by_name, &["oflo_hc_post_merge_f32"])?,
                embed_lookup_f32: resolve(&modules, &mut by_name, &["oflo_embed_lookup_f32"])?,
                deltanet_conv1d_silu: resolve(&modules, &mut by_name, &["oflo_deltanet_conv1d_silu_f32"])?,
                deltanet_recurrent_decode: resolve(&modules, &mut by_name, &["oflo_deltanet_recurrent_decode_f32"])?,
                deltanet_wy_prefill: resolve(&modules, &mut by_name, &["oflo_deltanet_wy_prefill_f32"])?,
                deltanet_fused_decode_step: resolve(&modules, &mut by_name, &["oflo_deltanet_fused_decode_step_f32"])?,
                moe_router_mailbox: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_f32"])?,
                moe_prefill_bucket_gpu: resolve(&modules, &mut by_name, &["oflo_moe_prefill_bucket_gpu"])?,
                mailbox_wait_ack: resolve(&modules, &mut by_name, &["oflo_mailbox_wait_ack"])?,
                mailbox_epilogue_merge: resolve(&modules, &mut by_name, &["oflo_mailbox_epilogue_merge_f32"])?,
                ple_gather_iq4nl: resolve(&modules, &mut by_name, &["oflo_ple_gather_iq4nl_f32"])?,
                engram_gated_inject: resolve(&modules, &mut by_name, &["oflo_engram_gated_inject_f32"])?,
                argmax_f32: resolve(&modules, &mut by_name, &["oflo_argmax_f32"])?,
                argmax_f32_pass1: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass1"])?,
                argmax_f32_pass2: resolve(&modules, &mut by_name, &["oflo_argmax_f32_pass2"])?,
                attn_gate_sigmoid_f32: resolve(&modules, &mut by_name, &["oflo_attn_gate_sigmoid_f32"])?,
                moe_router_mailbox_v2: resolve(&modules, &mut by_name, &["oflo_moe_router_mailbox_v2_f32"])?,
                swiglu_clamp_f32: resolve(&modules, &mut by_name, &["oflo_swiglu_clamp_f32"])?,
                qk_norm_bias_rope_kv_write_v2: resolve(&modules, &mut by_name, &["oflo_qk_norm_bias_rope_kv_write_v2"])?,
                rope_apply_v2_f32: resolve(&modules, &mut by_name, &["oflo_rope_apply_v2_f32"])?,
                rmsnorm_residual_f32: resolve(&modules, &mut by_name, &["oflo_rmsnorm_residual_f32"])?,
                logit_scale_softcap_f32: resolve(&modules, &mut by_name, &["oflo_logit_scale_softcap_f32"])?,
                dsv41_hc_mix_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_mix_f32"])?,
                dsv41_hc_pre_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_pre_f32"])?,
                dsv41_hc_post_f32: resolve(&modules, &mut by_name, &["oflo_dsv41_hc_post_f32"])?,
                mla_head_absorb_q_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_absorb_q_f32"])?,
                mla_head_expand_v_f32: resolve(&modules, &mut by_name, &["oflo_mla_head_expand_v_f32"])?,
                gemv: resolve(&modules, &mut by_name, &["oflo_gemv_sm8x"])?,
                gemv_iq: resolve(&modules, &mut by_name, &["oflo_gemv_sm8x"])?,
                gemv_batch: resolve(&modules, &mut by_name, &["oflo_gemm_sm8x"])?,
                gemv_fused2: None,
                dequant_to_f32: resolve(&modules, &mut by_name, &["oflo_dequant_to_f32"])?,
                gemm_bf16_mma: resolve(&modules, &mut by_name, &["oflo_gemm_sm8x"])?,
                gemm_fp8_mma: resolve(&modules, &mut by_name, &["oflo_gemm_sm8x"])?,
                gemm_mxfp4_native_mma: None,
                gemm_nvfp4_native_mma: None,
                moe_grouped_gate_up_swiglu: resolve(&modules, &mut by_name, &["oflo_moe_grouped_gate_up_swiglu_sm8x"])?,
                moe_grouped_down_canonical: resolve(&modules, &mut by_name, &["oflo_moe_grouped_down_canonical_sm8x"])?,
                moe_filter_dma_staged: resolve(&modules, &mut by_name, &["oflo_moe_filter_dma_staged"])?,
                zero_f32: resolve(&modules, &mut by_name, &["oflo_zero_f32"])?,
                flash_attn_prefill: resolve(&modules, &mut by_name, &["oflo_flash_attn_prefill_sm8x"])?,
                flash_attn_decode_splitkv: resolve(&modules, &mut by_name, &["oflo_flash_attn_decode_splitkv_sm8x"])?,
                flash_attn_decode_splitkv_posdev: None,
                flash_attn_splitkv_reduce: resolve(&modules, &mut by_name, &["oflo_flash_attn_splitkv_reduce_sm8x"])?,
                mla_decode: resolve(&modules, &mut by_name, &["oflo_mla_decode_sm8x", "oflo_mla_decode_common"])?,
                mla_decode_splitkv: None,
                mla_splitkv_reduce: None,
                mla_prefill: None,
                csa2_indexer_score: resolve(&modules, &mut by_name, &["oflo_csa2_indexer_score_sm8x", "oflo_csa2_indexer_score_common"])?,
                csa2_select_topk: None,
                l2_warm_persist: None,
                d2d_copy_u128: resolve(&modules, &mut by_name, &["oflo_d2d_copy_u128"])?,
            },
        };

        // Opt DeltaNet WY prefill into 91,392 B dynamic SMEM once at module load (CUDA-Graph safe).
        if let (Some(wy_fn), Some(first_mod)) = (table.deltanet_wy_prefill, modules.first()) {
            let max_optin = first_mod.ctx.props().max_shared_mem_optin;
            let req_bytes = 91_392u32;
            if max_optin >= req_bytes {
                wy_fn.set_max_dynamic_shared_size(&first_mod.ctx, req_bytes as i32)?;
            }
        }

        Ok(Arc::new(Self {
            _modules: modules,
            table,
            by_name,
        }))
    }

    #[inline]
    pub fn table(&self) -> &KernelTable {
        &self.table
    }

    pub fn function_by_name(&self, name: &str) -> Option<CudaFunction> {
        self.by_name.get(name).copied()
    }

    pub fn module_count(&self) -> usize {
        self._modules.len()
    }

    pub fn resolved_symbol_count(&self) -> usize {
        self.by_name.len()
    }
}
