use crate::models::{
    ContextWindowMode, GgufHeaderInfo, GpuInfo, SlotAllocationMode, SlotConfig, SlotOptionPreview,
    VramFitStatus,
};
use std::process::Command;

const MIB: f64 = 1024.0 * 1024.0;
const CONTEXT_LADDER: [i32; 4] = [32768, 16384, 8192, 4096];

pub fn normalize_kv_cache_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => "auto",
        "f16" | "fp16" | "bf16" => "f16",
        "q4_0" | "q4_1" => "q4_0",
        "q8_0" => "q8_0",
        _ => "q8_0",
    }
}

pub fn resolve_concrete_kv_fallback(
    resolved_kv: Option<&str>,
    requested_kv: Option<&str>,
) -> &'static str {
    if let Some(first) = resolved_kv {
        match first.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "bf16" => return "f16",
            "q4_0" | "q4_1" => return "q4_0",
            "q8_0" => return "q8_0",
            _ => {}
        }
    }
    if let Some(second) = requested_kv {
        match second.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "bf16" => return "f16",
            "q4_0" | "q4_1" => return "q4_0",
            _ => {}
        }
    }
    "q8_0"
}

pub fn clamp_manual_context(requested_tokens: i32, native_ctx: i32) -> i32 {
    let max_allowed = native_ctx.clamp(4096, 131072);
    let clamped = requested_tokens.clamp(4096, max_allowed);
    ((clamped / 4096) * 4096).max(4096)
}

pub fn kv_bytes_per_token(gguf: Option<&GgufHeaderInfo>, kv_type: &str) -> f64 {
    let kv_layers = gguf
        .map(|g| {
            if g.kv_layer_count > 0 {
                g.kv_layer_count
            } else {
                g.block_count
            }
        })
        .unwrap_or(32)
        .max(1);
    let kv_heads = gguf.map(|g| g.head_count_kv).unwrap_or(8).max(1);
    let dim_k = gguf.map(|g| g.head_dim_k).unwrap_or(128).max(32);
    let dim_v = gguf.map(|g| g.head_dim_v).unwrap_or(dim_k).max(32);

    let quant_factor = match resolve_concrete_kv_fallback(Some(kv_type), None) {
        "f16" => 2.0,
        "q4_0" => 0.5625,
        _ => 1.0625, // q8_0: 34 bytes per 32 elements
    };

    (kv_layers as f64) * (kv_heads as f64) * ((dim_k + dim_v) as f64) * quant_factor
}

pub fn estimate_worker_kv_cache_mb(
    gguf: Option<&GgufHeaderInfo>,
    kv_cache_type: &str,
    ctx_per_slot: u32,
    worker_slots: u32,
) -> u64 {
    let concrete = resolve_concrete_kv_fallback(Some(kv_cache_type), None);
    let per_tok = kv_bytes_per_token(gguf, concrete);
    let total_tokens = (ctx_per_slot.max(4096) as f64) * (worker_slots.max(1) as f64);
    ((per_tok * total_tokens) / MIB).ceil().max(256.0) as u64
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_auto_kv_cache_type(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    host_cap: i32,
    slot_mode: SlotAllocationMode,
    manual_count: i32,
    context_mode: ContextWindowMode,
    manual_context_tokens: Option<i32>,
    kv_cache_type: &str,
) -> &'static str {
    let mode_key = normalize_kv_cache_mode(kv_cache_type);
    if mode_key != "auto" {
        return mode_key;
    }

    if gpu_total_vram_mb <= 0 || model_size_bytes <= 0 {
        return "q8_0";
    }

    let model_mb = (model_size_bytes as f64) / MIB;
    let safety_mb = ((gpu_total_vram_mb as f64) * 0.06).max(1024.0);
    let compute_mb = (model_mb * 0.04 + 256.0).clamp(384.0, 1280.0);
    let avail_kv_mb = (gpu_total_vram_mb as f64) - model_mb - safety_mb - compute_mb;

    if avail_kv_mb <= 64.0 {
        return "q4_0";
    }

    let native_ctx = gguf
        .map(|g| g.context_length)
        .filter(|&c| c > 0)
        .unwrap_or(32768)
        .max(4096);
    let clamped_manual = manual_count.clamp(1, 8);
    let probe_ctx = match (context_mode, manual_context_tokens) {
        (ContextWindowMode::Manual, Some(req)) => clamp_manual_context(req, native_ctx),
        _ => native_ctx.min(32768),
    };
    let safe_host_cap = host_cap.clamp(1, 8);
    let comfort_slots = if slot_mode == SlotAllocationMode::Manual {
        clamped_manual
    } else {
        safe_host_cap.clamp(1, 4)
    };
    let min_parallel = if slot_mode == SlotAllocationMode::Manual {
        clamped_manual
    } else {
        safe_host_cap.clamp(1, 2)
    };

    let slot_mb = |kv: &str| ((kv_bytes_per_token(gguf, kv) * probe_ctx as f64) / MIB).max(1.0);

    if slot_mb("f16") * (comfort_slots as f64) <= avail_kv_mb * 0.70 {
        "f16"
    } else if slot_mb("q8_0") * (min_parallel as f64) <= avail_kv_mb {
        "q8_0"
    } else {
        "q4_0"
    }
}

#[allow(clippy::too_many_arguments)]
pub fn calculate_slots(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    logical_cores: usize,
    free_system_ram_mb: i64,
    mode: SlotAllocationMode,
    manual_count: i32,
    kv_cache_type: &str,
) -> SlotConfig {
    calculate_slots_with_context(
        model_size_bytes,
        gguf,
        gpu_total_vram_mb,
        logical_cores,
        free_system_ram_mb,
        mode,
        manual_count,
        kv_cache_type,
        ContextWindowMode::Auto,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn calculate_slots_with_context(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    logical_cores: usize,
    free_system_ram_mb: i64,
    mode: SlotAllocationMode,
    manual_count: i32,
    kv_cache_type: &str,
    context_mode: ContextWindowMode,
    manual_context_tokens: Option<i32>,
) -> SlotConfig {
    let clamped_manual = manual_count.clamp(1, 8);
    let requested_kv = normalize_kv_cache_mode(kv_cache_type);
    let native_ctx = gguf
        .map(|g| g.context_length)
        .filter(|&c| c > 0)
        .unwrap_or(32768)
        .max(4096);
    let use_manual_ctx =
        context_mode == ContextWindowMode::Manual && manual_context_tokens.is_some();
    let normalized_manual_ctx = if use_manual_ctx {
        manual_context_tokens.map(|req| clamp_manual_context(req, native_ctx))
    } else {
        None
    };
    let effective_ctx_mode = if normalized_manual_ctx.is_some() {
        ContextWindowMode::Manual
    } else {
        ContextWindowMode::Auto
    };

    let cores = if logical_cores > 0 {
        logical_cores
    } else {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .max(2)
    };
    let cpu_cap = ((cores / 2) as i32).clamp(1, 8);
    let ram_cap = if free_system_ram_mb > 0 {
        (((free_system_ram_mb - 4096) / 1024) as i32).clamp(1, 8)
    } else {
        8
    };
    let host_cap = cpu_cap.min(ram_cap).max(1);

    let resolved_kv = resolve_auto_kv_cache_type(
        model_size_bytes,
        gguf,
        gpu_total_vram_mb,
        host_cap,
        mode,
        clamped_manual,
        effective_ctx_mode,
        normalized_manual_ctx,
        requested_kv,
    );
    let kv_label = if requested_kv == "auto" {
        format!("auto ({resolved_kv})")
    } else {
        resolved_kv.to_string()
    };

    if gpu_total_vram_mb <= 0 || model_size_bytes <= 0 {
        let fallback_slots = if mode == SlotAllocationMode::Manual {
            clamped_manual
        } else {
            2
        };
        let fallback_ctx = normalized_manual_ctx.unwrap_or_else(|| native_ctx.min(16384));
        return SlotConfig {
            mode,
            manual_count: clamped_manual,
            resolved_count: fallback_slots,
            kv_per_slot_tokens: fallback_ctx,
            ctx_total_tokens: fallback_slots * fallback_ctx,
            kv_cache_type: requested_kv.to_string(),
            resolved_kv_cache_type: resolved_kv.to_string(),
            context_mode: effective_ctx_mode,
            manual_context_tokens: normalized_manual_ctx,
            fit_status: VramFitStatus::UnknownHardware,
            rationale: format!(
                "No NVIDIA GPU VRAM telemetry detected; using conservative default slot budget ({kv_label})."
            ),
        };
    }

    let model_mb = (model_size_bytes as f64) / MIB;
    let safety_mb = ((gpu_total_vram_mb as f64) * 0.06).max(1024.0);
    let compute_mb = (model_mb * 0.04 + 256.0).clamp(384.0, 1280.0);
    let avail_kv_mb = (gpu_total_vram_mb as f64) - model_mb - safety_mb - compute_mb;
    let kv_per_tok_bytes = kv_bytes_per_token(gguf, resolved_kv);

    if avail_kv_mb <= 64.0 {
        let slots = if mode == SlotAllocationMode::Manual {
            clamped_manual
        } else {
            1
        };
        let min_ctx = normalized_manual_ctx.unwrap_or_else(|| native_ctx.min(4096));
        return SlotConfig {
            mode,
            manual_count: clamped_manual,
            resolved_count: slots,
            kv_per_slot_tokens: min_ctx,
            ctx_total_tokens: slots * min_ctx,
            kv_cache_type: requested_kv.to_string(),
            resolved_kv_cache_type: resolved_kv.to_string(),
            context_mode: effective_ctx_mode,
            manual_context_tokens: normalized_manual_ctx,
            fit_status: VramFitStatus::CpuOffloadRisk,
            rationale: format!(
                "{:.1} GB VRAM - {:.1} GB model - {:.1} GB overhead = {:.0} MiB KV -> CPU offload risk ({} slot @ {}k {}).",
                gpu_total_vram_mb as f64 / 1024.0,
                model_mb / 1024.0,
                (safety_mb + compute_mb) / 1024.0,
                avail_kv_mb.max(0.0),
                slots,
                min_ctx / 1024,
                kv_label
            ),
        };
    }

    if let (ContextWindowMode::Manual, Some(chosen_ctx)) =
        (effective_ctx_mode, normalized_manual_ctx)
    {
        let kv_slot_mb = ((kv_per_tok_bytes * chosen_ctx as f64) / MIB).max(1.0);
        if mode == SlotAllocationMode::Auto {
            let vram_slots = (avail_kv_mb / kv_slot_mb).floor() as i32;
            let best_slots = vram_slots.max(1).min(host_cap).clamp(1, 8);
            let fit = if vram_slots >= 1 {
                VramFitStatus::FitsVram
            } else {
                VramFitStatus::CpuOffloadRisk
            };
            let rationale = format!(
                "{:.1} GB VRAM - {:.1} GB model - {:.1} GB overhead = {:.2} GB KV; {:.0} MiB/slot @ manual {}k {} -> {} slots (host cap {}).",
                gpu_total_vram_mb as f64 / 1024.0,
                model_mb / 1024.0,
                (safety_mb + compute_mb) / 1024.0,
                avail_kv_mb / 1024.0,
                kv_slot_mb,
                chosen_ctx / 1024,
                kv_label,
                best_slots,
                host_cap
            );
            return SlotConfig {
                mode: SlotAllocationMode::Auto,
                manual_count: clamped_manual,
                resolved_count: best_slots,
                kv_per_slot_tokens: chosen_ctx,
                ctx_total_tokens: best_slots * chosen_ctx,
                kv_cache_type: requested_kv.to_string(),
                resolved_kv_cache_type: resolved_kv.to_string(),
                context_mode: ContextWindowMode::Manual,
                manual_context_tokens: Some(chosen_ctx),
                fit_status: fit,
                rationale,
            };
        } else {
            let needed_kv_mb = kv_slot_mb * (clamped_manual as f64);
            let fit = if needed_kv_mb <= avail_kv_mb {
                VramFitStatus::FitsVram
            } else {
                VramFitStatus::CpuOffloadRisk
            };
            let rationale = format!(
                "Manual {} slots @ manual {}k {}: needs {:.2} GB KV vs {:.2} GB free KV VRAM ({:?}).",
                clamped_manual,
                chosen_ctx / 1024,
                kv_label,
                needed_kv_mb / 1024.0,
                avail_kv_mb / 1024.0,
                fit
            );
            return SlotConfig {
                mode: SlotAllocationMode::Manual,
                manual_count: clamped_manual,
                resolved_count: clamped_manual,
                kv_per_slot_tokens: chosen_ctx,
                ctx_total_tokens: clamped_manual * chosen_ctx,
                kv_cache_type: requested_kv.to_string(),
                resolved_kv_cache_type: resolved_kv.to_string(),
                context_mode: ContextWindowMode::Manual,
                manual_context_tokens: Some(chosen_ctx),
                fit_status: fit,
                rationale,
            };
        }
    }

    if mode == SlotAllocationMode::Auto {
        let mut best_slots = 1;
        let mut best_ctx = native_ctx.min(4096);
        let mut best_kv_per_slot_mb = 0.0;
        let mut fit = VramFitStatus::TightReducedCtx;

        for (idx, &rung) in CONTEXT_LADDER.iter().enumerate() {
            let ctx = native_ctx.min(rung);
            let kv_slot_mb = ((kv_per_tok_bytes * ctx as f64) / MIB).max(1.0);
            let vram_slots = (avail_kv_mb / kv_slot_mb).floor() as i32;
            if vram_slots >= 2 || idx == CONTEXT_LADDER.len() - 1 {
                best_slots = vram_slots.max(1).min(host_cap).clamp(1, 8);
                best_ctx = ctx;
                best_kv_per_slot_mb = kv_slot_mb;
                fit = if vram_slots >= 1 && ctx >= native_ctx.min(16384) {
                    VramFitStatus::FitsVram
                } else if vram_slots >= 1 {
                    VramFitStatus::TightReducedCtx
                } else {
                    VramFitStatus::CpuOffloadRisk
                };
                break;
            }
        }

        let rationale = format!(
            "{:.1} GB VRAM - {:.1} GB model - {:.1} GB overhead = {:.2} GB KV; {:.0} MiB/slot @ {}k {} -> {} slots (host cap {}).",
            gpu_total_vram_mb as f64 / 1024.0,
            model_mb / 1024.0,
            (safety_mb + compute_mb) / 1024.0,
            avail_kv_mb / 1024.0,
            best_kv_per_slot_mb,
            best_ctx / 1024,
            kv_label,
            best_slots,
            host_cap
        );
        SlotConfig {
            mode: SlotAllocationMode::Auto,
            manual_count: clamped_manual,
            resolved_count: best_slots,
            kv_per_slot_tokens: best_ctx,
            ctx_total_tokens: best_slots * best_ctx,
            kv_cache_type: requested_kv.to_string(),
            resolved_kv_cache_type: resolved_kv.to_string(),
            context_mode: ContextWindowMode::Auto,
            manual_context_tokens: None,
            fit_status: fit,
            rationale,
        }
    } else {
        let mut chosen_ctx = native_ctx.min(4096);
        let mut fit = VramFitStatus::CpuOffloadRisk;
        let mut kv_slot_mb = ((kv_per_tok_bytes * chosen_ctx as f64) / MIB).max(1.0);

        for &rung in &CONTEXT_LADDER {
            let ctx = native_ctx.min(rung);
            let slot_mb = ((kv_per_tok_bytes * ctx as f64) / MIB).max(1.0);
            if slot_mb * (clamped_manual as f64) <= avail_kv_mb {
                chosen_ctx = ctx;
                kv_slot_mb = slot_mb;
                fit = if ctx >= native_ctx.min(16384) {
                    VramFitStatus::FitsVram
                } else {
                    VramFitStatus::TightReducedCtx
                };
                break;
            }
        }

        let needed_kv_mb = kv_slot_mb * (clamped_manual as f64);
        let rationale = format!(
            "Manual {} slots @ {}k {}: needs {:.2} GB KV vs {:.2} GB free KV VRAM ({:?}).",
            clamped_manual,
            chosen_ctx / 1024,
            kv_label,
            needed_kv_mb / 1024.0,
            avail_kv_mb / 1024.0,
            fit
        );
        SlotConfig {
            mode: SlotAllocationMode::Manual,
            manual_count: clamped_manual,
            resolved_count: clamped_manual,
            kv_per_slot_tokens: chosen_ctx,
            ctx_total_tokens: clamped_manual * chosen_ctx,
            kv_cache_type: requested_kv.to_string(),
            resolved_kv_cache_type: resolved_kv.to_string(),
            context_mode: ContextWindowMode::Auto,
            manual_context_tokens: None,
            fit_status: fit,
            rationale,
        }
    }
}

pub fn build_slot_table(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    logical_cores: usize,
    free_system_ram_mb: i64,
    kv_cache_type: &str,
) -> Vec<SlotOptionPreview> {
    let mut table = Vec::with_capacity(8);
    let model_mb = ((model_size_bytes as f64) / MIB).ceil() as i64;
    for n in 1..=8 {
        let res = calculate_slots(
            model_size_bytes,
            gguf,
            gpu_total_vram_mb,
            logical_cores,
            free_system_ram_mb,
            SlotAllocationMode::Manual,
            n,
            kv_cache_type,
        );
        let kv_per_tok = kv_bytes_per_token(gguf, res.effective_kv_cache_type());
        let kv_total_mb = ((kv_per_tok * res.ctx_total_tokens as f64) / MIB).ceil() as i64;
        table.push(SlotOptionPreview {
            slots: n,
            kv_per_slot_tokens: res.kv_per_slot_tokens,
            ctx_total_tokens: res.ctx_total_tokens,
            estimated_total_vram_mb: model_mb + kv_total_mb + 1024,
            fit_status: res.fit_status,
            rationale: res.rationale,
        });
    }
    table
}

pub fn query_nvidia_smi() -> GpuInfo {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(output) = cmd.output() else {
        return GpuInfo::default();
    };
    if !output.status.success() {
        return GpuInfo::default();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(line) = text.lines().find(|l| !l.trim().is_empty()) else {
        return GpuInfo::default();
    };
    let parts: Vec<&str> = line.split(',').collect();
    if parts.len() < 5 {
        return GpuInfo::default();
    }
    GpuInfo {
        available: true,
        name: parts[0].trim().to_string(),
        utilization_pct: parts[1].trim().parse::<f64>().unwrap_or(0.0).round() as i32,
        vram_used_mb: parts[2].trim().parse::<f64>().unwrap_or(0.0).round() as i32,
        vram_total_mb: parts[3].trim().parse::<f64>().unwrap_or(0.0).round() as i32,
        temp_c: (parts[4].trim().parse::<f64>().unwrap_or(0.0) * 10.0).round() / 10.0,
    }
}

/// Enumerates all local NVIDIA GPUs via `nvidia-smi` (index, name, total/free VRAM, PCIe gen/lanes,
/// catalog bandwidth estimate).
pub fn query_all_nvidia_gpus() -> Vec<crate::cluster::models::GpuDeviceSpec> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(output) = cmd.output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < 4 {
            continue;
        }
        let index = parts[0].trim().parse::<u32>().unwrap_or(gpus.len() as u32);
        let name = parts[1].trim().to_string();
        let vram_total_mb = parts[2]
            .trim()
            .parse::<f64>()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as u64;
        let vram_free_mb = parts[3]
            .trim()
            .parse::<f64>()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as u64;
        let pcie_gen = parts
            .get(4)
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(4);
        let pcie_lanes = parts
            .get(5)
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(16);
        let mem_bw_gbps = crate::cluster::roofline::lookup_gpu_bandwidth_gbps(&name);
        gpus.push(crate::cluster::models::GpuDeviceSpec {
            index,
            name,
            vram_total_mb,
            vram_free_mb,
            mem_bw_gbps,
            compute_tflops_fp16: (mem_bw_gbps * 0.14).clamp(12.0, 400.0),
            pcie_gen,
            pcie_lanes,
            bw_provenance: "catalog".to_string(),
        });
    }
    gpus
}

pub fn probe_local_gpu_total_vram_mb() -> i64 {
    let gpu = query_nvidia_smi();
    if gpu.available && gpu.vram_total_mb > 0 {
        gpu.vram_total_mb as i64
    } else {
        0
    }
}

/// Probes `(total_ram_mb, free_ram_mb)` from OS memory counters (Win32 `GlobalMemoryStatusEx` /
/// Linux `/proc/meminfo`).
#[cfg(windows)]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut stat = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut stat) };
    if ok != 0 {
        (
            stat.ullTotalPhys / (1024 * 1024),
            stat.ullAvailPhys / (1024 * 1024),
        )
    } else {
        (0, 0)
    }
}

#[cfg(target_os = "linux")]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kb: u64 = 0;
    let mut avail_kb: u64 = 0;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    (total_kb / 1024, avail_kb / 1024)
}

#[cfg(all(not(windows), not(target_os = "linux")))]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    (0, 0)
}

pub fn probe_free_system_ram_mb() -> i64 {
    probe_total_and_free_ram_mb().1 as i64
}
