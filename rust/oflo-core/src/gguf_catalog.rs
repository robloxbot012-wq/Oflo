//! Native Rust GGUF Model Catalog & `notify` Filesystem Watcher.
//!
//! Replaces `OllamaCatalogService` completely:
//! - Fast header-only parallel scanner over configured `modelDirs` (default:
//!   `%LOCALAPPDATA%\Offload\models` + user-configured directories; ZERO hardcoded author paths).
//! - Groups split shards (`*-00001-of-0000N.gguf` or GGUF `split.no`/`split.count`), validates
//!   full shard completeness (`Complete` vs `IncompleteShards { have, expected, missing_indices }`),
//!   and computes exact total bytes and exact parameter counts directly from GGUF tensor headers.
//! - Debounced 500 ms `notify` watcher automatically rescans on manual GGUF file drops/deletions,
//!   bumping `catalog_version` and invoking a registered change callback (wired to `:11438` SSE).

use crate::cluster::profiler;
use crate::config::OfloConfigStore;
use crate::gguf::{self, GgufShardHeaderSummary};
use crate::models::{
    GgufHeaderInfo, GgufShardSetState, ModelExecutionClass, ModelsCatalogResponse, OfloConfig,
    OllamaModelDescriptor, SlotAllocationMode, UnifiedModelEntry, VramFitStatus,
};
use crate::strata;
use chrono::{DateTime, Utc};
use notify::{Config as NotifyConfig, Event, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_SCAN_DEPTH: usize = 4;
const WATCHER_DEBOUNCE_MS: u64 = 500;

/// Returns the default OS-native GGUF models directory (`%LOCALAPPDATA%\Offload\models` on Windows,
/// `$XDG_DATA_HOME/Offload/models` or `~/.local/share/Offload/models` on Unix).
/// Never hardcodes `C:\OfloClusterWorker` or any Ollama blob directory.
pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("OFLO_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Offload")
        .join("models")
}

/// Resolves the ordered, deduplicated list of configured GGUF model scan directories.
pub fn resolve_configured_model_dirs(cfg: &OfloConfig) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for raw in &cfg.model_dirs {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let key = p.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) {
                out.push(p);
            }
        }
    }

    if out.is_empty() {
        let def = default_models_dir();
        let key = def.to_string_lossy().to_ascii_lowercase();
        if seen.insert(key) {
            out.push(def);
        }
    } else {
        // Always include the default directory if the user hasn't explicitly excluded it and it exists.
        let def = default_models_dir();
        if def.is_dir() {
            let key = def.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) {
                out.push(def);
            }
        }
    }
    out
}

/// Parses a canonical llama.cpp/HuggingFace split GGUF filename:
/// `<stem>-00001-of-00005.gguf` -> `Some((stem, 1, 5))` (1-based index and total count).
pub fn parse_split_gguf_filename(file_name: &str) -> Option<(String, u16, u16)> {
    let lower = file_name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let without_ext = &file_name[..file_name.len() - 5];
    let lower_no_ext = without_ext.to_ascii_lowercase();
    let of_pos = lower_no_ext.rfind("-of-")?;
    let total_str = &without_ext[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let prefix_before_of = &without_ext[..of_pos];
    let dash_pos = prefix_before_of.rfind('-')?;
    let idx_str = &prefix_before_of[dash_pos + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let stem = prefix_before_of[..dash_pos].trim().to_string();
    if stem.is_empty() {
        return None;
    }
    let idx: u16 = idx_str.parse().ok()?;
    let total: u16 = total_str.parse().ok()?;
    if total == 0 || idx == 0 || idx > total {
        return None;
    }
    Some((stem, idx, total))
}

#[derive(Debug, Clone)]
struct ScannedFileInfo {
    path: PathBuf,
    file_name: String,
    parent_dir: PathBuf,
    file_bytes: u64,
    modified_utc: DateTime<Utc>,
    filename_split: Option<(String, u16, u16)>,
    summary: Result<GgufShardHeaderSummary, String>,
}

fn should_skip_dir_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with('.') || lower == ".staging" || lower == "staging" || lower == "tmp"
}

fn collect_gguf_files_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_SCAN_DEPTH || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if !should_skip_dir_name(&name) {
                collect_gguf_files_recursive(&path, depth + 1, out);
            }
        } else if path.is_file() {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".gguf")
                && !lower.ends_with(".part")
                && !lower.ends_with(".tmp")
                && !name.starts_with('.')
            {
                out.push(path);
            }
        }
    }
}

fn scan_file_header(path: PathBuf) -> ScannedFileInfo {
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent_dir = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let meta = fs::metadata(&path).ok();
    let file_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let modified_utc: DateTime<Utc> = meta
        .and_then(|m| m.modified().ok())
        .map(DateTime::<Utc>::from)
        .unwrap_or_else(Utc::now);
    let filename_split = parse_split_gguf_filename(&file_name);
    let summary = gguf::read_gguf_shard_summary(&path);
    ScannedFileInfo {
        path,
        file_name,
        parent_dir,
        file_bytes,
        modified_utc,
        filename_split,
        summary,
    }
}

/// Scans `paths` in parallel using bounded worker threads so even large model libraries with
/// dozens of multi-shard GGUFs parse headers in milliseconds.
fn scan_files_parallel(paths: Vec<PathBuf>) -> Vec<ScannedFileInfo> {
    if paths.len() <= 2 {
        return paths.into_iter().map(scan_file_header).collect();
    }
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 8)
        .min(paths.len());
    let chunk_size = paths.len().div_ceil(worker_count);
    let mut results = Vec::with_capacity(paths.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for chunk in paths.chunks(chunk_size) {
            let owned_chunk: Vec<PathBuf> = chunk.to_vec();
            handles.push(scope.spawn(move || {
                owned_chunk
                    .into_iter()
                    .map(scan_file_header)
                    .collect::<Vec<_>>()
            }));
        }
        for handle in handles {
            if let Ok(mut part) = handle.join() {
                results.append(&mut part);
            }
        }
    });
    results
}

fn classify_execution_class(
    is_moe: bool,
    total_bytes: u64,
    gpu_vram_total_mb: i64,
    complete: bool,
) -> ModelExecutionClass {
    if !complete || total_bytes == 0 {
        return ModelExecutionClass::Unknown;
    }
    if gpu_vram_total_mb <= 0 {
        return if is_moe {
            ModelExecutionClass::OversizedMoe
        } else {
            ModelExecutionClass::OversizedDense
        };
    }
    // Dynamic WDDM headroom matching DynamicHardwareProfile: reserve clamp(6% + 256 MiB, 384..=2048 MiB)
    let vram_bytes = (gpu_vram_total_mb as u64).saturating_mul(1024 * 1024);
    let reserve = ((vram_bytes * 6) / 100 + 256 * 1024 * 1024)
        .clamp(384 * 1024 * 1024, 2048 * 1024 * 1024);
    let usable_vram = vram_bytes.saturating_sub(reserve);
    // Leave modest ~512 MiB for KV/activations so fit classification is honest.
    let fits_vram = total_bytes.saturating_add(512 * 1024 * 1024) <= usable_vram;
    match (is_moe, fits_vram) {
        (false, true) => ModelExecutionClass::RegularDense,
        (true, true) => ModelExecutionClass::RegularMoe,
        (false, false) => ModelExecutionClass::OversizedDense,
        (true, false) => ModelExecutionClass::OversizedMoe,
    }
}

/// Validates a concrete list of GGUF shard paths (single or split) directly on disk.
/// Used both by the catalog scanner and by `POST /oflo/engine/ensure` before spawning `oflo-engine`.
pub fn inspect_shard_paths_state(shard_paths: &[PathBuf]) -> GgufShardSetState {
    if shard_paths.is_empty() {
        return GgufShardSetState::IncompleteShards {
            have: 0,
            expected: 1,
            missing_indices: vec![1],
            present_bytes: 0,
            root_dir: String::new(),
        };
    }
    let existing: Vec<PathBuf> = shard_paths
        .iter()
        .filter(|p| p.is_file())
        .cloned()
        .collect();
    if existing.is_empty() {
        let root_dir = shard_paths
            .first()
            .and_then(|p| p.parent())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        return GgufShardSetState::IncompleteShards {
            have: 0,
            expected: shard_paths.len().max(1) as u16,
            missing_indices: (1..=(shard_paths.len().max(1) as u16)).collect(),
            present_bytes: 0,
            root_dir,
        };
    }
    let scanned = scan_files_parallel(existing);
    evaluate_group_shard_state(&scanned)
}

fn evaluate_group_shard_state(files: &[ScannedFileInfo]) -> GgufShardSetState {
    let root_dir = files
        .first()
        .map(|f| f.parent_dir.to_string_lossy().into_owned())
        .unwrap_or_default();

    for f in files {
        if let Err(ref reason) = f.summary {
            return GgufShardSetState::CorruptHeader {
                path: f.path.to_string_lossy().into_owned(),
                reason: reason.clone(),
            };
        }
    }

    let mut expected_count: u16 = 1;
    let mut present_indices: BTreeMap<u16, u64> = BTreeMap::new();
    let mut total_bytes: u64 = 0;
    let mut verified_tensors: u64 = 0;
    let mut declared_split_tensors: Option<u64> = None;

    for f in files {
        total_bytes = total_bytes.saturating_add(f.file_bytes);
        if let Ok(ref sum) = f.summary {
            verified_tensors = verified_tensors.saturating_add(sum.tensor_count);
            if let Some(st) = sum.split_tensors_count {
                declared_split_tensors = Some(declared_split_tensors.unwrap_or(0).max(st));
            }
            if let Some(cnt) = sum.split_count.filter(|&c| c > 1) {
                expected_count = expected_count.max(cnt);
                // GGUF `split.no` is 0-based; normalize to 1-based human shard index `1..=expected_count`.
                let idx_1 = sum
                    .split_no
                    .map(|n| n.saturating_add(1))
                    .or_else(|| f.filename_split.as_ref().map(|(_, i, _)| *i))
                    .unwrap_or(1);
                present_indices.insert(idx_1, f.file_bytes);
                continue;
            }
        }
        if let Some((_, idx_1, tot)) = f.filename_split {
            expected_count = expected_count.max(tot);
            present_indices.insert(idx_1, f.file_bytes);
        } else {
            present_indices.insert(1, f.file_bytes);
        }
    }

    if expected_count > 1 {
        let mut missing_indices = Vec::new();
        for idx in 1..=expected_count {
            if !present_indices.contains_key(&idx) {
                missing_indices.push(idx);
            }
        }
        if !missing_indices.is_empty() {
            return GgufShardSetState::IncompleteShards {
                have: present_indices.len() as u16,
                expected: expected_count,
                missing_indices,
                present_bytes: total_bytes,
                root_dir,
            };
        }
    }

    if verified_tensors == 0 {
        return GgufShardSetState::IncompleteShards {
            have: present_indices.len() as u16,
            expected: expected_count.max(2),
            missing_indices: if expected_count > 1 {
                (2..=expected_count).collect()
            } else {
                vec![2]
            },
            present_bytes: total_bytes,
            root_dir,
        };
    }

    if let Some(expected_tensors) = declared_split_tensors {
        if expected_tensors > 0 && verified_tensors < expected_tensors && expected_count > 1 {
            return GgufShardSetState::IncompleteShards {
                have: present_indices.len() as u16,
                expected: expected_count,
                missing_indices: Vec::new(),
                present_bytes: total_bytes,
                root_dir,
            };
        }
    }

    GgufShardSetState::Complete {
        split_count: expected_count,
        present_count: present_indices.len() as u16,
        total_bytes,
        verified_tensor_count: verified_tensors,
    }
}

/// Scans `dirs` in parallel and produces sorted, deduplicated [`UnifiedModelEntry`] records.
pub fn scan_gguf_directories(
    dirs: &[PathBuf],
    gpu_vram_total_mb: i64,
    free_ram_mb: i64,
) -> Vec<UnifiedModelEntry> {
    let mut raw_paths: Vec<PathBuf> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    for dir in dirs {
        let mut found = Vec::new();
        collect_gguf_files_recursive(dir, 0, &mut found);
        for p in found {
            let key = p.to_string_lossy().to_ascii_lowercase();
            if seen_paths.insert(key) {
                raw_paths.push(p);
            }
        }
    }
    raw_paths.sort();

    let scanned = scan_files_parallel(raw_paths);

    // Group files into logical models:
    // - Split shards in the same directory sharing stem `<stem>-0000X-of-0000N.gguf` group together.
    // - Non-canonical split files sharing `(parent_dir, split.count > 1, general.name/architecture)`
    //   also group together if they have distinct `split.no` values.
    let mut groups: BTreeMap<String, Vec<ScannedFileInfo>> = BTreeMap::new();
    for item in scanned {
        let parent_key = item.parent_dir.to_string_lossy().to_ascii_lowercase();
        let group_key = if let Some((ref stem, _, total)) = item.filename_split {
            format!("{parent_key}::split::{}::{total}", stem.to_ascii_lowercase())
        } else if let Ok(ref sum) = item.summary {
            if sum.split_count.is_some_and(|c| c > 1) {
                let name_hint = if !sum.general_name.is_empty() {
                    sum.general_name.to_ascii_lowercase()
                } else {
                    sum.architecture.to_ascii_lowercase()
                };
                format!(
                    "{parent_key}::hdrsplit::{name_hint}::{}",
                    sum.split_count.unwrap_or(1)
                )
            } else {
                format!("single::{}", item.path.to_string_lossy().to_ascii_lowercase())
            }
        } else {
            format!("single::{}", item.path.to_string_lossy().to_ascii_lowercase())
        };
        groups.entry(group_key).or_default().push(item);
    }

    let mut entries: Vec<UnifiedModelEntry> = Vec::with_capacity(groups.len());
    for (_, mut group) in groups {
        // Sort shards by 1-based shard index (then path) so shard 1 is always `primary_path`.
        group.sort_by(|a, b| {
            let ai = a
                .summary
                .as_ref()
                .ok()
                .and_then(|s| s.split_no.map(|n| n.saturating_add(1)))
                .or_else(|| a.filename_split.as_ref().map(|(_, i, _)| *i))
                .unwrap_or(1);
            let bi = b
                .summary
                .as_ref()
                .ok()
                .and_then(|s| s.split_no.map(|n| n.saturating_add(1)))
                .or_else(|| b.filename_split.as_ref().map(|(_, i, _)| *i))
                .unwrap_or(1);
            ai.cmp(&bi).then_with(|| a.path.cmp(&b.path))
        });

        let shard_state = evaluate_group_shard_state(&group);
        let first = &group[0];
        let total_bytes: u64 = group.iter().map(|f| f.file_bytes).sum();
        let exact_param_count: u64 = group
            .iter()
            .filter_map(|f| f.summary.as_ref().ok())
            .map(|s| s.total_param_elements)
            .sum();
        let modified_utc = group
            .iter()
            .map(|f| f.modified_utc)
            .max()
            .unwrap_or_else(Utc::now);

        let shard_paths: Vec<String> = group
            .iter()
            .map(|f| f.path.to_string_lossy().into_owned())
            .collect();
        let primary_path = first.path.to_string_lossy().into_owned();
        let root_dir = first.parent_dir.to_string_lossy().into_owned();

        let base_stem = first
            .filename_split
            .as_ref()
            .map(|(stem, _, _)| stem.clone())
            .unwrap_or_else(|| {
                first
                    .path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| first.file_name.clone())
            });

        let header: Option<GgufHeaderInfo> = if shard_state.is_complete()
            || matches!(shard_state, GgufShardSetState::IncompleteShards { .. })
        {
            gguf::read_gguf_header_from_path(&first.path)
        } else {
            None
        };

        let first_summary = first.summary.as_ref().ok();
        let architecture = header
            .as_ref()
            .map(|h| h.architecture.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                first_summary
                    .map(|s| s.architecture.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "gguf".to_string());

        let quant = header
            .as_ref()
            .map(|h| h.quantization.clone())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
            .or_else(|| {
                first_summary
                    .map(|s| s.quantization.clone())
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
            })
            .unwrap_or_else(|| infer_quant_from_stem(&base_stem));

        let display_name = first_summary
            .map(|s| s.general_name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| base_stem.clone());

        let param_billions = if exact_param_count > 0 {
            ((exact_param_count as f64) / 1e9 * 100.0).round() / 100.0
        } else if let Some(ref h) = header {
            if h.param_billions_est > 0.0 {
                (h.param_billions_est * 100.0).round() / 100.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        let block_count = header.as_ref().map(|h| h.block_count).unwrap_or(0);
        let context_length = header.as_ref().map(|h| h.context_length).unwrap_or(0);
        let expert_count = header.as_ref().map(|h| h.expert_count).unwrap_or(0);
        let expert_used_count = header.as_ref().map(|h| h.expert_used_count).unwrap_or(0);
        let is_moe = expert_count > 1;
        let has_chat_template = header.as_ref().is_some_and(|h| h.has_chat_template);
        let has_mtp_tensors = header.as_ref().is_some_and(|h| h.has_mtp_tensors);

        let model_class = classify_execution_class(
            is_moe,
            total_bytes,
            gpu_vram_total_mb,
            shard_state.is_complete(),
        );

        let auto_slot_preview = strata::calculate_slots_with_context(
            total_bytes as i64,
            header.as_ref(),
            gpu_vram_total_mb,
            0,
            free_ram_mb,
            SlotAllocationMode::Auto,
            4,
            "auto",
            crate::models::ContextWindowMode::Auto,
            None,
        );
        let fit_status = if shard_state.is_complete() {
            auto_slot_preview.fit_status
        } else {
            VramFitStatus::UnknownHardware
        };

        entries.push(UnifiedModelEntry {
            id: base_stem,
            display_name,
            family: architecture.clone(),
            architecture,
            quant,
            total_bytes,
            param_count: exact_param_count,
            param_billions,
            context_length,
            block_count,
            expert_count,
            expert_used_count,
            is_moe,
            primary_path,
            shard_paths,
            root_dir,
            shard_state,
            model_class,
            fit_status,
            has_chat_template,
            has_mtp_tensors,
            modified_utc,
            gguf: header,
            auto_slot_preview,
        });
    }

    // Disambiguate duplicate model stems across distinct folders using parent folder prefix.
    let mut id_counts: BTreeMap<String, usize> = BTreeMap::new();
    for e in &entries {
        *id_counts.entry(e.id.to_ascii_lowercase()).or_insert(0) += 1;
    }
    for e in &mut entries {
        if id_counts
            .get(&e.id.to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
            > 1
        {
            if let Some(parent_name) = Path::new(&e.root_dir)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
            {
                e.id = format!("{parent_name}/{}", e.id);
            }
        }
    }

    entries.sort_by(|a, b| {
        b.shard_state
            .is_complete()
            .cmp(&a.shard_state.is_complete())
            .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
    });
    entries
}

fn infer_quant_from_stem(stem: &str) -> String {
    let upper = stem.to_ascii_uppercase();
    for pat in [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M",
        "Q4_0", "Q4_1", "Q5_K_S", "Q5_K_M", "Q5_0", "Q5_1", "Q6_K", "Q8_0", "BF16", "F16",
        "FP16", "TQ1_0", "TQ2_0",
    ] {
        if upper.contains(pat) {
            return pat.to_string();
        }
    }
    "GGUF".to_string()
}

pub type CatalogChangeCallback = Arc<dyn Fn(u64, Vec<UnifiedModelEntry>) + Send + Sync>;

struct CatalogInner {
    models: Vec<UnifiedModelEntry>,
    model_dirs: Vec<PathBuf>,
    last_vram_mb: i64,
    watcher: Option<RecommendedWatcher>,
    watcher_stop: Option<Arc<AtomicBool>>,
    on_change: Option<CatalogChangeCallback>,
}

/// Authoritative native Rust GGUF catalog service with monotonic `catalog_version` and
/// debounced 500 ms `notify` filesystem watching.
pub struct GgufCatalogService {
    config_store: Arc<OfloConfigStore>,
    catalog_version: AtomicU64,
    inner: Mutex<CatalogInner>,
}

impl GgufCatalogService {
    pub fn new(config_store: Arc<OfloConfigStore>) -> Self {
        let cfg = config_store.load();
        let dirs = resolve_configured_model_dirs(&cfg);
        Self {
            config_store,
            catalog_version: AtomicU64::new(0),
            inner: Mutex::new(CatalogInner {
                models: Vec::new(),
                model_dirs: dirs,
                last_vram_mb: 0,
                watcher: None,
                watcher_stop: None,
                on_change: None,
            }),
        }
    }

    pub fn catalog_version(&self) -> u64 {
        self.catalog_version.load(Ordering::SeqCst)
    }

    pub fn set_change_callback(&self, cb: CatalogChangeCallback) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.on_change = Some(cb);
    }

    pub fn configured_dirs(&self) -> Vec<PathBuf> {
        let cfg = self.config_store.load();
        resolve_configured_model_dirs(&cfg)
    }

    /// Forces an immediate parallel rescan of all configured `modelDirs` (or explicit `override_dirs`),
    /// bumps `catalog_version`, caches results, and notifies the registered SSE callback.
    pub fn rescan(
        &self,
        gpu_vram_override: Option<i64>,
        override_dirs: Option<&[PathBuf]>,
    ) -> ModelsCatalogResponse {
        let cfg = self.config_store.load();
        let dirs = override_dirs
            .map(|d| d.to_vec())
            .unwrap_or_else(|| resolve_configured_model_dirs(&cfg));
        let vram_mb = gpu_vram_override
            .unwrap_or_else(profiler::probe_local_gpu_total_vram_mb);
        let free_ram_mb = profiler::probe_free_system_ram_mb();
        let scanned = scan_gguf_directories(&dirs, vram_mb, free_ram_mb);
        let next_ver = self.catalog_version.fetch_add(1, Ordering::SeqCst) + 1;

        let cb = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.models = scanned.clone();
            g.model_dirs = dirs.clone();
            g.last_vram_mb = vram_mb;
            g.on_change.clone()
        };
        if let Some(callback) = cb {
            callback(next_ver, scanned.clone());
        }

        ModelsCatalogResponse {
            catalog_version: next_ver,
            model_dirs: dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            active_model_id: cfg.active_model.tag.clone(),
            gpu_vram_total_mb: vram_mb,
            models: scanned,
        }
    }

    /// Returns the cached catalog snapshot, automatically performing an initial scan if never scanned.
    pub fn snapshot(&self, force_refresh: bool) -> ModelsCatalogResponse {
        if force_refresh || self.catalog_version() == 0 {
            return self.rescan(None, None);
        }
        let cfg = self.config_store.load();
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ModelsCatalogResponse {
            catalog_version: self.catalog_version(),
            model_dirs: g
                .model_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            active_model_id: cfg.active_model.tag.clone(),
            gpu_vram_total_mb: g.last_vram_mb,
            models: g.models.clone(),
        }
    }

    /// Looks up a model by `id`, `display_name`, file stem, filename, or exact file path.
    /// Automatically performs one fresh rescan on cache miss so recently dropped files or updated
    /// `modelDirs` are never missed by `models/use` or `engine/ensure`.
    pub fn find_model(
        &self,
        needle: &str,
        gpu_vram_override: Option<i64>,
        extra_dir: Option<&Path>,
    ) -> Option<UnifiedModelEntry> {
        let q = needle.trim();
        if q.is_empty() {
            return None;
        }
        let match_in = |models: &[UnifiedModelEntry]| -> Option<UnifiedModelEntry> {
            let q_lower = q.to_ascii_lowercase();
            let q_norm = q_lower.replace('/', "\\");
            let q_fname = Path::new(q)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());
            let q_stem = Path::new(q)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());

            if let Some(exact) = models.iter().find(|m| {
                m.id.eq_ignore_ascii_case(q)
                    || m.display_name.eq_ignore_ascii_case(q)
                    || m.primary_path.eq_ignore_ascii_case(q)
                    || m.primary_path.to_ascii_lowercase().replace('/', "\\") == q_norm
                    || m.shard_paths.iter().any(|sp| {
                        sp.eq_ignore_ascii_case(q)
                            || sp.to_ascii_lowercase().replace('/', "\\") == q_norm
                    })
            }) {
                return Some(exact.clone());
            }
            if let Some(ref fname) = q_fname {
                if let Some(by_file) = models.iter().find(|m| {
                    Path::new(&m.primary_path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase() == *fname)
                        || q_stem
                            .as_deref()
                            .is_some_and(|st| m.id.eq_ignore_ascii_case(st))
                }) {
                    return Some(by_file.clone());
                }
            }
            models
                .iter()
                .find(|m| {
                    m.id.to_ascii_lowercase().contains(&q_lower)
                        || m.display_name.to_ascii_lowercase().contains(&q_lower)
                })
                .cloned()
        };

        let mut rescanned = false;
        let snap = if let Some(ed) = extra_dir {
            let mut dirs = self.configured_dirs();
            let pb = ed.to_path_buf();
            if !dirs.iter().any(|d| d == &pb) {
                dirs.insert(0, pb);
            }
            rescanned = true;
            self.rescan(gpu_vram_override, Some(&dirs))
        } else if self.catalog_version() == 0 || gpu_vram_override.is_some() {
            rescanned = true;
            self.rescan(gpu_vram_override, None)
        } else {
            self.snapshot(false)
        };

        if let Some(found) = match_in(&snap.models) {
            return Some(found);
        }
        if !rescanned {
            let fresh = self.rescan(gpu_vram_override, None);
            if let Some(found) = match_in(&fresh.models) {
                return Some(found);
            }
        }
        None
    }

    /// Legacy compatibility shim returning `OllamaModelDescriptor` for `engine.rs` callers.
    pub fn find_by_tag(
        &self,
        tag: &str,
        gpu_vram_mb: i64,
        models_dir_override: Option<&Path>,
    ) -> Option<OllamaModelDescriptor> {
        self.find_model(tag, Some(gpu_vram_mb), models_dir_override)
            .map(|m| m.to_legacy_descriptor())
    }

    /// Starts (or restarts) a 500 ms debounced `notify` filesystem watcher over all configured
    /// `modelDirs`. Whenever any non-staging `.gguf` file is created, modified, renamed, or
    /// removed, automatically triggers `rescan()` -> bumps `catalog_version` -> emits SSE.
    pub fn start_watcher(self: &Arc<Self>) -> Result<(), String> {
        let dirs = self.configured_dirs();
        for dir in &dirs {
            let _ = fs::create_dir_all(dir);
        }

        let (tx, rx) = std::sync::mpsc::channel::<notify::Result<Event>>();
        let mut watcher = RecommendedWatcher::new(
            move |res| {
                let _ = tx.send(res);
            },
            NotifyConfig::default(),
        )
        .map_err(|e| format!("Failed creating notify watcher: {e}"))?;

        for dir in &dirs {
            if dir.is_dir() {
                let _ = watcher.watch(dir, RecursiveMode::Recursive);
            }
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let svc = Arc::clone(self);

        std::thread::Builder::new()
            .name("oflo-gguf-catalog-watcher".to_string())
            .spawn(move || {
                let debounce = Duration::from_millis(WATCHER_DEBOUNCE_MS);
                let mut pending_since: Option<Instant> = None;

                while !stop_bg.load(Ordering::Relaxed) {
                    let wait = if let Some(since) = pending_since {
                        debounce.saturating_sub(since.elapsed()).min(Duration::from_millis(100))
                    } else {
                        Duration::from_millis(150)
                    };

                    match rx.recv_timeout(wait) {
                        Ok(Ok(ev)) => {
                            let relevant = ev.paths.iter().any(|p| {
                                let s = p.to_string_lossy().to_ascii_lowercase();
                                !s.contains(".staging")
                                    && !s.ends_with(".part")
                                    && !s.ends_with(".tmp")
                                    && (s.ends_with(".gguf") || p.is_dir())
                            });
                            if relevant {
                                pending_since = Some(Instant::now());
                            }
                        }
                        Ok(Err(_)) => {}
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }

                    if let Some(since) = pending_since {
                        if since.elapsed() >= debounce {
                            pending_since = None;
                            let _ = svc.rescan(None, None);
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed spawning catalog watcher thread: {e}"))?;

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev_stop) = g.watcher_stop.take() {
            prev_stop.store(true, Ordering::SeqCst);
        }
        g.watcher = Some(watcher);
        g.watcher_stop = Some(stop);
        g.model_dirs = dirs;
        Ok(())
    }

    pub fn stop_watcher(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(stop) = g.watcher_stop.take() {
            stop.store(true, Ordering::SeqCst);
        }
        g.watcher = None;
    }
}

impl Drop for GgufCatalogService {
    fn drop(&mut self) {
        self.stop_watcher();
    }
}

/// Writes a minimal valid synthetic GGUF v3 file for deterministic tests (no weights required).
#[cfg(test)]
pub(crate) fn write_test_gguf(
    path: &Path,
    arch: &str,
    split_no: Option<u16>,
    split_count: Option<u16>,
    tensors: &[(&str, &[u64])],
) {
    use std::io::Write;
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());

    let mut kv_count = 3u64;
    if split_no.is_some() {
        kv_count += 1;
    }
    if split_count.is_some() {
        kv_count += 1;
    }
    buf.extend_from_slice(&kv_count.to_le_bytes());

    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    // general.architecture (STRING = 8)
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, arch);
    // <arch>.block_count (UINT32 = 4)
    push_str(&mut buf, &format!("{arch}.block_count"));
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&32u32.to_le_bytes());
    // general.file_type (UINT32 = 4, Q4_K_M = 15)
    push_str(&mut buf, "general.file_type");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&15u32.to_le_bytes());

    if let Some(no) = split_no {
        push_str(&mut buf, "split.no");
        buf.extend_from_slice(&2u32.to_le_bytes()); // UINT16
        buf.extend_from_slice(&no.to_le_bytes());
    }
    if let Some(cnt) = split_count {
        push_str(&mut buf, "split.count");
        buf.extend_from_slice(&2u32.to_le_bytes()); // UINT16
        buf.extend_from_slice(&cnt.to_le_bytes());
    }

    let mut offset = 0u64;
    for &(name, dims) in tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&offset.to_le_bytes());
        offset += 64;
    }

    let mut f = fs::File::create(path).unwrap();
    f.write_all(&buf).unwrap();
    f.sync_all().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn split_filename_parser_handles_standard_and_rejects_invalid() {
        assert_eq!(
            parse_split_gguf_filename("DeepSeek-V4.1-IQ1_S-00001-of-00005.gguf"),
            Some(("DeepSeek-V4.1-IQ1_S".into(), 1, 5))
        );
        assert_eq!(
            parse_split_gguf_filename("Qwen3.5-0.8B-Q4_K_M.gguf"),
            None
        );
        assert_eq!(
            parse_split_gguf_filename("bad-00006-of-00005.gguf"),
            None
        );
    }

    #[test]
    fn scanner_detects_complete_vs_incomplete_shards_and_computes_exact_params() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        // 1. Complete single-shard dense model: 2 tensors = (4096*4096) + (4096*2048) = 25_165_824 params
        write_test_gguf(
            &dir.join("SmallDense-Q4_K_M.gguf"),
            "llama",
            None,
            None,
            &[
                ("blk.0.attn_q.weight", &[4096, 4096]),
                ("blk.0.ffn_gate.weight", &[4096, 2048]),
            ],
        );

        // 2. Incomplete 4-of-5 multi-shard model (shard 5 missing!)
        let inc_dir = dir.join("DeepSeek-Test");
        for shard_1 in 1u16..=4 {
            write_test_gguf(
                &inc_dir.join(format!("DeepSeek-Test-IQ1_S-{shard_1:05}-of-00005.gguf")),
                "deepseek2",
                Some(shard_1 - 1),
                Some(5),
                &[(&format!("blk.{shard_1}.attn_q.weight"), &[1024, 1024])],
            );
        }

        // 3. Complete 2-of-2 multi-shard model
        let ok_dir = dir.join("TwoShard");
        for shard_1 in 1u16..=2 {
            write_test_gguf(
                &ok_dir.join(format!("TwoShard-Q4_K_M-{shard_1:05}-of-00002.gguf")),
                "qwen2",
                Some(shard_1 - 1),
                Some(2),
                &[(&format!("blk.{shard_1}.attn_k.weight"), &[2048, 2048])],
            );
        }

        // 4. Staging directory must be ignored completely!
        write_test_gguf(
            &dir.join(".staging").join("job-1").join("ShouldIgnore.gguf"),
            "llama",
            None,
            None,
            &[("blk.0.attn_q.weight", &[64, 64])],
        );

        let entries = scan_gguf_directories(&[dir.to_path_buf()], 16_384, 32_768);
        assert_eq!(entries.len(), 3, "staging file must be ignored");

        let single = entries.iter().find(|e| e.id == "SmallDense-Q4_K_M").unwrap();
        assert!(single.shard_state.is_complete());
        assert_eq!(single.param_count, 4096 * 4096 + 4096 * 2048);
        assert_eq!(single.model_class, ModelExecutionClass::RegularDense);

        let two = entries.iter().find(|e| e.id == "TwoShard-Q4_K_M").unwrap();
        assert!(two.shard_state.is_complete());
        assert_eq!(two.shard_paths.len(), 2);
        assert_eq!(two.param_count, 2 * 2048 * 2048);

        let inc = entries
            .iter()
            .find(|e| e.id == "DeepSeek-Test-IQ1_S")
            .unwrap();
        match &inc.shard_state {
            GgufShardSetState::IncompleteShards {
                have,
                expected,
                missing_indices,
                ..
            } => {
                assert_eq!(*have, 4);
                assert_eq!(*expected, 5);
                assert_eq!(missing_indices, &vec![5u16]);
            }
            other => panic!("expected IncompleteShards, got {other:?}"),
        }
        assert_eq!(inc.model_class, ModelExecutionClass::Unknown);
    }

    #[test]
    fn notify_watcher_detects_new_gguf_drop_and_bumps_catalog_version() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let models_dir = tmp.path().join("models");
        fs::create_dir_all(&models_dir).unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.model_dirs = vec![models_dir.to_string_lossy().into_owned()];
        store.save(cfg, false).unwrap();

        let catalog = Arc::new(GgufCatalogService::new(Arc::clone(&store)));
        let seen_ver = Arc::new(AtomicU64::new(0));
        let seen_ver_cb = Arc::clone(&seen_ver);
        catalog.set_change_callback(Arc::new(move |ver, _models| {
            seen_ver_cb.store(ver, Ordering::SeqCst);
        }));

        let initial = catalog.rescan(Some(16_384), None);
        assert_eq!(initial.models.len(), 0);
        let v1 = initial.catalog_version;

        catalog.start_watcher().unwrap();
        std::thread::sleep(Duration::from_millis(120));

        write_test_gguf(
            &models_dir.join("DroppedModel-Q4_K_M.gguf"),
            "llama",
            None,
            None,
            &[("blk.0.attn_q.weight", &[512, 512])],
        );

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if catalog.catalog_version() > v1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        catalog.stop_watcher();
        assert!(
            catalog.catalog_version() > v1,
            "notify watcher must rescan and bump catalog_version on GGUF drop"
        );
        assert!(seen_ver.load(Ordering::SeqCst) > v1);
        let snap = catalog.snapshot(false);
        assert_eq!(snap.models.len(), 1);
        assert_eq!(snap.models[0].id, "DroppedModel-Q4_K_M");
    }
}
