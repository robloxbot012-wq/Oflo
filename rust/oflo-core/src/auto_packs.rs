use crate::models::{DatasetPackSelection, TelemetryEvent};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct AutoPackResolution {
    pub packs: Vec<DatasetPackSelection>,
    pub rationale: String,
    pub used_cold_start: bool,
}

/// Deterministic `AUTO` dataset pack solver shared in policy with Python `dataset_packs.py:resolve_auto_packs`.
///
/// Signal weights:
/// - **50%** recent `telemetry.jsonl` offload modes (coding / math / literature / general)
/// - **35%** workspace file extension distribution (code vs math/notebooks vs prose/docs)
/// - **15%** local `training-inbox.jsonl` / general safety floor
/// - Cold-start fallback (no telemetry and no workspace files): `0.60 coding / 0.40 general`.
pub fn resolve_auto_packs(
    telemetry_events: &[TelemetryEvent],
    workspace_extensions: &BTreeMap<String, usize>,
    inbox_sample_count: usize,
) -> AutoPackResolution {
    let mut tel_counts: [f64; 4] = [0.0; 4]; // [coding, math, literature, general]
    for ev in telemetry_events {
        if ev.synthetic {
            continue;
        }
        let m = ev.mode.trim().to_ascii_lowercase();
        let sum = ev.summary.trim().to_ascii_lowercase();
        let bucket = classify_telemetry_mode(&m, &sum);
        tel_counts[bucket] += 1.0;
    }
    let tel_total: f64 = tel_counts.iter().sum();

    let mut ws_counts: [f64; 4] = [0.0; 4];
    for (ext, &cnt) in workspace_extensions {
        if cnt == 0 {
            continue;
        }
        if let Some(bucket) = classify_extension(ext) {
            ws_counts[bucket] += cnt as f64;
        }
    }
    let ws_total: f64 = ws_counts.iter().sum();

    if tel_total <= 0.0 && ws_total <= 0.0 {
        return AutoPackResolution {
            packs: vec![
                pack("coding", 0.60),
                pack("general", 0.40),
            ],
            rationale: "Cold-start default: 60% Coding / 40% General (no recent telemetry or workspace files detected yet).".to_string(),
            used_cold_start: true,
        };
    }

    // Normalize available signal vectors and apply 50% telemetry + 35% workspace + 15% inbox/safety floor
    let mut combined = [0.0f64; 4];
    let mut active_signal_weight = 0.0;

    if tel_total > 0.0 {
        for i in 0..4 {
            combined[i] += 0.50 * (tel_counts[i] / tel_total);
        }
        active_signal_weight += 0.50;
    }

    if ws_total > 0.0 {
        for i in 0..4 {
            combined[i] += 0.35 * (ws_counts[i] / ws_total);
        }
        active_signal_weight += 0.35;
    }

    // Re-scale active dynamic signal to 0.85 so inbox/general safety floor always contributes 0.15
    if active_signal_weight > 0.0 {
        let scale = 0.85 / active_signal_weight;
        for c in &mut combined {
            *c *= scale;
        }
    }

    // 15% safety floor -> General / Local Logs (anchored by training-inbox.jsonl)
    combined[3] += 0.15;

    let names = ["coding", "math", "literature", "general"];
    let mut kept: Vec<(&str, f64)> = names
        .iter()
        .enumerate()
        .filter_map(|(i, &name)| (combined[i] >= 0.05).then_some((name, combined[i])))
        .collect();

    if kept.is_empty() {
        kept.push(("coding", 0.60));
        kept.push(("general", 0.40));
    }

    // Normalize weights to sum cleanly to 1.00 (rounded to 2 decimals)
    let sum: f64 = kept.iter().map(|(_, w)| *w).sum();
    let mut packs: Vec<DatasetPackSelection> = kept
        .iter()
        .map(|(id, w)| pack(id, ((w / sum) * 100.0).round() / 100.0))
        .collect();
    packs.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.pack_id.cmp(&b.pack_id))
    });

    // Ensure exact sum = 1.00 after rounding
    let rounded_sum: f64 = packs.iter().map(|p| p.weight).sum();
    if let Some(first) = packs.first_mut() {
        first.weight = ((first.weight + (1.0 - rounded_sum)) * 100.0).round() / 100.0;
    }

    let mix_summary: Vec<String> = packs
        .iter()
        .map(|p| format!("{} {:.0}%", p.pack_id, p.weight * 100.0))
        .collect();

    let rationale = format!(
        "AUTO mix [{}] from {} telemetry event(s), {} workspace file(s), and {} inbox sample(s).",
        mix_summary.join(" / "),
        tel_total as usize,
        ws_total as usize,
        inbox_sample_count
    );

    AutoPackResolution {
        packs,
        rationale,
        used_cold_start: false,
    }
}

/// Scans workspace root directories (bounded depth/files for <10ms speed) to collect extension counts.
pub fn scan_workspace_extensions(roots: &[&Path], max_files: usize) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let mut scanned = 0usize;
    for root in roots {
        if scanned >= max_files || !root.is_dir() {
            continue;
        }
        walk_extensions(root, 0, max_files, &mut scanned, &mut counts);
    }
    counts
}

fn walk_extensions(
    dir: &Path,
    depth: usize,
    max_files: usize,
    scanned: &mut usize,
    counts: &mut BTreeMap<String, usize>,
) {
    if depth > 4 || *scanned >= max_files {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if *scanned >= max_files {
            break;
        }
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if p.is_dir() {
            if matches!(
                name.as_str(),
                ".git" | "node_modules" | "target" | "bin" | "obj" | ".venv" | "venv" | "dist" | "build" | "__pycache__" | "graphify-out"
            ) {
                continue;
            }
            walk_extensions(&p, depth + 1, max_files, scanned, counts);
        } else if p.is_file() {
            *scanned += 1;
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                let norm = format!(".{}", ext.to_ascii_lowercase());
                *counts.entry(norm).or_insert(0) += 1;
            }
        }
    }
}

fn classify_telemetry_mode(mode: &str, summary: &str) -> usize {
    if mode.contains("math")
        || mode.contains("calc")
        || mode.contains("proof")
        || mode.contains("reason")
        || summary.contains("math")
        || summary.contains("equation")
    {
        1 // math
    } else if mode.contains("write")
        || mode.contains("prose")
        || mode.contains("doc")
        || mode.contains("essay")
        || mode.contains("liter")
        || mode.contains("draft")
    {
        2 // literature
    } else if mode.contains("code")
        || mode.contains("debug")
        || mode.contains("refactor")
        || mode.contains("review")
        || mode.contains("test")
        || mode.contains("patch")
        || mode.contains("edit")
        || mode.contains("skeleton")
        || mode.contains("repomap")
        || mode.contains("read_smart")
        || mode.contains("analyze")
        || mode.contains("execute")
        || mode.contains("agent")
    {
        0 // coding
    } else {
        3 // general
    }
}

fn classify_extension(raw_ext: &str) -> Option<usize> {
    let ext = raw_ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match ext.as_str() {
        "rs" | "cs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "py" | "go" | "c" | "cc"
        | "cpp" | "h" | "hpp" | "java" | "kt" | "swift" | "rb" | "php" | "ps1" | "psm1" | "sh"
        | "sql" | "zig" | "lua" | "vue" | "svelte" => Some(0), // coding
        "tex" | "ipynb" | "wl" | "nb" | "sage" | "lean" | "coq" | "v" => Some(1), // math
        "md" | "txt" | "rst" | "adoc" | "org" | "rtf" | "docx" => Some(2), // literature
        _ => None,
    }
}

fn pack(id: &str, weight: f64) -> DatasetPackSelection {
    DatasetPackSelection {
        pack_id: id.to_string(),
        weight,
        custom_path: None,
        custom_hf_repo: None,
        custom_format: None,
    }
}
