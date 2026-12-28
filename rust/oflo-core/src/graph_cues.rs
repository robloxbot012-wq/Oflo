use crate::config::with_file_lock;
use crate::resilience::{read_json_or_restore_backup, strip_utf8_bom, CachedJsonFile};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const GCUE_MAGIC: [u8; 4] = *b"GCUE";
pub const GCUE_VERSION: u16 = 1;
pub const GCUE_HEADER_SIZE: usize = 64;
pub const GCUE_FILE_DIR_ENTRY_SIZE: usize = 24;
pub const GCUE_TOKEN_DIR_ENTRY_SIZE: usize = 20;
pub const GCUE_POSTING_ENTRY_SIZE: usize = 6;
pub const GCUE_FLAG_SIDECAR_MERGED: u16 = 1 << 0;

pub const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hash matching Python `cues.py` byte-for-byte.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

/// Normalizes a repo-relative path to POSIX form for `GCUE` hashing and comparison
/// without repeated loop reallocations.
pub fn normalize_rel_path(rel_path: &str) -> String {
    let mut s = rel_path.trim();
    while let Some(rest) = s.strip_prefix("./").or_else(|| s.strip_prefix(".\\")) {
        s = rest;
    }
    s = s.trim_start_matches(['/', '\\']);
    if s.as_bytes().contains(&b'\\') {
        s.replace('\\', "/")
    } else {
        s.to_string()
    }
}

/// Code-calibrated token estimator: `max(ceil(bytes / 3.6), ceil(1.35 * words))`.
pub fn estimate_code_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let by_bytes = ((text.len() as f64) / 3.6).ceil() as u32;
    let words = text.split_whitespace().count();
    let by_words = ((words as f64) * 1.35).ceil() as u32;
    by_bytes.max(by_words).max(1)
}

/// Tokenizes a code/query string into lowercase identifier tokens matching Python `cues.py`
/// in O(N) time using `FxHashSet<u64>` deduplication and in-place lowercasing.
pub fn tokenize_cue_query(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let mut cur = String::new();
    let mut prev_is_lower = false;

    let flush = |cur: &mut String, out: &mut Vec<String>, seen: &mut FxHashSet<u64>| {
        if cur.len() >= 2 && !is_stop_token(cur.as_str()) {
            let h = fnv1a_64(cur.as_bytes());
            if seen.insert(h) {
                out.push(std::mem::take(cur));
                return;
            }
        }
        cur.clear();
    };

    for ch in input.chars() {
        if !ch.is_ascii_alphanumeric() {
            flush(&mut cur, &mut out, &mut seen);
            prev_is_lower = false;
            continue;
        }
        if prev_is_lower && ch.is_ascii_uppercase() && !cur.is_empty() {
            flush(&mut cur, &mut out, &mut seen);
        }
        prev_is_lower = ch.is_ascii_lowercase();
        cur.push(ch.to_ascii_lowercase());
    }
    flush(&mut cur, &mut out, &mut seen);
    out
}

fn is_stop_token(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "src"
            | "lib"
            | "mod"
            | "pub"
            | "fn"
            | "let"
            | "var"
            | "def"
            | "return"
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CueSymbol {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub line: u32,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub degree: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CueLink {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub line: u32,
    #[serde(default)]
    pub rel: String,
    #[serde(default)]
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileCueRecord {
    pub rel_path: String,
    #[serde(default)]
    pub sig_hash: String,
    #[serde(default)]
    pub lines: u32,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub raw_tokens: u32,
    #[serde(default)]
    pub community_id: i32,
    #[serde(default)]
    pub in_degree: u32,
    #[serde(default)]
    pub out_degree: u32,
    #[serde(default)]
    pub affected_files_est: u32,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub summary_source: String,
    #[serde(default)]
    pub symbols: Vec<CueSymbol>,
    #[serde(default)]
    pub cues: Vec<CueLink>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraphCueStats {
    pub version: u16,
    pub flags: u16,
    pub sidecar_merged: bool,
    pub revision: u64,
    pub graph_mtime_ns: u64,
    pub graph_size: u64,
    pub file_count: u32,
    pub token_count: u32,
    pub index_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileCentrality {
    pub rel_path: String,
    pub in_degree: u32,
    pub out_degree: u32,
    pub total_degree: u32,
    pub affected_files_est: u32,
    pub community_id: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CueQueryHit {
    pub record: FileCueRecord,
    pub score: u32,
    pub matched_tokens: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
struct GcueHeader {
    version: u16,
    flags: u16,
    revision: u64,
    graph_mtime_ns: u64,
    graph_size: u64,
    file_count: u32,
    token_count: u32,
    file_dir_offset: u64,
    token_dir_offset: u64,
    payload_offset: u64,
}

#[derive(Debug, Clone, Copy)]
struct FileDirEntry {
    path_hash: u64,
    record_offset: u64,
    record_len: u32,
    file_idx: u32,
}

#[derive(Debug, Clone, Copy)]
struct TokenDirEntry {
    token_hash: u64,
    posting_offset: u64,
    posting_count: u16,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SidecarEntry {
    #[serde(default)]
    sig_hash: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    summary_source: String,
}

/// Safe pure-Rust `Seek+Read` reader for `GCUE` v1 (`graphify-out/cues.gidx`) with optional
/// `sigHash`-verified `cues-sidecar.json` overlay. Zero `unsafe`, zero full payload parse.
pub struct GraphCueReader {
    file: Mutex<File>,
    file_len: u64,
    header: GcueHeader,
    file_dir: Vec<FileDirEntry>,
    token_dir: Vec<TokenDirEntry>,
    idx_to_dir_pos: Vec<Option<usize>>,
    sidecar: HashMap<String, SidecarEntry>,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MaybeSidecarEntry {
    Entry(SidecarEntry),
    Ignored(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SidecarFileSchema {
    WrappedEntries {
        entries: HashMap<String, MaybeSidecarEntry>,
    },
    WrappedFiles {
        files: HashMap<String, MaybeSidecarEntry>,
    },
    Flat(HashMap<String, MaybeSidecarEntry>),
}

fn load_sidecar_map(path: &Path) -> HashMap<String, SidecarEntry> {
    let Ok(raw) = fs::read_to_string(path) else {
        return HashMap::new();
    };
    let clean = strip_utf8_bom(&raw);
    let Ok(schema) = serde_json::from_str::<SidecarFileSchema>(clean) else {
        return HashMap::new();
    };
    let raw_map = match schema {
        SidecarFileSchema::WrappedEntries { entries } => entries,
        SidecarFileSchema::WrappedFiles { files } => files,
        SidecarFileSchema::Flat(flat) => flat,
    };
    let mut out = HashMap::with_capacity(raw_map.len());
    for (k, v) in raw_map {
        if let MaybeSidecarEntry::Entry(entry) = v {
            if !entry.sig_hash.trim().is_empty() && !entry.summary.trim().is_empty() {
                let norm = normalize_rel_path(&k).to_ascii_lowercase();
                out.insert(norm, entry);
            }
        }
    }
    out
}

impl GraphCueReader {
    /// Opens `<repo_root>/graphify-out/cues.gidx` and overlays `<repo_root>/graphify-out/cues-sidecar.json`
    /// (if present, strictly gated by per-file `sigHash` equality).
    pub fn open(repo_root: &Path) -> Result<Self, String> {
        let out_dir = repo_root.join("graphify-out");
        let gidx_path = out_dir.join("cues.gidx");
        let sidecar_path = out_dir.join("cues-sidecar.json");
        Self::open_gidx(
            &gidx_path,
            sidecar_path.exists().then_some(sidecar_path.as_path()),
        )
    }

    /// Fast-path opener for file-lookup / centrality / hub callers that do NOT need the inverted
    /// `token_dir` table. Optionally skips loading `cues-sidecar.json` when `load_sidecar == false`.
    pub fn open_file_dir_only(repo_root: &Path, load_sidecar: bool) -> Result<Self, String> {
        let out_dir = repo_root.join("graphify-out");
        let gidx_path = out_dir.join("cues.gidx");
        let sidecar_path = out_dir.join("cues-sidecar.json");
        let sidecar_opt = (load_sidecar && sidecar_path.exists()).then_some(sidecar_path.as_path());
        Self::open_gidx_with_options(&gidx_path, sidecar_opt, false)
    }

    /// Opens an explicit `cues.gidx` path with an optional `cues-sidecar.json` path.
    pub fn open_gidx(gidx_path: &Path, sidecar_path: Option<&Path>) -> Result<Self, String> {
        Self::open_gidx_with_options(gidx_path, sidecar_path, true)
    }

    /// Opens an explicit `cues.gidx` path with control over whether `token_dir` is loaded.
    pub fn open_gidx_with_options(
        gidx_path: &Path,
        sidecar_path: Option<&Path>,
        load_token_dir: bool,
    ) -> Result<Self, String> {
        let mut f = File::open(gidx_path)
            .map_err(|e| format!("failed to open {}: {e}", gidx_path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat {}: {e}", gidx_path.display()))?
            .len();
        if file_len < GCUE_HEADER_SIZE as u64 {
            return Err("cues.gidx truncated (< 64 bytes)".to_string());
        }

        let mut hdr_buf = [0u8; GCUE_HEADER_SIZE];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("failed to read GCUE header: {e}"))?;
        if hdr_buf[0..4] != GCUE_MAGIC {
            return Err("invalid GCUE magic bytes".to_string());
        }
        let version = read_u16_le(&hdr_buf, 4);
        if version != GCUE_VERSION {
            return Err(format!("unsupported GCUE version {version}"));
        }
        let header = GcueHeader {
            version,
            flags: read_u16_le(&hdr_buf, 6),
            revision: read_u64_le(&hdr_buf, 8),
            graph_mtime_ns: read_u64_le(&hdr_buf, 16),
            graph_size: read_u64_le(&hdr_buf, 24),
            file_count: read_u32_le(&hdr_buf, 32),
            token_count: read_u32_le(&hdr_buf, 36),
            file_dir_offset: read_u64_le(&hdr_buf, 40),
            token_dir_offset: read_u64_le(&hdr_buf, 48),
            payload_offset: read_u64_le(&hdr_buf, 56),
        };

        let fdir_bytes = (header.file_count as u64)
            .checked_mul(GCUE_FILE_DIR_ENTRY_SIZE as u64)
            .ok_or_else(|| "file_dir overflow".to_string())?;
        let tdir_bytes = (header.token_count as u64)
            .checked_mul(GCUE_TOKEN_DIR_ENTRY_SIZE as u64)
            .ok_or_else(|| "token_dir overflow".to_string())?;
        if header.file_dir_offset.saturating_add(fdir_bytes) > file_len
            || header.token_dir_offset.saturating_add(tdir_bytes) > file_len
            || header.payload_offset > file_len
        {
            return Err("GCUE section offsets exceed file length".to_string());
        }

        let mut raw_fdir = vec![0u8; fdir_bytes as usize];
        f.seek(SeekFrom::Start(header.file_dir_offset))
            .map_err(|e| format!("seek file_dir failed: {e}"))?;
        f.read_exact(&mut raw_fdir)
            .map_err(|e| format!("read file_dir failed: {e}"))?;

        let mut file_dir = Vec::with_capacity(header.file_count as usize);
        let mut idx_to_dir_pos = vec![None; header.file_count as usize];
        for i in 0..(header.file_count as usize) {
            let base = i * GCUE_FILE_DIR_ENTRY_SIZE;
            let entry = FileDirEntry {
                path_hash: read_u64_le(&raw_fdir, base),
                record_offset: read_u64_le(&raw_fdir, base + 8),
                record_len: read_u32_le(&raw_fdir, base + 16),
                file_idx: read_u32_le(&raw_fdir, base + 20),
            };
            if (entry.file_idx as usize) < idx_to_dir_pos.len() {
                idx_to_dir_pos[entry.file_idx as usize] = Some(i);
            }
            file_dir.push(entry);
        }

        let token_dir = if load_token_dir && tdir_bytes > 0 {
            let mut raw_tdir = vec![0u8; tdir_bytes as usize];
            f.seek(SeekFrom::Start(header.token_dir_offset))
                .map_err(|e| format!("seek token_dir failed: {e}"))?;
            f.read_exact(&mut raw_tdir)
                .map_err(|e| format!("read token_dir failed: {e}"))?;
            let mut dir = Vec::with_capacity(header.token_count as usize);
            for i in 0..(header.token_count as usize) {
                let base = i * GCUE_TOKEN_DIR_ENTRY_SIZE;
                dir.push(TokenDirEntry {
                    token_hash: read_u64_le(&raw_tdir, base),
                    posting_offset: read_u64_le(&raw_tdir, base + 8),
                    posting_count: read_u16_le(&raw_tdir, base + 16),
                });
            }
            dir
        } else {
            Vec::new()
        };

        let sidecar = sidecar_path.map(load_sidecar_map).unwrap_or_default();

        Ok(Self {
            file: Mutex::new(f),
            file_len,
            header,
            file_dir,
            token_dir,
            idx_to_dir_pos,
            sidecar,
        })
    }

    pub fn stats(&self) -> GraphCueStats {
        GraphCueStats {
            version: self.header.version,
            flags: self.header.flags,
            sidecar_merged: (self.header.flags & GCUE_FLAG_SIDECAR_MERGED) != 0
                || !self.sidecar.is_empty(),
            revision: self.header.revision,
            graph_mtime_ns: self.header.graph_mtime_ns,
            graph_size: self.header.graph_size,
            file_count: self.header.file_count,
            token_count: self.header.token_count,
            index_bytes: self.file_len,
        }
    }

    fn read_record_at(&self, entry: FileDirEntry) -> Option<FileCueRecord> {
        let end = entry.record_offset.checked_add(u64::from(entry.record_len))?;
        if end > self.file_len || entry.record_len == 0 {
            return None;
        }
        let mut buf = vec![0u8; entry.record_len as usize];
        {
            let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
            f.seek(SeekFrom::Start(entry.record_offset)).ok()?;
            f.read_exact(&mut buf).ok()?;
        }
        let mut rec: FileCueRecord = serde_json::from_slice(&buf).ok()?;
        self.apply_sidecar_overlay(&mut rec);
        Some(rec)
    }

    fn apply_sidecar_overlay(&self, rec: &mut FileCueRecord) {
        if self.sidecar.is_empty() || rec.sig_hash.trim().is_empty() {
            return;
        }
        let norm = normalize_rel_path(&rec.rel_path).to_ascii_lowercase();
        if let Some(ov) = self.sidecar.get(&norm) {
            // STRICT invariant: ONLY overlay when per-file sigHash matches byte-for-byte.
            if ov.sig_hash == rec.sig_hash && !ov.summary.trim().is_empty() {
                rec.summary = ov.summary.clone();
                rec.summary_source = if ov.summary_source.trim().is_empty() {
                    "sidecar-llm".to_string()
                } else {
                    ov.summary_source.clone()
                };
            }
        }
    }

    /// O(log F) lookup with lower-bound hash-collision tie-breaking via exact case-insensitive path check.
    pub fn lookup_file(&self, rel_path: &str) -> Option<FileCueRecord> {
        let norm = normalize_rel_path(rel_path);
        if norm.is_empty() || self.file_dir.is_empty() {
            return None;
        }
        let target_hash = fnv1a_64(norm.to_ascii_lowercase().as_bytes());
        let mut pos = self.file_dir.partition_point(|e| e.path_hash < target_hash);
        while pos < self.file_dir.len() && self.file_dir[pos].path_hash == target_hash {
            if let Some(rec) = self.read_record_at(self.file_dir[pos]) {
                let rec_norm = normalize_rel_path(&rec.rel_path);
                if rec_norm.eq_ignore_ascii_case(&norm) {
                    return Some(rec);
                }
            }
            pos += 1;
        }
        None
    }

    /// Fast centrality lookup used by `decide_route_v2` for blast-radius penalty `psi_blast`.
    pub fn file_centrality(&self, rel_path: &str) -> Option<FileCentrality> {
        let rec = self.lookup_file(rel_path)?;
        Some(FileCentrality {
            rel_path: rec.rel_path,
            in_degree: rec.in_degree,
            out_degree: rec.out_degree,
            total_degree: rec.in_degree.saturating_add(rec.out_degree),
            affected_files_est: rec.affected_files_est,
            community_id: rec.community_id,
        })
    }

    fn lookup_token_postings(&self, token_hash: u64) -> Vec<(u32, u16)> {
        if self.token_dir.is_empty() {
            return Vec::new();
        }
        let start = self
            .token_dir
            .partition_point(|entry| entry.token_hash < token_hash);
        let mut postings = Vec::new();
        for entry in &self.token_dir[start..] {
            if entry.token_hash != token_hash {
                break;
            }
            let byte_len = usize::from(entry.posting_count) * GCUE_POSTING_ENTRY_SIZE;
            if entry
                .posting_offset
                .checked_add(byte_len as u64)
                .is_some_and(|end| end <= self.file_len)
                && byte_len > 0
            {
                let mut buf = vec![0u8; byte_len];
                let ok = {
                    let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
                    f.seek(SeekFrom::Start(entry.posting_offset)).is_ok()
                        && f.read_exact(&mut buf).is_ok()
                };
                if ok {
                    for p in 0..usize::from(entry.posting_count) {
                        let base = p * GCUE_POSTING_ENTRY_SIZE;
                        let file_idx = read_u32_le(&buf, base);
                        let weight = read_u16_le(&buf, base + 4);
                        postings.push((file_idx, weight));
                    }
                }
            }
        }
        postings
    }

    /// O(k log T) multi-token query returning top-scored `FileCueRecord` matches.
    pub fn query_tokens(&self, query: &str, max_results: usize) -> Vec<CueQueryHit> {
        if max_results == 0 {
            return Vec::new();
        }
        let tokens = tokenize_cue_query(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut scores: HashMap<u32, (u32, Vec<String>)> = HashMap::new();
        for tok in &tokens {
            let h = fnv1a_64(tok.as_bytes());
            for (file_idx, weight) in self.lookup_token_postings(h) {
                let entry = scores.entry(file_idx).or_insert_with(|| (0, Vec::new()));
                entry.0 = entry.0.saturating_add(u32::from(weight));
                if !entry.1.contains(tok) {
                    entry.1.push(tok.clone());
                }
            }
        }
        let mut ranked: Vec<(u32, u32, Vec<String>)> = scores
            .into_iter()
            .map(|(fidx, (sc, toks))| {
                // Multi-token co-occurrence boost
                let boosted = sc.saturating_add((toks.len().saturating_sub(1) as u32) * 12);
                (fidx, boosted, toks)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut hits = Vec::with_capacity(max_results.min(ranked.len()));
        for (fidx, score, matched_tokens) in ranked.into_iter().take(max_results) {
            if let Some(Some(dir_pos)) = self.idx_to_dir_pos.get(fidx as usize) {
                if let Some(rec) = self.read_record_at(self.file_dir[*dir_pos]) {
                    hits.push(CueQueryHit {
                        record: rec,
                        score,
                        matched_tokens,
                    });
                }
            }
        }
        hits
    }

    /// Returns up to `limit` highest-connectivity architectural hub records (for session seeding),
    /// batch-reading payload slices under a single file lock sorted by offset.
    pub fn top_hub_records(&self, limit: usize) -> Vec<FileCueRecord> {
        if limit == 0 || self.file_dir.is_empty() {
            return Vec::new();
        }
        let mut entries: Vec<FileDirEntry> = self.file_dir.iter().copied().take(512).collect();
        entries.sort_by_key(|e| e.record_offset);

        let mut slab: Vec<u8> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
        {
            let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
            for entry in entries {
                let Some(end) = entry.record_offset.checked_add(u64::from(entry.record_len)) else {
                    continue;
                };
                if end > self.file_len || entry.record_len == 0 {
                    continue;
                }
                let start_off = slab.len();
                let len = entry.record_len as usize;
                slab.resize(start_off + len, 0);
                if f.seek(SeekFrom::Start(entry.record_offset)).is_ok()
                    && f.read_exact(&mut slab[start_off..start_off + len]).is_ok()
                {
                    spans.push((start_off, start_off + len));
                } else {
                    slab.truncate(start_off);
                }
            }
        }

        let mut recs = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            if let Ok(mut rec) = serde_json::from_slice::<FileCueRecord>(&slab[start..end]) {
                self.apply_sidecar_overlay(&mut rec);
                recs.push(rec);
            }
        }
        recs.sort_by(|a, b| {
            let da = a.in_degree.saturating_add(a.out_degree);
            let db = b.in_degree.saturating_add(b.out_degree);
            db.cmp(&da).then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        recs.truncate(limit);
        recs
    }

    /// Formats a `FileCueRecord` at the requested progressive compaction tier.
    pub fn format_cue_card(rec: &FileCueRecord, tier: CueTier) -> String {
        match tier {
            CueTier::Suppress => String::new(),
            CueTier::EmitMinimal => {
                let mut out = format!(
                    "{} ({}L, deg={}): {}",
                    rec.rel_path,
                    rec.lines,
                    rec.in_degree.saturating_add(rec.out_degree),
                    truncate_chars(&rec.summary, 120)
                );
                if let Some(top_cue) = rec.cues.first() {
                    out.push_str(&format!(" | see {}:{}", top_cue.file, top_cue.line));
                }
                out
            }
            CueTier::EmitCompact => {
                let mut lines = Vec::new();
                lines.push(format!(
                    "{} ({}L, in={}, out={}): {}",
                    rec.rel_path,
                    rec.lines,
                    rec.in_degree,
                    rec.out_degree,
                    truncate_chars(&rec.summary, 160)
                ));
                if !rec.symbols.is_empty() {
                    let syms: Vec<String> = rec
                        .symbols
                        .iter()
                        .take(4)
                        .map(|s| format!("{}:L{}", s.label, s.line))
                        .collect();
                    lines.push(format!("  syms: {}", syms.join(", ")));
                }
                if !rec.cues.is_empty() {
                    let cues: Vec<String> = rec
                        .cues
                        .iter()
                        .take(3)
                        .map(|c| format!("{} ({}:L{}, {})", c.label, c.file, c.line, c.rel))
                        .collect();
                    lines.push(format!("  cues: {}", cues.join("; ")));
                }
                lines.join("\n")
            }
            CueTier::EmitFull => {
                let mut lines = Vec::new();
                lines.push(format!(
                    "[Graphify Cue] {} ({}L, ~{} tok, in={}, out={}, blast~{}): {}",
                    rec.rel_path,
                    rec.lines,
                    rec.raw_tokens,
                    rec.in_degree,
                    rec.out_degree,
                    rec.affected_files_est,
                    truncate_chars(&rec.summary, 160)
                ));
                if !rec.symbols.is_empty() {
                    let syms: Vec<String> = rec
                        .symbols
                        .iter()
                        .take(8)
                        .map(|s| format!("{} {} (L{})", s.kind, s.label, s.line))
                        .collect();
                    lines.push(format!("  symbols: {}", syms.join(", ")));
                }
                if !rec.cues.is_empty() {
                    let cues: Vec<String> = rec
                        .cues
                        .iter()
                        .take(5)
                        .map(|c| {
                            format!(
                                "{} [{}:L{}, {}, {:.2}]",
                                c.label, c.file, c.line, c.rel, c.score
                            )
                        })
                        .collect();
                    lines.push(format!("  see-also: {}", cues.join("; ")));
                }
                lines.join("\n")
            }
        }
    }

    /// Pure-Rust `GCUE` v1 writer helper for deterministic round-trip & golden tests.
    pub fn write_gidx_for_test(
        gidx_path: &Path,
        revision: u64,
        graph_mtime_ns: u64,
        graph_size: u64,
        flags: u16,
        records: &[FileCueRecord],
    ) -> Result<(), String> {
        Self::write_gidx_with_hash_overrides_for_test(
            gidx_path,
            revision,
            graph_mtime_ns,
            graph_size,
            flags,
            records,
            &HashMap::new(),
        )
    }

    /// Pure-Rust `GCUE` v1 writer helper allowing explicit `path_hash` overrides to test hash collisions.
    pub fn write_gidx_with_hash_overrides_for_test(
        gidx_path: &Path,
        revision: u64,
        graph_mtime_ns: u64,
        graph_size: u64,
        flags: u16,
        records: &[FileCueRecord],
        path_hash_overrides: &HashMap<String, u64>,
    ) -> Result<(), String> {
        if let Some(parent) = gidx_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        // Build inverted token postings from path, summary, and symbol labels
        let mut token_postings: BTreeMap<u64, Vec<(u32, u16)>> = BTreeMap::new();
        for (idx, rec) in records.iter().enumerate() {
            let fidx = idx as u32;
            let mut weights: HashMap<String, u16> = HashMap::new();
            for tok in tokenize_cue_query(&rec.rel_path) {
                *weights.entry(tok).or_insert(0) = weights.get(&tok).copied().unwrap_or(0).saturating_add(10);
            }
            for sym in &rec.symbols {
                for tok in tokenize_cue_query(&sym.label) {
                    *weights.entry(tok).or_insert(0) =
                        weights.get(&tok).copied().unwrap_or(0).saturating_add(16);
                }
            }
            for tok in tokenize_cue_query(&rec.summary) {
                *weights.entry(tok).or_insert(0) =
                    weights.get(&tok).copied().unwrap_or(0).saturating_add(4);
            }
            for (tok, w) in weights {
                let h = fnv1a_64(tok.as_bytes());
                token_postings.entry(h).or_default().push((fidx, w.max(1)));
            }
        }
        for list in token_postings.values_mut() {
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            list.truncate(u16::MAX as usize);
        }

        let file_count = records.len() as u32;
        let token_count = token_postings.len() as u32;
        let file_dir_offset = GCUE_HEADER_SIZE as u64;
        let token_dir_offset =
            file_dir_offset + u64::from(file_count) * (GCUE_FILE_DIR_ENTRY_SIZE as u64);
        let payload_offset =
            token_dir_offset + u64::from(token_count) * (GCUE_TOKEN_DIR_ENTRY_SIZE as u64);

        let mut payload = Vec::new();
        let mut file_dir_entries: Vec<FileDirEntry> = Vec::with_capacity(records.len());

        for (idx, rec) in records.iter().enumerate() {
            let json_bytes = serde_json::to_vec(rec).map_err(|e| e.to_string())?;
            let record_offset = payload_offset + (payload.len() as u64);
            let record_len = json_bytes.len() as u32;
            payload.extend_from_slice(&json_bytes);

            let norm = normalize_rel_path(&rec.rel_path).to_ascii_lowercase();
            let path_hash = path_hash_overrides
                .get(&rec.rel_path)
                .or_else(|| path_hash_overrides.get(&norm))
                .copied()
                .unwrap_or_else(|| fnv1a_64(norm.as_bytes()));

            file_dir_entries.push(FileDirEntry {
                path_hash,
                record_offset,
                record_len,
                file_idx: idx as u32,
            });
        }
        file_dir_entries.sort_by(|a, b| {
            a.path_hash
                .cmp(&b.path_hash)
                .then_with(|| a.file_idx.cmp(&b.file_idx))
        });

        let mut token_dir_entries: Vec<TokenDirEntry> = Vec::with_capacity(token_postings.len());
        for (token_hash, postings) in token_postings {
            let posting_offset = payload_offset + (payload.len() as u64);
            let posting_count = postings.len() as u16;
            for (fidx, weight) in postings {
                payload.extend_from_slice(&fidx.to_le_bytes());
                payload.extend_from_slice(&weight.to_le_bytes());
            }
            token_dir_entries.push(TokenDirEntry {
                token_hash,
                posting_offset,
                posting_count,
            });
        }

        let mut out = Vec::with_capacity((payload_offset as usize) + payload.len());
        out.extend_from_slice(&GCUE_MAGIC);
        out.extend_from_slice(&GCUE_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&revision.to_le_bytes());
        out.extend_from_slice(&graph_mtime_ns.to_le_bytes());
        out.extend_from_slice(&graph_size.to_le_bytes());
        out.extend_from_slice(&file_count.to_le_bytes());
        out.extend_from_slice(&token_count.to_le_bytes());
        out.extend_from_slice(&file_dir_offset.to_le_bytes());
        out.extend_from_slice(&token_dir_offset.to_le_bytes());
        out.extend_from_slice(&payload_offset.to_le_bytes());
        debug_assert_eq!(out.len(), GCUE_HEADER_SIZE);

        for e in &file_dir_entries {
            out.extend_from_slice(&e.path_hash.to_le_bytes());
            out.extend_from_slice(&e.record_offset.to_le_bytes());
            out.extend_from_slice(&e.record_len.to_le_bytes());
            out.extend_from_slice(&e.file_idx.to_le_bytes());
        }
        for t in &token_dir_entries {
            out.extend_from_slice(&t.token_hash.to_le_bytes());
            out.extend_from_slice(&t.posting_offset.to_le_bytes());
            out.extend_from_slice(&t.posting_count.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        out.extend_from_slice(&payload);

        let mut f = File::create(gidx_path).map_err(|e| e.to_string())?;
        f.write_all(&out).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

// ============================================================================
// NetTokenGate & Cross-Process-Locked SessionRoiLedger
// ============================================================================

/// All 5 Graphify cue injection surfaces governed by `NetTokenGate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueSurface {
    SessionSeed,
    TurnDelta,
    PreToolRead,
    PreToolGrep,
    McpInvestigate,
}

impl CueSurface {
    /// Fixed JSON/XML/hook framing overhead `T_frame` billed to each surface.
    pub fn frame_tokens(self) -> u32 {
        match self {
            CueSurface::PreToolRead => 140,
            CueSurface::PreToolGrep => 120,
            CueSurface::SessionSeed => 90,
            CueSurface::TurnDelta => 60,
            CueSurface::McpInvestigate => 40,
        }
    }

    /// Prior hit probability `p_hit` that an emitted cue prevents downstream redundant reads.
    pub fn default_hit_probability(self) -> f64 {
        match self {
            CueSurface::PreToolRead => 0.85,
            CueSurface::PreToolGrep => 0.85,
            CueSurface::SessionSeed => 0.80,
            CueSurface::TurnDelta => 0.85,
            CueSurface::McpInvestigate => 0.90,
        }
    }
}

/// 4-tier progressive compaction decision emitted by `NetTokenGate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueTier {
    EmitFull,
    EmitCompact,
    EmitMinimal,
    Suppress,
}

/// Auditable output of `NetTokenGate::evaluate` proving positive net token ROI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetTokenDecision {
    pub surface: CueSurface,
    pub action: CueTier,
    pub payload: String,
    pub injected_tokens: u32,
    pub frame_tokens: u32,
    pub projected_saved_tokens: u32,
    pub expected_net_tokens: i32,
    pub p_hit: f64,
    pub margin: u32,
    pub roi_beta: f64,
    pub reason: String,
}

/// Strict net-token-positive admission gate guaranteeing that every non-`Suppress` cue emission
/// satisfies:
///   `projected_saved_tokens >= injected_tokens + T_frame + margin && expected_net_tokens > 0`.
#[derive(Debug, Clone, Copy)]
pub struct NetTokenGate {
    pub margin: u32,
    pub roi_beta: f64,
}

impl Default for NetTokenGate {
    fn default() -> Self {
        Self {
            margin: 40,
            roi_beta: 1.0,
        }
    }
}

impl NetTokenGate {
    pub fn new(margin: u32, roi_beta: f64) -> Self {
        Self {
            margin,
            roi_beta: roi_beta.clamp(1.0, 3.0),
        }
    }

    /// Evaluates progressive compaction (`EmitFull` -> `EmitCompact` -> `EmitMinimal` -> `Suppress`)
    /// using pre-rendered candidate strings for each tier.
    pub fn evaluate_tiers(
        &self,
        surface: CueSurface,
        projected_saved_tokens: u32,
        full_payload: &str,
        compact_payload: &str,
        minimal_payload: &str,
    ) -> NetTokenDecision {
        let frame_tokens = surface.frame_tokens();
        let p_hit = surface.default_hit_probability();

        if projected_saved_tokens == 0 {
            return NetTokenDecision {
                surface,
                action: CueTier::Suppress,
                payload: String::new(),
                injected_tokens: 0,
                frame_tokens,
                projected_saved_tokens: 0,
                expected_net_tokens: 0,
                p_hit,
                margin: self.margin,
                roi_beta: self.roi_beta,
                reason: "Suppressed: zero projected token savings.".to_string(),
            };
        }

        let candidates = [
            (CueTier::EmitFull, full_payload),
            (CueTier::EmitCompact, compact_payload),
            (CueTier::EmitMinimal, minimal_payload),
        ];

        for (tier, text) in candidates {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let injected_tokens = estimate_code_tokens(trimmed);
            let total_cost = injected_tokens.saturating_add(frame_tokens);
            let min_required_plain = total_cost.saturating_add(self.margin);
            let min_required_beta =
                ((f64::from(total_cost) * self.roi_beta).ceil() as u32).saturating_add(self.margin);
            let expected_net = ((p_hit * f64::from(projected_saved_tokens))
                - f64::from(total_cost))
            .floor() as i32;

            if projected_saved_tokens >= min_required_plain
                && projected_saved_tokens >= min_required_beta
                && expected_net > 0
            {
                return NetTokenDecision {
                    surface,
                    action: tier,
                    payload: trimmed.to_string(),
                    injected_tokens,
                    frame_tokens,
                    projected_saved_tokens,
                    expected_net_tokens: expected_net,
                    p_hit,
                    margin: self.margin,
                    roi_beta: self.roi_beta,
                    reason: format!(
                        "Admitted {tier:?}: saved={projected_saved_tokens} >= cost({injected_tokens}+{frame_tokens})+margin({}) & E[net]=+{expected_net}.",
                        self.margin
                    ),
                };
            }
        }

        NetTokenDecision {
            surface,
            action: CueTier::Suppress,
            payload: String::new(),
            injected_tokens: 0,
            frame_tokens,
            projected_saved_tokens,
            expected_net_tokens: 0,
            p_hit,
            margin: self.margin,
            roi_beta: self.roi_beta,
            reason: format!(
                "Suppressed: projected_saved={projected_saved_tokens} cannot beat cost+T_frame({frame_tokens})+margin({}) at beta={:.2}.",
                self.margin, self.roi_beta
            ),
        }
    }
}

/// Persisted session ROI accounting & circuit-breaker state (`<stateDir>/sessions/<key>.graphify-roi.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionRoiState {
    #[serde(default)]
    pub emissions: u64,
    #[serde(default)]
    pub suppressions: u64,
    #[serde(default)]
    pub hits: u64,
    #[serde(default)]
    pub total_injected_tokens: u64,
    #[serde(default)]
    pub total_frame_tokens: u64,
    #[serde(default)]
    pub total_projected_saved_tokens: u64,
    #[serde(default)]
    pub total_realized_saved_tokens: u64,
    #[serde(default = "default_roi_beta")]
    pub roi_beta: f64,
}

fn default_roi_beta() -> f64 {
    1.0
}

impl Default for SessionRoiState {
    fn default() -> Self {
        Self {
            emissions: 0,
            suppressions: 0,
            hits: 0,
            total_injected_tokens: 0,
            total_frame_tokens: 0,
            total_projected_saved_tokens: 0,
            total_realized_saved_tokens: 0,
            roi_beta: 1.0,
        }
    }
}

impl SessionRoiState {
    /// Net realized tokens saved (`realized - (injected + frame)`).
    pub fn realized_net_tokens(&self) -> i64 {
        (self.total_realized_saved_tokens as i64)
            - ((self.total_injected_tokens.saturating_add(self.total_frame_tokens)) as i64)
    }

    /// Recomputes the session ROI circuit-breaker multiplier (`1.0 -> 2.0`).
    pub fn recompute_beta(&mut self) {
        if self.emissions < 3 {
            self.roi_beta = 1.0;
            return;
        }
        let hit_rate = (self.hits as f64) / (self.emissions as f64);
        let net = self.realized_net_tokens();
        if net < 0 || hit_rate < 0.35 {
            self.roi_beta = 2.0;
        } else {
            self.roi_beta = 1.0;
        }
    }
}

/// Cross-process-locked session ROI ledger stored at `<stateDir>/sessions/<key>.graphify-roi.json`.
#[derive(Debug, Clone)]
pub struct SessionRoiLedger {
    file_path: PathBuf,
    lock_path: PathBuf,
    cache: CachedJsonFile<SessionRoiState>,
}

fn sanitize_session_key(key: &str) -> String {
    let s: String = key
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if s.is_empty() {
        "default".to_string()
    } else {
        s
    }
}

impl SessionRoiLedger {
    pub fn new(state_dir: impl AsRef<Path>, session_key: &str) -> Self {
        let safe = sanitize_session_key(session_key);
        let dir = state_dir.as_ref().join("sessions");
        let file_path = dir.join(format!("{safe}.graphify-roi.json"));
        let cache = CachedJsonFile::new(&file_path);
        Self {
            file_path,
            lock_path: dir.join(format!("{safe}.graphify-roi.lock")),
            cache,
        }
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn load(&self) -> SessionRoiState {
        self.cache.load_or_restore().unwrap_or_default()
    }

    pub fn current_beta(&self) -> f64 {
        self.load().roi_beta.clamp(1.0, 2.0)
    }

    pub fn record_decision(&self, decision: &NetTokenDecision) -> SessionRoiState {
        with_file_lock(&self.lock_path, || {
            let mut st: SessionRoiState =
                read_json_or_restore_backup(&self.file_path).unwrap_or_default();
            if decision.action == CueTier::Suppress {
                st.suppressions = st.suppressions.saturating_add(1);
            } else {
                st.emissions = st.emissions.saturating_add(1);
                st.total_injected_tokens = st
                    .total_injected_tokens
                    .saturating_add(u64::from(decision.injected_tokens));
                st.total_frame_tokens = st
                    .total_frame_tokens
                    .saturating_add(u64::from(decision.frame_tokens));
                st.total_projected_saved_tokens = st
                    .total_projected_saved_tokens
                    .saturating_add(u64::from(decision.projected_saved_tokens));
            }
            st.recompute_beta();
            let _ = self.cache.save_with_backup(&st);
            st
        })
    }

    pub fn record_feedback(&self, cue_was_helpful: bool, realized_saved_tokens: u32) -> SessionRoiState {
        with_file_lock(&self.lock_path, || {
            let mut st: SessionRoiState =
                read_json_or_restore_backup(&self.file_path).unwrap_or_default();
            if cue_was_helpful {
                st.hits = st.hits.saturating_add(1);
                st.total_realized_saved_tokens = st
                    .total_realized_saved_tokens
                    .saturating_add(u64::from(realized_saved_tokens));
            }
            st.recompute_beta();
            let _ = self.cache.save_with_backup(&st);
            st
        })
    }
}

// ============================================================================
// Pure-Rust Warm Hook Helpers (Ready for jstack-fast/src/graphify_hook.rs)
// ============================================================================

/// Warm `PreToolUse` read-hook evaluator (`<1 ms`, zero Python).
/// Automatically suppresses small files (`<= 100` lines or `<= 300` raw tokens).
pub fn evaluate_warm_pre_read(
    reader: &GraphCueReader,
    rel_path: &str,
    margin: u32,
    ledger: Option<&SessionRoiLedger>,
) -> NetTokenDecision {
    let beta = ledger.map(SessionRoiLedger::current_beta).unwrap_or(1.0);
    let gate = NetTokenGate::new(margin, beta);
    let Some(rec) = reader.lookup_file(rel_path) else {
        let dec = gate.evaluate_tiers(CueSurface::PreToolRead, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    };

    // 100% small-file suppression: never inject framing overhead or format cards for short files!
    let projected_saved = if rec.lines <= 100 || rec.raw_tokens <= 300 {
        0
    } else {
        let base_save = ((f64::from(rec.raw_tokens)) * 0.55).round() as u32;
        let hop_save = (rec.cues.len().min(3) as u32).saturating_mul(80);
        base_save.saturating_add(hop_save)
    };
    if projected_saved == 0 {
        let dec = gate.evaluate_tiers(CueSurface::PreToolRead, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    }

    let full = GraphCueReader::format_cue_card(&rec, CueTier::EmitFull);
    let compact = GraphCueReader::format_cue_card(&rec, CueTier::EmitCompact);
    let minimal = GraphCueReader::format_cue_card(&rec, CueTier::EmitMinimal);
    let dec = gate.evaluate_tiers(
        CueSurface::PreToolRead,
        projected_saved,
        &full,
        &compact,
        &minimal,
    );
    if let Some(l) = ledger {
        l.record_decision(&dec);
    }
    dec
}

/// Warm `PreToolUse` grep/search-hook evaluator (`<1 ms`, zero Python).
pub fn evaluate_warm_pre_grep(
    reader: &GraphCueReader,
    query: &str,
    max_results: usize,
    margin: u32,
    ledger: Option<&SessionRoiLedger>,
) -> NetTokenDecision {
    let beta = ledger.map(SessionRoiLedger::current_beta).unwrap_or(1.0);
    let gate = NetTokenGate::new(margin, beta);
    let hits = reader.query_tokens(query, max_results.clamp(1, 5));
    if hits.is_empty() {
        let dec = gate.evaluate_tiers(CueSurface::PreToolGrep, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    }

    let raw_sum: u32 = hits
        .iter()
        .map(|h| h.record.raw_tokens)
        .fold(0u32, u32::saturating_add);
    let projected_saved = if raw_sum <= 320 {
        0
    } else {
        ((f64::from(raw_sum)) * 0.40).round().min(2800.0) as u32
    };

    let full = hits
        .iter()
        .take(5)
        .map(|h| GraphCueReader::format_cue_card(&h.record, CueTier::EmitCompact))
        .collect::<Vec<_>>()
        .join("\n");
    let compact = hits
        .iter()
        .take(3)
        .map(|h| GraphCueReader::format_cue_card(&h.record, CueTier::EmitMinimal))
        .collect::<Vec<_>>()
        .join("\n");
    let minimal = hits
        .iter()
        .take(2)
        .map(|h| format!("{} (score={})", h.record.rel_path, h.score))
        .collect::<Vec<_>>()
        .join("; ");

    let dec = gate.evaluate_tiers(
        CueSurface::PreToolGrep,
        projected_saved,
        &full,
        &compact,
        &minimal,
    );
    if let Some(l) = ledger {
        l.record_decision(&dec);
    }
    dec
}

/// Warm `SessionStart` architecture seed evaluator (`<2 ms`, zero Python).
/// Automatically suppresses tiny repos (`file_count < 15`).
pub fn evaluate_warm_session_seed(
    reader: &GraphCueReader,
    margin: u32,
    ledger: Option<&SessionRoiLedger>,
) -> NetTokenDecision {
    let beta = ledger.map(SessionRoiLedger::current_beta).unwrap_or(1.0);
    let gate = NetTokenGate::new(margin, beta);
    let stats = reader.stats();
    if stats.file_count < 15 {
        let dec = gate.evaluate_tiers(CueSurface::SessionSeed, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    }

    let hubs = reader.top_hub_records(6);
    if hubs.is_empty() {
        let dec = gate.evaluate_tiers(CueSurface::SessionSeed, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    }

    let projected_saved = (stats.file_count.min(300)).saturating_mul(22);
    let full = format!(
        "[Graphify Seed: {} files, rev={}]\n{}",
        stats.file_count,
        stats.revision,
        hubs.iter()
            .take(5)
            .map(|r| GraphCueReader::format_cue_card(r, CueTier::EmitMinimal))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let compact = format!(
        "[Graphify Seed: {} files] Hubs: {}",
        stats.file_count,
        hubs.iter()
            .take(4)
            .map(|r| format!(
                "{} (deg={})",
                r.rel_path,
                r.in_degree.saturating_add(r.out_degree)
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let minimal = format!(
        "[Graphify: {} files] Top hub: {}",
        stats.file_count, hubs[0].rel_path
    );

    let dec = gate.evaluate_tiers(
        CueSurface::SessionSeed,
        projected_saved,
        &full,
        &compact,
        &minimal,
    );
    if let Some(l) = ledger {
        l.record_decision(&dec);
    }
    dec
}

/// Warm per-turn delta cue evaluator for recently modified files (`<1 ms`, zero Python).
pub fn evaluate_warm_turn_delta(
    reader: &GraphCueReader,
    changed_rel_paths: &[String],
    margin: u32,
    ledger: Option<&SessionRoiLedger>,
) -> NetTokenDecision {
    let beta = ledger.map(SessionRoiLedger::current_beta).unwrap_or(1.0);
    let gate = NetTokenGate::new(margin, beta);
    let mut recs = Vec::new();
    for p in changed_rel_paths.iter().take(6) {
        if let Some(r) = reader.lookup_file(p) {
            recs.push(r);
        }
    }
    if recs.is_empty() {
        let dec = gate.evaluate_tiers(CueSurface::TurnDelta, 0, "", "", "");
        if let Some(l) = ledger {
            l.record_decision(&dec);
        }
        return dec;
    }

    let projected_saved: u32 = recs
        .iter()
        .map(|r| {
            let deg = r.in_degree.saturating_add(r.out_degree);
            if r.lines <= 80 && deg <= 1 {
                0
            } else {
                (r.affected_files_est.min(8)).saturating_mul(65)
                    .saturating_add((r.raw_tokens / 4).min(240))
            }
        })
        .fold(0u32, u32::saturating_add);

    let full = recs
        .iter()
        .take(4)
        .map(|r| GraphCueReader::format_cue_card(r, CueTier::EmitCompact))
        .collect::<Vec<_>>()
        .join("\n");
    let compact = recs
        .iter()
        .take(3)
        .map(|r| GraphCueReader::format_cue_card(r, CueTier::EmitMinimal))
        .collect::<Vec<_>>()
        .join("\n");
    let minimal = recs
        .iter()
        .take(2)
        .map(|r| format!("{} (blast~{})", r.rel_path, r.affected_files_est))
        .collect::<Vec<_>>()
        .join("; ");

    let dec = gate.evaluate_tiers(
        CueSurface::TurnDelta,
        projected_saved,
        &full,
        &compact,
        &minimal,
    );
    if let Some(l) = ledger {
        l.record_decision(&dec);
    }
    dec
}

#[cfg(test)]
mod a09_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn normalize_tokenize_file_dir_only_sidecar_and_top_hub_batch() {
        assert_eq!(normalize_rel_path("././src\\foo\\bar.rs"), "src/foo/bar.rs");
        assert_eq!(normalize_rel_path("///leading/path.rs"), "leading/path.rs");
        assert_eq!(normalize_rel_path(".\\win\\rel.rs"), "win/rel.rs");

        let toks = tokenize_cue_query("GraphCueReader readRecordAt readRecordAt the and src");
        assert_eq!(toks, vec!["graph", "cue", "reader", "read", "record", "at"]);

        let tmp = TempDir::new().unwrap();
        let out_dir = tmp.path().join("graphify-out");
        fs::create_dir_all(&out_dir).unwrap();
        let gidx_path = out_dir.join("cues.gidx");
        let sidecar_path = out_dir.join("cues-sidecar.json");

        let small_rec = FileCueRecord {
            rel_path: "src/tiny.rs".into(),
            lines: 40,
            bytes: 420,
            raw_tokens: 120,
            community_id: 0,
            in_degree: 2,
            out_degree: 1,
            affected_files_est: 2,
            summary: "tiny helper".into(),
            summary_source: "ast".into(),
            sig_hash: "sig-tiny".into(),
            symbols: vec![],
            cues: vec![],
        };
        let hub_rec = FileCueRecord {
            rel_path: "src/hub.rs".into(),
            lines: 420,
            bytes: 6400,
            raw_tokens: 1800,
            community_id: 1,
            in_degree: 18,
            out_degree: 9,
            affected_files_est: 12,
            summary: "core hub".into(),
            summary_source: "ast".into(),
            sig_hash: "sig-hub".into(),
            symbols: vec![],
            cues: vec![],
        };
        GraphCueReader::write_gidx_for_test(&gidx_path, 1, 10, 100, 0, &[small_rec, hub_rec])
            .unwrap();

        // Typed sidecar deserialization with sibling metadata keys (no Value DOM / clone)
        fs::write(
            &sidecar_path,
            r#"{"version":1,"entries":{"src\\hub.rs":{"sigHash":"sig-hub","summary":"enriched hub","summarySource":"sidecar-llm"},"meta":123}}"#,
        )
        .unwrap();

        // open_file_dir_only(false) skips token_dir and sidecar
        let reader_no_sc = GraphCueReader::open_file_dir_only(tmp.path(), false).unwrap();
        assert!(reader_no_sc.token_dir.is_empty());
        assert_eq!(
            reader_no_sc.lookup_file("src/hub.rs").unwrap().summary,
            "core hub"
        );

        // open_file_dir_only(true) skips token_dir but loads typed sidecar
        let reader_sc = GraphCueReader::open_file_dir_only(tmp.path(), true).unwrap();
        assert!(reader_sc.token_dir.is_empty());
        assert_eq!(
            reader_sc.lookup_file("src/hub.rs").unwrap().summary,
            "enriched hub"
        );

        // Batch-read top_hub_records returns highest-degree hub first
        let hubs = reader_sc.top_hub_records(2);
        assert_eq!(hubs.len(), 2);
        assert_eq!(hubs[0].rel_path, "src/hub.rs");

        // evaluate_warm_pre_read short-circuits small files (projected_saved == 0)
        let ledger = SessionRoiLedger::new(tmp.path(), "sess-1");
        let small_dec = evaluate_warm_pre_read(&reader_sc, "src/tiny.rs", 20, Some(&ledger));
        assert_eq!(small_dec.action, CueTier::Suppress);
        assert_eq!(small_dec.projected_saved_tokens, 0);
        assert!(small_dec.payload.is_empty());
    }
}

