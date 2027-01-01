use crate::config::write_atomic;
use crate::models::{
    ModelFamily, ModelRate, PricingMatchKind, PricingResolution, PricingSource, TelemetryEvent,
};
use chrono::{DateTime, Duration, Utc};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

pub const LITELLM_PRICES_URL: &str =
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";
const EMBEDDED_BASELINE_JSON: &str = include_str!("../assets/pricing-baseline.json");

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BaselineEntry {
    #[serde(rename = "inputPer1MUsd", alias = "inputPer1mUsd")]
    input_per_1m_usd: f64,
    #[serde(rename = "outputPer1MUsd", alias = "outputPer1mUsd")]
    output_per_1m_usd: f64,
    #[serde(default, rename = "cacheReadPer1MUsd", alias = "cacheReadPer1mUsd")]
    cache_read_per_1m_usd: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BaselineDocument {
    models: FxHashMap<String, BaselineEntry>,
    #[serde(default)]
    family_tier_defaults: FxHashMap<String, ModelRate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct LiteLlmCacheEnvelope {
    fetched_utc: Option<DateTime<Utc>>,
    etag: Option<String>,
    models: FxHashMap<String, ModelRate>,
}

/// 4-tier future-proof `ModelPricingService`:
/// 1. `<stateDir>/pricing-overrides.json` (`PricingSource::UserOverride`)
/// 2. 24h ETag-cached LiteLLM `model_prices_and_context_window.json` (`PricingSource::LiteLlmCache`)
/// 3. Structured future `(family, tier)` matcher (`PricingMatchKind::FamilyLatest`)
///    (e.g. `claude-opus-5-5` -> live/baseline Claude Opus tier, `gpt-6-mini` -> GPT mini,
///    `gemini-3.5-pro` -> Gemini Pro, `grok-5`, `deepseek-r2`)
/// 4. Embedded `pricing-baseline.json` (`PricingSource::EmbeddedBaseline`), else honest `Unavailable` (`$0`).
pub struct ModelPricingService {
    state_dir: PathBuf,
    overrides: RwLock<FxHashMap<String, ModelRate>>,
    litellm_cache: RwLock<LiteLlmCacheEnvelope>,
    baseline_models: FxHashMap<String, BaselineEntry>,
    baseline_family_tiers: FxHashMap<String, ModelRate>,
    litellm_url: String,
    cache_generation: AtomicU64,
}

impl ModelPricingService {
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        let state_dir = state_dir.into();
        let baseline: BaselineDocument =
            serde_json::from_str(EMBEDDED_BASELINE_JSON).expect("valid embedded pricing-baseline.json");

        let mut baseline_models = FxHashMap::default();
        for (k, v) in baseline.models {
            baseline_models.insert(k.to_ascii_lowercase(), v);
        }
        let mut baseline_family_tiers = FxHashMap::default();
        for (k, v) in baseline.family_tier_defaults {
            baseline_family_tiers.insert(k.to_ascii_lowercase(), v);
        }

        let svc = Self {
            state_dir,
            overrides: RwLock::new(FxHashMap::default()),
            litellm_cache: RwLock::new(LiteLlmCacheEnvelope::default()),
            baseline_models,
            baseline_family_tiers,
            litellm_url: LITELLM_PRICES_URL.to_string(),
            cache_generation: AtomicU64::new(1),
        };
        svc.reload_disk_caches();
        svc
    }

    pub fn with_litellm_url(mut self, url: impl Into<String>) -> Self {
        self.litellm_url = url.into();
        self
    }

    pub fn overrides_path(&self) -> PathBuf {
        self.state_dir.join("pricing-overrides.json")
    }

    pub fn litellm_cache_path(&self) -> PathBuf {
        self.state_dir.join("pricing-litellm-cache.json")
    }

    /// Monotonic generation bumped whenever override or LiteLLM cache contents change.
    /// Session scanners key priced usage records on this so a catalog refresh cannot
    /// keep serving USD amounts computed from a previous rate table.
    pub fn cache_generation(&self) -> u64 {
        self.cache_generation.load(Ordering::Acquire)
    }

    fn bump_cache_generation(&self) {
        self.cache_generation.fetch_add(1, Ordering::AcqRel);
    }

    pub fn reload_disk_caches(&self) {
        match fs::read_to_string(self.overrides_path()) {
            Ok(raw) => {
                if let Ok(parsed) = parse_override_map(&raw) {
                    if let Ok(mut guard) = self.overrides.write() {
                        *guard = parsed;
                    }
                }
            }
            Err(_) => {
                if let Ok(mut guard) = self.overrides.write() {
                    guard.clear();
                }
            }
        }
        match fs::read_to_string(self.litellm_cache_path()) {
            Ok(raw) => {
                if let Ok(env) =
                    serde_json::from_str::<LiteLlmCacheEnvelope>(raw.trim_start_matches('\u{feff}'))
                {
                    if let Ok(mut guard) = self.litellm_cache.write() {
                        *guard = env;
                    }
                }
            }
            Err(_) => {
                if let Ok(mut guard) = self.litellm_cache.write() {
                    *guard = LiteLlmCacheEnvelope::default();
                }
            }
        }
        self.bump_cache_generation();
    }

    /// Loads LiteLLM JSON directly into the in-memory + on-disk cache (also used by refresh & tests).
    pub fn ingest_litellm_json(&self, raw_json: &str, etag: Option<String>) -> Result<usize, String> {
        let parsed = parse_litellm_prices_json(raw_json)?;
        let count = parsed.len();
        let env = LiteLlmCacheEnvelope {
            fetched_utc: Some(Utc::now()),
            etag,
            models: parsed,
        };
        if let Ok(mut guard) = self.litellm_cache.write() {
            *guard = env.clone();
        }
        if let Ok(serialized) = serde_json::to_string(&env) {
            let _ = write_atomic(&self.litellm_cache_path(), &serialized);
        }
        self.bump_cache_generation();
        Ok(count)
    }

    pub async fn refresh_litellm_if_stale(&self, force: bool) -> Result<usize, String> {
        let (etag, is_fresh, cached_len) = {
            let guard = self.litellm_cache.read().unwrap_or_else(|e| e.into_inner());
            let fresh = guard
                .fetched_utc
                .is_some_and(|ts| Utc::now().signed_duration_since(ts) < Duration::hours(24));
            (guard.etag.clone(), fresh, guard.models.len())
        };

        if !force && is_fresh && cached_len > 0 {
            return Ok(cached_len);
        }

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;

        let mut req = client.get(&self.litellm_url);
        if let Some(ref tag) = etag {
            if !force {
                req = req.header("If-None-Match", tag);
            }
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("LiteLLM pricing fetch failed: {e}"))?;

        if resp.status() == reqwest::StatusCode::NOT_MODIFIED {
            let mut guard = self.litellm_cache.write().unwrap_or_else(|e| e.into_inner());
            guard.fetched_utc = Some(Utc::now());
            let count = guard.models.len();
            if let Ok(serialized) = serde_json::to_string(&*guard) {
                let _ = write_atomic(&self.litellm_cache_path(), &serialized);
            }
            return Ok(count);
        }

        if !resp.status().is_success() {
            return Err(format!("LiteLLM pricing HTTP {}", resp.status()));
        }

        let new_etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let body = resp
            .text()
            .await
            .map_err(|e| format!("LiteLLM body read error: {e}"))?;
        self.ingest_litellm_json(&body, new_etag)
    }

    pub fn resolve(&self, raw_model: &str) -> PricingResolution {
        let requested = raw_model.trim();
        if requested.is_empty() {
            return PricingResolution {
                requested_model: String::new(),
                matched_model: String::new(),
                rate: ModelRate::default(),
                source: PricingSource::Unavailable,
                match_kind: PricingMatchKind::Unavailable,
            };
        }

        let exact_key = requested.to_ascii_lowercase();
        let norm_key = normalize_model_key(&exact_key);

        // Tier 1: User override
        {
            let ov = self.overrides.read().unwrap_or_else(|e| e.into_inner());
            if let Some(rate) = ov.get(&exact_key) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: exact_key,
                    rate: rate.clone(),
                    source: PricingSource::UserOverride,
                    match_kind: PricingMatchKind::Exact,
                };
            }
            if let Some(rate) = ov.get(&norm_key) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: norm_key,
                    rate: rate.clone(),
                    source: PricingSource::UserOverride,
                    match_kind: PricingMatchKind::Normalized,
                };
            }
        }

        // Tier 2: LiteLLM 24h cached catalog (exact & normalized)
        {
            let cache = self.litellm_cache.read().unwrap_or_else(|e| e.into_inner());
            if let Some(rate) = cache.models.get(&exact_key) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: exact_key,
                    rate: rate.clone(),
                    source: PricingSource::LiteLlmCache,
                    match_kind: PricingMatchKind::Exact,
                };
            }
            if let Some(rate) = cache.models.get(&norm_key) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: norm_key,
                    rate: rate.clone(),
                    source: PricingSource::LiteLlmCache,
                    match_kind: PricingMatchKind::Normalized,
                };
            }
        }

        // Tier 4 exact/normalized check against embedded baseline BEFORE falling back to FamilyLatest
        if let Some(entry) = self.baseline_models.get(&exact_key) {
            return PricingResolution {
                requested_model: requested.to_string(),
                matched_model: exact_key,
                rate: ModelRate {
                    input_per_1m_usd: entry.input_per_1m_usd,
                    output_per_1m_usd: entry.output_per_1m_usd,
                    cache_read_per_1m_usd: entry.cache_read_per_1m_usd,
                },
                source: PricingSource::EmbeddedBaseline,
                match_kind: PricingMatchKind::Exact,
            };
        }
        if let Some(entry) = self.baseline_models.get(&norm_key) {
            return PricingResolution {
                requested_model: requested.to_string(),
                matched_model: norm_key,
                rate: ModelRate {
                    input_per_1m_usd: entry.input_per_1m_usd,
                    output_per_1m_usd: entry.output_per_1m_usd,
                    cache_read_per_1m_usd: entry.cache_read_per_1m_usd,
                },
                source: PricingSource::EmbeddedBaseline,
                match_kind: PricingMatchKind::Normalized,
            };
        }

        // Tier 3: Future-proof structured (family, tier) matcher!
        // Prefers live LiteLLM cache entries in the same (family, tier) before embedded defaults.
        if let Some((family, tier)) = classify_family_and_tier(&norm_key) {
            let cache = self.litellm_cache.read().unwrap_or_else(|e| e.into_inner());
            if let Some((matched_name, rate)) = find_latest_in_litellm(&cache.models, family, tier) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: matched_name,
                    rate,
                    source: PricingSource::LiteLlmCache,
                    match_kind: PricingMatchKind::FamilyLatest,
                };
            }
            let ft_key = format!("{family}:{tier}");
            if let Some(rate) = self.baseline_family_tiers.get(&ft_key) {
                return PricingResolution {
                    requested_model: requested.to_string(),
                    matched_model: ft_key,
                    rate: rate.clone(),
                    source: PricingSource::EmbeddedBaseline,
                    match_kind: PricingMatchKind::FamilyLatest,
                };
            }
        }

        // Honest Unavailable ($0, never fabricated!)
        PricingResolution {
            requested_model: requested.to_string(),
            matched_model: String::new(),
            rate: ModelRate::default(),
            source: PricingSource::Unavailable,
            match_kind: PricingMatchKind::Unavailable,
        }
    }

    /// Computes USD cost using explicit uncached input, cache read, and output token counts.
    pub fn estimate_cost_usd(
        rate: &ModelRate,
        uncached_input_tokens: i64,
        cache_read_tokens: i64,
        output_tokens: i64,
    ) -> f64 {
        let in_usd = (uncached_input_tokens.max(0) as f64) * rate.input_per_1m_usd / 1_000_000.0;
        let cache_usd = (cache_read_tokens.max(0) as f64) * rate.cache_read_per_1m_usd / 1_000_000.0;
        let out_usd = (output_tokens.max(0) as f64) * rate.output_per_1m_usd / 1_000_000.0;
        ((in_usd + cache_usd + out_usd) * 1_000_000.0).round() / 1_000_000.0
    }

    /// Immutably stamps resolved USD/1M rates and `avoided_cloud_usd` onto a `TelemetryEvent` v3.
    /// If the event already has stamped rates & `avoided_cloud_usd`, preserves them unchanged so
    /// historical savings NEVER drift retroactively when pricing tables update!
    pub fn stamp_telemetry_event(&self, ev: &mut TelemetryEvent) {
        if ev.avoided_cloud_usd.is_some()
            && ev.resolved_input_per_1m.is_some()
            && ev.pricing_source.is_some()
        {
            return;
        }
        ev.schema_version = ev.schema_version.max(3);
        let model_for_pricing = ev.caller_model.trim();
        let res = self.resolve(model_for_pricing);
        ev.resolved_input_per_1m = Some(res.rate.input_per_1m_usd);
        ev.resolved_output_per_1m = Some(res.rate.output_per_1m_usd);
        ev.resolved_cache_read_per_1m = Some(res.rate.cache_read_per_1m_usd);
        ev.pricing_source = Some(res.source);
        ev.pricing_match_kind = Some(res.match_kind);

        if res.source == PricingSource::Unavailable {
            ev.avoided_cloud_usd = Some(0.0);
            return;
        }

        let uncached_saved = ev
            .net_cloud_tokens_saved
            .unwrap_or_else(|| (ev.prompt_tokens - ev.completion_tokens).max(0))
            .max(0);
        let cache_tokens = ev.cached_kv_tokens.unwrap_or(0).max(0);
        let output_avoided = ev.completion_tokens.max(0);
        ev.avoided_cloud_usd = Some(Self::estimate_cost_usd(
            &res.rate,
            uncached_saved,
            cache_tokens,
            output_avoided,
        ));
    }
}

pub fn normalize_model_key(raw_lower: &str) -> String {
    let mut s = raw_lower.trim().to_string();
    // Strip common provider prefixes (anthropic/, openai/, google/, openrouter/anthropic/, etc.)
    for prefix in [
        "openrouter/",
        "anthropic/",
        "openai/",
        "google/",
        "vertex_ai/",
        "bedrock/",
        "xai/",
        "deepseek/",
        "qwen/",
        "models/",
    ] {
        while let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
        }
    }
    // Strip trailing date stamps like -20250929 or -2026-01-15
    if s.len() > 9 {
        let tail = &s[s.len() - 9..];
        if tail.starts_with('-') && tail[1..].bytes().all(|b| b.is_ascii_digit()) {
            s.truncate(s.len() - 9);
        }
    }
    if s.len() > 11 {
        let tail = &s[s.len() - 11..];
        let b = tail.as_bytes();
        if b[0] == b'-'
            && b[5] == b'-'
            && b[8] == b'-'
            && b[1..5].iter().all(u8::is_ascii_digit)
            && b[6..8].iter().all(u8::is_ascii_digit)
            && b[9..11].iter().all(u8::is_ascii_digit)
        {
            s.truncate(s.len() - 11);
        }
    }
    // Strip thinking/preview suffixes when matching canonical keys
    for suffix in ["-thinking", "-preview", "-latest"] {
        if let Some(base) = s.strip_suffix(suffix) {
            if !base.is_empty() {
                s = base.to_string();
            }
        }
    }
    s
}

pub fn classify_family_and_tier(norm: &str) -> Option<(&'static str, &'static str)> {
    if norm.contains("claude") {
        let tier = if norm.contains("opus") {
            "opus"
        } else if norm.contains("haiku") {
            "haiku"
        } else {
            "sonnet"
        };
        return Some(("anthropic", tier));
    }
    if norm.starts_with("gpt-") || norm.starts_with("chatgpt-") {
        let tier = if norm.contains("nano") {
            "nano"
        } else if norm.contains("mini") {
            "mini"
        } else if norm.contains("codex") {
            "codex"
        } else if norm.contains("pro") {
            "pro"
        } else {
            "flagship"
        };
        return Some(("openai", tier));
    }
    if is_openai_o_series(norm) {
        let tier = if norm.contains("mini") {
            "reasoning-mini"
        } else if norm.contains("pro") {
            "pro"
        } else {
            "reasoning"
        };
        return Some(("openai", tier));
    }
    if norm.contains("gemini") {
        let tier = if norm.contains("lite") {
            "lite"
        } else if norm.contains("flash") {
            "flash"
        } else {
            "pro"
        };
        return Some(("google", tier));
    }
    if norm.contains("grok") {
        let tier = if norm.contains("mini") {
            "mini"
        } else if norm.contains("fast") {
            "fast"
        } else {
            "flagship"
        };
        return Some(("xai", tier));
    }
    if norm.contains("deepseek") {
        let tier = if norm.contains("-r") || norm.contains("reasoner") {
            "reasoning"
        } else {
            "chat"
        };
        return Some(("deepseek", tier));
    }
    if norm.contains("qwen") && !norm.contains(':') {
        let tier = if norm.contains("turbo") || norm.contains("flash") {
            "fast"
        } else if norm.contains("coder") {
            "coder"
        } else if norm.contains("plus") {
            "plus"
        } else {
            "flagship"
        };
        return Some(("qwen", tier));
    }
    None
}

fn is_openai_o_series(norm: &str) -> bool {
    let b = norm.as_bytes();
    b.len() >= 2
        && b[0] == b'o'
        && b[1].is_ascii_digit()
        && (b.len() == 2 || b[2] == b'-' || b[2] == b'.')
}

fn find_latest_in_litellm(
    models: &FxHashMap<String, ModelRate>,
    family: &str,
    tier: &str,
) -> Option<(String, ModelRate)> {
    let mut best: Option<(&String, &ModelRate)> = None;
    for (name, rate) in models {
        if rate.input_per_1m_usd <= 0.0 && rate.output_per_1m_usd <= 0.0 {
            continue;
        }
        let norm = normalize_model_key(name);
        if let Some((f, t)) = classify_family_and_tier(&norm) {
            if f == family && t == tier {
                match best {
                    None => best = Some((name, rate)),
                    Some((prev_name, _)) => {
                        // Prefer lexicographically higher versioned model names without provider slashes
                        let cur_clean = !name.contains('/');
                        let prev_clean = !prev_name.contains('/');
                        if (cur_clean && !prev_clean) || (cur_clean == prev_clean && name > prev_name)
                        {
                            best = Some((name, rate));
                        }
                    }
                }
            }
        }
    }
    best.map(|(k, v)| (k.clone(), v.clone()))
}

pub fn parse_litellm_prices_json(raw: &str) -> Result<FxHashMap<String, ModelRate>, String> {
    let root: Value =
        serde_json::from_str(raw.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
    let Some(obj) = root.as_object() else {
        return Err("LiteLLM pricing JSON root must be an object".to_string());
    };
    let mut map = FxHashMap::default();
    for (key, val) in obj {
        if key == "sample_spec" {
            continue;
        }
        let Some(entry) = val.as_object() else {
            continue;
        };
        let in_per_tok = entry
            .get("input_cost_per_token")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let out_per_tok = entry
            .get("output_cost_per_token")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if in_per_tok <= 0.0 && out_per_tok <= 0.0 {
            continue;
        }
        let cache_per_tok = entry
            .get("cache_read_input_token_cost")
            .and_then(Value::as_f64)
            .unwrap_or(in_per_tok * 0.1);
        map.insert(
            key.to_ascii_lowercase(),
            ModelRate {
                input_per_1m_usd: round4(in_per_tok * 1_000_000.0),
                output_per_1m_usd: round4(out_per_tok * 1_000_000.0),
                cache_read_per_1m_usd: round4(cache_per_tok * 1_000_000.0),
            },
        );
    }
    Ok(map)
}

fn parse_override_map(raw: &str) -> Result<FxHashMap<String, ModelRate>, String> {
    let val: Value =
        serde_json::from_str(raw.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
    let map_obj = val
        .get("models")
        .and_then(Value::as_object)
        .or_else(|| val.as_object())
        .ok_or_else(|| "Invalid pricing-overrides.json".to_string())?;
    let mut out = FxHashMap::default();
    for (k, v) in map_obj {
        if let Ok(rate) = serde_json::from_value::<ModelRate>(v.clone()) {
            out.insert(k.to_ascii_lowercase(), rate);
        }
    }
    Ok(out)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

pub fn infer_model_family(raw_model: &str, harness_id: &str) -> (ModelFamily, String) {
    let trimmed = raw_model.trim();
    if harness_id.eq_ignore_ascii_case("local-aide") {
        return (
            ModelFamily::Local,
            if trimmed.is_empty() {
                "Local Model".to_string()
            } else {
                trimmed.to_string()
            },
        );
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("claude") {
        (ModelFamily::Claude, trimmed.to_string())
    } else if lower.contains("gemini") {
        (ModelFamily::Gemini, trimmed.to_string())
    } else if lower.contains("grok") {
        (ModelFamily::Grok, trimmed.to_string())
    } else if lower.starts_with("gpt") || is_openai_o_series(&lower) || lower.contains("codex") {
        (ModelFamily::OpenAi, trimmed.to_string())
    } else if lower.contains("deepseek") {
        (ModelFamily::DeepSeek, trimmed.to_string())
    } else if lower.contains("qwen") {
        if lower.contains(':') {
            (ModelFamily::Local, trimmed.to_string())
        } else {
            (ModelFamily::Qwen, trimmed.to_string())
        }
    } else {
        (
            ModelFamily::Other,
            if trimmed.is_empty() {
                "Unknown".to_string()
            } else {
                trimmed.to_string()
            },
        )
    }
}

pub fn write_pricing_override(
    state_dir: &Path,
    model_id: &str,
    rate: ModelRate,
) -> std::io::Result<()> {
    let path = state_dir.join("pricing-overrides.json");
    let mut map = fs::read_to_string(&path)
        .ok()
        .and_then(|s| parse_override_map(&s).ok())
        .unwrap_or_default();
    map.insert(model_id.trim().to_ascii_lowercase(), rate);
    let json = serde_json::to_string_pretty(&map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    write_atomic(&path, &(json + "\n"))
}
