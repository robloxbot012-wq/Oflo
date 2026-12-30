//! Loopback-only (`127.0.0.1:11441`) Axum HTTP server for `oflo-verifyd`,
//! supporting both runtime-loaded `llama.dll` / `libllama.so` execution and
//! deterministic `--sim-backend` CI/integration mode.

use crate::ffi::{sha256_bytes, FfiError, LlamaSession, UnavailableInfo};
use crate::oflo_session::OfloNativeSession;
use crate::sampler::{
    sample_single_token_with_scratch, verify_speculative_batch_with_scratch, ActiveSamplerState,
    DraftProbInput, SamplerConfig, SamplerScratch,
};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(test)]
use tokio::net::TcpListener;
use tokio::sync::Mutex;

pub const DEFAULT_VERIFYD_PORT: u16 = 11441;

/// Validates that a bind address is strictly loopback (`127.0.0.1` or `::1`).
pub fn validate_loopback_bind(ip: IpAddr) -> Result<(), String> {
    if ip.is_loopback() {
        Ok(())
    } else {
        Err(format!(
            "oflo-verifyd refuses non-loopback bind address '{ip}'; only 127.0.0.1 / ::1 is permitted"
        ))
    }
}

// ============================================================================
// Deterministic --sim-backend engine (CI / integration testing without GPU)
// ============================================================================

#[derive(Debug, Clone)]
pub struct SimConfig {
    pub vocab_size: usize,
    pub eos_token: i32,
    pub secondary_eog_token: Option<i32>,
    /// Optional stationary logits override (used for statistical distribution tests).
    pub fixed_logits_override: Option<Vec<f32>>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            vocab_size: 64,
            eos_token: 2,
            secondary_eog_token: Some(3),
            fixed_logits_override: None,
        }
    }
}

pub struct SimVerifyEngine {
    cfg: SimConfig,
    pieces: Vec<String>,
    piece_to_id: HashMap<String, i32>,
    tokenizer_sha256: String,
    slot_kv: HashMap<u32, Vec<i32>>,
    slot_histories: HashMap<u32, Vec<i32>>,
    decode_calls: u64,
    total_tokens_decoded: u64,
    rollbacks_executed: u64,
}

impl SimVerifyEngine {
    pub fn new(cfg: SimConfig) -> Self {
        let vocab_size = cfg.vocab_size.max(8);
        let mut pieces = Vec::with_capacity(vocab_size);
        let mut piece_to_id = HashMap::with_capacity(vocab_size);

        let builtins: [&str; 12] = [
            "<bos>",
            "<unk>",
            "<eos>",
            "<eot>",
            " the",
            " quick",
            " brown",
            " fox",
            " STOP",
            "<|im_",
            "end|>",
            " world",
        ];

        for i in 0..vocab_size {
            let piece = if i < builtins.len() {
                builtins[i].to_string()
            } else {
                format!(" tok{i}")
            };
            piece_to_id.insert(piece.trim().to_string(), i as i32);
            piece_to_id.insert(piece.clone(), i as i32);
            pieces.push(piece);
        }

        let mut fp_bytes = Vec::new();
        fp_bytes.extend_from_slice(&(vocab_size as u64).to_le_bytes());
        fp_bytes.extend_from_slice(&cfg.eos_token.to_le_bytes());
        for p in &pieces {
            fp_bytes.extend_from_slice(p.as_bytes());
            fp_bytes.push(0xff);
        }
        let tokenizer_sha256 = sha256_bytes(&fp_bytes);

        Self {
            cfg: SimConfig {
                vocab_size,
                ..cfg
            },
            pieces,
            piece_to_id,
            tokenizer_sha256,
            slot_kv: HashMap::new(),
            slot_histories: HashMap::new(),
            decode_calls: 0,
            total_tokens_decoded: 0,
            rollbacks_executed: 0,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub fn eos_token(&self) -> i32 {
        self.cfg.eos_token
    }

    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    pub fn is_eog(&self, token: i32) -> bool {
        token == self.cfg.eos_token || self.cfg.secondary_eog_token == Some(token)
    }

    pub fn token_to_piece(&self, token: i32) -> Option<String> {
        if token >= 0 && (token as usize) < self.pieces.len() {
            Some(self.pieces[token as usize].clone())
        } else {
            None
        }
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_special {
            out.push(0); // <bos>
        }
        for word in text.split_whitespace() {
            if let Some(&id) = self.piece_to_id.get(word) {
                out.push(id);
            } else {
                // Deterministic hash into non-special token IDs [4..vocab_size).
                let usable = (self.cfg.vocab_size - 4).max(1) as u64;
                let h = splitmix64(hash_bytes(word.as_bytes()));
                out.push((4 + (h % usable) as usize) as i32);
            }
        }
        out
    }

    pub fn kv_len(&self, slot_id: u32) -> usize {
        self.slot_kv.get(&slot_id).map_or(0, Vec::len)
    }

    #[cfg(test)]
    pub fn kv_tokens(&self, slot_id: u32) -> Vec<i32> {
        self.slot_kv.get(&slot_id).cloned().unwrap_or_default()
    }

    pub fn decode_calls(&self) -> u64 {
        self.decode_calls
    }

    pub fn rollbacks_executed(&self) -> u64 {
        self.rollbacks_executed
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

    pub fn clear_slot(&mut self, slot_id: u32) {
        self.slot_kv.remove(&slot_id);
        self.slot_histories.remove(&slot_id);
    }

    /// Runs a 1-pass batched simulated decode, appending `tokens` at `kv_pos` and
    /// computing context-dependent deterministic full-vocab logits for each position.
    pub fn decode_batch_logits(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("decode_batch_logits requires at least 1 token".to_string());
        }
        let kv = self.slot_kv.entry(slot_id).or_default();
        if kv.len() != kv_pos {
            return Err(format!(
                "sim KV cursor mismatch for slot {slot_id}: expected {}, got {kv_pos}",
                kv.len()
            ));
        }

        self.decode_calls += 1;
        self.total_tokens_decoded += tokens.len() as u64;

        let mut out = Vec::with_capacity(if all_logits { tokens.len() } else { 1 });
        for (i, &tok) in tokens.iter().enumerate() {
            if tok < 0 || (tok as usize) >= self.cfg.vocab_size {
                return Err(format!(
                    "token {tok} out of vocabulary range [0, {})",
                    self.cfg.vocab_size
                ));
            }
            kv.push(tok);
            if all_logits || i + 1 == tokens.len() {
                out.push(compute_sim_logits(&self.cfg, kv));
            }
        }
        Ok(out)
    }

    pub fn kv_rollback(&mut self, slot_id: u32, keep_len: usize) -> Result<usize, String> {
        let kv = self.slot_kv.entry(slot_id).or_default();
        let prev = kv.len();
        if keep_len > prev {
            return Err(format!(
                "cannot roll back slot {slot_id} from kv_len {prev} to larger keep_len {keep_len}"
            ));
        }
        kv.truncate(keep_len);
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

    /// Pure deterministic context-dependent logits function over the entire KV prefix.
    /// Any KV corruption or position misalignment immediately changes subsequent logits!
    #[cfg(test)]
    pub fn compute_logits_for_prefix(&self, prefix: &[i32]) -> Vec<f32> {
        compute_sim_logits(&self.cfg, prefix)
    }
}

fn compute_sim_logits(cfg: &SimConfig, prefix: &[i32]) -> Vec<f32> {
    if let Some(fixed) = cfg.fixed_logits_override.as_ref() {
        return fixed.clone();
    }
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for (pos, &tok) in prefix.iter().enumerate() {
        let mixed = ((pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((tok as u32 as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        state = splitmix64(state ^ mixed);
    }

    let v = cfg.vocab_size;
    let mut logits = vec![0.0_f32; v];
    for (tok, slot) in logits.iter_mut().enumerate() {
        let h = splitmix64(state ^ ((tok as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
        // Map to [-3.0, +3.0]
        let unit = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let mut val = (unit * 6.0 - 3.0) as f32;
        let is_eog = tok as i32 == cfg.eos_token || cfg.secondary_eog_token == Some(tok as i32);
        // Suppress accidental EOG spikes in general trajectories unless prefix explicitly triggers them.
        if is_eog {
            val -= 3.5;
        }
        *slot = val;
    }
    // Add one clear peak token (non-EOG) so greedy & speculative trajectories have realistic sharpness.
    let usable = (v - 4).max(1) as u64;
    let peak_tok = 4 + (splitmix64(state ^ 0xA5A5_5A5A) % usable) as usize;
    logits[peak_tok] += 3.2;
    logits
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

// ============================================================================
// Unified VerifyBackend enum & ServerState
// ============================================================================

pub enum VerifyBackend {
    OfloNative(Box<OfloNativeSession>),
    Llama(Box<LlamaSession>),
    Sim(SimVerifyEngine),
    Unavailable(UnavailableInfo),
}

pub struct ServerState {
    pub backend: Arc<Mutex<VerifyBackend>>,
    sampler_scratch: Arc<std::sync::Mutex<SamplerScratch>>,
    capabilities: CapabilitiesResponse,
    backend_name: &'static str,
    available: AtomicBool,
    unavailable: Option<UnavailableInfo>,
    decode_calls: AtomicU64,
    rollbacks_executed: AtomicU64,
}

impl ServerState {
    pub fn new_oflo_native(session: OfloNativeSession) -> Arc<Self> {
        let vocab_size = session.vocab_size();
        let decode_calls = session.decode_calls();
        let rollbacks_executed = session.rollbacks_executed();
        let capabilities = CapabilitiesResponse {
            service: "oflo-verifyd".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            available: true,
            backend: "oflo-native-v8".to_string(),
            loopback_only: true,
            full_vocab_in_process: true,
            prompt_logprobs: true,
            zero_top_m_truncation: true,
            kv_rollback_api: "oflo_kv_cow_ssm_rollback".to_string(),
            rpc_plugin_loaded: !session.rpc_endpoints_registered().is_empty(),
            rpc_endpoints_registered: session.rpc_endpoints_registered().to_vec(),
            llama_build_rev: Some("oflo-v8-native".to_string()),
            library_sha256: None,
            vocab_size,
            eos_token: session.eos_token(),
            tokenizer_sha256: Some(session.tokenizer_sha256().to_string()),
            unavailable: None,
        };
        Arc::new(Self {
            backend: Arc::new(Mutex::new(VerifyBackend::OfloNative(Box::new(session)))),
            sampler_scratch: Arc::new(std::sync::Mutex::new(SamplerScratch::new(vocab_size))),
            capabilities,
            backend_name: "oflo-native-v8",
            available: AtomicBool::new(true),
            unavailable: None,
            decode_calls: AtomicU64::new(decode_calls),
            rollbacks_executed: AtomicU64::new(rollbacks_executed),
        })
    }

    pub fn new_llama(session: LlamaSession) -> Arc<Self> {
        let meta = session.metadata();
        let vocab_size = session.vocab_size();
        let decode_calls = session.decode_calls();
        let rollbacks_executed = session.rollbacks_executed();
        let capabilities = CapabilitiesResponse {
            service: "oflo-verifyd".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            available: true,
            backend: "llama-ffi".to_string(),
            loopback_only: true,
            full_vocab_in_process: true,
            prompt_logprobs: true,
            zero_top_m_truncation: true,
            kv_rollback_api: meta.kv_rollback_api.to_string(),
            rpc_plugin_loaded: meta.rpc_plugin_loaded,
            rpc_endpoints_registered: meta.rpc_endpoints_registered.clone(),
            llama_build_rev: Some(meta.llama_build_rev.clone()),
            library_sha256: Some(meta.library_sha256.clone()),
            vocab_size,
            eos_token: session.eos_token(),
            tokenizer_sha256: Some(session.tokenizer_sha256().to_string()),
            unavailable: None,
        };
        Arc::new(Self {
            backend: Arc::new(Mutex::new(VerifyBackend::Llama(Box::new(session)))),
            sampler_scratch: Arc::new(std::sync::Mutex::new(SamplerScratch::new(vocab_size))),
            capabilities,
            backend_name: "llama-ffi",
            available: AtomicBool::new(true),
            unavailable: None,
            decode_calls: AtomicU64::new(decode_calls),
            rollbacks_executed: AtomicU64::new(rollbacks_executed),
        })
    }

    pub fn new_sim(cfg: SimConfig) -> Arc<Self> {
        let sim = SimVerifyEngine::new(cfg);
        let vocab_size = sim.vocab_size();
        let decode_calls = sim.decode_calls();
        let rollbacks_executed = sim.rollbacks_executed();
        let capabilities = CapabilitiesResponse {
            service: "oflo-verifyd".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            available: true,
            backend: "sim".to_string(),
            loopback_only: true,
            full_vocab_in_process: true,
            prompt_logprobs: true,
            zero_top_m_truncation: true,
            kv_rollback_api: "sim_kv_seq_rm".to_string(),
            rpc_plugin_loaded: false,
            rpc_endpoints_registered: Vec::new(),
            llama_build_rev: Some("sim-deterministic-v1".to_string()),
            library_sha256: None,
            vocab_size,
            eos_token: sim.eos_token(),
            tokenizer_sha256: Some(sim.tokenizer_sha256().to_string()),
            unavailable: None,
        };
        Arc::new(Self {
            backend: Arc::new(Mutex::new(VerifyBackend::Sim(sim))),
            sampler_scratch: Arc::new(std::sync::Mutex::new(SamplerScratch::new(vocab_size))),
            capabilities,
            backend_name: "sim",
            available: AtomicBool::new(true),
            unavailable: None,
            decode_calls: AtomicU64::new(decode_calls),
            rollbacks_executed: AtomicU64::new(rollbacks_executed),
        })
    }

    pub fn new_unavailable(info: UnavailableInfo) -> Arc<Self> {
        let capabilities = CapabilitiesResponse {
            service: "oflo-verifyd".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            available: false,
            backend: "unavailable".to_string(),
            loopback_only: true,
            full_vocab_in_process: true,
            prompt_logprobs: false,
            zero_top_m_truncation: true,
            kv_rollback_api: "none".to_string(),
            rpc_plugin_loaded: false,
            rpc_endpoints_registered: Vec::new(),
            llama_build_rev: info.actual_build_rev.clone(),
            library_sha256: None,
            vocab_size: 0,
            eos_token: -1,
            tokenizer_sha256: None,
            unavailable: Some(info.clone()),
        };
        Arc::new(Self {
            backend: Arc::new(Mutex::new(VerifyBackend::Unavailable(info.clone()))),
            sampler_scratch: Arc::new(std::sync::Mutex::new(SamplerScratch::default())),
            capabilities,
            backend_name: "unavailable",
            available: AtomicBool::new(false),
            unavailable: Some(info),
            decode_calls: AtomicU64::new(0),
            rollbacks_executed: AtomicU64::new(0),
        })
    }

    fn sync_counters(&self, backend: &VerifyBackend) {
        match backend {
            VerifyBackend::OfloNative(session) => {
                self.decode_calls
                    .store(session.decode_calls(), Ordering::Relaxed);
                self.rollbacks_executed
                    .store(session.rollbacks_executed(), Ordering::Relaxed);
            }
            VerifyBackend::Llama(session) => {
                self.decode_calls
                    .store(session.decode_calls(), Ordering::Relaxed);
                self.rollbacks_executed
                    .store(session.rollbacks_executed(), Ordering::Relaxed);
            }
            VerifyBackend::Sim(sim) => {
                self.decode_calls
                    .store(sim.decode_calls(), Ordering::Relaxed);
                self.rollbacks_executed
                    .store(sim.rollbacks_executed(), Ordering::Relaxed);
            }
            VerifyBackend::Unavailable(_) => {}
        }
    }
}

// ============================================================================
// Wire DTOs (camelCase JSON with snake_case aliases for interoperability)
// ============================================================================

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    pub status: String,
    pub available: bool,
    pub backend: String,
    pub loopback_only: bool,
    pub decode_calls: u64,
    pub rollbacks_executed: u64,
    pub unavailable: Option<UnavailableInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapabilitiesResponse {
    pub service: String,
    pub version: String,
    pub available: bool,
    pub backend: String,
    pub loopback_only: bool,
    pub full_vocab_in_process: bool,
    pub prompt_logprobs: bool,
    pub zero_top_m_truncation: bool,
    pub kv_rollback_api: String,
    pub rpc_plugin_loaded: bool,
    pub rpc_endpoints_registered: Vec<String>,
    pub llama_build_rev: Option<String>,
    pub library_sha256: Option<String>,
    pub vocab_size: usize,
    pub eos_token: i32,
    pub tokenizer_sha256: Option<String>,
    pub unavailable: Option<UnavailableInfo>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizeRequest {
    pub text: String,
    #[serde(default, alias = "add_special")]
    pub add_special: bool,
    #[serde(default, alias = "parse_special")]
    pub parse_special: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizeResponse {
    pub tokens: Vec<i32>,
    pub count: usize,
    pub tokenizer_sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetokenizeRequest {
    pub tokens: Vec<i32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetokenizeResponse {
    pub content: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FormatChatRequest {
    pub messages: Vec<ChatMessageInput>,
    #[serde(default = "default_true", alias = "add_generation_prompt")]
    pub add_generation_prompt: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FormatChatResponse {
    pub prompt: String,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefillRequest {
    #[serde(default, alias = "slot_id")]
    pub slot_id: u32,
    pub tokens: Vec<i32>,
    #[serde(default, alias = "sampler_cfg")]
    pub sampler_cfg: SamplerConfig,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_true", alias = "reset_slot")]
    pub reset_slot: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefillResponse {
    pub slot_id: u32,
    pub kv_len: usize,
    pub anchor_token: i32,
    pub eog_hit: bool,
    pub stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecVerifyRequest {
    #[serde(default, alias = "slot_id")]
    pub slot_id: u32,
    #[serde(alias = "kv_pos")]
    pub kv_pos: usize,
    #[serde(alias = "anchor_token")]
    pub anchor_token: i32,
    #[serde(default, alias = "draft_tokens")]
    pub draft_tokens: Vec<i32>,
    #[serde(default, alias = "draft_probs")]
    pub draft_probs: Vec<DraftProbInput>,
    #[serde(default, alias = "sampler_cfg")]
    pub sampler_cfg: SamplerConfig,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, alias = "history_tokens")]
    pub history_tokens: Option<Vec<i32>>,
    #[serde(default, alias = "prior_text_tail")]
    pub prior_text_tail: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecVerifyResponse {
    pub slot_id: u32,
    pub accepted_len: usize,
    pub bonus_token: i32,
    pub emitted_tokens: Vec<i32>,
    pub new_kv_len: usize,
    pub rolled_back: usize,
    pub eog_hit: bool,
    pub stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KvRollbackRequest {
    #[serde(default, alias = "slot_id")]
    pub slot_id: u32,
    #[serde(alias = "keep_len")]
    pub keep_len: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KvRollbackResponse {
    pub slot_id: u32,
    pub previous_kv_len: usize,
    pub new_kv_len: usize,
    pub removed_tokens: usize,
}

// ============================================================================
// Router & strict loopback-only middleware
// ============================================================================

async fn enforce_loopback_peer(req: Request, next: Next) -> Response {
    let peer = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0);
    match peer {
        Some(addr) if addr.ip().is_loopback() => next.run(req).await,
        Some(addr) => (
            StatusCode::FORBIDDEN,
            Json(json!({
                "code": "loopback_only",
                "error": format!("oflo-verifyd rejects non-loopback peer {}", addr.ip()),
                "peer": addr.to_string(),
            })),
        )
            .into_response(),
        None => (
            StatusCode::FORBIDDEN,
            Json(json!({
                "code": "loopback_only",
                "error": "oflo-verifyd requires verified loopback ConnectInfo peer identity",
            })),
        )
            .into_response(),
    }
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/capabilities", get(handle_capabilities))
        .route("/v1/tokenize", post(handle_tokenize))
        .route("/detokenize", post(handle_detokenize))
        .route("/v1/detokenize", post(handle_detokenize))
        .route("/v1/format-chat", post(handle_format_chat))
        .route("/v1/prefill", post(handle_prefill))
        .route("/v1/spec-verify", post(handle_spec_verify))
        .route("/v1/kv-rollback", post(handle_kv_rollback))
        .layer(middleware::from_fn(enforce_loopback_peer))
        .with_state(state)
}

pub async fn serve_loopback(
    host: IpAddr,
    port: u16,
    state: Arc<ServerState>,
) -> Result<(), String> {
    use axum::serve::ListenerExt;
    validate_loopback_bind(host)?;
    let addr = SocketAddr::new(host, port);
    let socket = match addr {
        SocketAddr::V4(_) => tokio::net::TcpSocket::new_v4(),
        SocketAddr::V6(_) => tokio::net::TcpSocket::new_v6(),
    }
    .map_err(|e| format!("failed to create socket for {addr}: {e}"))?;
    let _ = socket.set_nodelay(true);
    #[cfg(not(windows))]
    {
        let _ = socket.set_recv_buffer_size(256 * 1024);
        let _ = socket.set_send_buffer_size(256 * 1024);
    }
    socket
        .bind(addr)
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let listener = socket
        .listen(256)
        .map_err(|e| format!("failed to listen on {addr}: {e}"))?;
    let tuned = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    let router = build_router(state);
    axum::serve(
        tuned,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
    .map_err(|e| format!("axum server error: {e}"))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

// ============================================================================
// HTTP Handlers
// ============================================================================

fn unavailable_response(info: &UnavailableInfo) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({
            "code": info.code,
            "available": false,
            "error": info.reason,
            "unavailable": info,
        })),
    )
        .into_response()
}

fn error_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "code": code,
            "error": message.into(),
        })),
    )
        .into_response()
}

fn ffi_err_response(err: FfiError) -> Response {
    match &err {
        FfiError::Unavailable(info) => unavailable_response(info),
        FfiError::InvalidArgument(msg) => error_response(StatusCode::BAD_REQUEST, "invalid_argument", msg),
        _ => error_response(StatusCode::INTERNAL_SERVER_ERROR, "llama_runtime_error", err.to_string()),
    }
}

async fn handle_health(State(state): State<Arc<ServerState>>) -> Response {
    let available = state.available.load(Ordering::Acquire);
    let decode_calls = state.decode_calls.load(Ordering::Relaxed);
    let rollbacks_executed = state.rollbacks_executed.load(Ordering::Relaxed);
    if available {
        (
            StatusCode::OK,
            Json(HealthResponse {
                status: "ok".to_string(),
                available: true,
                backend: state.backend_name.to_string(),
                loopback_only: true,
                decode_calls,
                rollbacks_executed,
                unavailable: None,
            }),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "unavailable".to_string(),
                available: false,
                backend: state.backend_name.to_string(),
                loopback_only: true,
                decode_calls: 0,
                rollbacks_executed: 0,
                unavailable: state.unavailable.clone(),
            }),
        )
            .into_response()
    }
}

async fn handle_capabilities(State(state): State<Arc<ServerState>>) -> Json<CapabilitiesResponse> {
    Json(state.capabilities.clone())
}

async fn handle_tokenize(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let guard = state.backend.lock().await;
    match &*guard {
        VerifyBackend::OfloNative(session) => {
            let tokens = session.tokenize(&req.text, req.add_special);
            (
                StatusCode::OK,
                Json(TokenizeResponse {
                    count: tokens.len(),
                    tokens,
                    tokenizer_sha256: session.tokenizer_sha256().to_string(),
                }),
            )
                .into_response()
        }
        VerifyBackend::Llama(session) => {
            match session.tokenize(&req.text, req.add_special, req.parse_special) {
                Ok(tokens) => (
                    StatusCode::OK,
                    Json(TokenizeResponse {
                        count: tokens.len(),
                        tokens,
                        tokenizer_sha256: session.tokenizer_sha256().to_string(),
                    }),
                )
                    .into_response(),
                Err(err) => ffi_err_response(err),
            }
        }
        VerifyBackend::Sim(sim) => {
            let tokens = sim.tokenize(&req.text, req.add_special);
            (
                StatusCode::OK,
                Json(TokenizeResponse {
                    count: tokens.len(),
                    tokens,
                    tokenizer_sha256: sim.tokenizer_sha256().to_string(),
                }),
            )
                .into_response()
        }
        VerifyBackend::Unavailable(info) => unavailable_response(info),
    }
}

async fn handle_prefill(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<PrefillRequest>,
) -> Response {
    if req.tokens.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "empty_prompt",
            "prefill requires at least one prompt token",
        );
    }
    if !state.available.load(Ordering::Acquire) {
        if let Some(ref info) = state.unavailable {
            return unavailable_response(info);
        }
    }

    let mut guard = state.backend.clone().lock_owned().await;
    let state_bg = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || {
        let mut scratch = state_bg
            .sampler_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let resp = match &mut *guard {
            VerifyBackend::OfloNative(session) => {
                if req.reset_slot {
                    if let Err(msg) = session.clear_slot(req.slot_id) {
                        return error_response(StatusCode::INTERNAL_SERVER_ERROR, "prefill_reset_failed", msg);
                    }
                }
                let start_pos = session.kv_len(req.slot_id);
                let logits_vec =
                    match session.decode_batch_logits(req.slot_id, start_pos, &req.tokens, false) {
                        Ok(v) => v,
                        Err(msg) => {
                            return error_response(StatusCode::BAD_REQUEST, "prefill_failed", msg)
                        }
                    };
                let mut history = if req.reset_slot {
                    req.tokens.clone()
                } else {
                    let mut h = session.slot_history(req.slot_id);
                    h.extend_from_slice(&req.tokens);
                    h
                };
                let sampler_state =
                    ActiveSamplerState::new(req.sampler_cfg.repeat_last_n, &history);
                let anchor_token = sample_single_token_with_scratch(
                    &logits_vec[0],
                    &sampler_state,
                    &req.sampler_cfg,
                    req.seed,
                    &mut scratch,
                );
                history.push(anchor_token);
                session.set_slot_history(req.slot_id, history);
                let (eog_hit, stop_reason) = check_single_stop(
                    anchor_token,
                    &req.sampler_cfg,
                    session.is_eog(anchor_token),
                    session.token_to_piece(anchor_token),
                );
                (
                    StatusCode::OK,
                    Json(PrefillResponse {
                        slot_id: req.slot_id,
                        kv_len: session.kv_len(req.slot_id),
                        anchor_token,
                        eog_hit,
                        stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Llama(session) => {
                if req.reset_slot {
                    if let Err(err) = session.clear_slot(req.slot_id) {
                        return ffi_err_response(err);
                    }
                }
                let start_pos = session.kv_len(req.slot_id);
                let mut history = if req.reset_slot {
                    req.tokens.clone()
                } else {
                    let mut h = session.slot_history(req.slot_id);
                    h.extend_from_slice(&req.tokens);
                    h
                };
                let sampler_state =
                    ActiveSamplerState::new(req.sampler_cfg.repeat_last_n, &history);
                let sample_res = session.decode_batch_with_logits(
                    req.slot_id,
                    start_pos,
                    &req.tokens,
                    false,
                    |session_ref, slices| {
                        let anchor_token = sample_single_token_with_scratch(
                            slices[0],
                            &sampler_state,
                            &req.sampler_cfg,
                            req.seed,
                            &mut scratch,
                        );
                        let (eog_hit, stop_reason) = check_single_stop(
                            anchor_token,
                            &req.sampler_cfg,
                            session_ref.is_eog(anchor_token),
                            session_ref.token_to_piece(anchor_token),
                        );
                        (anchor_token, eog_hit, stop_reason)
                    },
                );
                let (anchor_token, eog_hit, stop_reason) = match sample_res {
                    Ok(v) => v,
                    Err(err) => return ffi_err_response(err),
                };
                history.push(anchor_token);
                session.set_slot_history(req.slot_id, history);

                (
                    StatusCode::OK,
                    Json(PrefillResponse {
                        slot_id: req.slot_id,
                        kv_len: session.kv_len(req.slot_id),
                        anchor_token,
                        eog_hit,
                        stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Sim(sim) => {
                if req.reset_slot {
                    sim.clear_slot(req.slot_id);
                }
                let start_pos = sim.kv_len(req.slot_id);
                let logits_vec =
                    match sim.decode_batch_logits(req.slot_id, start_pos, &req.tokens, false) {
                        Ok(v) => v,
                        Err(msg) => {
                            return error_response(StatusCode::BAD_REQUEST, "prefill_failed", msg)
                        }
                    };
                let mut history = if req.reset_slot {
                    req.tokens.clone()
                } else {
                    let mut h = sim.slot_history(req.slot_id);
                    h.extend_from_slice(&req.tokens);
                    h
                };
                let sampler_state =
                    ActiveSamplerState::new(req.sampler_cfg.repeat_last_n, &history);
                let anchor_token = sample_single_token_with_scratch(
                    &logits_vec[0],
                    &sampler_state,
                    &req.sampler_cfg,
                    req.seed,
                    &mut scratch,
                );
                history.push(anchor_token);
                sim.set_slot_history(req.slot_id, history);

                let (eog_hit, stop_reason) = check_single_stop(
                    anchor_token,
                    &req.sampler_cfg,
                    sim.is_eog(anchor_token),
                    sim.token_to_piece(anchor_token),
                );
                (
                    StatusCode::OK,
                    Json(PrefillResponse {
                        slot_id: req.slot_id,
                        kv_len: sim.kv_len(req.slot_id),
                        anchor_token,
                        eog_hit,
                        stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Unavailable(info) => unavailable_response(info),
        };
        state_bg.sync_counters(&guard);
        resp
    })
    .await
    {
        Ok(resp) => resp,
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "prefill_task_failed",
            format!("blocking prefill task failed: {err}"),
        ),
    }
}

fn check_single_stop(
    token: i32,
    cfg: &SamplerConfig,
    is_eog: bool,
    piece: Option<String>,
) -> (bool, Option<String>) {
    if is_eog {
        return (true, Some("eog".to_string()));
    }
    if cfg.stop_tokens.contains(&token) {
        return (true, Some(format!("stop_token:{token}")));
    }
    if let Some(text) = piece {
        if let Some(s) = cfg
            .stop_strings
            .iter()
            .find(|s| !s.is_empty() && text.contains(s.as_str()))
        {
            return (true, Some(format!("stop_string:{s}")));
        }
    }
    (false, None)
}

async fn handle_spec_verify(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<SpecVerifyRequest>,
) -> Response {
    if !state.available.load(Ordering::Acquire) {
        if let Some(ref info) = state.unavailable {
            return unavailable_response(info);
        }
    }

    let mut batch_tokens = Vec::with_capacity(1 + req.draft_tokens.len());
    batch_tokens.push(req.anchor_token);
    batch_tokens.extend_from_slice(&req.draft_tokens);

    let mut guard = state.backend.clone().lock_owned().await;
    let state_bg = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || {
        let prior_tail = req.prior_text_tail.as_deref().unwrap_or("");
        let mut scratch = state_bg
            .sampler_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let resp = match &mut *guard {
            VerifyBackend::OfloNative(session) => {
                let current_kv = session.kv_len(req.slot_id);
                if current_kv != req.kv_pos {
                    return (
                        StatusCode::CONFLICT,
                        Json(json!({
                            "code": "kv_cursor_mismatch",
                            "error": format!("slot {} KV cursor is {}, request sent kvPos={}", req.slot_id, current_kv, req.kv_pos),
                            "expectedKvPos": current_kv,
                            "receivedKvPos": req.kv_pos,
                        })),
                    )
                        .into_response();
                }

                let history = req
                    .history_tokens
                    .clone()
                    .unwrap_or_else(|| session.slot_history(req.slot_id));
                let _ckpt = session.checkpoint_slot(req.slot_id);

                let batch_logits = match session.decode_batch_logits(
                    req.slot_id,
                    req.kv_pos,
                    &batch_tokens,
                    true,
                ) {
                    Ok(v) => v,
                    Err(msg) => {
                        state_bg.sync_counters(&guard);
                        return error_response(StatusCode::BAD_REQUEST, "decode_failed", msg);
                    }
                };

                let outcome = match verify_speculative_batch_with_scratch(
                    req.kv_pos,
                    batch_logits.as_slice(),
                    &req.draft_tokens,
                    &req.draft_probs,
                    &history,
                    &req.sampler_cfg,
                    req.seed,
                    prior_tail,
                    |tok| session.is_eog(tok),
                    |tok| session.token_to_piece(tok),
                    &mut scratch,
                ) {
                    Ok(o) => o,
                    Err(msg) => {
                        let _ = session.kv_rollback(req.slot_id, req.kv_pos);
                        state_bg.sync_counters(&guard);
                        return error_response(StatusCode::BAD_REQUEST, "invalid_spec_verify", msg);
                    }
                };

                if outcome.rolled_back > 0 {
                    if let Err(msg) = session.kv_rollback(req.slot_id, outcome.new_kv_len) {
                        state_bg.sync_counters(&guard);
                        return error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "kv_rollback_failed",
                            msg,
                        );
                    }
                }

                if let Some(mut custom_hist) = req.history_tokens {
                    custom_hist.extend_from_slice(&outcome.emitted_tokens);
                    session.set_slot_history(req.slot_id, custom_hist);
                } else {
                    session.append_slot_history(req.slot_id, &outcome.emitted_tokens);
                }

                (
                    StatusCode::OK,
                    Json(SpecVerifyResponse {
                        slot_id: req.slot_id,
                        accepted_len: outcome.accepted_len,
                        bonus_token: outcome.bonus_token,
                        emitted_tokens: outcome.emitted_tokens,
                        new_kv_len: outcome.new_kv_len,
                        rolled_back: outcome.rolled_back,
                        eog_hit: outcome.eog_hit,
                        stop_reason: outcome.stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Llama(session) => {
                let current_kv = session.kv_len(req.slot_id);
                if current_kv != req.kv_pos {
                    return (
                        StatusCode::CONFLICT,
                        Json(json!({
                            "code": "kv_cursor_mismatch",
                            "error": format!("slot {} KV cursor is {}, request sent kvPos={}", req.slot_id, current_kv, req.kv_pos),
                            "expectedKvPos": current_kv,
                            "receivedKvPos": req.kv_pos,
                        })),
                    )
                        .into_response();
                }

                let history = req
                    .history_tokens
                    .clone()
                    .unwrap_or_else(|| session.slot_history(req.slot_id));

                // Snapshot KV + recurrent SSM state into GPU shadow slot before batched decode
                // so hybrid DeltaNet/Mamba models roll back losslessly on any rejected draft token.
                let has_shadow = session.snapshot_slot_to_shadow(req.slot_id);

                // 1-pass batched llama_decode over [anchor_token, d_1..d_k] with borrowed logits
                // slices (zero multi-MB `slice.to_vec()` copies) and reusable `SamplerScratch`.
                let verify_res = session.decode_batch_with_logits(
                    req.slot_id,
                    req.kv_pos,
                    &batch_tokens,
                    true,
                    |session_ref, batch_slices| {
                        verify_speculative_batch_with_scratch(
                            req.kv_pos,
                            batch_slices,
                            &req.draft_tokens,
                            &req.draft_probs,
                            &history,
                            &req.sampler_cfg,
                            req.seed,
                            prior_tail,
                            |tok| session_ref.is_eog(tok),
                            |tok| session_ref.token_to_piece(tok),
                            &mut scratch,
                        )
                    },
                );

                let outcome = match verify_res {
                    Ok(Ok(o)) => o,
                    Ok(Err(msg)) => {
                        // Roll back the speculative batch cleanly before reporting client error.
                        let _ = session.rollback_speculative_batch(
                            req.slot_id,
                            req.kv_pos,
                            req.kv_pos,
                            &[],
                            has_shadow,
                        );
                        state_bg.sync_counters(&guard);
                        return error_response(StatusCode::BAD_REQUEST, "invalid_spec_verify", msg);
                    }
                    Err(err) => {
                        if has_shadow {
                            session.clear_shadow_slot(req.slot_id);
                        }
                        state_bg.sync_counters(&guard);
                        return ffi_err_response(err);
                    }
                };

                // O(1) KV rollback on pure Transformers OR GPU shadow restore + accepted replay on hybrid SSM.
                if outcome.rolled_back > 0 {
                    let accepted_prefix = &batch_tokens[..=outcome.accepted_len];
                    if let Err(err) = session.rollback_speculative_batch(
                        req.slot_id,
                        req.kv_pos,
                        outcome.new_kv_len,
                        accepted_prefix,
                        has_shadow,
                    ) {
                        state_bg.sync_counters(&guard);
                        return ffi_err_response(err);
                    }
                } else if has_shadow {
                    session.clear_shadow_slot(req.slot_id);
                }

                if let Some(mut custom_hist) = req.history_tokens {
                    custom_hist.extend_from_slice(&outcome.emitted_tokens);
                    session.set_slot_history(req.slot_id, custom_hist);
                } else {
                    session.append_slot_history(req.slot_id, &outcome.emitted_tokens);
                }

                (
                    StatusCode::OK,
                    Json(SpecVerifyResponse {
                        slot_id: req.slot_id,
                        accepted_len: outcome.accepted_len,
                        bonus_token: outcome.bonus_token,
                        emitted_tokens: outcome.emitted_tokens,
                        new_kv_len: outcome.new_kv_len,
                        rolled_back: outcome.rolled_back,
                        eog_hit: outcome.eog_hit,
                        stop_reason: outcome.stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Sim(sim) => {
                let current_kv = sim.kv_len(req.slot_id);
                if current_kv != req.kv_pos {
                    return (
                        StatusCode::CONFLICT,
                        Json(json!({
                            "code": "kv_cursor_mismatch",
                            "error": format!("slot {} KV cursor is {}, request sent kvPos={}", req.slot_id, current_kv, req.kv_pos),
                            "expectedKvPos": current_kv,
                            "receivedKvPos": req.kv_pos,
                        })),
                    )
                        .into_response();
                }

                let history = req
                    .history_tokens
                    .clone()
                    .unwrap_or_else(|| sim.slot_history(req.slot_id));

                // 1-pass batched simulated decode over [anchor_token, d_1..d_k].
                let batch_logits =
                    match sim.decode_batch_logits(req.slot_id, req.kv_pos, &batch_tokens, true) {
                        Ok(v) => v,
                        Err(msg) => {
                            state_bg.sync_counters(&guard);
                            return error_response(StatusCode::BAD_REQUEST, "decode_failed", msg);
                        }
                    };

                let outcome = match verify_speculative_batch_with_scratch(
                    req.kv_pos,
                    batch_logits.as_slice(),
                    &req.draft_tokens,
                    &req.draft_probs,
                    &history,
                    &req.sampler_cfg,
                    req.seed,
                    prior_tail,
                    |tok| sim.is_eog(tok),
                    |tok| sim.token_to_piece(tok),
                    &mut scratch,
                ) {
                    Ok(o) => o,
                    Err(msg) => {
                        let _ = sim.kv_rollback(req.slot_id, req.kv_pos);
                        state_bg.sync_counters(&guard);
                        return error_response(StatusCode::BAD_REQUEST, "invalid_spec_verify", msg);
                    }
                };

                if outcome.rolled_back > 0 {
                    if let Err(msg) = sim.kv_rollback(req.slot_id, outcome.new_kv_len) {
                        state_bg.sync_counters(&guard);
                        return error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "kv_rollback_failed",
                            msg,
                        );
                    }
                }

                if let Some(mut custom_hist) = req.history_tokens {
                    custom_hist.extend_from_slice(&outcome.emitted_tokens);
                    sim.set_slot_history(req.slot_id, custom_hist);
                } else {
                    sim.append_slot_history(req.slot_id, &outcome.emitted_tokens);
                }

                (
                    StatusCode::OK,
                    Json(SpecVerifyResponse {
                        slot_id: req.slot_id,
                        accepted_len: outcome.accepted_len,
                        bonus_token: outcome.bonus_token,
                        emitted_tokens: outcome.emitted_tokens,
                        new_kv_len: outcome.new_kv_len,
                        rolled_back: outcome.rolled_back,
                        eog_hit: outcome.eog_hit,
                        stop_reason: outcome.stop_reason,
                    }),
                )
                    .into_response()
            }
            VerifyBackend::Unavailable(info) => unavailable_response(info),
        };
        state_bg.sync_counters(&guard);
        resp
    })
    .await
    {
        Ok(resp) => resp,
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "spec_verify_task_failed",
            format!("blocking spec-verify task failed: {err}"),
        ),
    }
}

async fn handle_detokenize(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    let guard = state.backend.lock().await;
    match &*guard {
        VerifyBackend::OfloNative(session) => {
            let content = session.detokenize_tokens(&req.tokens);
            (StatusCode::OK, Json(DetokenizeResponse { content })).into_response()
        }
        VerifyBackend::Llama(session) => {
            let content = session.detokenize_tokens(&req.tokens);
            (StatusCode::OK, Json(DetokenizeResponse { content })).into_response()
        }
        VerifyBackend::Sim(sim) => {
            let mut content = String::new();
            for &tok in &req.tokens {
                if let Some(p) = sim.token_to_piece(tok) {
                    content.push_str(&p);
                }
            }
            (StatusCode::OK, Json(DetokenizeResponse { content })).into_response()
        }
        VerifyBackend::Unavailable(info) => unavailable_response(info),
    }
}

async fn handle_format_chat(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<FormatChatRequest>,
) -> Response {
    let pairs: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content))
        .collect();
    let guard = state.backend.lock().await;
    match &*guard {
        VerifyBackend::OfloNative(session) => {
            let prompt = session.format_chat(&pairs, req.add_generation_prompt);
            (StatusCode::OK, Json(FormatChatResponse { prompt })).into_response()
        }
        VerifyBackend::Llama(session) => {
            let prompt = session.format_chat(&pairs, req.add_generation_prompt);
            (StatusCode::OK, Json(FormatChatResponse { prompt })).into_response()
        }
        VerifyBackend::Sim(_) => {
            let prompt = crate::ffi::format_chatml_fallback(&pairs, req.add_generation_prompt);
            (StatusCode::OK, Json(FormatChatResponse { prompt })).into_response()
        }
        VerifyBackend::Unavailable(info) => unavailable_response(info),
    }
}

async fn handle_kv_rollback(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<KvRollbackRequest>,
) -> Response {
    let mut guard = state.backend.lock().await;
    let resp = match &mut *guard {
        VerifyBackend::OfloNative(session) => match session.kv_rollback(req.slot_id, req.keep_len) {
            Ok(prev) => (
                StatusCode::OK,
                Json(KvRollbackResponse {
                    slot_id: req.slot_id,
                    previous_kv_len: prev,
                    new_kv_len: req.keep_len,
                    removed_tokens: prev - req.keep_len,
                }),
            )
                .into_response(),
            Err(msg) => error_response(StatusCode::BAD_REQUEST, "invalid_rollback_target", msg),
        },
        VerifyBackend::Llama(session) => match session.kv_rollback(req.slot_id, req.keep_len) {
            Ok(prev) => (
                StatusCode::OK,
                Json(KvRollbackResponse {
                    slot_id: req.slot_id,
                    previous_kv_len: prev,
                    new_kv_len: req.keep_len,
                    removed_tokens: prev - req.keep_len,
                }),
            )
                .into_response(),
            Err(err) => ffi_err_response(err),
        },
        VerifyBackend::Sim(sim) => match sim.kv_rollback(req.slot_id, req.keep_len) {
            Ok(prev) => (
                StatusCode::OK,
                Json(KvRollbackResponse {
                    slot_id: req.slot_id,
                    previous_kv_len: prev,
                    new_kv_len: req.keep_len,
                    removed_tokens: prev - req.keep_len,
                }),
            )
                .into_response(),
            Err(msg) => error_response(StatusCode::BAD_REQUEST, "invalid_rollback_target", msg),
        },
        VerifyBackend::Unavailable(info) => unavailable_response(info),
    };
    state.sync_counters(&guard);
    resp
}

/// Formats capabilities / unavailable probe output as pretty JSON for `--check`.
pub fn format_capabilities_json(state: &VerifyBackend) -> Value {
    match state {
        VerifyBackend::OfloNative(session) => json!({
            "service": "oflo-verifyd",
            "available": true,
            "backend": "oflo-native-v8",
            "kvRollbackApi": "oflo_kv_cow_ssm_rollback",
            "rpcPluginLoaded": !session.rpc_endpoints_registered().is_empty(),
            "rpcEndpointsRegistered": session.rpc_endpoints_registered(),
            "vocabSize": session.vocab_size(),
            "eosToken": session.eos_token(),
            "tokenizerSha256": session.tokenizer_sha256(),
        }),
        VerifyBackend::Llama(session) => {
            let meta = session.metadata();
            json!({
                "service": "oflo-verifyd",
                "available": true,
                "backend": "llama-ffi",
                "kvRollbackApi": meta.kv_rollback_api,
                "vocabApi": meta.vocab_api,
                "llamaBuildRev": meta.llama_build_rev,
                "librarySha256": meta.library_sha256,
                "rpcPluginLoaded": meta.rpc_plugin_loaded,
                "rpcEndpointsRegistered": meta.rpc_endpoints_registered,
                "vocabSize": session.vocab_size(),
                "eosToken": session.eos_token(),
                "tokenizerSha256": session.tokenizer_sha256(),
            })
        }
        VerifyBackend::Sim(sim) => json!({
            "service": "oflo-verifyd",
            "available": true,
            "backend": "sim",
            "kvRollbackApi": "sim_kv_seq_rm",
            "vocabSize": sim.vocab_size(),
            "eosToken": sim.eos_token(),
            "tokenizerSha256": sim.tokenizer_sha256(),
        }),
        VerifyBackend::Unavailable(info) => json!({
            "service": "oflo-verifyd",
            "available": false,
            "backend": "unavailable",
            "unavailable": info,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{expected_llama_library_name, LlamaLibrary, LlamaLoadConfig};
    use crate::sampler::greedy_argmax;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::net::{Ipv4Addr, Ipv6Addr};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tower::ServiceExt;

    async fn spawn_live_server(state: Arc<ServerState>) -> SocketAddr {
        let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .await
            .expect("bind ephemeral loopback");
        let addr = listener.local_addr().expect("local addr");
        let router = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });
        addr
    }

    async fn live_http_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> (u16, Value) {
        let mut stream = TcpStream::connect(addr).await.expect("connect loopback");
        let body_bytes = body
            .map(|v| serde_json::to_vec(v).expect("serialize body"))
            .unwrap_or_default();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        stream.write_all(req.as_bytes()).await.expect("write headers");
        if !body_bytes.is_empty() {
            stream.write_all(&body_bytes).await.expect("write body");
        }
        stream.flush().await.expect("flush");

        let mut resp_bytes = Vec::new();
        stream.read_to_end(&mut resp_bytes).await.expect("read resp");
        let resp_str = String::from_utf8_lossy(&resp_bytes);
        let (head, body_part) = resp_str.split_once("\r\n\r\n").expect("valid HTTP response");
        let status_line = head.lines().next().expect("status line");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("parse status");
        let json_val: Value = serde_json::from_str(body_part).unwrap_or_else(|e| {
            panic!("invalid JSON body ({e}): {body_part}");
        });
        (status, json_val)
    }

    #[tokio::test]
    async fn loopback_only_enforcement_rejects_non_loopback_bind_and_peers() {
        // 1. Bind validation rejects 0.0.0.0, RFC1918, Tailscale CGNAT, and public IPs.
        assert!(validate_loopback_bind(IpAddr::V4(Ipv4Addr::LOCALHOST)).is_ok());
        assert!(validate_loopback_bind(IpAddr::V6(Ipv6Addr::LOCALHOST)).is_ok());
        assert!(validate_loopback_bind(IpAddr::V4(Ipv4Addr::UNSPECIFIED)).is_err());
        assert!(validate_loopback_bind(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50))).is_err());
        assert!(validate_loopback_bind(IpAddr::V4(Ipv4Addr::new(100, 64, 0, 10))).is_err());
        assert!(validate_loopback_bind(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))).is_err());

        // 2. HTTP middleware rejects non-loopback peers (RFC1918, CGNAT, public, missing ConnectInfo) with 403.
        let state = ServerState::new_sim(SimConfig::default());
        let router = build_router(state.clone());

        for bad_ip in [
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)),
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5)),
            IpAddr::V4(Ipv4Addr::new(100, 64, 1, 9)),
            IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)),
        ] {
            let mut req = HttpRequest::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut()
                .insert(ConnectInfo(SocketAddr::new(bad_ip, 51234)));
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "non-loopback peer {bad_ip} MUST be rejected with 403"
            );
        }

        // Missing ConnectInfo fails closed with 403.
        let bare_req = HttpRequest::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let bare_resp = router.oneshot(bare_req).await.unwrap();
        assert_eq!(bare_resp.status(), StatusCode::FORBIDDEN);

        // 3. Live TCP loopback (127.0.0.1) succeeds with 200 OK.
        let addr = spawn_live_server(state).await;
        let (status, body) = live_http_json(addr, "GET", "/health", None).await;
        assert_eq!(status, 200);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["loopbackOnly"], true);
    }

    #[tokio::test]
    async fn live_http_one_pass_greedy_bit_identity_and_repeat_penalty_alignment() {
        let state = ServerState::new_sim(SimConfig::default());
        let addr = spawn_live_server(state.clone()).await;

        let (tok_status, tok_resp) = live_http_json(
            addr,
            "POST",
            "/v1/tokenize",
            Some(&json!({"text": "the quick brown fox", "addSpecial": true})),
        )
        .await;
        assert_eq!(tok_status, 200);
        let prompt_tokens: Vec<i32> = tok_resp["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert!(prompt_tokens.len() >= 5);

        // Test BOTH pure greedy (repeat_penalty = 1.0) AND penalized greedy (repeat_penalty = 1.25,
        // frequency_penalty = 0.2, presence_penalty = 0.15) across 128 generated tokens!
        for (slot_base, sampler_cfg) in [
            (0u32, json!({"temperature": 0.0, "repeatPenalty": 1.0, "repeatLastN": 0})),
            (
                10u32,
                json!({
                    "temperature": 0.0,
                    "repeatPenalty": 1.25,
                    "repeatLastN": 16,
                    "frequencyPenalty": 0.2,
                    "presencePenalty": 0.15
                }),
            ),
        ] {
            let ref_slot = slot_base;
            let spec_slot = slot_base + 1;

            // Reference: pure target-only 1-token-at-a-time decode (draftTokens = []).
            let (st_ref, pre_ref) = live_http_json(
                addr,
                "POST",
                "/v1/prefill",
                Some(&json!({
                    "slotId": ref_slot,
                    "tokens": prompt_tokens,
                    "samplerCfg": sampler_cfg,
                    "seed": 77
                })),
            )
            .await;
            assert_eq!(st_ref, 200);
            let mut ref_kv_len = pre_ref["kvLen"].as_u64().unwrap() as usize;
            let mut ref_anchor = pre_ref["anchorToken"].as_i64().unwrap() as i32;
            let mut ref_generated = vec![ref_anchor];

            while ref_generated.len() < 128 {
                let (st, v) = live_http_json(
                    addr,
                    "POST",
                    "/v1/spec-verify",
                    Some(&json!({
                        "slotId": ref_slot,
                        "kvPos": ref_kv_len,
                        "anchorToken": ref_anchor,
                        "draftTokens": [],
                        "draftProbs": [],
                        "samplerCfg": sampler_cfg,
                        "seed": 77
                    })),
                )
                .await;
                assert_eq!(st, 200);
                ref_kv_len = v["newKvLen"].as_u64().unwrap() as usize;
                ref_anchor = v["bonusToken"].as_i64().unwrap() as i32;
                ref_generated.push(ref_anchor);
            }

            // Speculative: 1-pass batched verify with mixed exact & mismatched draft chains (k=5).
            let (st_spec, pre_spec) = live_http_json(
                addr,
                "POST",
                "/v1/prefill",
                Some(&json!({
                    "slotId": spec_slot,
                    "tokens": prompt_tokens,
                    "samplerCfg": sampler_cfg,
                    "seed": 77
                })),
            )
            .await;
            assert_eq!(st_spec, 200);
            let mut spec_kv_len = pre_spec["kvLen"].as_u64().unwrap() as usize;
            let mut spec_anchor = pre_spec["anchorToken"].as_i64().unwrap() as i32;
            let mut spec_generated = vec![spec_anchor];
            let mut round = 0usize;
            let mut saw_partial_rollback = false;
            let mut saw_full_accept = false;

            while spec_generated.len() < 128 {
                let remaining = 128 - spec_generated.len();
                let k = remaining.min(5);
                let pos_in_ref = spec_generated.len();
                // Craft deterministic draft chains exercising full accept, mid-chain reject, and 0-accept!
                let mut draft = Vec::with_capacity(k);
                for j in 0..k {
                    let exact_tok = ref_generated[pos_in_ref + j];
                    let mismatch = match round % 4 {
                        0 => false,           // full accept (a = k)
                        1 => j >= 2,          // partial accept (a = 2, rollback k - 2)
                        2 => j == 0,          // immediate reject (a = 0, rollback k)
                        _ => j >= (k / 2),    // mid-chain reject
                    };
                    if mismatch {
                        draft.push(if exact_tok == 4 { 5 } else { 4 });
                    } else {
                        draft.push(exact_tok);
                    }
                }

                let decode_before = {
                    let g = state.backend.lock().await;
                    match &*g {
                        VerifyBackend::Sim(sim) => sim.decode_calls(),
                        _ => unreachable!(),
                    }
                };

                let (st, v) = live_http_json(
                    addr,
                    "POST",
                    "/v1/spec-verify",
                    Some(&json!({
                        "slotId": spec_slot,
                        "kvPos": spec_kv_len,
                        "anchorToken": spec_anchor,
                        "draftTokens": draft,
                        "draftProbs": [],
                        "samplerCfg": sampler_cfg,
                        "seed": 77
                    })),
                )
                .await;
                assert_eq!(st, 200);

                // Strictly 1 decode call per batched spec-verify!
                let decode_after = {
                    let g = state.backend.lock().await;
                    match &*g {
                        VerifyBackend::Sim(sim) => sim.decode_calls(),
                        _ => unreachable!(),
                    }
                };
                assert_eq!(decode_after, decode_before + 1, "spec-verify MUST execute in 1 pass");

                let accepted = v["acceptedLen"].as_u64().unwrap() as usize;
                let rolled_back = v["rolledBack"].as_u64().unwrap() as usize;
                let new_kv = v["newKvLen"].as_u64().unwrap() as usize;
                assert_eq!(new_kv, spec_kv_len + accepted + 1);
                assert_eq!(rolled_back, k - accepted);
                if rolled_back > 0 && accepted > 0 {
                    saw_partial_rollback = true;
                }
                if accepted == k {
                    saw_full_accept = true;
                }

                let emitted: Vec<i32> = v["emittedTokens"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap() as i32)
                    .collect();
                assert_eq!(emitted.len(), accepted + 1);
                spec_generated.extend(emitted);
                spec_kv_len = new_kv;
                spec_anchor = v["bonusToken"].as_i64().unwrap() as i32;
                round += 1;
            }

            assert!(saw_partial_rollback, "must exercise partial KV rollback");
            assert!(saw_full_accept, "must exercise full acceptance");

            // Bit-identical 128-token output!
            spec_generated.truncate(128);
            assert_eq!(
                spec_generated, ref_generated,
                "1-pass speculative greedy MUST be bit-identical to target-only decode (slot_base={slot_base})"
            );

            // Exact KV cache prefix equality!
            let (ref_kv, spec_kv) = {
                let g = state.backend.lock().await;
                match &*g {
                    VerifyBackend::Sim(sim) => (sim.kv_tokens(ref_slot), sim.kv_tokens(spec_slot)),
                    _ => unreachable!(),
                }
            };
            let min_len = ref_kv.len().min(spec_kv.len());
            assert_eq!(&ref_kv[..min_len], &spec_kv[..min_len], "KV caches must match exactly");
        }
    }

    #[tokio::test]
    async fn live_http_ordered_eog_and_stop_string_truncation_and_kv_rollback() {
        // Construct a sim engine whose fixed logits point to token 2 (EOS) so we can also test
        // EOG and stop-string truncation cleanly over live loopback HTTP!
        let mut eos_logits = vec![-5.0_f32; 64];
        eos_logits[2] = 10.0; // EOS token
        let state_eog = ServerState::new_sim(SimConfig {
            vocab_size: 64,
            eos_token: 2,
            secondary_eog_token: Some(3),
            fixed_logits_override: Some(eos_logits),
        });
        let addr_eog = spawn_live_server(state_eog.clone()).await;

        let (st, pre) = live_http_json(
            addr_eog,
            "POST",
            "/v1/prefill",
            Some(&json!({"slotId": 0, "tokens": [0, 4, 5, 6]})),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(pre["kvLen"], 4);
        assert_eq!(pre["anchorToken"], 2);
        assert_eq!(pre["eogHit"], true);

        // Now verify mid-chunk EOG truncation: draft = [2, 7, 8] -> MUST stop at index 0 (token 2)
        // and roll back all 3 draft positions from KV!
        let (st2, ver) = live_http_json(
            addr_eog,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 4,
                "anchorToken": 6,
                "draftTokens": [2, 7, 8],
                "draftProbs": [],
                "samplerCfg": {"temperature": 0.0},
                "seed": 1
            })),
        )
        .await;
        assert_eq!(st2, 200);
        assert_eq!(ver["eogHit"], true);
        assert_eq!(ver["stopReason"], "eog");
        assert_eq!(ver["acceptedLen"], 0);
        assert_eq!(ver["bonusToken"], 2);
        assert_eq!(ver["emittedTokens"], json!([2]));
        assert_eq!(ver["newKvLen"], 5);
        assert_eq!(ver["rolledBack"], 3);

        // Verify stale kvPos is rejected with 409 Conflict!
        let (st_conflict, err_conflict) = live_http_json(
            addr_eog,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 4, // stale! actual is 5
                "anchorToken": 2,
                "draftTokens": [7],
                "samplerCfg": {"temperature": 0.0},
                "seed": 1
            })),
        )
        .await;
        assert_eq!(st_conflict, 409);
        assert_eq!(err_conflict["code"], "kv_cursor_mismatch");
        assert_eq!(err_conflict["expectedKvPos"], 5);

        // Verify explicit POST /v1/kv-rollback restores KV cursor cleanly!
        let (st_rb, rb) = live_http_json(
            addr_eog,
            "POST",
            "/v1/kv-rollback",
            Some(&json!({"slotId": 0, "keepLen": 2})),
        )
        .await;
        assert_eq!(st_rb, 200);
        assert_eq!(rb["previousKvLen"], 5);
        assert_eq!(rb["newKvLen"], 2);
        assert_eq!(rb["removedTokens"], 3);

        // Verify stop-string truncation over live HTTP (" STOP" = token 8)!
        let mut stop_logits = vec![-5.0_f32; 64];
        stop_logits[8] = 10.0; // " STOP"
        let state_stop = ServerState::new_sim(SimConfig {
            vocab_size: 64,
            eos_token: 2,
            secondary_eog_token: Some(3),
            fixed_logits_override: Some(stop_logits),
        });
        let addr_stop = spawn_live_server(state_stop).await;
        let (st_p, _) = live_http_json(
            addr_stop,
            "POST",
            "/v1/prefill",
            Some(&json!({"slotId": 1, "tokens": [0, 4, 5]})),
        )
        .await;
        assert_eq!(st_p, 200);
        let (st_s, sv) = live_http_json(
            addr_stop,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 1,
                "kvPos": 3,
                "anchorToken": 5,
                "draftTokens": [8, 8, 8],
                "samplerCfg": {"temperature": 0.0, "stopStrings": ["STOP"]},
                "seed": 1
            })),
        )
        .await;
        assert_eq!(st_s, 200);
        assert_eq!(sv["eogHit"], true);
        assert_eq!(sv["stopReason"], "stop_string:STOP");
        assert_eq!(sv["acceptedLen"], 0);
        assert_eq!(sv["emittedTokens"], json!([8]));
        assert_eq!(sv["newKvLen"], 4);
        assert_eq!(sv["rolledBack"], 3);
    }

    #[tokio::test]
    async fn live_http_graceful_unavailable_reporting_when_llama_dll_absent() {
        let missing_dir = std::env::temp_dir().join(format!(
            "oflo-verifyd-http-missing-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&missing_dir);
        let err = LlamaLibrary::load(&LlamaLoadConfig {
            lib_dir: Some(missing_dir.clone()),
            expected_build_rev: Some("b5400".to_string()),
            ..Default::default()
        })
        .err()
        .expect("llama.dll absent");
        let _ = std::fs::remove_dir_all(&missing_dir);

        let state = ServerState::new_unavailable(err.to_unavailable_info());
        let addr = spawn_live_server(state).await;

        let (h_status, h_body) = live_http_json(addr, "GET", "/health", None).await;
        assert_eq!(h_status, 503);
        assert_eq!(h_body["status"], "unavailable");
        assert_eq!(h_body["available"], false);
        assert_eq!(
            h_body["unavailable"]["missingLibrary"],
            expected_llama_library_name()
        );

        let (c_status, c_body) = live_http_json(addr, "GET", "/v1/capabilities", None).await;
        assert_eq!(c_status, 200);
        assert_eq!(c_body["available"], false);
        assert_eq!(c_body["backend"], "unavailable");
        assert_eq!(c_body["loopbackOnly"], true);
        assert_eq!(c_body["unavailable"]["code"], "llama_library_not_staged");

        let (v_status, v_body) = live_http_json(
            addr,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 0,
                "anchorToken": 1,
                "draftTokens": [4],
                "samplerCfg": {"temperature": 0.0},
                "seed": 0
            })),
        )
        .await;
        assert_eq!(v_status, 503);
        assert_eq!(v_body["available"], false);
        assert_eq!(v_body["code"], "llama_library_not_staged");
    }

    #[tokio::test]
    async fn live_http_kv_rollback_restores_exact_continuation_equivalence() {
        let state = ServerState::new_sim(SimConfig::default());
        let addr = spawn_live_server(state.clone()).await;

        // Prefill prompt on slot 0.
        let (st, pre) = live_http_json(
            addr,
            "POST",
            "/v1/prefill",
            Some(&json!({"slotId": 0, "tokens": [0, 4, 5, 6, 7]})),
        )
        .await;
        assert_eq!(st, 200);
        let anchor0 = pre["anchorToken"].as_i64().unwrap() as i32;
        assert_eq!(pre["kvLen"], 5);

        // Advance 4 tokens with speculative verify.
        let (st1, v1) = live_http_json(
            addr,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 5,
                "anchorToken": anchor0,
                "draftTokens": [4, 5, 6],
                "samplerCfg": {"temperature": 0.0},
                "seed": 99
            })),
        )
        .await;
        assert_eq!(st1, 200);
        let first_bonus = v1["bonusToken"].as_i64().unwrap() as i32;

        // Roll back KV cleanly to keepLen = 5 and re-run identical verify -> MUST match bit-for-bit!
        let (st_rb, rb) = live_http_json(
            addr,
            "POST",
            "/v1/kv-rollback",
            Some(&json!({"slotId": 0, "keepLen": 5})),
        )
        .await;
        assert_eq!(st_rb, 200);
        assert_eq!(rb["newKvLen"], 5);

        let (st2, v2) = live_http_json(
            addr,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 5,
                "anchorToken": anchor0,
                "draftTokens": [4, 5, 6],
                "samplerCfg": {"temperature": 0.0},
                "seed": 99
            })),
        )
        .await;
        assert_eq!(st2, 200);
        assert_eq!(v2["bonusToken"].as_i64().unwrap() as i32, first_bonus);
        assert_eq!(v2["emittedTokens"], v1["emittedTokens"]);
        assert_eq!(v2["newKvLen"], v1["newKvLen"]);

        // Also confirm greedy_argmax matches compute_logits_for_prefix directly on rolled-back KV.
        let expected_next = {
            let g = state.backend.lock().await;
            match &*g {
                VerifyBackend::Sim(sim) => {
                    let kv = sim.kv_tokens(0);
                    greedy_argmax(&sim.compute_logits_for_prefix(&kv))
                }
                _ => unreachable!(),
            }
        };
        assert_eq!(expected_next, first_bonus);
    }

    #[tokio::test]
    async fn live_http_stochastic_unbounded_full_vocab_and_snake_case_wire_compat() {
        // Stationary uniform-ish logits across all 64 tokens including tail tokens 48..63.
        let mut logits = vec![0.0_f32; 64];
        for (i, slot) in logits.iter_mut().enumerate() {
            if i < 4 {
                *slot = f32::NEG_INFINITY; // suppress special/EOG tokens
            } else {
                *slot = if i >= 48 { 1.6 } else { 0.4 };
            }
        }
        let state = ServerState::new_sim(SimConfig {
            vocab_size: 64,
            eos_token: 2,
            secondary_eog_token: Some(3),
            fixed_logits_override: Some(logits),
        });
        let addr = spawn_live_server(state).await;

        let (st_cap, cap) = live_http_json(addr, "GET", "/v1/capabilities", None).await;
        assert_eq!(st_cap, 200);
        assert_eq!(cap["fullVocabInProcess"], true);
        assert_eq!(cap["zeroTopMTruncation"], true);
        assert_eq!(cap["promptLogprobs"], true);

        // Prefill with snake_case field aliases to verify wire interoperability.
        let (st_pre, pre) = live_http_json(
            addr,
            "POST",
            "/v1/prefill",
            Some(&json!({
                "slot_id": 7,
                "tokens": [0, 4, 5],
                "sampler_cfg": {"temperature": 1.0, "top_k": 0},
                "seed": 42
            })),
        )
        .await;
        assert_eq!(st_pre, 200);
        let anchor = pre["anchorToken"].as_i64().unwrap() as i32;
        assert_eq!(pre["kvLen"], 3);

        // Exercise Structured (SparseTokenDist), SparsePairs, Dense, and Scalar draft_probs over HTTP!
        let mut dense_q = vec![0.0_f32; 64];
        for slot in dense_q.iter_mut().take(64).skip(4) {
            *slot = 1.0 / 60.0;
        }
        let structured_q = json!({
            "entries": [[4, 0.5], [5, 0.5]],
            "totalMass": 1.0
        });
        let sparse_pairs_q = json!([[4, 0.25], [50, 0.75]]);

        // Verify deterministic replay over live HTTP with top_k == 0.
        let req_payload = json!({
            "slot_id": 7,
            "kv_pos": 3,
            "anchor_token": anchor,
            "draft_tokens": [4, 50, 55, 60],
            "draft_probs": [structured_q, sparse_pairs_q, dense_q, 0.02],
            "sampler_cfg": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0},
            "seed": 98765
        });

        let (st1, r1) = live_http_json(addr, "POST", "/v1/spec-verify", Some(&req_payload)).await;
        assert_eq!(st1, 200);
        let new_kv_1 = r1["newKvLen"].as_u64().unwrap() as usize;
        let accepted_1 = r1["acceptedLen"].as_u64().unwrap() as usize;
        assert_eq!(new_kv_1, 3 + accepted_1 + 1);
        assert_eq!(r1["rolledBack"].as_u64().unwrap() as usize, 4 - accepted_1);

        // Roll back to 3 and replay exact same request -> MUST return identical tokens!
        let (st_rb, _) = live_http_json(
            addr,
            "POST",
            "/v1/kv-rollback",
            Some(&json!({"slot_id": 7, "keep_len": 3})),
        )
        .await;
        assert_eq!(st_rb, 200);

        let (st2, r2) = live_http_json(addr, "POST", "/v1/spec-verify", Some(&req_payload)).await;
        assert_eq!(st2, 200);
        assert_eq!(r1, r2, "seeded stochastic live HTTP verification must be deterministic");

        // Confirm unbounded top_k=0 reaches tail tokens 48..63 over live HTTP when draft misses.
        let mut saw_tail_token = false;
        for s in 0..40u64 {
            let _ = live_http_json(
                addr,
                "POST",
                "/v1/kv-rollback",
                Some(&json!({"slot_id": 7, "keep_len": 3})),
            )
            .await;
            let (st, resp) = live_http_json(
                addr,
                "POST",
                "/v1/spec-verify",
                Some(&json!({
                    "slotId": 7,
                    "kvPos": 3,
                    "anchorToken": anchor,
                    "draftTokens": [4],
                    "draftProbs": [[[4, 1.0]]],
                    "samplerCfg": {"temperature": 1.0, "topK": 0},
                    "seed": 1000 + s
                })),
            )
            .await;
            assert_eq!(st, 200);
            let bonus = resp["bonusToken"].as_i64().unwrap() as i32;
            if bonus >= 48 {
                saw_tail_token = true;
                break;
            }
        }
        assert!(saw_tail_token, "unbounded top_k=0 must sample tail tokens >= 48");
    }

    #[tokio::test]
    async fn health_and_capabilities_respond_lock_free_while_backend_mutex_is_held() {
        let state = ServerState::new_sim(SimConfig {
            vocab_size: 64,
            eos_token: 2,
            ..SimConfig::default()
        });
        let addr = spawn_live_server(Arc::clone(&state)).await;

        // Hold the backend mutex across both probe requests to prove /health and /v1/capabilities
        // never block on `state.backend.lock()`.
        let _held_guard = state.backend.lock().await;

        let (health_status, health_json) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            live_http_json(addr, "GET", "/health", None),
        )
        .await
        .expect("/health must not block on backend mutex");
        assert_eq!(health_status, 200);
        assert_eq!(health_json["available"], true);
        assert_eq!(health_json["backend"], "sim");

        let (caps_status, caps_json) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            live_http_json(addr, "GET", "/v1/capabilities", None),
        )
        .await
        .expect("/v1/capabilities must not block on backend mutex");
        assert_eq!(caps_status, 200);
        assert_eq!(caps_json["available"], true);
        assert_eq!(caps_json["vocabSize"], 64);
    }
}
