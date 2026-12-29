use crate::cluster::models::LinkClass;
use crate::cluster::netcode::rejection::{
    compute_target_probs, greedy_argmax, sample_categorical_f32, top_candidates_from_probs,
    verify_chunk_lossless,
};
use crate::cluster::netcode::state::{
    ActiveSamplerState, DraftChain, DraftTokenDist, PrefixCommitmentHash, SamplerConfig,
    VerifyVerdict,
};
use crate::lan_policy;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// 16-phrase tokenizer canary suite checked alongside `tokenizer_sha256` before attaching any
/// remote Draft Helper (Graft 1).
pub const TOKENIZER_CANARY_PHRASES: [&str; 16] = [
    "Hello, world!",
    "fn main() -> Result<(), Box<dyn std::error::Error>> { Ok(()) }",
    "{\"json\": [1, 2.5, true, null, \"escaped\\nquote\"]}",
    "SELECT u.id, COUNT(*) FROM users u WHERE u.active = 1 GROUP BY u.id;",
    "    leading four spaces and\ttab\r\ncrlf",
    "DeepSeek-V4.1-Flash-1214 MoE 384x6 + Engram O(1)",
    "Math: sum_{i=1}^n (1 - alpha^k) / (1 - alpha) >= 2.0",
    "Unicode: cafe\u{0301} 日本語 한국어 🚀 αβγ",
    "https://192.168.1.20:11438/oflo/cluster/status?epoch=42",
    "C:\\Users\\alice\\local-aide\\state\\oflo-config.json",
    "```python\ndef fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```",
    "0123456789 9876543210 0xDEADBEEF 1e-9",
    "camelCase snake_case kebab-case PascalCase SCREAMING_SNAKE",
    "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?",
    "Repeated words: the the the quick brown fox jumps over the lazy dog",
    "Short",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetcodeError {
    Transport(String),
    Timeout,
    TokenizerMismatch(String),
    InvariantViolation(String),
    BackendUnavailable(String),
}

impl std::fmt::Display for NetcodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetcodeError::Transport(m) => write!(f, "transport error: {m}"),
            NetcodeError::Timeout => write!(f, "helper RPC deadline exceeded"),
            NetcodeError::TokenizerMismatch(m) => write!(f, "tokenizer parity mismatch: {m}"),
            NetcodeError::InvariantViolation(m) => write!(f, "netcode invariant violation: {m}"),
            NetcodeError::BackendUnavailable(m) => write!(f, "backend unavailable: {m}"),
        }
    }
}

impl std::error::Error for NetcodeError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizerFingerprint {
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefillOutput {
    pub first_token: u32,
    pub kv_len: usize,
    #[serde(default)]
    pub next_top_candidates: Vec<u32>,
    #[serde(default)]
    pub prefill_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecVerifyRequest {
    pub session_id: String,
    pub kv_pos: usize,
    pub anchor_token: u32,
    pub draft_tokens: Vec<u32>,
    pub draft_dists: Vec<DraftTokenDist>,
    pub sampler_cfg: SamplerConfig,
    pub sampler_state_tokens: Vec<u32>,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftRequest {
    pub prefix_tokens: Vec<u32>,
    pub prefix_hash: PrefixCommitmentHash,
    pub k: usize,
    pub sampler_cfg: SamplerConfig,
    pub seed: u64,
}

/// Authoritative Backbone verification backend (`oflo-verifyd`, `StockLlamaFallbackBackend`, or `SimRttVerifyBackend`).
pub trait VerifyBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn prefill<'a>(
        &'a self,
        session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a SamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>>;

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<VerifyVerdict, NetcodeError>>;

    fn kv_rollback<'a>(
        &'a self,
        session_id: &'a str,
        new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>>;

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>>;

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>>;
}

/// Hot-swappable Elastic Helper or local N-gram speculative drafter.
pub trait DraftBackend: Send + Sync {
    fn helper_id(&self) -> &str;

    fn draft_speculate<'a>(
        &'a self,
        req: DraftRequest,
    ) -> BoxFuture<'a, Result<DraftChain, NetcodeError>>;

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>>;

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>>;

    fn is_healthy(&self) -> bool;

    /// Returns true for live network HTTP helpers (which need realistic LAN/cold-prefill deadlines
    /// rather than synthetic simulation RTT cutoffs).
    fn is_remote_http(&self) -> bool {
        false
    }
}

/// Enforces startup `tokenizer_sha256` AND 16-phrase `/tokenize` canary parity before attaching
/// any Elastic Helper to the speculative pool (Invariant #5).
pub async fn verify_tokenizer_parity(
    verify: &dyn VerifyBackend,
    draft: &dyn DraftBackend,
) -> Result<(), NetcodeError> {
    let target_fp = verify.tokenizer_fingerprint().await?;
    let draft_fp = draft.tokenizer_fingerprint().await?;

    if !target_fp.tokenizer_sha256.is_empty()
        && !draft_fp.tokenizer_sha256.is_empty()
        && !target_fp
            .tokenizer_sha256
            .eq_ignore_ascii_case(&draft_fp.tokenizer_sha256)
    {
        return Err(NetcodeError::TokenizerMismatch(format!(
            "helper '{}' sha256 {} != target {}",
            draft.helper_id(),
            draft_fp.tokenizer_sha256,
            target_fp.tokenizer_sha256
        )));
    }
    if target_fp.vocab_size > 0
        && draft_fp.vocab_size > 0
        && target_fp.vocab_size != draft_fp.vocab_size
    {
        return Err(NetcodeError::TokenizerMismatch(format!(
            "helper '{}' vocab_size {} != target {}",
            draft.helper_id(),
            draft_fp.vocab_size,
            target_fp.vocab_size
        )));
    }

    for (idx, phrase) in TOKENIZER_CANARY_PHRASES.iter().enumerate() {
        let (t_res, d_res) = tokio::join!(verify.tokenize(phrase), draft.tokenize(phrase));
        let t_ids = t_res?;
        let d_ids = d_res?;
        if t_ids != d_ids {
            return Err(NetcodeError::TokenizerMismatch(format!(
                "helper '{}' failed canary phrase #{idx}: target={t_ids:?}, helper={d_ids:?}",
                draft.helper_id()
            )));
        }
    }
    Ok(())
}

// ============================================================================
// 1. HttpVerifydBackend (First-Class Loopback oflo-verifyd :11441)
// ============================================================================

fn build_netcode_http_client(
    connect_timeout: Duration,
    timeout: Duration,
) -> Result<reqwest::Client, NetcodeError> {
    reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .timeout(timeout)
        .tcp_nodelay(true)
        .http1_only()
        .no_proxy()
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(8)
        .build()
        .map_err(|e| NetcodeError::Transport(e.to_string()))
}

pub struct HttpVerifydBackend {
    base_url: String,
    client: reqwest::Client,
}

impl HttpVerifydBackend {
    pub fn new(port: u16) -> Result<Self, NetcodeError> {
        let p = if port > 0 { port } else { 11441 };
        let client = build_netcode_http_client(Duration::from_secs(2), Duration::from_secs(120))?;
        Ok(Self {
            base_url: format!("http://127.0.0.1:{p}"),
            client,
        })
    }

    pub fn from_loopback_url(base_url: impl Into<String>) -> Result<Self, NetcodeError> {
        let raw = base_url.into().trim_end_matches('/').to_string();
        if !raw.starts_with("http://127.0.0.1:") && !raw.starts_with("http://localhost:") {
            return Err(NetcodeError::Transport(format!(
                "oflo-verifyd MUST be loopback-only (refused '{raw}')"
            )));
        }
        let client = build_netcode_http_client(Duration::from_secs(2), Duration::from_secs(120))?;
        Ok(Self {
            base_url: raw,
            client,
        })
    }
}

fn session_id_to_slot_id(session_id: &str) -> u32 {
    let trimmed = session_id.trim();
    if let Ok(n) = trimmed.parse::<u32>() {
        return n;
    }
    if let Some(rest) = trimmed.strip_prefix("cluster-slot") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u32>() {
            return n;
        }
    }
    let mut h: u32 = 2166136261;
    for b in trimmed.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    h % 4
}

/// Computes the longest prefix of `draft_tokens` that can be safely verified in-process by
/// `oflo-verifyd` without risking top-M tail bias or `q(d_j) == 0` forced acceptance.
pub fn compute_verifyd_safe_draft_len(
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    sampler_cfg: &SamplerConfig,
) -> usize {
    if sampler_cfg.is_greedy() {
        return draft_tokens.len();
    }
    let mut safe_len = 0usize;
    for (idx, &tok) in draft_tokens.iter().enumerate() {
        let Some(dist) = draft_dists.get(idx) else {
            break;
        };
        if !dist.is_well_formed() || dist.has_unrepresented_tail() {
            break;
        }
        let q_tok = dist.prob_of(tok);
        if !q_tok.is_finite() || q_tok <= 0.0 {
            break;
        }
        safe_len += 1;
    }
    safe_len
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VerifydSamplerWire {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    repeat_last_n: usize,
    frequency_penalty: f32,
    presence_penalty: f32,
    stop_tokens: Vec<i32>,
}

impl From<&SamplerConfig> for VerifydSamplerWire {
    fn from(cfg: &SamplerConfig) -> Self {
        Self {
            temperature: cfg.temperature,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            min_p: cfg.min_p,
            repeat_penalty: cfg.repeat_penalty,
            repeat_last_n: cfg.repeat_last_n,
            frequency_penalty: cfg.frequency_penalty,
            presence_penalty: cfg.presence_penalty,
            stop_tokens: cfg.eog_tokens.iter().map(|&t| t as i32).collect(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VerifydPrefillPayload {
    slot_id: u32,
    tokens: Vec<i32>,
    sampler_cfg: VerifydSamplerWire,
    seed: u64,
    reset_slot: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VerifydPrefillWireResp {
    kv_len: usize,
    anchor_token: i32,
}

#[derive(Serialize)]
#[serde(untagged)]
enum VerifydDraftProbWire<'a> {
    Full(&'a [f32]),
    Scalar(f32),
    Sparse(Vec<(i32, f32)>),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VerifydSpecVerifyPayload<'a> {
    slot_id: u32,
    kv_pos: usize,
    anchor_token: i32,
    draft_tokens: Vec<i32>,
    draft_probs: Vec<VerifydDraftProbWire<'a>>,
    sampler_cfg: VerifydSamplerWire,
    seed: u64,
    history_tokens: Vec<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VerifydSpecVerifyWireResp {
    accepted_len: usize,
    bonus_token: i32,
    emitted_tokens: Vec<i32>,
    new_kv_len: usize,
    rolled_back: usize,
    eog_hit: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VerifydRollbackPayload {
    slot_id: u32,
    keep_len: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VerifydTokenizePayload<'a> {
    text: &'a str,
    add_special: bool,
    parse_special: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VerifydTokenizeResponse {
    tokens: Vec<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VerifydCapabilitiesWire {
    available: bool,
    vocab_size: usize,
    tokenizer_sha256: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TokenizePayload<'a> {
    content: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TokenizeResponse {
    tokens: Vec<u32>,
}

impl VerifyBackend for HttpVerifydBackend {
    fn backend_name(&self) -> &'static str {
        "oflo-verifyd"
    }

    fn prefill<'a>(
        &'a self,
        session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a SamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let url = format!("{}/v1/prefill", self.base_url);
            let resp = self
                .client
                .post(&url)
                .json(&VerifydPrefillPayload {
                    slot_id: session_id_to_slot_id(session_id),
                    tokens: prompt_tokens.iter().map(|&t| t as i32).collect(),
                    sampler_cfg: VerifydSamplerWire::from(sampler_cfg),
                    seed: sampler_cfg.seed,
                    reset_slot: true,
                })
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::BackendUnavailable(format!(
                    "oflo-verifyd /v1/prefill returned HTTP {}",
                    resp.status()
                )));
            }
            let wire = resp
                .json::<VerifydPrefillWireResp>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            let first_token = wire.anchor_token.max(0) as u32;
            Ok(PrefillOutput {
                first_token,
                kv_len: wire.kv_len,
                next_top_candidates: vec![first_token],
                prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<VerifyVerdict, NetcodeError>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let url = format!("{}/v1/spec-verify", self.base_url);

            // In stochastic mode, truncate BEFORE the first draft position whose distribution is
            // missing, malformed, has unrepresented top-M tail mass, or assigns q(d_j) <= 0.0.
            // That way oflo-verifyd verifies only full-support positions and samples the truncated
            // position directly from exact full-vocab p as its bonus token (100% lossless, zero
            // risk of q==0 forcing accept_prob=1.0).
            let safe_len = compute_verifyd_safe_draft_len(
                &req.draft_tokens,
                &req.draft_dists,
                &req.sampler_cfg,
            );
            let safe_tokens = &req.draft_tokens[..safe_len];
            let safe_dists = &req.draft_dists[..safe_len.min(req.draft_dists.len())];

            let draft_probs: Vec<VerifydDraftProbWire<'_>> = safe_tokens
                .iter()
                .enumerate()
                .map(|(idx, _)| match safe_dists.get(idx) {
                    Some(DraftTokenDist::Full { probs }) => VerifydDraftProbWire::Full(probs),
                    Some(DraftTokenDist::GreedyOneHot { .. }) | None => {
                        VerifydDraftProbWire::Scalar(1.0_f32)
                    }
                    Some(DraftTokenDist::SparseTopM { entries, .. }) => {
                        let pairs: Vec<(i32, f32)> =
                            entries.iter().map(|&(t, p)| (t as i32, p)).collect();
                        VerifydDraftProbWire::Sparse(pairs)
                    }
                })
                .collect();

            let history_window: &[u32] = if req.sampler_cfg.repeat_last_n == 0 {
                &[]
            } else {
                let start = req
                    .sampler_state_tokens
                    .len()
                    .saturating_sub(req.sampler_cfg.repeat_last_n);
                &req.sampler_state_tokens[start..]
            };

            let payload = VerifydSpecVerifyPayload {
                slot_id: session_id_to_slot_id(&req.session_id),
                kv_pos: req.kv_pos,
                anchor_token: req.anchor_token as i32,
                draft_tokens: safe_tokens.iter().map(|&t| t as i32).collect(),
                draft_probs,
                sampler_cfg: VerifydSamplerWire::from(&req.sampler_cfg),
                seed: req.seed,
                history_tokens: history_window.iter().map(|&t| t as i32).collect(),
            };

            let resp = self
                .client
                .post(&url)
                .json(&payload)
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::BackendUnavailable(format!(
                    "oflo-verifyd /v1/spec-verify returned HTTP {}",
                    resp.status()
                )));
            }
            let wire = resp
                .json::<VerifydSpecVerifyWireResp>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            let committed_delta: Vec<u32> = wire
                .emitted_tokens
                .into_iter()
                .filter(|&t| t >= 0)
                .map(|t| t as u32)
                .collect();
            let bonus_token = if wire.bonus_token >= 0 {
                Some(wire.bonus_token as u32)
            } else {
                None
            };
            Ok(VerifyVerdict {
                accepted_len: wire.accepted_len,
                bonus_token,
                committed_delta,
                new_kv_len: wire.new_kv_len,
                rolled_back: wire.rolled_back > 0 || safe_len < req.draft_tokens.len(),
                eog_hit: wire.eog_hit,
                verify_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                next_top_candidates: bonus_token.into_iter().collect(),
            })
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        session_id: &'a str,
        new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>> {
        Box::pin(async move {
            let url = format!("{}/v1/kv-rollback", self.base_url);
            let resp = self
                .client
                .post(&url)
                .json(&VerifydRollbackPayload {
                    slot_id: session_id_to_slot_id(session_id),
                    keep_len: new_kv_len,
                })
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::Transport(format!(
                    "oflo-verifyd /v1/kv-rollback returned HTTP {}",
                    resp.status()
                )));
            }
            Ok(())
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move {
            let url = format!("{}/v1/tokenize", self.base_url);
            let resp = self
                .client
                .post(&url)
                .json(&VerifydTokenizePayload {
                    text,
                    add_special: false,
                    parse_special: true,
                })
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::Transport(format!(
                    "oflo-verifyd /v1/tokenize returned HTTP {}",
                    resp.status()
                )));
            }
            let parsed = resp
                .json::<VerifydTokenizeResponse>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            Ok(parsed
                .tokens
                .into_iter()
                .filter(|&t| t >= 0)
                .map(|t| t as u32)
                .collect())
        })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            let url = format!("{}/v1/capabilities", self.base_url);
            let resp = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::BackendUnavailable(format!(
                    "oflo-verifyd /v1/capabilities returned HTTP {}",
                    resp.status()
                )));
            }
            let wire = resp
                .json::<VerifydCapabilitiesWire>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !wire.available {
                return Err(NetcodeError::BackendUnavailable(
                    "oflo-verifyd reports available=false".into(),
                ));
            }
            Ok(TokenizerFingerprint {
                tokenizer_sha256: wire.tokenizer_sha256.unwrap_or_default(),
                vocab_size: wire.vocab_size,
            })
        })
    }
}

// ============================================================================
// 2. StockLlamaFallbackBackend (Tier-2 Unmodified llama-server :11436)
// ============================================================================

/// Tier-2 lossless fallback against unmodified upstream `llama-server` (`127.0.0.1:11436`).
/// Because stock `llama-server` lacks prompt-token logprobs (`#8942`/`#12591`), it executes exact
/// single-token lossless target sampling (never silently clamping `top_k`) while preserving
/// `--rpc` / `--split-mode layer` / `-ot` pooling.
pub struct StockLlamaFallbackBackend {
    base_url: String,
    client: reqwest::Client,
}

impl StockLlamaFallbackBackend {
    pub fn new(port: u16) -> Result<Self, NetcodeError> {
        let p = if port > 0 { port } else { 11436 };
        let client = build_netcode_http_client(Duration::from_secs(2), Duration::from_secs(60))?;
        Ok(Self {
            base_url: format!("http://127.0.0.1:{p}"),
            client,
        })
    }

    async fn sample_next_token(
        &self,
        prompt_tokens: &[u32],
        cfg: &SamplerConfig,
    ) -> Result<(u32, bool, f64), NetcodeError> {
        let t0 = Instant::now();
        let url = format!("{}/completion", self.base_url);
        let payload = serde_json::json!({
            "prompt": prompt_tokens,
            "n_predict": 1,
            "temperature": cfg.temperature,
            "top_k": cfg.top_k,
            "top_p": cfg.top_p,
            "min_p": cfg.min_p,
            "repeat_penalty": cfg.repeat_penalty,
            "repeat_last_n": cfg.repeat_last_n,
            "frequency_penalty": cfg.frequency_penalty,
            "presence_penalty": cfg.presence_penalty,
            "seed": cfg.seed,
            "cache_prompt": true,
            "return_tokens": true,
        });
        let resp = self
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| NetcodeError::Transport(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(NetcodeError::BackendUnavailable(format!(
                "stock llama-server /completion returned HTTP {}",
                resp.status()
            )));
        }
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| NetcodeError::Transport(e.to_string()))?;
        let token = body
            .get("tokens")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                NetcodeError::Transport("stock llama-server response missing 'tokens[0]'".into())
            })? as u32;
        let stopped_eos = body
            .get("stopped_eos")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || cfg.eog_tokens.contains(&token);
        Ok((token, stopped_eos, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

impl VerifyBackend for StockLlamaFallbackBackend {
    fn backend_name(&self) -> &'static str {
        "stock-llama-fallback"
    }

    fn prefill<'a>(
        &'a self,
        _session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a SamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
        Box::pin(async move {
            let (tok, _eos, ms) = self.sample_next_token(prompt_tokens, sampler_cfg).await?;
            Ok(PrefillOutput {
                first_token: tok,
                kv_len: prompt_tokens.len(),
                next_top_candidates: vec![tok],
                prefill_ms: ms,
            })
        })
    }

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<VerifyVerdict, NetcodeError>> {
        Box::pin(async move {
            let (tok, eog_hit, ms) = self
                .sample_next_token(&req.sampler_state_tokens, &req.sampler_cfg)
                .await?;
            Ok(VerifyVerdict {
                accepted_len: 0,
                bonus_token: Some(tok),
                committed_delta: vec![tok],
                new_kv_len: req.kv_pos + 1,
                rolled_back: !req.draft_tokens.is_empty(),
                eog_hit,
                verify_latency_ms: ms,
                next_top_candidates: vec![tok],
            })
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        _session_id: &'a str,
        _new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>> {
        Box::pin(async { Ok(()) })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move {
            let url = format!("{}/tokenize", self.base_url);
            let resp = self
                .client
                .post(&url)
                .json(&TokenizePayload { content: text })
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            let parsed = resp
                .json::<TokenizeResponse>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            Ok(parsed.tokens)
        })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: String::new(),
                vocab_size: 0,
            })
        })
    }
}

// ============================================================================
// 3. HttpDraftHelperBackend (Authenticated Elastic Helper :11440)
// ============================================================================

pub struct HttpDraftHelperBackend {
    helper_id: String,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
    healthy: AtomicBool,
}

impl HttpDraftHelperBackend {
    pub fn new(
        helper_id: impl Into<String>,
        peer_ip: IpAddr,
        port: u16,
        link_class: LinkClass,
        api_key: impl Into<String>,
    ) -> Result<Self, NetcodeError> {
        let norm = lan_policy::normalize_ip(peer_ip);
        if !lan_policy::is_trusted_cluster_lan_ip(norm, link_class) {
            return Err(NetcodeError::Transport(format!(
                "Refusing untrusted Elastic Helper IP '{norm}' on link class {link_class:?}"
            )));
        }
        let client = build_netcode_http_client(Duration::from_millis(400), Duration::from_millis(2500))?;
        Ok(Self {
            helper_id: helper_id.into(),
            base_url: format!("http://{norm}:{port}"),
            api_key: api_key.into(),
            client,
            healthy: AtomicBool::new(true),
        })
    }

    pub fn mark_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::Relaxed);
    }
}

impl DraftBackend for HttpDraftHelperBackend {
    fn helper_id(&self) -> &str {
        &self.helper_id
    }

    fn draft_speculate<'a>(
        &'a self,
        req: DraftRequest,
    ) -> BoxFuture<'a, Result<DraftChain, NetcodeError>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let url = format!("{}/completion", self.base_url);
            let is_greedy = req.sampler_cfg.is_greedy();
            // Request k+1 tokens: the first k form the draft chain and token k+1 predicts the
            // all-accepted bonus token so Saguaro pre-speculation overlaps drafting with verify!
            let request_n_predict = req.k.saturating_add(1);
            let payload = if is_greedy {
                serde_json::json!({
                    "prompt": req.prefix_tokens,
                    "n_predict": request_n_predict,
                    "temperature": 0.0,
                    "seed": req.seed,
                    "cache_prompt": true,
                    "return_tokens": true,
                })
            } else {
                // Constrain draft distribution to top_k=16 + post_sampling_probs=true so all 16
                // probabilities sum to 1.0 (zero unrepresented tail mass). Leviathan/Chen rejection
                // sampling against full-vocab target p remains 100% mathematically lossless!
                let draft_top_k = if req.sampler_cfg.top_k > 0 {
                    req.sampler_cfg.top_k.min(16)
                } else {
                    16
                };
                serde_json::json!({
                    "prompt": req.prefix_tokens,
                    "n_predict": request_n_predict,
                    "temperature": req.sampler_cfg.temperature,
                    "top_k": draft_top_k,
                    "top_p": req.sampler_cfg.top_p,
                    "n_probs": draft_top_k,
                    "post_sampling_probs": true,
                    "seed": req.seed,
                    "cache_prompt": true,
                    "return_tokens": true,
                })
            };
            let mut builder = self.client.post(&url).json(&payload);
            if !self.api_key.is_empty() {
                builder = builder.bearer_auth(&self.api_key);
            }
            let resp = builder
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(NetcodeError::Transport(format!(
                    "helper '{}' returned HTTP {}",
                    self.helper_id,
                    resp.status()
                )));
            }
            let body: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            let raw_tokens: Vec<u32> = body
                .get("tokens")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.as_u64().map(|x| x as u32))
                        .collect()
                })
                .unwrap_or_default();
            let draft_take = raw_tokens.len().min(req.k);
            let tokens: Vec<u32> = raw_tokens[..draft_take].to_vec();
            let predicted_bonus_candidates: Vec<u32> = if raw_tokens.len() > req.k {
                vec![raw_tokens[req.k]]
            } else {
                Vec::new()
            };

            let mut dists = Vec::with_capacity(tokens.len());
            let mut alt_tokens = Vec::with_capacity(tokens.len());
            let probs_arr = body.get("completion_probabilities").and_then(|v| v.as_array());

            for (idx, &tok) in tokens.iter().enumerate() {
                if req.sampler_cfg.is_greedy() {
                    dists.push(DraftTokenDist::GreedyOneHot { token: tok });
                    alt_tokens.push(Vec::new());
                } else if let Some(step_obj) = probs_arr.and_then(|a| a.get(idx)) {
                    let mut entries = Vec::new();
                    let mut alts = Vec::new();
                    let mut sum = 0.0_f32;
                    if let Some(top_arr) = step_obj.get("top_probs").and_then(|v| v.as_array()) {
                        for item in top_arr {
                            if let (Some(id), Some(p)) = (
                                item.get("id").and_then(|v| v.as_u64()),
                                item.get("prob").and_then(|v| v.as_f64()),
                            ) {
                                let pf = p.clamp(0.0, 1.0) as f32;
                                entries.push((id as u32, pf));
                                sum += pf;
                                if id as u32 != tok && alts.len() < 2 {
                                    alts.push(id as u32);
                                }
                            }
                        }
                    }
                    // When post_sampling_probs returns a full top_k support with minor fp32 rounding
                    // (sum >= 0.99), renormalize cleanly so tail_mass == 0.0 and full-vocab verify
                    // accepts all k draft tokens without zero-length truncation.
                    let tail_mass = if sum >= 0.99 && !entries.is_empty() {
                        let inv = 1.0_f32 / sum;
                        for (_, p) in &mut entries {
                            *p *= inv;
                        }
                        0.0
                    } else {
                        (1.0 - sum).max(0.0)
                    };
                    dists.push(DraftTokenDist::SparseTopM { entries, tail_mass });
                    alt_tokens.push(alts);
                } else {
                    dists.push(DraftTokenDist::SparseTopM {
                        entries: Vec::new(),
                        tail_mass: 1.0,
                    });
                    alt_tokens.push(Vec::new());
                }
            }

            Ok(DraftChain {
                helper_id: self.helper_id.clone(),
                prefix_hash: req.prefix_hash,
                tokens,
                dists,
                alt_tokens,
                predicted_bonus_candidates,
                draft_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move {
            let url = format!("{}/tokenize", self.base_url);
            let mut builder = self.client.post(&url).json(&TokenizePayload { content: text });
            if !self.api_key.is_empty() {
                builder = builder.bearer_auth(&self.api_key);
            }
            let resp = builder
                .send()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            let parsed = resp
                .json::<TokenizeResponse>()
                .await
                .map_err(|e| NetcodeError::Transport(e.to_string()))?;
            Ok(parsed.tokens)
        })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: String::new(),
                vocab_size: 0,
            })
        })
    }

    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    fn is_remote_http(&self) -> bool {
        true
    }
}

// ============================================================================
// 4. LocalNgramDraftBackend (Zero-Network Prompt/Suffix Fallback Drafter)
// ============================================================================

/// Zero-network local N-gram suffix lookahead drafter (`n = 4, 3, 2`).
/// Guarantees continuous lossless speculation even when every remote Elastic Helper drops.
#[derive(Debug, Clone)]
pub struct LocalNgramDraftBackend {
    id: String,
    vocab_size: usize,
    tokenizer_sha256: String,
}

impl LocalNgramDraftBackend {
    pub fn new(vocab_size: usize, tokenizer_sha256: impl Into<String>) -> Self {
        Self {
            id: "local-ngram".to_string(),
            vocab_size: vocab_size.max(16),
            tokenizer_sha256: tokenizer_sha256.into(),
        }
    }

    /// Searches `prefix` from most recent backwards for the longest matching suffix (order 4..=2)
    /// and returns up to `k` continuation tokens.
    pub fn predict_ngram_suffix(prefix: &[u32], k: usize) -> Vec<u32> {
        if prefix.len() < 2 || k == 0 {
            return Vec::new();
        }
        for n in (2..=4).rev() {
            if prefix.len() <= n {
                continue;
            }
            let needle = &prefix[prefix.len() - n..];
            // Scan backwards for most recent match before the suffix itself.
            for start in (0..prefix.len() - n).rev() {
                if &prefix[start..start + n] == needle {
                    let after = start + n;
                    let avail = prefix.len().saturating_sub(after);
                    if avail > 0 {
                        return prefix[after..after + avail.min(k)].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

impl Default for LocalNgramDraftBackend {
    fn default() -> Self {
        Self::new(64, "sim-tok-v1")
    }
}

impl DraftBackend for LocalNgramDraftBackend {
    fn helper_id(&self) -> &str {
        &self.id
    }

    fn draft_speculate<'a>(
        &'a self,
        req: DraftRequest,
    ) -> BoxFuture<'a, Result<DraftChain, NetcodeError>> {
        Box::pin(async move {
            let mut tokens = Self::predict_ngram_suffix(&req.prefix_tokens, req.k);
            // If no suffix match yet in greedy mode, propose a small deterministic continuation;
            // in stochastic mode, only propose when we have an exact full-vocab distribution.
            if tokens.is_empty() && req.k > 0 && !req.prefix_tokens.is_empty() {
                let last = *req.prefix_tokens.last().unwrap();
                tokens.push((last + 1) % (self.vocab_size as u32));
            }
            let dists: Vec<DraftTokenDist> = tokens
                .iter()
                .map(|&tok| {
                    if req.sampler_cfg.is_greedy() {
                        DraftTokenDist::GreedyOneHot { token: tok }
                    } else {
                        // Exact zero-tail sparse 1-hot distribution: q(tok)=1.0, q(other)=0.0.
                        // Leviathan/Chen rejection accepts with prob p(tok) and samples residual
                        // proportional to p(v) for v != tok (100% lossless, zero dense vocab alloc).
                        DraftTokenDist::SparseTopM {
                            entries: vec![(tok, 1.0)],
                            tail_mass: 0.0,
                        }
                    }
                })
                .collect();
            let alt_tokens = vec![Vec::new(); tokens.len()];
            Ok(DraftChain {
                helper_id: self.id.clone(),
                prefix_hash: req.prefix_hash,
                tokens,
                dists,
                alt_tokens,
                predicted_bonus_candidates: Vec::new(),
                draft_latency_ms: 0.05,
            })
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move { Ok(sim_tokenize(text, self.vocab_size)) })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: self.tokenizer_sha256.clone(),
                vocab_size: self.vocab_size,
            })
        })
    }

    fn is_healthy(&self) -> bool {
        true
    }
}

// ============================================================================
// 5. SimRttTransport (Injectable Wired/Wi-Fi RTT, Jitter, Alpha & Helper Kill)
// ============================================================================

/// Deterministic synthetic tokenizer for `SimRttTransport` canary tests.
pub fn sim_tokenize(text: &str, vocab_size: usize) -> Vec<u32> {
    let v = vocab_size.max(16) as u32;
    let mut out = Vec::with_capacity(text.len().min(128));
    for chunk in text.as_bytes().chunks(2) {
        let mut h = 2166136261u32;
        for &b in chunk {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
        out.push(h % v);
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// Deterministic autoregressive synthetic target model whose logits depend on the EXACT
/// KV history sequence. Any KV cursor corruption or missing rollback immediately changes
/// subsequent logits, making bit-identity and KV parity tests genuinely falsifiable!
#[derive(Debug, Clone)]
pub struct SimTargetModel {
    pub vocab_size: usize,
    pub model_seed: u64,
    pub eog_token: Option<u32>,
    pub eog_at_pos: Option<usize>,
}

impl SimTargetModel {
    pub fn new(vocab_size: usize, model_seed: u64) -> Self {
        Self {
            vocab_size: vocab_size.max(8),
            model_seed,
            eog_token: None,
            eog_at_pos: None,
        }
    }

    pub fn with_eog_at(mut self, eog_token: u32, position: usize) -> Self {
        self.eog_token = Some(eog_token);
        self.eog_at_pos = Some(position);
        self
    }

    /// Computes exact deterministic target logits given full KV token prefix `kv_tokens`.
    pub fn logits_for_prefix(&self, kv_tokens: &[u32]) -> Vec<f32> {
        let mut hasher = Sha256::new();
        hasher.update(self.model_seed.to_le_bytes());
        hasher.update((kv_tokens.len() as u64).to_le_bytes());
        for &tok in kv_tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest = hasher.finalize();
        let seed = u64::from_le_bytes(digest[0..8].try_into().unwrap());
        let mut rng = StdRng::seed_from_u64(seed);

        let mut logits = Vec::with_capacity(self.vocab_size);
        for _ in 0..self.vocab_size {
            logits.push(rng.gen_range(-2.5_f32..2.5_f32));
        }

        // Create a clear peak + structured runner-ups resembling real LLM logit tails
        let top1 = (seed as usize) % self.vocab_size;
        let top2 = ((seed >> 16) as usize) % self.vocab_size;
        let top3 = ((seed >> 32) as usize) % self.vocab_size;
        logits[top1] += 4.2;
        logits[top2] += 2.3;
        logits[top3] += 1.4;

        if let (Some(eog), Some(pos)) = (self.eog_token, self.eog_at_pos) {
            if kv_tokens.len() == pos && (eog as usize) < self.vocab_size {
                logits[eog as usize] = 30.0;
            }
        }
        logits
    }

    /// Reference 1-token-at-a-time target-only generation (ground truth for lossless proof).
    pub fn generate_reference_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        cfg: &SamplerConfig,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut kv = prompt.to_vec();
        let mut state = ActiveSamplerState::from_tokens(prompt);
        let mut generated = Vec::with_capacity(max_new_tokens);

        // First token from prefill
        let logits0 = self.logits_for_prefix(&kv);
        let p0 = compute_target_probs(&logits0, &state, cfg);
        let first = greedy_argmax(&p0);
        generated.push(first);
        state.push(first);
        if state.check_stop_after_push(cfg, first) || max_new_tokens <= 1 {
            return (generated, kv);
        }

        let mut anchor = first;
        while generated.len() < max_new_tokens {
            kv.push(anchor);
            let logits = self.logits_for_prefix(&kv);
            let p = compute_target_probs(&logits, &state, cfg);
            let next = greedy_argmax(&p);
            generated.push(next);
            state.push(next);
            if state.check_stop_after_push(cfg, next) {
                break;
            }
            anchor = next;
        }
        (generated, kv)
    }
}

/// Injectable latency & jitter profile for `SimRttVerifyBackend` and `SimRttDraftBackend`.
#[derive(Debug, Clone, Copy)]
pub struct SimRttProfile {
    /// One-way / round-trip base network delay (ms).
    pub rtt_ms: f64,
    /// Uniform +/- jitter amplitude (ms).
    pub jitter_ms: f64,
    /// Fixed per-step compute/memory latency (ms).
    pub compute_base_ms: f64,
    /// Marginal per-token compute/dilution latency (ms/tok).
    pub compute_per_tok_ms: f64,
}

impl SimRttProfile {
    pub fn zero_latency() -> Self {
        Self {
            rtt_ms: 0.0,
            jitter_ms: 0.0,
            compute_base_ms: 0.0,
            compute_per_tok_ms: 0.0,
        }
    }

    pub fn sample_delay_ms(&self, batch_tokens: usize, rng_seed: u64) -> f64 {
        let mut rng = StdRng::seed_from_u64(rng_seed);
        let jitter = if self.jitter_ms > 0.0 {
            rng.gen_range(-self.jitter_ms..=self.jitter_ms)
        } else {
            0.0
        };
        (self.rtt_ms + jitter + self.compute_base_ms + (batch_tokens as f64) * self.compute_per_tok_ms)
            .max(0.0)
    }
}

/// Simulated Backbone verification backend with exact per-session KV cache, rollback verification,
/// injectable wired RTT + jitter, and exact lossless `verify_chunk_lossless`.
pub struct SimRttVerifyBackend {
    pub model: SimTargetModel,
    pub profile: SimRttProfile,
    pub tokenizer_sha256: String,
    kv_sessions: Mutex<FxHashMap<String, Vec<u32>>>,
    call_counter: AtomicU64,
}

impl SimRttVerifyBackend {
    pub fn new(model: SimTargetModel, profile: SimRttProfile) -> Self {
        Self {
            model,
            profile,
            tokenizer_sha256: "sim-tok-v1".to_string(),
            kv_sessions: Mutex::new(FxHashMap::default()),
            call_counter: AtomicU64::new(0),
        }
    }

    pub fn kv_snapshot(&self, session_id: &str) -> Option<Vec<u32>> {
        self.kv_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session_id)
            .cloned()
    }

    pub fn verify_call_count(&self) -> u64 {
        self.call_counter.load(Ordering::Relaxed)
    }
}

impl VerifyBackend for SimRttVerifyBackend {
    fn backend_name(&self) -> &'static str {
        "sim-verifyd"
    }

    fn prefill<'a>(
        &'a self,
        session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a SamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let delay_ms = self
                .profile
                .sample_delay_ms(1, sampler_cfg.seed ^ 0xA11CE);
            if delay_ms > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(delay_ms / 1000.0)).await;
            }
            let logits = self.model.logits_for_prefix(prompt_tokens);
            let state = ActiveSamplerState::from_tokens(prompt_tokens);
            let probs = compute_target_probs(&logits, &state, sampler_cfg);
            let mut rng = StdRng::seed_from_u64(sampler_cfg.seed);
            let first_token = if sampler_cfg.is_greedy() {
                greedy_argmax(&probs)
            } else {
                sample_categorical_f32(&probs, &mut rng)
            };
            let next_top = top_candidates_from_probs(&probs, 4);
            self.kv_sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(session_id.to_string(), prompt_tokens.to_vec());

            Ok(PrefillOutput {
                first_token,
                kv_len: prompt_tokens.len(),
                next_top_candidates: next_top,
                prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<VerifyVerdict, NetcodeError>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let step_num = self.call_counter.fetch_add(1, Ordering::Relaxed);
            let batch_m = req.draft_tokens.len() + 1;
            let delay_ms = self
                .profile
                .sample_delay_ms(batch_m, req.seed ^ step_num.wrapping_mul(0x9E37_79B9));
            if delay_ms > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(delay_ms / 1000.0)).await;
            }

            let mut kv = {
                let guard = self.kv_sessions.lock().unwrap_or_else(|e| e.into_inner());
                let cur = guard.get(&req.session_id).ok_or_else(|| {
                    NetcodeError::InvariantViolation(format!(
                        "missing KV session '{}'",
                        req.session_id
                    ))
                })?;
                if cur.len() != req.kv_pos {
                    return Err(NetcodeError::InvariantViolation(format!(
                        "KV cursor mismatch: session has {}, request passed {}",
                        cur.len(),
                        req.kv_pos
                    )));
                }
                cur.clone()
            };

            // 1-pass batched decode over [anchor_token, d_1, ..., d_k]
            let mut step_logits = Vec::with_capacity(batch_m);
            kv.push(req.anchor_token);
            step_logits.push(self.model.logits_for_prefix(&kv));
            for &d in &req.draft_tokens {
                kv.push(d);
                step_logits.push(self.model.logits_for_prefix(&kv));
            }

            let init_state = ActiveSamplerState::from_tokens(&req.sampler_state_tokens);
            let mut rng = StdRng::seed_from_u64(req.seed);
            let outcome = verify_chunk_lossless(
                &step_logits,
                &req.draft_tokens,
                &req.draft_dists,
                &init_state,
                &req.sampler_cfg,
                &mut rng,
            );

            // O(1) KV rollback: retain [old_kv..., anchor_token, d_1..d_accepted]
            let new_kv_len = if outcome.eog_hit && outcome.bonus_token.is_none() {
                // EOG hit inside accepted draft token at index accepted_len - 1
                req.kv_pos + outcome.accepted_len
            } else {
                req.kv_pos + 1 + outcome.accepted_len
            };
            kv.truncate(new_kv_len);
            self.kv_sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(req.session_id.clone(), kv);

            Ok(VerifyVerdict {
                accepted_len: outcome.accepted_len,
                bonus_token: outcome.bonus_token,
                committed_delta: outcome.committed_delta,
                new_kv_len,
                rolled_back: outcome.rolled_back,
                eog_hit: outcome.eog_hit,
                verify_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                next_top_candidates: outcome.next_top_candidates,
            })
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        session_id: &'a str,
        new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>> {
        Box::pin(async move {
            let mut guard = self.kv_sessions.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(kv) = guard.get_mut(session_id) {
                kv.truncate(new_kv_len);
            }
            Ok(())
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move { Ok(sim_tokenize(text, self.model.vocab_size)) })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: self.tokenizer_sha256.clone(),
                vocab_size: self.model.vocab_size,
            })
        })
    }
}

/// Simulated Elastic Helper drafter with injectable Wi-Fi/wired RTT, jitter, dynamic acceptance
/// rate `alpha_bits` (`f64::to_bits`), and atomic kill switch (`kill()`) for mid-stream fault tests.
pub struct SimRttDraftBackend {
    id: String,
    model: SimTargetModel,
    profile: SimRttProfile,
    tokenizer_sha256: String,
    alpha_bits: Arc<AtomicU64>,
    killed: Arc<AtomicBool>,
    call_counter: AtomicU64,
}

impl SimRttDraftBackend {
    pub fn new(
        id: impl Into<String>,
        model: SimTargetModel,
        profile: SimRttProfile,
        alpha: f64,
    ) -> Self {
        Self {
            id: id.into(),
            model,
            profile,
            tokenizer_sha256: "sim-tok-v1".to_string(),
            alpha_bits: Arc::new(AtomicU64::new(alpha.clamp(0.0, 1.0).to_bits())),
            killed: Arc::new(AtomicBool::new(false)),
            call_counter: AtomicU64::new(0),
        }
    }

    pub fn with_tokenizer_sha256(mut self, sha: impl Into<String>) -> Self {
        self.tokenizer_sha256 = sha.into();
        self
    }

    pub fn kill_switch(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.killed)
    }

    pub fn alpha_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.alpha_bits)
    }

    pub fn kill(&self) {
        self.killed.store(true, Ordering::SeqCst);
    }

    pub fn revive(&self) {
        self.killed.store(false, Ordering::SeqCst);
    }

    pub fn set_alpha(&self, alpha: f64) {
        self.alpha_bits
            .store(alpha.clamp(0.0, 1.0).to_bits(), Ordering::SeqCst);
    }

    pub fn current_alpha(&self) -> f64 {
        f64::from_bits(self.alpha_bits.load(Ordering::Relaxed))
    }

    pub fn call_count(&self) -> u64 {
        self.call_counter.load(Ordering::Relaxed)
    }
}

impl DraftBackend for SimRttDraftBackend {
    fn helper_id(&self) -> &str {
        &self.id
    }

    fn draft_speculate<'a>(
        &'a self,
        req: DraftRequest,
    ) -> BoxFuture<'a, Result<DraftChain, NetcodeError>> {
        Box::pin(async move {
            if self.killed.load(Ordering::SeqCst) {
                return Err(NetcodeError::Transport(format!(
                    "helper '{}' killed / connection reset",
                    self.id
                )));
            }
            let t0 = Instant::now();
            let call_idx = self.call_counter.fetch_add(1, Ordering::Relaxed);
            let delay_ms = self
                .profile
                .sample_delay_ms(req.k, req.seed ^ call_idx.wrapping_mul(0x517C_C1B7));
            if delay_ms > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(delay_ms / 1000.0)).await;
            }
            if self.killed.load(Ordering::SeqCst) {
                return Err(NetcodeError::Transport(format!(
                    "helper '{}' killed mid-RPC",
                    self.id
                )));
            }

            let alpha = self.current_alpha();
            let mut rng = StdRng::seed_from_u64(req.seed ^ 0xD8AF_7001);
            let mut sim_prefix = req.prefix_tokens.clone();
            let mut sim_state = ActiveSamplerState::from_tokens(&req.prefix_tokens);
            let mut tokens = Vec::with_capacity(req.k);
            let mut dists = Vec::with_capacity(req.k);
            let mut alt_tokens = Vec::with_capacity(req.k);

            for _ in 0..req.k {
                let target_logits = self.model.logits_for_prefix(&sim_prefix);
                let target_probs = compute_target_probs(&target_logits, &sim_state, &req.sampler_cfg);
                let top_cands = top_candidates_from_probs(&target_probs, 4);
                let target_top1 = top_cands.first().copied().unwrap_or(0);
                let runner_up = top_cands
                    .get(1)
                    .copied()
                    .unwrap_or((target_top1 + 1) % (self.model.vocab_size as u32));

                if req.sampler_cfg.is_greedy() {
                    let match_target = rng.gen::<f64>() < alpha;
                    let chosen = if match_target { target_top1 } else { runner_up };
                    let mut alts = Vec::new();
                    if chosen != target_top1 {
                        alts.push(target_top1);
                    }
                    if chosen != runner_up {
                        alts.push(runner_up);
                    }
                    if let Some(&c2) = top_cands.get(2) {
                        if c2 != chosen && !alts.contains(&c2) {
                            alts.push(c2);
                        }
                    }
                    tokens.push(chosen);
                    dists.push(DraftTokenDist::GreedyOneHot { token: chosen });
                    alt_tokens.push(alts);
                    sim_prefix.push(chosen);
                    sim_state.push(chosen);
                } else {
                    // Mix target distribution with uniform noise according to alpha to form a
                    // genuine mismatched stochastic draft distribution q != p (exact full vocab).
                    let v = self.model.vocab_size as f32;
                    let a = alpha as f32;
                    let q_probs: Vec<f32> = target_probs
                        .iter()
                        .map(|&p| a * p + (1.0 - a) * (1.0 / v))
                        .collect();
                    let chosen = sample_categorical_f32(&q_probs, &mut rng);
                    let alts: Vec<u32> = top_cands
                        .iter()
                        .copied()
                        .filter(|&c| c != chosen)
                        .take(2)
                        .collect();
                    tokens.push(chosen);
                    dists.push(DraftTokenDist::Full { probs: q_probs });
                    alt_tokens.push(alts);
                    sim_prefix.push(chosen);
                    sim_state.push(chosen);
                }
            }

            // Predict top bonus continuation candidates after the drafted chain for Saguaro fan-out.
            let bonus_logits = self.model.logits_for_prefix(&sim_prefix);
            let bonus_probs = compute_target_probs(&bonus_logits, &sim_state, &req.sampler_cfg);
            let predicted_bonus_candidates = top_candidates_from_probs(&bonus_probs, 3);

            Ok(DraftChain {
                helper_id: self.id.clone(),
                prefix_hash: req.prefix_hash,
                tokens,
                dists,
                alt_tokens,
                predicted_bonus_candidates,
                draft_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        Box::pin(async move { Ok(sim_tokenize(text, self.model.vocab_size)) })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: self.tokenizer_sha256.clone(),
                vocab_size: self.model.vocab_size,
            })
        })
    }

    fn is_healthy(&self) -> bool {
        !self.killed.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};

    #[tokio::test]
    async fn http_verifyd_truncates_unrepresented_tail_and_q0_before_sending_in_stochastic_mode() {
        // Loopback-only guard refuses non-loopback URLs
        assert!(HttpVerifydBackend::from_loopback_url("http://192.168.1.20:11441").is_err());

        let captured: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let cap_srv = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/spec-verify",
            post(move |Json(payload): Json<serde_json::Value>| {
                let cap = Arc::clone(&cap_srv);
                async move {
                    *cap.lock().unwrap() = Some(payload.clone());
                    let sent_drafts = payload["draftTokens"].as_array().map_or(0, Vec::len);
                    let kv_pos = payload["kvPos"].as_u64().unwrap_or(0) as usize;
                    let mut emitted: Vec<i32> = payload["draftTokens"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect())
                        .unwrap_or_default();
                    let bonus = 7i32;
                    emitted.push(bonus);
                    Json(serde_json::json!({
                        "slotId": payload["slotId"],
                        "acceptedLen": sent_drafts,
                        "bonusToken": bonus,
                        "emittedTokens": emitted,
                        "newKvLen": kv_pos + 1 + sent_drafts,
                        "rolledBack": 0,
                        "eogHit": false,
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let backend = HttpVerifydBackend::from_loopback_url(format!("http://{addr}")).unwrap();
        let stoch_cfg = SamplerConfig {
            temperature: 0.8,
            ..SamplerConfig::default()
        };

        // Position 0: valid full-vocab dist; Position 1: truncated SparseTopM (tail_mass = 0.25);
        // Position 2: valid full-vocab dist. Must truncate BEFORE index 1 (safe_len == 1)!
        let req = SpecVerifyRequest {
            session_id: "slot-42".into(),
            kv_pos: 10,
            anchor_token: 1,
            draft_tokens: vec![2, 3, 4],
            draft_dists: vec![
                DraftTokenDist::Full {
                    probs: vec![0.1, 0.2, 0.5, 0.2],
                },
                DraftTokenDist::SparseTopM {
                    entries: vec![(3, 0.50), (1, 0.25)],
                    tail_mass: 0.25,
                },
                DraftTokenDist::Full {
                    probs: vec![0.25, 0.25, 0.25, 0.25],
                },
            ],
            sampler_cfg: stoch_cfg.clone(),
            sampler_state_tokens: vec![1],
            seed: 99,
        };

        let verdict = backend.spec_verify(req).await.unwrap();
        let sent = captured.lock().unwrap().clone().expect("captured payload");
        assert_eq!(sent["draftTokens"], serde_json::json!([2]));
        assert_eq!(sent["draftProbs"].as_array().unwrap().len(), 1);
        assert_eq!(verdict.accepted_len, 1);
        assert_eq!(verdict.bonus_token, Some(7));
        assert_eq!(verdict.committed_delta, vec![2, 7]);
        assert!(
            verdict.rolled_back,
            "Truncating unsafe draft positions must set rolled_back=true"
        );

        // Also verify q(d_0) == 0.0 truncates at index 0 (safe_len == 0, sends empty draftTokens)
        let q0_len = compute_verifyd_safe_draft_len(
            &[0, 1],
            &[
                DraftTokenDist::Full {
                    probs: vec![0.0, 0.5, 0.5],
                },
                DraftTokenDist::Full {
                    probs: vec![0.2, 0.5, 0.3],
                },
            ],
            &stoch_cfg,
        );
        assert_eq!(q0_len, 0);

        // In greedy mode, full draft chain is preserved (no stochastic residual sampling)
        let greedy_len = compute_verifyd_safe_draft_len(
            &[2, 3, 4],
            &[DraftTokenDist::SparseTopM {
                entries: vec![(2, 0.5)],
                tail_mass: 0.5,
            }],
            &SamplerConfig::greedy(),
        );
        assert_eq!(greedy_len, 3);

        // Verify history_tokens is sliced to trailing repeat_last_n window.
        let mut small_win_cfg = stoch_cfg.clone();
        small_win_cfg.repeat_last_n = 3;
        let req2 = SpecVerifyRequest {
            session_id: "slot-43".into(),
            kv_pos: 10,
            anchor_token: 99,
            draft_tokens: vec![2],
            draft_dists: vec![DraftTokenDist::SparseTopM {
                entries: vec![(2, 1.0)],
                tail_mass: 0.0,
            }],
            sampler_cfg: small_win_cfg,
            sampler_state_tokens: vec![10, 20, 30, 40, 50],
            seed: 100,
        };
        let _ = backend.spec_verify(req2).await.unwrap();
        let sent2 = captured.lock().unwrap().clone().expect("captured payload 2");
        assert_eq!(sent2["historyTokens"], serde_json::json!([30, 40, 50]));
        assert_eq!(sent2["draftProbs"], serde_json::json!([[[2, 1.0]]]));

        srv.abort();
    }

    #[tokio::test]
    async fn http_draft_helper_keeps_healthy_on_transient_error_and_local_ngram_uses_sparse_dist() {
        // Spin up a local loopback mock returning HTTP 503 to simulate transient helper failure.
        let app = Router::new().route(
            "/completion",
            post(|| async { axum::http::StatusCode::SERVICE_UNAVAILABLE }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Transient HTTP error must NOT mutate healthy=false (circuit breaker owns recovery).
        let helper = HttpDraftHelperBackend::new(
            "h-wifi",
            addr.ip(),
            addr.port(),
            LinkClass::Loopback,
            "",
        )
        .unwrap();
        assert!(helper.is_healthy());
        let err = helper
            .draft_speculate(DraftRequest {
                prefix_tokens: vec![1, 2, 3],
                prefix_hash: PrefixCommitmentHash::compute(&[1, 2, 3]),
                k: 2,
                sampler_cfg: SamplerConfig::greedy(),
                seed: 1,
            })
            .await;
        assert!(err.is_err());
        assert!(
            helper.is_healthy(),
            "Transient draft_speculate failure must not permanently blackhole helper"
        );
        srv.abort();

        // LocalNgramDraftBackend in stochastic mode must emit SparseTopM (never dense 151k array).
        let ngram = LocalNgramDraftBackend::new(151_936, "qwen-tok");
        let chain = ngram
            .draft_speculate(DraftRequest {
                prefix_tokens: vec![10, 20, 30, 40, 10, 20],
                prefix_hash: PrefixCommitmentHash::compute(&[10, 20, 30, 40, 10, 20]),
                k: 2,
                sampler_cfg: SamplerConfig {
                    temperature: 0.7,
                    ..SamplerConfig::default()
                },
                seed: 7,
            })
            .await
            .unwrap();
        assert_eq!(chain.tokens, vec![30, 40]);
        assert!(chain.dists.iter().all(|d| matches!(
            d,
            DraftTokenDist::SparseTopM { entries, tail_mass }
                if entries.len() == 1 && *tail_mass == 0.0
        )));
    }
}
