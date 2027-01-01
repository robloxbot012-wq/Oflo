use crate::telemetry_emit::{
    estimate_bpe_tokens, is_local_aide_test_mode, new_job_id, TelemetryEmitter, TelemetryParams,
};
use crate::zero_llm::write_file_atomic;
use chrono::Utc;
use futures_util::StreamExt;
use oflo_core::{allows_wired_link_local, lan_policy, ConnectivityRole, OfloConfigStore};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MODEL: &str = "";
pub const DEFAULT_ROUTER_PORT: u16 = 11434;
pub const DEFAULT_MONITOR_PORT: u16 = 11438;
pub const STATIC_SYSTEM_PREFIX: &str = "You are Local Aide on the local Oflo AI host. Follow user instructions precisely and concisely. Cite exact file paths, line numbers, symbols, exit codes, and error lines when relevant. Output only what is requested with zero filler.";

#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct ResolvedEndpoint {
    pub host: String,
    pub router_port: u16,
    pub monitor_port: u16,
    pub router_base_url: String,
    pub monitor_base_url: String,
    pub bearer_token: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub mode: String,
    pub prompt: String,
    pub system_prompt: String,
    pub files: Vec<String>,
    pub summary: String,
    pub workspace_hint: String,
    pub num_predict: u64,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct LlmResponse {
    pub is_error: bool,
    pub text: String,
    pub tier: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub is_transport_error: bool,
}

/// Validates a host string against `oflo_core::lan_policy`.
/// Preserves RFC1918 LAN routes and loopback; explicitly REJECTS Tailscale `100.64.0.0/10` and public IPs!
pub fn validate_lan_host(raw: &str) -> Result<String, String> {
    validate_lan_host_with_link_local(raw, false)
}

pub fn validate_lan_host_with_link_local(
    raw: &str,
    allow_link_local: bool,
) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty host".into());
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Ok("127.0.0.1".into());
    }
    let ip: IpAddr = trimmed
        .parse()
        .map_err(|_| format!("non-IP host '{trimmed}' rejected by LAN policy"))?;
    if lan_policy::is_tailscale_cgnat(ip) {
        return Err(format!("Tailscale CGNAT address '{trimmed}' is forbidden"));
    }
    let allowed = lan_policy::is_trusted_lan_or_loopback(ip)
        || (allow_link_local && lan_policy::is_rfc3927_link_local(ip));
    if !allowed {
        return Err(format!("Non-RFC1918 address '{trimmed}' is forbidden"));
    }
    Ok(lan_policy::normalize_ip(ip).to_string())
}

fn parse_http_url_host_port(url: &str, default_port: u16) -> Option<(String, u16)> {
    let parsed = reqwest::Url::parse(url.trim()).ok()?;
    let host = parsed.host_str()?.to_string();
    let port = parsed.port_or_known_default().unwrap_or(default_port);
    Some((host, port))
}

fn read_json_file_hosts(path: &Path, pointer: &[&str]) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        return Vec::new();
    };
    let mut cur = &v;
    for key in pointer {
        let Some(next) = cur.get(*key) else {
            return Vec::new();
        };
        cur = next;
    }
    cur.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn push_resolved_endpoint_with_policy(
    out: &mut Vec<ResolvedEndpoint>,
    raw_host: &str,
    router_port: u16,
    monitor_port: u16,
    tok: Option<String>,
    allow_link_local: bool,
) {
    let Ok(clean_ip) = validate_lan_host_with_link_local(raw_host, allow_link_local) else {
        return;
    };
    let router_base_url = format!("http://{clean_ip}:{router_port}");
    if out
        .iter()
        .any(|e: &ResolvedEndpoint| e.router_base_url == router_base_url)
    {
        return;
    }
    let monitor_base_url = format!("http://{clean_ip}:{monitor_port}");
    out.push(ResolvedEndpoint {
        host: clean_ip,
        router_port,
        monitor_port,
        router_base_url,
        monitor_base_url,
        bearer_token: tok,
    });
}

fn push_resolved_endpoint(
    out: &mut Vec<ResolvedEndpoint>,
    raw_host: &str,
    router_port: u16,
    monitor_port: u16,
    tok: Option<String>,
) {
    push_resolved_endpoint_with_policy(out, raw_host, router_port, monitor_port, tok, false);
}

/// Resolves ordered, strictly LAN-policy-validated inference + monitor endpoints using
/// `OfloConfigStore` + `oflo_core::lan_policy`. Never includes Tailscale `100.64.0.0/10`
/// and never uses hardcoded personal LAN IPs.
pub fn resolve_lan_endpoints(store: &OfloConfigStore) -> Vec<ResolvedEndpoint> {
    let cfg = store.load();
    let secrets = store.load_secrets();
    let default_token = env::var("LOCAL_AIDE_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let t = secrets.paired_host_token.trim();
            (!t.is_empty()).then(|| t.to_string())
        });

    let mut out = Vec::new();
    let allow_link_local =
        allows_wired_link_local(&cfg) || cfg.cluster.transport_mode.allows_wired_link_local();

    // 1. Explicit LOCAL_AIDE_URL override (for tests or direct targeting; still LAN/loopback checked!)
    if let Ok(explicit_url) = env::var("LOCAL_AIDE_URL") {
        let trimmed = explicit_url.trim();
        if !trimmed.is_empty() {
            if let Some((h, p)) = parse_http_url_host_port(trimmed, DEFAULT_ROUTER_PORT) {
                let mon_port = env::var("LOCAL_AIDE_MONITOR_PORT")
                    .ok()
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(DEFAULT_MONITOR_PORT);
                push_resolved_endpoint_with_policy(
                    &mut out,
                    &h,
                    p,
                    mon_port,
                    default_token.clone(),
                    allow_link_local,
                );
                return out;
            }
        }
    }

    let router_port_default = env::var("LOCAL_AIDE_ROUTER_PORT")
        .or_else(|_| env::var("LOCAL_AIDE_OLLAMA_PORT"))
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_ROUTER_PORT);
    let monitor_port_default = env::var("LOCAL_AIDE_CONTROL_PORT")
        .or_else(|_| env::var("LOCAL_AIDE_MONITOR_PORT"))
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_MONITOR_PORT);

    // 2. Explicit LOCAL_AIDE_HOSTS env override (filtered strictly through lan_policy;
    //    never fall through to config/loopback if explicitly set and all hosts fail validation)
    if let Ok(env_hosts) = env::var("LOCAL_AIDE_HOSTS") {
        let trimmed = env_hosts.trim();
        if !trimmed.is_empty() {
            let list: Vec<String> = if trimmed.starts_with('[') {
                serde_json::from_str::<Vec<String>>(trimmed).unwrap_or_default()
            } else {
                trimmed
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            };
            for item in list {
                let (h, p) = split_host_port(&item, router_port_default);
                push_resolved_endpoint_with_policy(
                    &mut out,
                    &h,
                    p,
                    monitor_port_default,
                    default_token.clone(),
                    allow_link_local,
                );
            }
            return out;
        }
    }

    // 3. Role-strict endpoint selection from canonical `ConnectivityRole`:
    //    - `owns_local_inference()` (`Standalone | LanHost | ClusterServer`):
    //      ALWAYS targets `127.0.0.1:<router_port>` ONLY (never misroutes ClusterServer
    //      to `manual_peer_ips` or WSL virtual NICs ahead of local loopback!).
    //    - `delegates_to_remote_server()` (`LanClient | ClusterWorker`):
    //      ALWAYS targets paired remote host (`lan_host` / `last_known_lan_host` /
    //      `manual_peer_ips`, filtered by `lan_policy` + virtual NIC filter) ONLY —
    //      NEVER falls back to dead `127.0.0.1:11434`!
    let conn_role = cfg.effective_connectivity_role();
    if conn_role.owns_local_inference() {
        push_resolved_endpoint(
            &mut out,
            "127.0.0.1",
            router_port_default,
            monitor_port_default,
            default_token,
        );
        return out;
    }

    // Delegating roles (`LanClient | ClusterWorker`): paired remote server endpoints ONLY.
    let virtual_ips = lan_policy::enumerate_virtual_adapter_ipv4s();
    let is_virtual_nic = |raw_ip: &str| -> bool {
        raw_ip
            .trim()
            .parse::<IpAddr>()
            .ok()
            .is_some_and(|ip| match lan_policy::normalize_ip(ip) {
                IpAddr::V4(v4) => virtual_ips.contains(&v4),
                IpAddr::V6(_) => false,
            })
    };

    if let Some(ref lh) = cfg.lan_host {
        if !is_virtual_nic(&lh.ip) {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lh.ip,
                lh.router_port,
                lh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
    }
    if conn_role == ConnectivityRole::ClusterWorker {
        for peer in &cfg.cluster.manual_peer_ips {
            let (host, port) = split_host_port(peer, router_port_default);
            if !is_virtual_nic(&host) {
                push_resolved_endpoint_with_policy(
                    &mut out,
                    &host,
                    port,
                    monitor_port_default,
                    default_token.clone(),
                    allow_link_local,
                );
            }
        }
    }
    if let Some(ref lkh) = cfg.last_known_lan_host {
        if !is_virtual_nic(&lkh.ip) {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lkh.ip,
                lkh.router_port,
                lkh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
    }

    let local_aide_root = store
        .state_dir()
        .parent()
        .unwrap_or_else(|| store.state_dir());
    for h in read_json_file_hosts(&local_aide_root.join("config.json"), &["hosts"]) {
        let (host, port) = split_host_port(&h, router_port_default);
        if host != "127.0.0.1" && host != "localhost" && !is_virtual_nic(&host) {
            push_resolved_endpoint_with_policy(
                &mut out,
                &host,
                port,
                monitor_port_default,
                default_token.clone(),
                allow_link_local,
            );
        }
    }
    let jstack_local = store.resolve_repo_root().join("jstack.local.json");
    for h in read_json_file_hosts(&jstack_local, &["localAide", "lanHosts"]) {
        let (host, port) = split_host_port(&h, router_port_default);
        if host != "127.0.0.1" && host != "localhost" && !is_virtual_nic(&host) {
            push_resolved_endpoint_with_policy(
                &mut out,
                &host,
                port,
                monitor_port_default,
                default_token.clone(),
                allow_link_local,
            );
        }
    }
    out
}

fn split_host_port(raw: &str, default_port: u16) -> (String, u16) {
    if let Some((h, p)) = raw.trim().rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return (h.trim().to_string(), port);
        }
    }
    (raw.trim().to_string(), default_port)
}

pub fn resolve_active_model_name(store: &OfloConfigStore) -> String {
    if let Ok(m) = env::var("LOCAL_AIDE_MODEL") {
        let t = m.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let cfg = store.load();
    if !cfg.active_model.tag.trim().is_empty() {
        return cfg.active_model.tag.trim().to_string();
    }
    let local_cfg = store
        .state_dir()
        .parent()
        .unwrap_or_else(|| store.state_dir())
        .join("config.json");
    if let Ok(raw) = fs::read_to_string(&local_cfg) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(m) = v.get("model").and_then(Value::as_str).map(str::trim) {
                if !m.is_empty() {
                    return m.to_string();
                }
            }
        }
    }
    if !DEFAULT_MODEL.is_empty() {
        DEFAULT_MODEL.to_string()
    } else {
        "auto".to_string()
    }
}

pub fn check_training_disabled_reason(store: &OfloConfigStore) -> Option<String> {
    if env::var("LOCAL_AIDE_FORCE_TRAINING").ok().as_deref() == Some("1") {
        return Some("LoRA training active (forced test)".into());
    }
    if env::var("LOCAL_AIDE_IGNORE_TRAINING").ok().as_deref() == Some("1") {
        return None;
    }
    let cfg = store.load();
    let train_state = store.resolve_training_dir(Some(&cfg)).join("state");
    if !train_state.is_dir() {
        return None;
    }
    let run_lock = train_state.join("run-lock.json");
    if let Ok(raw) = fs::read_to_string(&run_lock) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            let pid = v.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
            if pid > 0 && oflo_core::is_process_alive(pid) {
                return Some(format!("LoRA training active (PID {pid})"));
            }
        }
    }
    let status_file = train_state.join("training-status.json");
    if let Ok(raw) = fs::read_to_string(&status_file) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            let st = v
                .get("state")
                .or_else(|| v.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(st.as_str(), "running" | "evaluating" | "training") {
                let pid = v.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
                let child = v.get("childPid").and_then(Value::as_u64).unwrap_or(0) as u32;
                if (pid > 0 && oflo_core::is_process_alive(pid))
                    || (child > 0 && oflo_core::is_process_alive(child))
                {
                    return Some(format!("LoRA training active ({st})"));
                }
            }
        }
    }
    None
}

fn build_system_prompt(extra: &str) -> String {
    let trimmed = extra.trim();
    if trimmed.is_empty() {
        STATIC_SYSTEM_PREFIX.to_string()
    } else if trimmed.starts_with(STATIC_SYSTEM_PREFIX) {
        trimmed.to_string()
    } else {
        format!("{STATIC_SYSTEM_PREFIX}\n\n{trimmed}")
    }
}

fn prompt_cache_hash(model: &str, sys: &str, usr: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"v3|");
    h.update(model.as_bytes());
    h.update(b"|");
    h.update(sys.trim().as_bytes());
    h.update(b"|");
    h.update(usr.trim().as_bytes());
    hex::encode(h.finalize())
}

const CIRCUIT_FAILURE_WINDOW_MS: i64 = 3 * 60 * 1000;
const CIRCUIT_DEFAULT_COOLDOWN_MS: i64 = 30 * 1000;

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn circuit_breaker_path(state_dir: &Path) -> PathBuf {
    env::var("LOCAL_AIDE_CIRCUIT_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state_dir.join("circuit-breaker.json"))
}

fn is_isolated_prod_circuit(state_dir: &Path) -> bool {
    if !is_local_aide_test_mode() {
        return false;
    }
    if env::var("LOCAL_AIDE_CIRCUIT_FILE")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return false;
    }
    let default_state = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("local-aide")
        .join("state");
    state_dir
        .to_string_lossy()
        .eq_ignore_ascii_case(&default_state.to_string_lossy())
}

#[derive(Debug, Default)]
struct CircuitState {
    consecutive_failures: u64,
    open_until_ms: i64,
    last_failure_ms: i64,
    last_probe_ms: i64,
    daemon_epoch: u64,
    last_error: String,
}

fn read_circuit_state(state_dir: &Path) -> CircuitState {
    let path = circuit_breaker_path(state_dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return CircuitState::default();
    };
    let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        return CircuitState::default();
    };
    CircuitState {
        consecutive_failures: v
            .get("consecutiveFailures")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        open_until_ms: v.get("openUntilMs").and_then(Value::as_i64).unwrap_or(0),
        last_failure_ms: v.get("lastFailureMs").and_then(Value::as_i64).unwrap_or(0),
        last_probe_ms: v.get("lastProbeMs").and_then(Value::as_i64).unwrap_or(0),
        daemon_epoch: v.get("daemonEpoch").and_then(Value::as_u64).unwrap_or(0),
        last_error: v
            .get("lastError")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
    }
}

fn write_circuit_state_atomic(state_dir: &Path, st: &CircuitState) {
    if is_isolated_prod_circuit(state_dir) {
        return;
    }
    let path = circuit_breaker_path(state_dir);
    let payload = json!({
        "consecutiveFailures": st.consecutive_failures,
        "openUntilMs": st.open_until_ms,
        "lastFailureMs": st.last_failure_ms,
        "lastProbeMs": st.last_probe_ms,
        "daemonEpoch": st.daemon_epoch,
        "lastError": st.last_error,
        "updatedUtc": Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    });
    if let Ok(text) = serde_json::to_string_pretty(&payload) {
        let _ = write_file_atomic(&path, &format!("{text}\n"));
    }
}

pub fn check_circuit_breaker_open(state_dir: &Path) -> Option<String> {
    if env::var("LOCAL_AIDE_IGNORE_CIRCUIT").ok().as_deref() == Some("1") {
        return None;
    }
    if env::var("LOCAL_AIDE_FORCE_CIRCUIT").ok().as_deref() == Some("1") {
        return Some("circuit-breaker open (forced test)".into());
    }
    let st = read_circuit_state(state_dir);
    let rem_ms = st.open_until_ms - now_unix_ms();
    if rem_ms > 0 {
        let rem_sec = ((rem_ms + 999) / 1000).max(1);
        let detail = if st.last_error.is_empty() {
            String::new()
        } else {
            let mut end = st.last_error.len().min(80);
            while end > 0 && !st.last_error.is_char_boundary(end) {
                end -= 1;
            }
            format!(": {}", &st.last_error[..end])
        };
        return Some(format!("circuit-breaker open ({rem_sec}s remaining{detail})"));
    }
    None
}

fn record_circuit_success(state_dir: &Path) {
    if is_isolated_prod_circuit(state_dir) {
        return;
    }
    let st = read_circuit_state(state_dir);
    if st.consecutive_failures > 0
        || st.open_until_ms > 0
        || st.last_probe_ms > 0
        || !st.last_error.is_empty()
    {
        write_circuit_state_atomic(state_dir, &CircuitState::default());
    }
}

fn record_circuit_failure(state_dir: &Path, reason: &str, daemon_epoch: u64) {
    if is_isolated_prod_circuit(state_dir) {
        return;
    }
    let now = now_unix_ms();
    let prev = read_circuit_state(state_dir);
    let within_window =
        prev.last_failure_ms > 0 && now.saturating_sub(prev.last_failure_ms) <= CIRCUIT_FAILURE_WINDOW_MS;
    let failures = if within_window {
        prev.consecutive_failures.saturating_add(1)
    } else {
        1
    };
    let cooldown_ms = env::var("LOCAL_AIDE_CIRCUIT_COOLDOWN_MS")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .filter(|&v| v >= 1000)
        .unwrap_or(CIRCUIT_DEFAULT_COOLDOWN_MS);
    let should_open = failures >= 2;
    let clean_err: String = reason
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(140)
        .collect();
    let next = CircuitState {
        consecutive_failures: failures,
        open_until_ms: if should_open {
            now.saturating_add(cooldown_ms)
        } else {
            prev.open_until_ms
        },
        last_failure_ms: now,
        last_probe_ms: prev.last_probe_ms,
        daemon_epoch: if daemon_epoch > 0 {
            daemon_epoch
        } else {
            prev.daemon_epoch
        },
        last_error: clean_err,
    };
    write_circuit_state_atomic(state_dir, &next);
}

fn jittered_backoff(seed: &str, attempt: usize) -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mut h = nanos ^ ((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for b in seed.as_bytes() {
        h = h
            .wrapping_mul(6364136223846793005)
            .wrapping_add(*b as u64);
    }
    Duration::from_millis(50 + (h % 101))
}

/// Deferred telemetry + cache record returned by `LocalLlmClient::run_deferred`
/// so callers that perform post-generation validation (JSON parsing, patch apply, syntax check)
/// only credit `netCloudTokensSaved` when validation succeeds.
#[derive(Debug, Clone)]
pub struct PendingLlmTelemetry {
    params: TelemetryParams,
    event_kind: String,
    in_bytes: usize,
    out_bytes: usize,
    monitor_url: Option<String>,
    bearer_token: Option<String>,
    cache_file: Option<PathBuf>,
    cache_content: Option<String>,
}

enum StreamChatError {
    /// Non-retryable HTTP 4xx client error.
    ClientError(String),
    /// Retryable transport error, timeout, HTTP 5xx, or empty completion.
    Retryable(String),
}

/// HTTP 408/429 are retryable even though they are 4xx: the request timed out
/// or the router is saturated, so failing over or retrying can succeed.
fn classify_http_status_error(status: reqwest::StatusCode, msg: String) -> StreamChatError {
    if status.is_server_error()
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
    {
        StreamChatError::Retryable(msg)
    } else if status.is_client_error() {
        StreamChatError::ClientError(msg)
    } else {
        StreamChatError::Retryable(msg)
    }
}

/// Extra attempts against the same endpoint after a retryable failure.
/// Single-host setups (LOCAL_AIDE_URL, standalone loopback) otherwise never retry.
const SAME_ENDPOINT_RETRIES: usize = 2;

pub struct LocalLlmClient {
    store: Arc<OfloConfigStore>,
    telemetry: Arc<TelemetryEmitter>,
    http: OnceLock<reqwest::Client>,
    last_healthy_base_url: std::sync::Mutex<Option<String>>,
}

impl LocalLlmClient {
    pub fn new(store: Arc<OfloConfigStore>, telemetry: Arc<TelemetryEmitter>) -> Self {
        Self {
            store,
            telemetry,
            http: OnceLock::new(),
            last_healthy_base_url: std::sync::Mutex::new(None),
        }
    }

    fn client(&self) -> &reqwest::Client {
        self.http.get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_millis(500))
                .pool_idle_timeout(Duration::from_secs(90))
                .pool_max_idle_per_host(8)
                .tcp_keepalive(Duration::from_secs(30))
                .tcp_nodelay(true)
                .no_proxy()
                .build()
                .unwrap_or_else(|_| reqwest::Client::new())
        })
    }

    pub fn primary_monitor_endpoint(&self) -> Option<(String, Option<String>)> {
        let eps = resolve_lan_endpoints(&self.store);
        eps.into_iter()
            .next()
            .map(|e| (e.monitor_base_url, e.bearer_token))
    }

    pub fn finalize_deferred_telemetry(
        &self,
        pending: Option<PendingLlmTelemetry>,
        succeeded: bool,
    ) {
        let Some(mut p) = pending else {
            return;
        };
        if !succeeded {
            p.params.status = "error".into();
        }
        let ev = self.telemetry.build_event(p.params);
        self.telemetry
            .persist_finish_event(&ev, &p.event_kind, p.in_bytes, p.out_bytes);
        if let Some(mon_url) = p.monitor_url {
            self.telemetry.post_ingest_nonblocking(
                Some(mon_url),
                p.bearer_token,
                "/ingest/finish",
                ev,
            );
        }
        if succeeded && !is_local_aide_test_mode() {
            if let (Some(cf), Some(content)) = (p.cache_file, p.cache_content) {
                let _ = write_file_atomic(&cf, &content);
            }
        }
    }

    pub async fn run(&self, req: LlmRequest) -> LlmResponse {
        let (resp, pending) = self.run_deferred(req).await;
        self.finalize_deferred_telemetry(pending, !resp.is_error);
        resp
    }

    /// Probes `/v1/health` on the primary endpoint to detect whether the router/daemon restarted
    /// under a newer `daemonEpoch` and resets the circuit breaker immediately when recovered.
    async fn try_epoch_reset_circuit_breaker(&self) -> (bool, u64) {
        if env::var("LOCAL_AIDE_FORCE_CIRCUIT").ok().as_deref() == Some("1") {
            return (false, 0);
        }
        let endpoints = resolve_lan_endpoints(&self.store);
        let Some(ep) = endpoints.first() else {
            return (false, 0);
        };
        let url = format!("{}/v1/health", ep.router_base_url);
        let mut rb = self
            .client()
            .get(&url)
            .timeout(Duration::from_millis(500));
        if let Some(ref tok) = ep.bearer_token {
            rb = rb.bearer_auth(tok);
        }
        let Ok(resp) = rb.send().await else {
            return (false, 0);
        };
        if !resp.status().is_success() {
            return (false, 0);
        }
        let Ok(v) = resp.json::<Value>().await else {
            return (false, 0);
        };
        let ok = v.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let live_epoch = v.get("daemonEpoch").and_then(Value::as_u64).unwrap_or(0);
        if ok && live_epoch > 0 {
            let stored = read_circuit_state(self.store.state_dir());
            if live_epoch > stored.daemon_epoch {
                record_circuit_success(self.store.state_dir());
                return (true, live_epoch);
            }
        }
        (false, live_epoch)
    }

    pub async fn run_deferred(
        &self,
        req: LlmRequest,
    ) -> (LlmResponse, Option<PendingLlmTelemetry>) {
        if let Some(reason) = check_training_disabled_reason(&self.store) {
            return (
                LlmResponse {
                    is_error: true,
                    text: format!(
                        "Local AI disabled ({reason}). Local models cannot be used right now—proceed directly on the cloud model."
                    ),
                    tier: "local-llm".into(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    is_transport_error: true,
                },
                None,
            );
        }

        let mut observed_daemon_epoch: u64 = 0;
        if let Some(cb_reason) = check_circuit_breaker_open(self.store.state_dir()) {
            let (was_reset, live_ep) = self.try_epoch_reset_circuit_breaker().await;
            observed_daemon_epoch = live_ep;
            if !was_reset {
                let model = resolve_active_model_name(&self.store);
                let err_ev = self.telemetry.build_event(TelemetryParams {
                    job_id: new_job_id(),
                    slot: 0,
                    target_host: "circuit-breaker".into(),
                    model,
                    mode: req.mode.clone(),
                    tier: "local-llm".into(),
                    summary: req.summary,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    raw_prompt_tokens: 0,
                    cached_kv_tokens: 0,
                    unique_context_tokens: 0,
                    returned_cloud_tokens: 0,
                    written_tokens: 0,
                    tokens_per_sec: 0.0,
                    duration_ms: 1,
                    cache_hit: false,
                    status: "error".into(),
                    workspace_hint: req.workspace_hint,
                    plugin_overhead: false,
                });
                self.telemetry
                    .persist_finish_event(&err_ev, &req.mode, req.prompt.len(), 0);
                return (
                    LlmResponse {
                        is_error: true,
                        text: format!(
                            "oflo-mcp: {cb_reason}. Proceed directly on the cloud model."
                        ),
                        tier: "local-llm".into(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        is_transport_error: true,
                    },
                    None,
                );
            }
        }

        let mut prompt = req.prompt.clone();
        if !req.files.is_empty() {
            let mut blocks = Vec::new();
            let mut remaining = 80_000usize;
            for f in &req.files {
                let p = Path::new(f);
                if !p.exists() {
                    return (
                        LlmResponse {
                            is_error: true,
                            text: format!("oflo-mcp: file not found: {f}"),
                            tier: "local-llm".into(),
                            prompt_tokens: 0,
                            completion_tokens: 0,
                            is_transport_error: true,
                        },
                        None,
                    );
                }
                if remaining <= 500 {
                    blocks.push(format!("=== FILE: {f} ===\n...(omitted: 80KB budget reached)"));
                    continue;
                }
                match crate::zero_llm::read_file_bounded(p, remaining) {
                    Ok(chunk) => {
                        remaining = remaining.saturating_sub(chunk.len());
                        blocks.push(format!("=== FILE: {f} ===\n{chunk}"));
                    }
                    Err(e) => {
                        return (
                            LlmResponse {
                                is_error: true,
                                text: format!("oflo-mcp: read error for {f}: {e}"),
                                tier: "local-llm".into(),
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                is_transport_error: true,
                            },
                            None,
                        );
                    }
                }
            }
            if !blocks.is_empty() {
                let joined = blocks.join("\n\n");
                if prompt.trim().is_empty() {
                    prompt = joined;
                } else {
                    // Place static file contents BEFORE dynamic query so repeated queries on the
                    // same files reuse 100% of the static file KV prefix in llama-server.
                    prompt = format!("{joined}\n\n{prompt}");
                }
            }
        }

        if prompt.trim().is_empty() {
            return (
                LlmResponse {
                    is_error: true,
                    text: "oflo-mcp: empty prompt".into(),
                    tier: "local-llm".into(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    is_transport_error: true,
                },
                None,
            );
        }

        if env::var("LOCAL_AIDE_OFFLINE").ok().as_deref() == Some("1") {
            return (
                LlmResponse {
                    is_error: true,
                    text: "oflo-mcp: offline (LOCAL_AIDE_OFFLINE=1) — proceed directly on the cloud model."
                        .into(),
                    tier: "local-llm".into(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    is_transport_error: true,
                },
                None,
            );
        }

        let model = resolve_active_model_name(&self.store);
        let sys_prompt = build_system_prompt(&req.system_prompt);
        let cache_key = prompt_cache_hash(&model, &sys_prompt, &prompt);
        let prompt_bytes = prompt.len();
        let est_prompt_tokens = estimate_bpe_tokens(&prompt);
        let job_id = new_job_id();

        let endpoints = resolve_lan_endpoints(&self.store);
        if endpoints.is_empty() {
            return (
                LlmResponse {
                    is_error: true,
                    text: "oflo-mcp: no valid LAN or loopback inference endpoints configured (Tailscale is disabled). Proceed directly on the cloud model."
                        .into(),
                    tier: "local-llm".into(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    is_transport_error: true,
                },
                None,
            );
        }

        // Check normalized local cache
        let cache_file = self
            .store
            .state_dir()
            .join("cache")
            .join(format!("{cache_key}.txt"));
        if !is_local_aide_test_mode() && cache_file.is_file() {
            if let Ok(cached) = fs::read_to_string(&cache_file) {
                let trimmed = cached.trim_end();
                if !trimmed.is_empty() {
                    let ret_tok = estimate_bpe_tokens(trimmed);
                    let params = TelemetryParams {
                        job_id: job_id.clone(),
                        slot: 0,
                        target_host: "cache".into(),
                        model: model.clone(),
                        mode: req.mode.clone(),
                        tier: "cache-hit".into(),
                        summary: req.summary.clone(),
                        prompt_tokens: est_prompt_tokens,
                        completion_tokens: 0,
                        raw_prompt_tokens: est_prompt_tokens,
                        cached_kv_tokens: est_prompt_tokens,
                        unique_context_tokens: est_prompt_tokens,
                        returned_cloud_tokens: ret_tok,
                        written_tokens: 0,
                        tokens_per_sec: 0.0,
                        duration_ms: 1,
                        cache_hit: true,
                        status: "done".into(),
                        workspace_hint: req.workspace_hint.clone(),
                        plugin_overhead: false,
                    };
                    let (mon_url, mon_tok) = endpoints
                        .first()
                        .map(|ep| (Some(ep.monitor_base_url.clone()), ep.bearer_token.clone()))
                        .unwrap_or((None, None));
                    let pending = PendingLlmTelemetry {
                        params,
                        event_kind: format!("cache-hit:{}", req.mode),
                        in_bytes: prompt_bytes,
                        out_bytes: trimmed.len(),
                        monitor_url: mon_url,
                        bearer_token: mon_tok,
                        cache_file: None,
                        cache_content: None,
                    };
                    return (
                        LlmResponse {
                            is_error: false,
                            text: trimmed.to_string(),
                            tier: "cache-hit".into(),
                            prompt_tokens: est_prompt_tokens.max(0) as u64,
                            completion_tokens: ret_tok.max(0) as u64,
                            is_transport_error: false,
                        },
                        Some(pending),
                    );
                }
            }
        }

        let prefix_hash = {
            let mut h = Sha256::new();
            let prefix_slice: String = sys_prompt.chars().take(8192).collect();
            h.update(prefix_slice.as_bytes());
            hex::encode(&h.finalize()[..8])
        };

        let payload = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": sys_prompt },
                { "role": "user", "content": prompt }
            ],
            "stream": true,
            "stream_options": { "include_usage": true },
            "temperature": 0.0,
            "max_tokens": if req.num_predict > 0 { req.num_predict } else { 4096 },
            "chat_template_kwargs": { "enable_thinking": false }
        });

        let primary_ep = &endpoints[0];
        let start_ev = self.telemetry.build_running_event(
            &job_id,
            1,
            &primary_ep.host,
            &model,
            &req.mode,
            &req.summary,
            0.0,
            &req.workspace_hint,
        );
        self.telemetry.post_ingest_nonblocking(
            Some(primary_ep.monitor_base_url.clone()),
            primary_ep.bearer_token.clone(),
            "/ingest/start",
            start_ev,
        );

        let started = Instant::now();
        let total_timeout = Duration::from_millis(req.timeout_ms.clamp(3000, 95_000));
        let deadline = started + total_timeout;
        let last_healthy = self
            .last_healthy_base_url
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let mut candidates: Vec<&ResolvedEndpoint> = endpoints.iter().take(3).collect();
        if let Some(ref healthy_url) = last_healthy {
            if let Some(pos) = candidates.iter().position(|e| e.router_base_url == *healthy_url) {
                if pos > 0 {
                    let ep = candidates.remove(pos);
                    candidates.insert(0, ep);
                }
            }
        }
        let mut last_err = String::from("no reachable endpoint");
        let mut chosen_ep = primary_ep.clone();
        let mut hit_client_error = false;
        let mut had_retryable_failure = false;

        'endpoints: for (idx, ep) in candidates.iter().enumerate() {
            for retry in 0..=SAME_ENDPOINT_RETRIES {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                last_err = format!("shared timeout ({}ms) exhausted", total_timeout.as_millis());
                had_retryable_failure = true;
                break 'endpoints;
            };
            if remaining.is_zero() {
                last_err = format!("shared timeout ({}ms) exhausted", total_timeout.as_millis());
                had_retryable_failure = true;
                break 'endpoints;
            }
            chosen_ep = (*ep).clone();
            match self
                .stream_openai_chat(
                    ep,
                    &payload,
                    &prefix_hash,
                    &cache_key,
                    remaining,
                    &job_id,
                    &req,
                    &model,
                )
                .await
            {
                Ok(stream_res) => {
                    if let Ok(mut guard) = self.last_healthy_base_url.lock() {
                        *guard = Some(ep.router_base_url.clone());
                    }
                    record_circuit_success(self.store.state_dir());
                    let dur_ms = started.elapsed().as_millis().max(1) as i64;
                    let p_tok = if stream_res.prompt_tokens > 0 {
                        stream_res.prompt_tokens
                    } else {
                        est_prompt_tokens
                    };
                    let c_tok = if stream_res.completion_tokens > 0 {
                        stream_res.completion_tokens
                    } else {
                        estimate_bpe_tokens(&stream_res.content)
                    };
                    let tps = if stream_res.measured_tps > 0.0 {
                        (stream_res.measured_tps * 100.0).round() / 100.0
                    } else if dur_ms > 50 && c_tok > 0 {
                        let raw = (c_tok as f64) / ((dur_ms as f64) / 1000.0);
                        (raw * 100.0).round() / 100.0
                    } else {
                        0.0
                    };
                    let tier = if stream_res.router_cache_hit {
                        "cache-hit"
                    } else {
                        "local-llm"
                    };
                    let ret_tok = estimate_bpe_tokens(&stream_res.content);
                    let written = if matches!(req.mode.as_str(), "write" | "edit") {
                        c_tok
                    } else {
                        0
                    };
                    let params = TelemetryParams {
                        job_id: job_id.clone(),
                        slot: stream_res.slot,
                        target_host: ep.host.clone(),
                        model: model.clone(),
                        mode: req.mode.clone(),
                        tier: tier.into(),
                        summary: req.summary.clone(),
                        prompt_tokens: p_tok,
                        completion_tokens: c_tok,
                        raw_prompt_tokens: p_tok,
                        cached_kv_tokens: stream_res.cached_kv_tokens,
                        unique_context_tokens: p_tok,
                        returned_cloud_tokens: ret_tok,
                        written_tokens: written,
                        tokens_per_sec: tps,
                        duration_ms: dur_ms,
                        cache_hit: stream_res.router_cache_hit,
                        status: "done".into(),
                        workspace_hint: req.workspace_hint.clone(),
                        plugin_overhead: false,
                    };
                    let pending = PendingLlmTelemetry {
                        params,
                        event_kind: req.mode.clone(),
                        in_bytes: prompt_bytes,
                        out_bytes: stream_res.content.len(),
                        monitor_url: Some(ep.monitor_base_url.clone()),
                        bearer_token: ep.bearer_token.clone(),
                        cache_file: Some(cache_file),
                        cache_content: Some(stream_res.content.clone()),
                    };

                    return (
                        LlmResponse {
                            is_error: false,
                            text: stream_res.content,
                            tier: tier.into(),
                            prompt_tokens: p_tok.max(0) as u64,
                            completion_tokens: c_tok.max(0) as u64,
                            is_transport_error: false,
                        },
                        Some(pending),
                    );
                }
                Err(StreamChatError::ClientError(e)) => {
                    last_err = e;
                    hit_client_error = true;
                    break 'endpoints;
                }
                Err(StreamChatError::Retryable(e)) => {
                    last_err = e;
                    had_retryable_failure = true;
                    let more_same = retry < SAME_ENDPOINT_RETRIES;
                    let more_hosts = idx + 1 < candidates.len();
                    if more_same || more_hosts {
                        let backoff = jittered_backoff(&job_id, idx + retry);
                        if let Some(rem) = deadline.checked_duration_since(Instant::now()) {
                            if rem > backoff {
                                tokio::time::sleep(backoff).await;
                            } else {
                                break 'endpoints;
                            }
                        } else {
                            break 'endpoints;
                        }
                    }
                }
            }
            }
        }

        if had_retryable_failure && !hit_client_error {
            record_circuit_failure(self.store.state_dir(), &last_err, observed_daemon_epoch);
        }

        let dur_ms = started.elapsed().as_millis().max(1) as i64;
        let err_ev = self.telemetry.build_event(TelemetryParams {
            job_id,
            slot: 0,
            target_host: chosen_ep.host.clone(),
            model,
            mode: req.mode.clone(),
            tier: "local-llm".into(),
            summary: req.summary,
            prompt_tokens: 0,
            completion_tokens: 0,
            raw_prompt_tokens: 0,
            cached_kv_tokens: 0,
            unique_context_tokens: 0,
            returned_cloud_tokens: 0,
            written_tokens: 0,
            tokens_per_sec: 0.0,
            duration_ms: dur_ms,
            cache_hit: false,
            status: "error".into(),
            workspace_hint: req.workspace_hint,
            plugin_overhead: false,
        });
        self.telemetry
            .persist_finish_event(&err_ev, &req.mode, prompt_bytes, 0);
        self.telemetry.post_ingest_nonblocking(
            Some(chosen_ep.monitor_base_url),
            chosen_ep.bearer_token,
            "/ingest/finish",
            err_ev,
        );

        (
            LlmResponse {
                is_error: true,
                text: format!(
                    "oflo-mcp: local inference unreachable ({last_err}). Proceed directly on the cloud model."
                ),
                tier: "local-llm".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                is_transport_error: !hit_client_error,
            },
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_openai_chat(
        &self,
        ep: &ResolvedEndpoint,
        payload: &Value,
        prefix_hash: &str,
        cache_key: &str,
        timeout: Duration,
        job_id: &str,
        req: &LlmRequest,
        model: &str,
    ) -> Result<StreamChatResult, StreamChatError> {
        let url = format!("{}/v1/chat/completions", ep.router_base_url);
        let task_tier = match req.mode.trim().to_ascii_lowercase().as_str() {
            "compact" | "git" => "easy",
            "swarm" | "test-fix" => "complex",
            _ => "routine",
        };
        let priority = match req.mode.trim().to_ascii_lowercase().as_str() {
            "swarm" | "local-agent" | "test-fix" => "swarm",
            _ => "interactive",
        };
        let mut rb = self
            .client()
            .post(&url)
            .timeout(timeout)
            .header("Accept", "text/event-stream")
            .header("X-Aide-Priority", priority)
            .header("X-Aide-Prefix-Hash", prefix_hash)
            .header("X-Aide-Cache-Key", cache_key)
            .header("X-Oflo-Task-Tier", task_tier)
            .json(payload);
        if let Some(ref tok) = ep.bearer_token {
            rb = rb.bearer_auth(tok);
        }

        let resp = rb
            .send()
            .await
            .map_err(|e| StreamChatError::Retryable(e.to_string()))?;
        let status = resp.status();
        let slot = resp
            .headers()
            .get("x-aide-slot")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(1);
        let router_cache_hit = resp
            .headers()
            .get("x-aide-cache")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.eq_ignore_ascii_case("hit"));

        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            let msg = format!("HTTP {} {}", status.as_u16(), snippet);
            return Err(classify_http_status_error(status, msg));
        }

        let mut content = String::new();
        let mut prompt_tokens = 0i64;
        let mut cached_kv_tokens = 0i64;
        let mut completion_tokens = 0i64;
        let mut measured_tps = 0.0f64;
        let mut tok_chunks = 0u64;
        let mut prev_tick_chunks = 0u64;
        let mut first_tok: Option<Instant> = None;
        let mut last_tick = Instant::now();
        let mut buf: Vec<u8> = Vec::new();

        let apply_openai_event = |v: &Value,
                                  content: &mut String,
                                  prompt_tokens: &mut i64,
                                  cached_kv_tokens: &mut i64,
                                  completion_tokens: &mut i64,
                                  measured_tps: &mut f64|
         -> bool {
            let mut has_tok = false;
            if let Some(choice) = v.get("choices").and_then(|c| c.get(0)) {
                if let Some(delta) = choice.get("delta") {
                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                        if !c.is_empty() {
                            content.push_str(c);
                            has_tok = true;
                        }
                    } else if delta
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .is_some_and(|t| !t.is_empty())
                    {
                        has_tok = true;
                    }
                } else if let Some(msg) = choice.get("message") {
                    if let Some(c) = msg.get("content").and_then(Value::as_str) {
                        if !c.is_empty() {
                            content.push_str(c);
                            has_tok = true;
                        }
                    }
                }
            }
            if let Some(usage) = v.get("usage") {
                if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_i64) {
                    *prompt_tokens = p;
                }
                if let Some(c) = usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_i64)
                {
                    *cached_kv_tokens = c;
                }
                if let Some(e) = usage.get("completion_tokens").and_then(Value::as_i64) {
                    *completion_tokens = e;
                }
            }
            if let Some(timings) = v.get("timings") {
                if let Some(tps) = timings
                    .get("predicted_per_second")
                    .and_then(Value::as_f64)
                    .filter(|x| x.is_finite() && *x > 0.0)
                {
                    *measured_tps = tps;
                }
                if *cached_kv_tokens == 0 {
                    if let Some(cn) = timings.get("cache_n").and_then(Value::as_i64) {
                        *cached_kv_tokens = cn;
                    }
                }
            }
            has_tok
        };

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let bytes = chunk_res.map_err(|e| StreamChatError::Retryable(e.to_string()))?;
            buf.extend_from_slice(&bytes);
            let mut cursor = 0usize;
            while let Some(rel_nl) = buf[cursor..].iter().position(|&b| b == b'\n') {
                let end = cursor + rel_nl;
                let line_slice = &buf[cursor..end];
                cursor = end + 1;
                let line_str = String::from_utf8_lossy(line_slice);
                let line = line_str.trim();
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let data_str = line.strip_prefix("data:").map(str::trim).unwrap_or(line);
                if data_str.is_empty() || data_str == "[DONE]" {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(data_str) else {
                    continue;
                };
                if apply_openai_event(
                    &v,
                    &mut content,
                    &mut prompt_tokens,
                    &mut cached_kv_tokens,
                    &mut completion_tokens,
                    &mut measured_tps,
                ) {
                    if first_tok.is_none() {
                        first_tok = Some(Instant::now());
                        last_tick = Instant::now();
                    }
                    tok_chunks += 1;
                }
                if let Some(ft) = first_tok {
                    let dt = last_tick.elapsed().as_secs_f64();
                    if dt >= 0.5 && tok_chunks > prev_tick_chunks {
                        let delta = tok_chunks - prev_tick_chunks;
                        let live_tps = if delta >= 3 && dt >= 0.25 {
                            ((delta as f64 / dt) * 10.0).round() / 10.0
                        } else {
                            ((tok_chunks as f64 / ft.elapsed().as_secs_f64().max(0.1)) * 10.0)
                                .round()
                                / 10.0
                        };
                        last_tick = Instant::now();
                        prev_tick_chunks = tok_chunks;
                        let tick_ev = self.telemetry.build_running_event(
                            job_id,
                            slot,
                            &ep.host,
                            model,
                            &req.mode,
                            &req.summary,
                            live_tps,
                            &req.workspace_hint,
                        );
                        self.telemetry.post_ingest_nonblocking(
                            Some(ep.monitor_base_url.clone()),
                            ep.bearer_token.clone(),
                            "/ingest/tick",
                            tick_ev,
                        );
                    }
                }
            }
            if cursor > 0 {
                buf.drain(..cursor);
            }
        }

        // Trailing non-streaming JSON or final SSE data line without trailing newline
        if !buf.is_empty() {
            let rem_str = String::from_utf8_lossy(&buf);
            let rem = rem_str.trim();
            let data_str = rem.strip_prefix("data:").map(str::trim).unwrap_or(rem);
            if !data_str.is_empty() && data_str != "[DONE]" {
                if let Ok(v) = serde_json::from_str::<Value>(data_str) {
                    let _ = apply_openai_event(
                        &v,
                        &mut content,
                        &mut prompt_tokens,
                        &mut cached_kv_tokens,
                        &mut completion_tokens,
                        &mut measured_tps,
                    );
                }
            }
        }

        let trimmed = content.trim().to_string();
        if trimmed.is_empty() {
            return Err(StreamChatError::Retryable(
                "empty completion from local model".into(),
            ));
        }

        Ok(StreamChatResult {
            content: trimmed,
            prompt_tokens,
            cached_kv_tokens,
            completion_tokens,
            measured_tps,
            slot,
            router_cache_hit,
        })
    }
}

struct StreamChatResult {
    content: String,
    prompt_tokens: i64,
    cached_kv_tokens: i64,
    completion_tokens: i64,
    measured_tps: f64,
    slot: i32,
    router_cache_hit: bool,
}

#[cfg(test)]
mod timeout_retry_tests {
    use super::*;

    #[test]
    fn http_408_and_429_are_retryable() {
        match classify_http_status_error(reqwest::StatusCode::REQUEST_TIMEOUT, "HTTP 408".into()) {
            StreamChatError::Retryable(_) => {}
            StreamChatError::ClientError(_) => panic!("HTTP 408 must be retryable"),
        }
        match classify_http_status_error(reqwest::StatusCode::TOO_MANY_REQUESTS, "HTTP 429".into()) {
            StreamChatError::Retryable(_) => {}
            StreamChatError::ClientError(_) => panic!("HTTP 429 must be retryable"),
        }
    }

    #[test]
    fn http_400_is_not_retryable() {
        match classify_http_status_error(reqwest::StatusCode::BAD_REQUEST, "HTTP 400".into()) {
            StreamChatError::ClientError(_) => {}
            StreamChatError::Retryable(_) => panic!("HTTP 400 must stop without retry"),
        }
    }

    #[test]
    fn http_503_is_retryable() {
        match classify_http_status_error(reqwest::StatusCode::SERVICE_UNAVAILABLE, "HTTP 503".into())
        {
            StreamChatError::Retryable(_) => {}
            StreamChatError::ClientError(_) => panic!("HTTP 503 must be retryable"),
        }
    }
}
