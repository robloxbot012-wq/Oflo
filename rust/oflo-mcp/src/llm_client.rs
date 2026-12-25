use crate::telemetry_emit::{
    estimate_bpe_tokens, is_local_aide_test_mode, new_job_id, TelemetryEmitter, TelemetryParams,
};
use futures_util::StreamExt;
use oflo_core::{allows_wired_link_local, lan_policy, OfloConfigStore, OfloRole};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::net::IpAddr;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const DEFAULT_MODEL: &str = "qwen4-35b-a3b:iq4xs";
pub const DEFAULT_ROUTER_PORT: u16 = 11434;
pub const DEFAULT_MONITOR_PORT: u16 = 11435;
pub const STATIC_SYSTEM_PREFIX: &str = "You are Local Aide on the local Oflo AI host. Follow user instructions precisely and concisely. Cite exact file paths, line numbers, symbols, exit codes, and error lines when relevant. Output only what is requested with zero filler.";

#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct ResolvedEndpoint {
    pub host: String,
    pub router_port: u16,
    pub monitor_port: u16,
    pub ollama_base_url: String,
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
    let ollama_base_url = format!("http://{clean_ip}:{router_port}");
    if out
        .iter()
        .any(|e: &ResolvedEndpoint| e.ollama_base_url == ollama_base_url)
    {
        return;
    }
    let monitor_base_url = format!("http://{clean_ip}:{monitor_port}");
    out.push(ResolvedEndpoint {
        host: clean_ip,
        router_port,
        monitor_port,
        ollama_base_url,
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

    // 1. Explicit LOCAL_AIDE_URL override (for tests or direct targeting; still LAN/loopback checked!)
    if let Ok(explicit_url) = env::var("LOCAL_AIDE_URL") {
        let trimmed = explicit_url.trim();
        if !trimmed.is_empty() {
            if let Some((h, p)) = parse_http_url_host_port(trimmed, DEFAULT_ROUTER_PORT) {
                let mon_port = env::var("LOCAL_AIDE_MONITOR_PORT")
                    .ok()
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(DEFAULT_MONITOR_PORT);
                push_resolved_endpoint(&mut out, &h, p, mon_port, default_token.clone());
                return out;
            }
        }
    }

    let router_port_default = env::var("LOCAL_AIDE_OLLAMA_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_ROUTER_PORT);
    let monitor_port_default = env::var("LOCAL_AIDE_MONITOR_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_MONITOR_PORT);

    // 2. Explicit LOCAL_AIDE_HOSTS env override (filtered strictly through lan_policy)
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
                push_resolved_endpoint(&mut out, &h, p, monitor_port_default, default_token.clone());
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    // 3. Automatic zero-setting endpoint priority derived from existing oflo-config.json:
    //    - Cluster (`role == Cluster || cluster.enabled`): wired Ethernet / LAN cluster host
    //      (`lan_host`, `cluster.manual_peer_ips`, `last_known_lan_host`) FIRST, then loopback.
    //    - Client / paired LAN (`role == Client || (lan_host present && network_link_mode == lan)`):
    //      `lan_host` / `last_known_lan_host` FIRST, then loopback.
    //    - Standalone / Host: loopback `127.0.0.1` FIRST, then RFC1918 fallback routes.
    let allow_link_local = allows_wired_link_local(&cfg);
    let is_cluster_priority = cfg.role == OfloRole::Cluster || cfg.cluster.enabled;
    let is_client_or_lan_priority = cfg.role == OfloRole::Client
        || (cfg.lan_host.is_some()
            && cfg.network_link_mode.as_str().eq_ignore_ascii_case("lan"));

    let mut fallback_lan_hosts: Vec<(String, u16)> = Vec::new();
    let local_aide_root = store
        .state_dir()
        .parent()
        .unwrap_or_else(|| store.state_dir());
    for h in read_json_file_hosts(&local_aide_root.join("config.json"), &["hosts"]) {
        let (host, port) = split_host_port(&h, router_port_default);
        if host != "127.0.0.1" && host != "localhost" {
            fallback_lan_hosts.push((host, port));
        }
    }
    let jstack_local = store.resolve_repo_root().join("jstack.local.json");
    for h in read_json_file_hosts(&jstack_local, &["localAide", "lanHosts"]) {
        let (host, port) = split_host_port(&h, router_port_default);
        if host != "127.0.0.1" && host != "localhost" {
            fallback_lan_hosts.push((host, port));
        }
    }

    if is_cluster_priority {
        if let Some(ref lh) = cfg.lan_host {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lh.ip,
                lh.router_port,
                lh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
        for peer in &cfg.cluster.manual_peer_ips {
            let (host, port) = split_host_port(peer, router_port_default);
            push_resolved_endpoint_with_policy(
                &mut out,
                &host,
                port,
                monitor_port_default,
                default_token.clone(),
                allow_link_local,
            );
        }
        if let Some(ref lkh) = cfg.last_known_lan_host {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lkh.ip,
                lkh.router_port,
                lkh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
        for (host, port) in &fallback_lan_hosts {
            push_resolved_endpoint_with_policy(
                &mut out,
                host,
                *port,
                monitor_port_default,
                default_token.clone(),
                allow_link_local,
            );
        }
        push_resolved_endpoint(
            &mut out,
            "127.0.0.1",
            router_port_default,
            monitor_port_default,
            default_token,
        );
    } else if is_client_or_lan_priority {
        if let Some(ref lh) = cfg.lan_host {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lh.ip,
                lh.router_port,
                lh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
        if let Some(ref lkh) = cfg.last_known_lan_host {
            push_resolved_endpoint_with_policy(
                &mut out,
                &lkh.ip,
                lkh.router_port,
                lkh.monitor_port,
                default_token.clone(),
                allow_link_local,
            );
        }
        for (host, port) in &fallback_lan_hosts {
            push_resolved_endpoint_with_policy(
                &mut out,
                host,
                *port,
                monitor_port_default,
                default_token.clone(),
                allow_link_local,
            );
        }
        push_resolved_endpoint(
            &mut out,
            "127.0.0.1",
            router_port_default,
            monitor_port_default,
            default_token,
        );
    } else {
        // Standalone / Host: loopback FIRST, then any discovered RFC1918 fallback routes
        push_resolved_endpoint(
            &mut out,
            "127.0.0.1",
            router_port_default,
            monitor_port_default,
            default_token.clone(),
        );
        for (host, port) in &fallback_lan_hosts {
            push_resolved_endpoint_with_policy(
                &mut out,
                host,
                *port,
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
    DEFAULT_MODEL.to_string()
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
            if pid > 0 && oflo_core::lan_server::is_process_alive(pid) {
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
                if (pid > 0 && oflo_core::lan_server::is_process_alive(pid))
                    || (child > 0 && oflo_core::lan_server::is_process_alive(child))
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

pub struct LocalLlmClient {
    store: Arc<OfloConfigStore>,
    telemetry: Arc<TelemetryEmitter>,
    http: OnceLock<reqwest::Client>,
}

impl LocalLlmClient {
    pub fn new(store: Arc<OfloConfigStore>, telemetry: Arc<TelemetryEmitter>) -> Self {
        Self {
            store,
            telemetry,
            http: OnceLock::new(),
        }
    }

    fn client(&self) -> &reqwest::Client {
        self.http.get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(4))
                .pool_idle_timeout(Duration::from_secs(90))
                .pool_max_idle_per_host(8)
                .tcp_keepalive(Duration::from_secs(30))
                .tcp_nodelay(true)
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

    pub async fn run(&self, req: LlmRequest) -> LlmResponse {
        if let Some(reason) = check_training_disabled_reason(&self.store) {
            return LlmResponse {
                is_error: true,
                text: format!(
                    "Local AI disabled ({reason}). Local models cannot be used right now—proceed directly on the cloud model."
                ),
                tier: "local-llm".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                is_transport_error: true,
            };
        }

        let mut prompt = req.prompt.clone();
        if !req.files.is_empty() {
            let mut blocks = Vec::new();
            let mut remaining = 80_000usize;
            for f in &req.files {
                let p = Path::new(f);
                if !p.exists() {
                    return LlmResponse {
                        is_error: true,
                        text: format!("oflo-mcp: file not found: {f}"),
                        tier: "local-llm".into(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        is_transport_error: true,
                    };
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
                        return LlmResponse {
                            is_error: true,
                            text: format!("oflo-mcp: read error for {f}: {e}"),
                            tier: "local-llm".into(),
                            prompt_tokens: 0,
                            completion_tokens: 0,
                            is_transport_error: true,
                        };
                    }
                }
            }
            if !blocks.is_empty() {
                let joined = blocks.join("\n\n");
                if prompt.trim().is_empty() {
                    prompt = joined;
                } else {
                    prompt = format!("{prompt}\n\n{joined}");
                }
            }
        }

        if prompt.trim().is_empty() {
            return LlmResponse {
                is_error: true,
                text: "oflo-mcp: empty prompt".into(),
                tier: "local-llm".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                is_transport_error: true,
            };
        }

        if env::var("LOCAL_AIDE_OFFLINE").ok().as_deref() == Some("1") {
            return LlmResponse {
                is_error: true,
                text: "oflo-mcp: offline (LOCAL_AIDE_OFFLINE=1) — proceed directly on the cloud model."
                    .into(),
                tier: "local-llm".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                is_transport_error: true,
            };
        }

        let model = resolve_active_model_name(&self.store);
        let sys_prompt = build_system_prompt(&req.system_prompt);
        let cache_key = prompt_cache_hash(&model, &sys_prompt, &prompt);
        let prompt_bytes = prompt.len();
        let est_prompt_tokens = estimate_bpe_tokens(&prompt);
        let job_id = new_job_id();

        let endpoints = resolve_lan_endpoints(&self.store);
        if endpoints.is_empty() {
            return LlmResponse {
                is_error: true,
                text: "oflo-mcp: no valid LAN or loopback inference endpoints configured (Tailscale is disabled). Proceed directly on the cloud model."
                    .into(),
                tier: "local-llm".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                is_transport_error: true,
            };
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
                    let ev = self.telemetry.build_event(TelemetryParams {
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
                    });
                    self.telemetry.persist_finish_event(
                        &ev,
                        &format!("cache-hit:{}", req.mode),
                        prompt_bytes,
                        trimmed.len(),
                    );
                    if let Some(ep) = endpoints.first() {
                        self.telemetry.post_ingest_nonblocking(
                            Some(ep.monitor_base_url.clone()),
                            ep.bearer_token.clone(),
                            "/ingest/finish",
                            ev,
                        );
                    }
                    return LlmResponse {
                        is_error: false,
                        text: trimmed.to_string(),
                        tier: "cache-hit".into(),
                        prompt_tokens: est_prompt_tokens.max(0) as u64,
                        completion_tokens: ret_tok.max(0) as u64,
                        is_transport_error: false,
                    };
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
            "keep_alive": "60m",
            "messages": [
                { "role": "system", "content": sys_prompt },
                { "role": "user", "content": prompt }
            ],
            "stream": true,
            "think": false,
            "options": {
                "temperature": 0,
                "num_predict": if req.num_predict > 0 { req.num_predict } else { 4096 }
            }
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
        let timeout = Duration::from_millis(req.timeout_ms.clamp(3000, 95_000));
        let mut last_err = String::from("no reachable endpoint");
        let mut chosen_ep = primary_ep.clone();

        for ep in endpoints.iter().take(3) {
            chosen_ep = ep.clone();
            match self
                .stream_ollama_chat(ep, &payload, &prefix_hash, &cache_key, timeout, &job_id, &req, &model)
                .await
            {
                Ok(stream_res) => {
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
                    let tps = if stream_res.eval_duration_ns > 0 && c_tok > 0 {
                        let raw = (c_tok as f64) / ((stream_res.eval_duration_ns as f64) / 1e9);
                        (raw * 100.0).round() / 100.0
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
                    let done_ev = self.telemetry.build_event(TelemetryParams {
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
                    });
                    self.telemetry.persist_finish_event(
                        &done_ev,
                        &req.mode,
                        prompt_bytes,
                        stream_res.content.len(),
                    );
                    self.telemetry.post_ingest_nonblocking(
                        Some(ep.monitor_base_url.clone()),
                        ep.bearer_token.clone(),
                        "/ingest/finish",
                        done_ev,
                    );

                    if !is_local_aide_test_mode() {
                        if let Some(parent) = cache_file.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        let _ = fs::write(&cache_file, &stream_res.content);
                    }

                    return LlmResponse {
                        is_error: false,
                        text: stream_res.content,
                        tier: tier.into(),
                        prompt_tokens: p_tok.max(0) as u64,
                        completion_tokens: c_tok.max(0) as u64,
                        is_transport_error: false,
                    };
                }
                Err(e) => {
                    last_err = e;
                }
            }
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

        LlmResponse {
            is_error: true,
            text: format!(
                "oflo-mcp: local inference unreachable ({last_err}). Proceed directly on the cloud model."
            ),
            tier: "local-llm".into(),
            prompt_tokens: 0,
            completion_tokens: 0,
            is_transport_error: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_ollama_chat(
        &self,
        ep: &ResolvedEndpoint,
        payload: &Value,
        prefix_hash: &str,
        cache_key: &str,
        timeout: Duration,
        job_id: &str,
        req: &LlmRequest,
        model: &str,
    ) -> Result<StreamChatResult, String> {
        let url = format!("{}/api/chat", ep.ollama_base_url);
        let task_tier = match req.mode.trim().to_ascii_lowercase().as_str() {
            "compact" | "git" => "easy",
            "swarm" | "test-fix" => "complex",
            _ => "routine",
        };
        let mut rb = self
            .client()
            .post(&url)
            .timeout(timeout)
            .header("Accept", "application/x-ndjson")
            .header("X-Aide-Priority", "interactive")
            .header("X-Aide-Prefix-Hash", prefix_hash)
            .header("X-Aide-Cache-Key", cache_key)
            .header("X-Oflo-Task-Tier", task_tier)
            .json(payload);
        if let Some(ref tok) = ep.bearer_token {
            rb = rb.bearer_auth(tok);
        }

        let resp = rb.send().await.map_err(|e| e.to_string())?;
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
            return Err(format!("HTTP {} {}", status.as_u16(), snippet));
        }

        let mut content = String::new();
        let mut prompt_tokens = 0i64;
        let mut cached_kv_tokens = 0i64;
        let mut completion_tokens = 0i64;
        let mut eval_duration_ns = 0u64;
        let mut tok_chunks = 0u64;
        let mut prev_tick_chunks = 0u64;
        let mut first_tok: Option<Instant> = None;
        let mut last_tick = Instant::now();
        let mut buf = String::new();

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let bytes = chunk_res.map_err(|e| e.to_string())?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                if line.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if let Some(msg) = v.get("message") {
                    let mut has_tok = false;
                    if let Some(c) = msg.get("content").and_then(Value::as_str) {
                        if !c.is_empty() {
                            content.push_str(c);
                            has_tok = true;
                        }
                    } else if msg
                        .get("thinking")
                        .and_then(Value::as_str)
                        .is_some_and(|t| !t.is_empty())
                    {
                        has_tok = true;
                    }
                    if has_tok {
                        if first_tok.is_none() {
                            first_tok = Some(Instant::now());
                            last_tick = Instant::now();
                        }
                        tok_chunks += 1;
                    }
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
                if v.get("done").and_then(Value::as_bool) == Some(true) {
                    if let Some(p) = v.get("prompt_eval_count").and_then(Value::as_i64) {
                        prompt_tokens = p;
                    }
                    if let Some(c) = v.get("prompt_cached_count").and_then(Value::as_i64) {
                        cached_kv_tokens = c;
                    }
                    if let Some(e) = v.get("eval_count").and_then(Value::as_i64) {
                        completion_tokens = e;
                    }
                    if let Some(d) = v.get("eval_duration").and_then(Value::as_u64) {
                        eval_duration_ns = d;
                    }
                }
            }
        }

        // Trailing single JSON object (non-streaming or without trailing newline)
        let rem = buf.trim();
        if !rem.is_empty() {
            if let Ok(v) = serde_json::from_str::<Value>(rem) {
                if let Some(c) = v
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                {
                    content.push_str(c);
                }
                if let Some(p) = v.get("prompt_eval_count").and_then(Value::as_i64) {
                    prompt_tokens = p;
                }
                if let Some(c) = v.get("prompt_cached_count").and_then(Value::as_i64) {
                    cached_kv_tokens = c;
                }
                if let Some(e) = v.get("eval_count").and_then(Value::as_i64) {
                    completion_tokens = e;
                }
                if let Some(d) = v.get("eval_duration").and_then(Value::as_u64) {
                    eval_duration_ns = d;
                }
            }
        }

        let trimmed = content.trim().to_string();
        if trimmed.is_empty() {
            return Err("empty completion from local model".into());
        }

        Ok(StreamChatResult {
            content: trimmed,
            prompt_tokens,
            cached_kv_tokens,
            completion_tokens,
            eval_duration_ns,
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
    eval_duration_ns: u64,
    slot: i32,
    router_cache_hit: bool,
}
