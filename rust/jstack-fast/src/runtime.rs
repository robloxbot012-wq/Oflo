use crate::dialect::{find_jstack_root, NormalizedEvent};
use chrono::Utc;
use oflo_core::{
    write_atomic_file, ModelCapabilityProfile, OfloConfig, OfloConfigStore, RoutingConfig,
    RoutingMode, RuntimeHealth,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const OPTOUT_TTL_MS: i64 = 2 * 60 * 60 * 1000;
pub const RESOLVED_ENDPOINT_TTL_MS: i64 = 15 * 1000;
pub const ROUTER_STATUS_TIMEOUT_MS: u64 = 100;
pub const LAN_CONNECT_TIMEOUT_MS: u64 = 40;
pub const ROUTER_HEALTH_CACHE_FILE: &str = "router-health-cache.json";
pub const ROUTER_HEALTH_POSITIVE_TTL_MS: i64 = 5_000;
pub const ROUTER_HEALTH_NEGATIVE_TTL_MS: i64 = 3_000;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct JStackLocalConfig {
    pub node: String,
    pub lan_hosts: Vec<String>,
    pub tailscale_host: Option<String>,
    pub router_port: u16,
    pub monitor_port: u16,
    pub model: String,
    pub state_dir: Option<PathBuf>,
    pub lora_dir: String,
}

impl Default for JStackLocalConfig {
    fn default() -> Self {
        let default_training = user_home()
            .join("oflo")
            .join("training")
            .to_string_lossy()
            .into_owned();
        Self {
            node: "node".into(),
            lan_hosts: vec!["127.0.0.1".into()],
            tailscale_host: None,
            router_port: 11434,
            monitor_port: 11438,
            model: String::new(),
            state_dir: None,
            lora_dir: default_training,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RouterStatusFast {
    pub router: String,
    pub locked: bool,
    pub lock_reason: Option<String>,
    pub backend_ready: bool,
    pub circuit_open: bool,
    pub free_slots: usize,
    pub total_slots: usize,
    pub slot_ctx_cap: Option<u32>,
    pub endpoint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterHealthCacheRecord {
    pub checked_at_ms: i64,
    pub gpu_online: bool,
    pub backend_ready: bool,
    pub locked: bool,
    pub lock_reason: Option<String>,
    pub free_slots: usize,
    pub total_slots: usize,
    pub slot_ctx_cap: Option<u32>,
    pub circuit_open: bool,
    pub endpoint: String,
}

pub fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn file_mtime_ms(path: &Path) -> Option<i64> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?;
    Some(mtime.duration_since(UNIX_EPOCH).ok()?.as_millis() as i64)
}

pub fn user_home() -> PathBuf {
    env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn load_oflo_config_json() -> Option<&'static Value> {
    static CACHE: OnceLock<Option<Value>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mut candidates = Vec::new();
            if let Ok(sd) = env::var("LOCAL_AIDE_STATE_DIR") {
                let t = sd.trim();
                if !t.is_empty() {
                    candidates.push(PathBuf::from(t).join("oflo-config.json"));
                }
            }
            candidates.push(user_home().join("local-aide").join("state").join("oflo-config.json"));
            candidates.push(find_jstack_root().join("local-aide").join("state").join("oflo-config.json"));
            for p in candidates {
                if let Ok(raw) = fs::read_to_string(&p) {
                    if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                        return Some(v);
                    }
                }
            }
            None
        })
        .as_ref()
}

fn cached_jstack_local_config() -> &'static JStackLocalConfig {
    static CACHE: OnceLock<JStackLocalConfig> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = JStackLocalConfig::default();
        let cfg_path = env::var("JSTACK_LOCAL_CONFIG")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| find_jstack_root().join("jstack.local.json"));

        if let Ok(raw) = fs::read_to_string(&cfg_path) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                if let Some(n) = v.get("node").and_then(Value::as_str).map(str::trim) {
                    if !n.is_empty() {
                        out.node = n.to_string();
                    }
                }
                if let Some(la) = v.get("localAide").and_then(Value::as_object) {
                    if let Some(arr) = la.get("lanHosts").and_then(Value::as_array) {
                        let parsed: Vec<String> = arr
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        if !parsed.is_empty() {
                            out.lan_hosts = parsed;
                        }
                    }
                    // Tailscale is permanently disabled by Oflo LAN-only policy.
                    out.tailscale_host = None;
                    if let Some(ports) = la.get("ports").and_then(Value::as_object) {
                        if let Some(rp) = ports.get("router").and_then(Value::as_u64) {
                            if rp > 0 && rp <= 65535 {
                                out.router_port = rp as u16;
                            }
                        }
                        if let Some(mp) = ports.get("monitor").and_then(Value::as_u64) {
                            if mp > 0 && mp <= 65535 {
                                out.monitor_port = mp as u16;
                            }
                        }
                    }
                    if let Some(m) = la.get("model").and_then(Value::as_str).map(str::trim) {
                        if !m.is_empty() {
                            out.model = m.to_string();
                        }
                    }
                    if let Some(sd) = la.get("stateDir").and_then(Value::as_str).map(str::trim) {
                        if !sd.is_empty() {
                            out.state_dir = Some(PathBuf::from(sd));
                        }
                    }
                    if let Some(ld) = la.get("loraDir").and_then(Value::as_str).map(str::trim) {
                        if !ld.is_empty() {
                            out.lora_dir = ld.to_string();
                        }
                    }
                }
            }
        }

        if let Some(oflo) = load_oflo_config_json() {
            out.tailscale_host = None;
            if let Some(tag) = oflo
                .get("activeModel")
                .and_then(|m| m.get("tag"))
                .or_else(|| oflo.get("model").and_then(|m| m.get("activeTag")))
                .and_then(Value::as_str)
                .map(str::trim)
            {
                if !tag.is_empty() {
                    out.model = tag.to_string();
                }
            }
            if let Some(td) = oflo
                .get("trainingDir")
                .and_then(Value::as_str)
                .map(str::trim)
            {
                if !td.is_empty() {
                    out.lora_dir = td.to_string();
                }
            }
            let router_port = oflo
                .get("lanHost")
                .and_then(|l| l.get("routerPort"))
                .or_else(|| oflo.get("lastKnownLanHost").and_then(|l| l.get("routerPort")))
                .and_then(Value::as_u64);
            if let Some(rp) = router_port {
                if rp > 0 && rp <= 65535 {
                    out.router_port = rp as u16;
                }
            }
            let monitor_port = oflo
                .get("lanHost")
                .and_then(|l| l.get("monitorPort"))
                .or_else(|| oflo.get("lastKnownLanHost").and_then(|l| l.get("monitorPort")))
                .and_then(Value::as_u64);
            if let Some(mp) = monitor_port {
                if mp > 0 && mp <= 65535 {
                    out.monitor_port = mp as u16;
                }
            }
            let hosts = prioritize_hosts_from_oflo_json(Some(oflo), &out.lan_hosts, &[]);
            if !hosts.is_empty() {
                out.lan_hosts = hosts;
            }
        }

        out
    })
}

#[allow(dead_code)]
pub fn load_jstack_local_config() -> JStackLocalConfig {
    cached_jstack_local_config().clone()
}

pub fn resolve_node_exe() -> String {
    if let Ok(n) = env::var("JSTACK_NODE_EXE") {
        let t = n.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let cfg = cached_jstack_local_config();
    if cfg.node != "node" && Path::new(&cfg.node).is_file() {
        return cfg.node.clone();
    }
    "node".into()
}

pub fn resolve_state_dir() -> PathBuf {
    static STATE_DIR: OnceLock<PathBuf> = OnceLock::new();
    STATE_DIR
        .get_or_init(|| {
            if let Ok(d) = env::var("LOCAL_AIDE_STATE_DIR") {
                if !d.trim().is_empty() {
                    return PathBuf::from(d);
                }
            }
            if env::var("LOCAL_AIDE_TEST").map(|v| v == "1").unwrap_or(false) {
                return user_home().join("local-aide").join("state");
            }
            let cfg = cached_jstack_local_config();
            if let Some(ref sd) = cfg.state_dir {
                return sd.clone();
            }
            user_home().join("local-aide").join("state")
        })
        .clone()
}

fn oflo_config_file_sig(state_dir: &Path) -> (Option<SystemTime>, u64) {
    match fs::metadata(state_dir.join("oflo-config.json")) {
        Ok(meta) => (meta.modified().ok(), meta.len()),
        Err(_) => (None, 0),
    }
}

fn load_oflo_config_for_state_cached(state_dir: &Path) -> Option<OfloConfig> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, ((Option<SystemTime>, u64), Option<OfloConfig>)>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let sig = oflo_config_file_sig(state_dir);
    if let Ok(guard) = map.lock() {
        if let Some((cached_sig, cached)) = guard.get(state_dir) {
            if *cached_sig == sig {
                return cached.clone();
            }
        }
    }
    let loaded = if state_dir.join("oflo-config.json").is_file() {
        Some(OfloConfigStore::new(state_dir, None).load())
    } else {
        None
    };
    if let Ok(mut guard) = map.lock() {
        guard.insert(state_dir.to_path_buf(), (sig, loaded.clone()));
    }
    loaded
}

/// Pure in-process (<1 ms, zero network I/O) loader for `RoutingConfig` from
/// `<stateDir>/oflo-config.json`, honoring `OFLO_ROUTING_MODE` env override for fast testing.
pub fn load_routing_config(state_dir: &Path) -> RoutingConfig {
    let mut cfg = load_oflo_config_for_state_cached(state_dir)
        .map(|c| c.routing)
        .unwrap_or_default();
    if let Ok(raw) = env::var("OFLO_ROUTING_MODE") {
        if let Some(mode) = RoutingMode::parse_loose(&raw) {
            cfg.mode = mode;
        }
    }
    cfg
}

pub fn is_test_isolated(explicit_override: Option<&str>) -> bool {
    if let Some(o) = explicit_override {
        if !o.trim().is_empty() {
            return false;
        }
    }
    env::var("LOCAL_AIDE_TEST").map(|v| v == "1").unwrap_or(false)
}

#[cfg(windows)]
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            desired_access: u32,
            inherit_handle: i32,
            process_id: u32,
        ) -> *mut core::ffi::c_void;
        fn GetExitCodeProcess(process: *mut core::ffi::c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(object: *mut core::ffi::c_void) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(h, &mut code);
        let _ = CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    Path::new(&format!("/proc/{pid}")).exists()
}

pub fn check_circuit_breaker_reason_in(state_dir: &Path) -> Option<String> {
    if env::var("LOCAL_AIDE_IGNORE_CIRCUIT").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    if env::var("LOCAL_AIDE_FORCE_CIRCUIT").map(|v| v == "1").unwrap_or(false) {
        return Some("circuit-breaker open (forced test)".into());
    }
    let path = env::var("LOCAL_AIDE_CIRCUIT_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state_dir.join("circuit-breaker.json"));
    let raw = fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    // Strictly check openUntilMs > now_ms (NEVER treat mere presence of lastError as open!)
    let open_until = v.get("openUntilMs").and_then(Value::as_i64).unwrap_or(0);
    let rem_ms = open_until - now_unix_ms();
    if rem_ms > 0 {
        let rem_sec = ((rem_ms + 999) / 1000).max(1);
        let err = v.get("lastError").and_then(Value::as_str).unwrap_or("");
        return Some(if err.is_empty() {
            format!("circuit-breaker open ({rem_sec}s remaining)")
        } else {
            let mut end = err.len().min(80);
            while end > 0 && !err.is_char_boundary(end) {
                end -= 1;
            }
            format!("circuit-breaker open ({rem_sec}s remaining: {})", &err[..end])
        });
    }
    None
}

pub fn check_circuit_breaker_reason() -> Option<String> {
    check_circuit_breaker_reason_in(&resolve_state_dir())
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    h == "127.0.0.1" || h == "localhost" || h == "::1"
}

fn is_tailscale_cgnat_host(raw: &str) -> bool {
    let host_only = raw.trim().split(':').next().unwrap_or("").trim();
    if let Ok(std::net::IpAddr::V4(v4)) = host_only.parse::<std::net::IpAddr>() {
        let b = v4.octets();
        return b[0] == 100 && (64..=127).contains(&b[1]);
    }
    false
}

/// Wired direct-Ethernet / ICS (`192.168.137.x`) or APIPA link-local (`169.254.x.x`) peer.
fn is_wired_direct_host(raw: &str) -> bool {
    let host_only = raw.trim().split(':').next().unwrap_or("").trim();
    if let Ok(std::net::IpAddr::V4(v4)) = host_only.parse::<std::net::IpAddr>() {
        let b = v4.octets();
        return (b[0] == 192 && b[1] == 168 && b[2] == 137) || (b[0] == 169 && b[1] == 254);
    }
    false
}

fn is_verified_jstack_router(v: &Value) -> bool {
    matches!(
        v.get("router").and_then(Value::as_str),
        Some("rust") | Some("jstack-router") | Some("node")
    )
}

fn push_unique_host(raw: &str, out: &mut Vec<String>) {
    let t = raw.trim();
    if t.is_empty() || is_tailscale_cgnat_host(t) {
        return;
    }
    if !out.iter().any(|x| x == t) {
        out.push(t.to_string());
    }
}

fn push_host_entry(raw: &str, non_loopback: &mut Vec<String>, has_loopback: &mut bool) {
    let t = raw.trim();
    if t.is_empty() || is_tailscale_cgnat_host(t) {
        return;
    }
    let host_only = t.split(':').next().unwrap_or(t);
    if is_loopback_host(host_only) {
        *has_loopback = true;
        return;
    }
    if !non_loopback.iter().any(|x| x == t) {
        non_loopback.push(t.to_string());
    }
}

/// Automatic zero-setting endpoint priority derived from `oflo-config.json`:
/// - `role == "Cluster"` OR `cluster.enabled == true`: wired Ethernet (`192.168.137.x` / `169.254.x.x`)
///   and LAN cluster peers (`lanHost.ip`, `cluster.manualPeerIps`, `lastKnownLanHost.ip`) FIRST,
///   then loopback `127.0.0.1` fallback.
/// - Else if `role == "Client"` OR `networkLinkMode == "lan"` (with a LAN host): `lanHost.ip` /
///   `lastKnownLanHost.ip` FIRST, then loopback `127.0.0.1` fallback.
/// - Else (`Standalone` / `Host`): loopback `127.0.0.1` FIRST, then non-loopback fallbacks.
pub fn prioritize_hosts_from_oflo_json(
    oflo: Option<&Value>,
    jcfg_lan_hosts: &[String],
    extra_hosts: &[String],
) -> Vec<String> {
    let Some(oflo) = oflo else {
        let mut non_loopback = Vec::new();
        let mut has_loopback = false;
        for h in jcfg_lan_hosts.iter().chain(extra_hosts.iter()) {
            push_host_entry(h, &mut non_loopback, &mut has_loopback);
        }
        non_loopback.push("127.0.0.1".into());
        return non_loopback;
    };

    let role = oflo
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let cluster_enabled = oflo
        .get("cluster")
        .and_then(|c| c.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let network_link_mode = oflo
        .get("networkLinkMode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let lan_host_ip = oflo
        .get("lanHost")
        .and_then(|l| l.get("ip"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let last_known_ip = oflo
        .get("lastKnownLanHost")
        .and_then(|l| l.get("ip"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let legacy_lan_ip = oflo
        .get("lan")
        .and_then(|l| l.get("hostIp"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();

    let mut manual_peers: Vec<String> = Vec::new();
    if let Some(arr) = oflo
        .get("cluster")
        .and_then(|c| c.get("manualPeerIps"))
        .and_then(Value::as_array)
    {
        for item in arr {
            if let Some(s) = item.as_str() {
                let t = s.trim();
                if !t.is_empty() && !is_tailscale_cgnat_host(t) {
                    manual_peers.push(t.to_string());
                }
            }
        }
    }

    let is_cluster_mode = role == "cluster" || cluster_enabled;
    let has_configured_lan = !lan_host_ip.is_empty()
        || !last_known_ip.is_empty()
        || !legacy_lan_ip.is_empty();
    let is_lan_first_mode = role == "client"
        || (network_link_mode == "lan"
            && (has_configured_lan || (!matches!(role.as_str(), "standalone" | "host") && !jcfg_lan_hosts.is_empty())));

    let mut raw_candidates: Vec<String> = Vec::new();
    if !lan_host_ip.is_empty() {
        raw_candidates.push(lan_host_ip.to_string());
    }
    for p in &manual_peers {
        raw_candidates.push(p.clone());
    }
    if !last_known_ip.is_empty() {
        raw_candidates.push(last_known_ip.to_string());
    }
    if !legacy_lan_ip.is_empty() {
        raw_candidates.push(legacy_lan_ip.to_string());
    }
    for h in jcfg_lan_hosts.iter().chain(extra_hosts.iter()) {
        raw_candidates.push(h.clone());
    }

    let mut wired: Vec<String> = Vec::new();
    let mut lan: Vec<String> = Vec::new();
    for cand in &raw_candidates {
        let t = cand.trim();
        if t.is_empty() || is_tailscale_cgnat_host(t) {
            continue;
        }
        let host_only = t.split(':').next().unwrap_or(t);
        if is_loopback_host(host_only) {
            continue;
        }
        if is_wired_direct_host(t) {
            push_unique_host(t, &mut wired);
        } else {
            push_unique_host(t, &mut lan);
        }
    }

    let mut ordered = Vec::with_capacity(wired.len() + lan.len() + 1);
    if is_cluster_mode || is_lan_first_mode {
        for h in wired {
            push_unique_host(&h, &mut ordered);
        }
        for h in lan {
            push_unique_host(&h, &mut ordered);
        }
        ordered.push("127.0.0.1".into());
    } else {
        ordered.push("127.0.0.1".into());
        for h in wired {
            push_unique_host(&h, &mut ordered);
        }
        for h in lan {
            push_unique_host(&h, &mut ordered);
        }
    }
    ordered
}

pub fn configured_hosts() -> Vec<String> {
    let mut non_loopback = Vec::new();
    let mut has_loopback = false;

    if let Ok(env_hosts) = env::var("LOCAL_AIDE_HOSTS") {
        let trimmed = env_hosts.trim();
        if !trimmed.is_empty() {
            if trimmed.starts_with('[') {
                if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
                    for h in arr {
                        push_host_entry(&h, &mut non_loopback, &mut has_loopback);
                    }
                }
            } else {
                for h in trimmed.split(',') {
                    push_host_entry(h, &mut non_loopback, &mut has_loopback);
                }
            }
            if has_loopback {
                non_loopback.push("127.0.0.1".into());
            }
            if !non_loopback.is_empty() {
                return non_loopback;
            }
        }
    }

    let jcfg = cached_jstack_local_config();
    let mut extra_hosts = Vec::new();
    let cfg_path = user_home().join("local-aide").join("config.json");
    if let Ok(raw) = fs::read_to_string(cfg_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(arr) = v.get("hosts").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !is_tailscale_cgnat_host(s) {
                            extra_hosts.push(s.to_string());
                        }
                    }
                }
            }
        }
    }

    let oflo = load_oflo_config_json();
    prioritize_hosts_from_oflo_json(oflo, &jcfg.lan_hosts, &extra_hosts)
}

fn parse_host_port(entry: &str, default_port: u16) -> (String, u16) {
    if let Some((h, p)) = entry.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return (h.trim().to_string(), port);
        }
    }
    (entry.trim().to_string(), default_port)
}

fn parse_http_url(url: &str) -> Option<(String, u16)> {
    let rest = url.trim().trim_end_matches('/').strip_prefix("http://")?;
    let (hp, _) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = hp
        .rsplit_once(':')
        .and_then(|(h, p)| p.parse::<u16>().ok().map(|pn| (h.to_string(), pn)))
        .unwrap_or_else(|| (hp.to_string(), 80));
    if host.is_empty() {
        return None;
    }
    Some((host, port))
}

pub fn http_get_json_fast_timeouts(
    host: &str,
    port: u16,
    path: &str,
    connect_timeout_ms: u64,
    io_timeout_ms: u64,
    bearer: Option<&str>,
) -> Option<Value> {
    let connect_dur = Duration::from_millis(connect_timeout_ms.max(1));
    let io_dur = Duration::from_millis(io_timeout_ms.max(1));
    let trimmed_host = host.trim().trim_start_matches('[').trim_end_matches(']');
    let mut stream = if let Ok(ip) = trimmed_host.parse::<IpAddr>() {
        TcpStream::connect_timeout(&SocketAddr::new(ip, port), connect_dur).ok()?
    } else {
        let mut addrs: Vec<SocketAddr> = (trimmed_host, port).to_socket_addrs().ok()?.collect();
        // Prefer IPv4 addresses first so Windows `localhost` tries 127.0.0.1 before [::1]
        addrs.sort_by_key(|a| if a.is_ipv4() { 0u8 } else { 1u8 });
        let mut connected = None;
        for addr in addrs {
            if let Ok(s) = TcpStream::connect_timeout(&addr, connect_dur) {
                connected = Some(s);
                break;
            }
        }
        connected?
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(io_dur));
    let _ = stream.set_write_timeout(Some(io_dur));
    let mut req = format!("GET {path} HTTP/1.0\r\nHost: {host}:{port}\r\nConnection: close\r\n");
    if let Some(tok) = bearer {
        if !tok.is_empty() {
            req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
        }
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    while buf.len() < 256 * 1024 {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let (head, raw_body) = text.split_once("\r\n\r\n")?;
    let status_line = head.lines().next()?;
    if !status_line.contains(" 200") {
        return None;
    }
    let trimmed = raw_body.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    // Fallback: decode HTTP/1.1 chunked body if server forced chunked encoding
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            return serde_json::from_str::<Value>(&trimmed[start..=end]).ok();
        }
    }
    None
}

pub fn http_get_json_fast(
    host: &str,
    port: u16,
    path: &str,
    timeout_ms: u64,
    bearer: Option<&str>,
) -> Option<Value> {
    http_get_json_fast_timeouts(
        host,
        port,
        path,
        timeout_ms.min(LAN_CONNECT_TIMEOUT_MS),
        timeout_ms,
        bearer,
    )
}

fn parse_router_status_value(v: &Value, endpoint: String) -> RouterStatusFast {
    let router = v
        .get("router")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let locked = v.get("locked").and_then(Value::as_bool).unwrap_or(false);
    let lock_reason = v
        .get("lockReason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let backend_ready = v
        .get("backendReady")
        .or_else(|| v.get("backend_ready"))
        .or_else(|| v.get("backend").and_then(|b| b.get("ready")))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let circuit_open = v
        .get("circuitOpen")
        .or_else(|| v.get("circuit_open"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let slots_arr = v.get("slots").and_then(Value::as_array);
    let total_slots = v
        .get("totalSlots")
        .or_else(|| v.get("maxSlots"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .or_else(|| slots_arr.map(|a| a.len()))
        .unwrap_or(5);
    let free_slots = v
        .get("freeSlots")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .or_else(|| {
            slots_arr.map(|a| {
                a.iter()
                    .filter(|s| !s.get("busy").and_then(Value::as_bool).unwrap_or(false))
                    .count()
            })
        })
        .unwrap_or(if locked { 0 } else { total_slots });
    let slot_ctx_cap = v
        .get("slotCtxCap")
        .or_else(|| v.get("slot_ctx_cap"))
        .or_else(|| v.get("kvPerSlotTokens"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0 && n <= u32::MAX as u64)
        .map(|n| n as u32);

    RouterStatusFast {
        router,
        locked,
        lock_reason,
        backend_ready,
        circuit_open,
        free_slots,
        total_slots,
        slot_ctx_cap,
        endpoint,
    }
}

fn probe_endpoint_router_status(
    host: &str,
    port: u16,
    timeout_ms: u64,
    bearer: Option<&str>,
    strict_loopback_identity: bool,
) -> Option<RouterStatusFast> {
    let ep = format!("http://{host}:{port}");
    if is_loopback_host(host) && strict_loopback_identity {
        // Never allow an unrelated service on 127.0.0.1 to hijack: require /router/health identity!
        let health = http_get_json_fast(host, port, "/router/health", timeout_ms, bearer)?;
        if !is_verified_jstack_router(&health) {
            return None;
        }
        if let Some(st) = http_get_json_fast(host, port, "/router/status", timeout_ms, bearer) {
            if is_verified_jstack_router(&st) {
                return Some(parse_router_status_value(&st, ep));
            }
        }
        return Some(parse_router_status_value(&health, ep));
    }

    if let Some(st) = http_get_json_fast(host, port, "/router/status", timeout_ms, bearer) {
        return Some(parse_router_status_value(&st, ep));
    }
    if let Some(health) = http_get_json_fast(host, port, "/router/health", timeout_ms, bearer) {
        if is_verified_jstack_router(&health) {
            return Some(parse_router_status_value(&health, ep));
        }
    }
    None
}

fn read_cached_resolved_endpoint(state_dir: &Path) -> Option<Value> {
    let p = state_dir.join("resolved-endpoint.json");
    let raw = fs::read_to_string(&p).ok()?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    let now = now_unix_ms();
    if let Some(exp) = v.get("expiresAtMs").and_then(Value::as_i64) {
        if now >= exp {
            return None;
        }
    }
    let ts_ms = v
        .get("resolvedAtMs")
        .or_else(|| v.get("updatedAtMs"))
        .or_else(|| v.get("tsMs"))
        .and_then(Value::as_i64)
        .or_else(|| file_mtime_ms(&p))?;
    if now - ts_ms > RESOLVED_ENDPOINT_TTL_MS {
        return None;
    }
    Some(v)
}

fn read_configured_remote_token() -> Option<String> {
    let cfg_path = user_home().join("local-aide").join("config.json");
    let raw = fs::read_to_string(cfg_path).ok()?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    v.get("remoteToken")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn has_env_health_bypass() -> bool {
    let non_empty = |k: &str| {
        env::var(k)
            .ok()
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    };
    let is_one = |k: &str| env::var(k).map(|v| v == "1").unwrap_or(false);
    non_empty("LOCAL_AIDE_URL")
        || is_one("LOCAL_AIDE_FORCE_REMOTE")
        || is_one("LOCAL_AIDE_FORCE_CIRCUIT")
        || is_one("LOCAL_AIDE_FORCE_TRAINING")
        || non_empty("LOCAL_AIDE_FORCE_OFFLINE")
}

fn check_local_training_lock_for_state(state_dir: &Path) -> Option<String> {
    if env::var("LOCAL_AIDE_FORCE_TRAINING")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return Some("LoRA training is currently active on Oflo host (running: forced_test)".into());
    }
    if env::var("LOCAL_AIDE_IGNORE_TRAINING")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return None;
    }
    if let Some(lock) = check_local_training_lock_dir(state_dir) {
        return Some(lock);
    }
    let jcfg = cached_jstack_local_config();
    let train_root = env::var("LOCAL_AIDE_TRAINING_DIR").unwrap_or_else(|_| jcfg.lora_dir.clone());
    let local_train_state = Path::new(&train_root).join("state");
    if local_train_state.is_dir() && local_train_state != state_dir {
        if let Some(lock) = check_local_training_lock_dir(&local_train_state) {
            return Some(lock);
        }
    }
    None
}

pub fn read_router_health_cache(state_dir: &Path, now_ms: i64) -> Option<RouterHealthCacheRecord> {
    let path = state_dir.join(ROUTER_HEALTH_CACHE_FILE);
    let raw = fs::read_to_string(&path).ok()?;
    let rec: RouterHealthCacheRecord = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    let age_ms = now_ms - rec.checked_at_ms;
    let ttl = if rec.gpu_online {
        ROUTER_HEALTH_POSITIVE_TTL_MS
    } else {
        ROUTER_HEALTH_NEGATIVE_TTL_MS
    };
    if age_ms >= 0 && age_ms <= ttl {
        Some(rec)
    } else {
        None
    }
}

pub fn write_router_health_cache(state_dir: &Path, rec: &RouterHealthCacheRecord) {
    let path = state_dir.join(ROUTER_HEALTH_CACHE_FILE);
    if let Ok(text) = serde_json::to_string(rec) {
        let _ = write_atomic_file(&path, &text);
    }
}

fn cache_record_to_status(
    rec: &RouterHealthCacheRecord,
    local_training_lock: Option<String>,
    local_circuit_open: bool,
) -> Option<RouterStatusFast> {
    if !rec.gpu_online {
        return None;
    }
    let locked = rec.locked || local_training_lock.is_some();
    let lock_reason = local_training_lock.or_else(|| rec.lock_reason.clone());
    let circuit_open = rec.circuit_open || local_circuit_open;
    let free_slots = if locked { 0 } else { rec.free_slots };
    Some(RouterStatusFast {
        router: "cache".into(),
        locked,
        lock_reason,
        backend_ready: rec.backend_ready,
        circuit_open,
        free_slots,
        total_slots: rec.total_slots,
        slot_ctx_cap: rec.slot_ctx_cap,
        endpoint: rec.endpoint.clone(),
    })
}

fn probe_candidates_parallel(
    candidates: &[(String, u16, Option<String>, bool)],
) -> Option<RouterStatusFast> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        let (host, port, bearer, strict) = &candidates[0];
        if let Some(st) = probe_endpoint_router_status(
            host,
            *port,
            ROUTER_STATUS_TIMEOUT_MS,
            bearer.as_deref(),
            *strict,
        ) {
            return Some(st);
        }
        if !strict
            && http_get_json_fast(
                host,
                *port,
                "/api/tags",
                ROUTER_STATUS_TIMEOUT_MS,
                bearer.as_deref(),
            )
            .is_some()
        {
            return Some(RouterStatusFast {
                router: "ollama".into(),
                locked: false,
                lock_reason: None,
                backend_ready: true,
                circuit_open: false,
                free_slots: 5,
                total_slots: 5,
                slot_ctx_cap: None,
                endpoint: format!("http://{host}:{port}"),
            });
        }
        return None;
    }

    // Fast-path parallel probe returning on the first healthy endpoint (preferring index 0)
    // without blocking on dead/unreachable secondary NIC threads (+120ms latency win).
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Option<RouterStatusFast>)>();
    let total = candidates.len();
    for (idx, (host, port, bearer, strict)) in candidates.iter().enumerate() {
        let tx = tx.clone();
        let host = host.clone();
        let port = *port;
        let bearer = bearer.clone();
        let strict = *strict;
        std::thread::spawn(move || {
            let found = if let Some(st) = probe_endpoint_router_status(
                &host,
                port,
                ROUTER_STATUS_TIMEOUT_MS,
                bearer.as_deref(),
                strict,
            ) {
                Some(st)
            } else if !strict
                && http_get_json_fast(
                    &host,
                    port,
                    "/api/tags",
                    ROUTER_STATUS_TIMEOUT_MS,
                    bearer.as_deref(),
                )
                .is_some()
            {
                Some(RouterStatusFast {
                    router: "ollama".into(),
                    locked: false,
                    lock_reason: None,
                    backend_ready: true,
                    circuit_open: false,
                    free_slots: 5,
                    total_slots: 5,
                    slot_ctx_cap: None,
                    endpoint: format!("http://{host}:{port}"),
                })
            } else {
                None
            };
            let _ = tx.send((idx, found));
        });
    }
    drop(tx);

    let mut fallback: Option<(usize, RouterStatusFast)> = None;
    let mut received = 0usize;
    let deadline = std::time::Instant::now()
        + std::time::Duration::from_millis(ROUTER_STATUS_TIMEOUT_MS.saturating_add(50));
    while received < total {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            break;
        }
        match rx.recv_timeout(rem) {
            Ok((idx, Some(st))) => {
                if idx == 0 {
                    return Some(st);
                }
                if fallback.as_ref().is_none_or(|(best_i, _)| idx < *best_i) {
                    fallback = Some((idx, st));
                }
                // Brief 20ms grace window for index 0 if a secondary NIC responded first,
                // otherwise return immediately without waiting for dead NIC timeouts!
                let grace = std::time::Duration::from_millis(20);
                if let Ok((0, Some(primary))) = rx.recv_timeout(grace) {
                    return Some(primary);
                }
                return fallback.map(|(_, st)| st);
            }
            Ok((_, None)) => {
                received += 1;
            }
            Err(_) => break,
        }
    }
    fallback.map(|(_, st)| st)
}

pub fn fetch_router_status_fast_in(state_dir: &Path) -> Option<RouterStatusFast> {
    let tok = env::var("LOCAL_AIDE_TOKEN").ok();
    let bypass_cache = has_env_health_bypass();
    let local_circuit_open = check_circuit_breaker_reason_in(state_dir).is_some();
    let local_training_lock = check_local_training_lock_for_state(state_dir);

    // 1. Explicit LOCAL_AIDE_URL override (used by tests & cloud-gateway configs) — bypasses cache
    if let Ok(url) = env::var("LOCAL_AIDE_URL") {
        let u = url.trim().trim_end_matches('/');
        if !u.is_empty() {
            if let Some((host, port)) = parse_http_url(u) {
                let strict_loopback = is_loopback_host(&host) && port == 11434;
                if let Some(mut st) = probe_endpoint_router_status(
                    &host,
                    port,
                    ROUTER_STATUS_TIMEOUT_MS,
                    tok.as_deref(),
                    strict_loopback,
                ) {
                    if local_circuit_open {
                        st.circuit_open = true;
                    }
                    if let Some(lock) = local_training_lock {
                        st.locked = true;
                        st.free_slots = 0;
                        st.lock_reason = Some(lock);
                    }
                    return Some(st);
                }
                // Compatibility for lightweight unit-test stubs on ephemeral ports serving only /api/tags
                if !strict_loopback
                    && http_get_json_fast(
                        &host,
                        port,
                        "/api/tags",
                        ROUTER_STATUS_TIMEOUT_MS,
                        tok.as_deref(),
                    )
                    .is_some()
                {
                    let is_locked = local_training_lock.is_some();
                    return Some(RouterStatusFast {
                        router: "stub".into(),
                        locked: is_locked,
                        lock_reason: local_training_lock,
                        backend_ready: true,
                        circuit_open: local_circuit_open,
                        free_slots: if is_locked { 0 } else { 5 },
                        total_slots: 5,
                        slot_ctx_cap: None,
                        endpoint: u.to_string(),
                    });
                }
            }
            return None;
        }
    }

    // 2. Sub-2ms warm cache hit (<stateDir>/router-health-cache.json) with <0.1ms live local overrides
    let now_ms = now_unix_ms();
    if !bypass_cache {
        if let Some(rec) = read_router_health_cache(state_dir, now_ms) {
            return cache_record_to_status(&rec, local_training_lock, local_circuit_open);
        }
    }

    if env::var("LOCAL_AIDE_FORCE_REMOTE")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return None;
    }

    // 3. Shared state/resolved-endpoint.json (15s TTL — enables Rust HTTPS sharing!)
    let mut probed: Option<RouterStatusFast> = None;
    let mut resolved_http_cand: Option<(String, u16, Option<String>, bool)> = None;
    if let Some(cached) = read_cached_resolved_endpoint(state_dir) {
        let url_str = cached
            .get("ollamaBaseUrl")
            .or_else(|| cached.get("url"))
            .or_else(|| {
                cached
                    .get("endpoints")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|e| e.get("ollamaBaseUrl"))
            })
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let cached_tok = cached
            .get("token")
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| {
                cached
                    .get("headers")
                    .and_then(|h| h.get("Authorization").or_else(|| h.get("authorization")))
                    .and_then(Value::as_str)
                    .and_then(|a| a.strip_prefix("Bearer ").or_else(|| a.strip_prefix("bearer ")))
                    .map(String::from)
            })
            .or_else(|| tok.clone())
            .or_else(|| {
                if cached
                    .get("hasAuth")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    read_configured_remote_token()
                } else {
                    None
                }
            });

        if url_str.starts_with("https://") {
            let reachable = cached
                .get("reachable")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if reachable {
                probed = Some(parse_router_status_value(&cached, url_str.to_string()));
            }
        } else if let Some((host, port)) = parse_http_url(url_str) {
            let strict = is_loopback_host(&host);
            resolved_http_cand = Some((host, port, cached_tok, strict));
        }
    }

    // 4. Parallel probe across prioritized Cluster Ethernet / LAN / Loopback candidates (<=40ms connect)
    if probed.is_none() {
        let jcfg = cached_jstack_local_config();
        let default_port = env::var("LOCAL_AIDE_OLLAMA_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(jcfg.router_port);

        let mut candidates: Vec<(String, u16, Option<String>, bool)> = Vec::new();
        if let Some(rc) = resolved_http_cand {
            candidates.push(rc);
        }
        for raw_entry in configured_hosts() {
            let (host, port) = parse_host_port(&raw_entry, default_port);
            if !candidates.iter().any(|(h, p, _, _)| h == &host && *p == port) {
                let strict_loopback = is_loopback_host(&host);
                candidates.push((host, port, tok.clone(), strict_loopback));
            }
        }
        probed = probe_candidates_parallel(&candidates);
    }

    // Persist atomic router-health-cache.json on cache miss (positive 5s TTL / negative 3s TTL)
    if !bypass_cache && !is_test_isolated(env::var("LOCAL_AIDE_STATE_DIR").ok().as_deref()) {
        let cache_rec = match &probed {
            Some(st) => RouterHealthCacheRecord {
                checked_at_ms: now_unix_ms(),
                gpu_online: true,
                backend_ready: st.backend_ready,
                locked: st.locked,
                lock_reason: st.lock_reason.clone(),
                free_slots: st.free_slots,
                total_slots: st.total_slots,
                slot_ctx_cap: st.slot_ctx_cap,
                circuit_open: st.circuit_open,
                endpoint: st.endpoint.clone(),
            },
            None => RouterHealthCacheRecord {
                checked_at_ms: now_unix_ms(),
                gpu_online: false,
                backend_ready: false,
                locked: false,
                lock_reason: None,
                free_slots: 0,
                total_slots: 0,
                slot_ctx_cap: None,
                circuit_open: local_circuit_open,
                endpoint: String::new(),
            },
        };
        write_router_health_cache(state_dir, &cache_rec);
    }

    probed.map(|mut st| {
        if local_circuit_open {
            st.circuit_open = true;
        }
        if let Some(lock) = local_training_lock {
            st.locked = true;
            st.free_slots = 0;
            st.lock_reason = Some(lock);
        }
        st
    })
}

#[allow(dead_code)]
pub fn fetch_router_status_fast() -> Option<RouterStatusFast> {
    fetch_router_status_fast_in(&resolve_state_dir())
}

pub fn check_local_training_lock_dir(state_dir: &Path) -> Option<String> {
    let run_lock_path = state_dir.join("run-lock.json");
    if let Ok(raw) = fs::read_to_string(&run_lock_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            let pid = v.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
            if pid > 0 && is_pid_alive(pid) {
                return Some(format!(
                    "LoRA training is currently active on Oflo host (run-lock PID {pid})"
                ));
            }
        }
    }

    let status_path = state_dir.join("training-status.json");
    if let Ok(raw) = fs::read_to_string(&status_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            let st = v
                .get("state")
                .or_else(|| v.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("idle")
                .to_ascii_lowercase();
            if matches!(st.as_str(), "running" | "evaluating" | "training") {
                let pid = v.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
                let child_pid = v.get("childPid").and_then(Value::as_u64).unwrap_or(0) as u32;
                if (pid > 0 && is_pid_alive(pid)) || (child_pid > 0 && is_pid_alive(child_pid)) {
                    let stage = v.get("stage").and_then(Value::as_str).unwrap_or("");
                    let detail = if stage.is_empty() {
                        st
                    } else {
                        format!("{st}: {stage}")
                    };
                    return Some(format!(
                        "LoRA training is currently active on Oflo host ({detail})"
                    ));
                }
            }
        }
    }
    None
}

fn parse_monitor_stats_lock(snap: &Value) -> Option<String> {
    let ts = snap.get("trainingStatus");
    let st = ts
        .and_then(|t| t.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("idle")
        .trim()
        .to_ascii_lowercase();
    let stage = ts
        .and_then(|t| t.get("stage"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();

    let paused_for_query = snap.get("pausedForQuery").and_then(Value::as_bool)
        .or_else(|| ts.and_then(|t| t.get("pausedForQuery")).and_then(Value::as_bool))
        .unwrap_or(false)
        || st == "paused_for_query";
    let pid_alive = snap.get("pidAlive").and_then(Value::as_bool)
        .or_else(|| ts.and_then(|t| t.get("pidAlive")).and_then(Value::as_bool));
    let active_locked = snap.get("activeLocked").and_then(Value::as_bool)
        .or_else(|| ts.and_then(|t| t.get("activeLocked")).and_then(Value::as_bool));

    if paused_for_query && pid_alive != Some(true) {
        return None;
    }
    if let Some(locked) = active_locked {
        if !locked {
            return None;
        }
        let detail = if !stage.is_empty() {
            format!("{}: {stage}", if st.is_empty() || st == "idle" { "running" } else { st.as_str() })
        } else if !st.is_empty() && st != "idle" {
            st
        } else {
            "active".into()
        };
        return Some(format!("LoRA training is currently active on Oflo host ({detail})"));
    }
    if matches!(st.as_str(), "running" | "evaluating" | "training") && pid_alive != Some(false) {
        let detail = if stage.is_empty() { st } else { format!("{st}: {stage}") };
        return Some(format!("LoRA training is currently active on Oflo host ({detail})"));
    }
    None
}

fn get_local_ai_disabled_reason_with_train_dir(
    state_dir: &Path,
    local_train_state: Option<&Path>,
) -> Option<String> {
    if env::var("LOCAL_AIDE_FORCE_TRAINING").map(|v| v == "1").unwrap_or(false) {
        return Some("LoRA training is currently active on Oflo host (running: forced_test)".into());
    }
    if env::var("LOCAL_AIDE_IGNORE_TRAINING").map(|v| v == "1").unwrap_or(false) {
        return None;
    }

    // Fast path on local GPU host: OS-verified PID check on training state dir
    if let Some(train_state) = local_train_state {
        if train_state.is_dir() {
            return check_local_training_lock_dir(train_state);
        }
    }

    // Remote check via router /router/status first (authoritative PID-verified lock)
    if let Some(rs) = fetch_router_status_fast_in(state_dir) {
        if rs.locked {
            let reason = rs.lock_reason.unwrap_or_else(|| "lora_training_active".into());
            return Some(format!("LoRA training is currently active on Oflo host ({reason})"));
        }
        return None;
    }

    // A06-05: If router-health-cache has a fresh negative entry (GPU offline), skip uncached :11435/stats TCP probes!
    if !has_env_health_bypass() {
        if let Some(rec) = read_router_health_cache(state_dir, now_unix_ms()) {
            if !rec.gpu_online {
                return None;
            }
        }
    }

    // Fallback: Monitor :11435/stats (strictly PID-verified / activeLocked, never quiet hours)
    if env::var("LOCAL_AIDE_FORCE_REMOTE").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    let mon_port = cached_jstack_local_config().monitor_port;
    for raw_entry in configured_hosts() {
        let (host, _) = parse_host_port(&raw_entry, mon_port);
        let timeout = if is_loopback_host(&host) { 90 } else { ROUTER_STATUS_TIMEOUT_MS };
        if let Some(snap) = http_get_json_fast(&host, mon_port, "/stats", timeout, None) {
            return parse_monitor_stats_lock(&snap);
        }
    }
    None
}

pub fn get_local_ai_disabled_reason() -> Option<String> {
    let jcfg = cached_jstack_local_config();
    let train_root = env::var("LOCAL_AIDE_TRAINING_DIR").unwrap_or_else(|_| jcfg.lora_dir.clone());
    let local_train_state = Path::new(&train_root).join("state");
    let state_dir = resolve_state_dir();
    get_local_ai_disabled_reason_with_train_dir(&state_dir, Some(&local_train_state))
}

pub fn get_guard_bypass_reason() -> Option<String> {
    if let Some(r) = get_local_ai_disabled_reason() {
        return Some(r);
    }
    check_circuit_breaker_reason()
}

pub fn is_router_status_healthy(st: &RouterStatusFast) -> bool {
    !st.locked && st.backend_ready && st.free_slots > 0 && !st.circuit_open
}

#[allow(dead_code)]
pub fn is_ollama_reachable() -> bool {
    let state_dir = resolve_state_dir();
    if check_circuit_breaker_reason_in(&state_dir).is_some()
        || check_local_training_lock_for_state(&state_dir).is_some()
    {
        return false;
    }
    match fetch_router_status_fast_in(&state_dir) {
        Some(st) => is_router_status_healthy(&st),
        None => false,
    }
}

/// Converts a probed/stubbed `RouterStatusFast` plus local lock/circuit signals into `RuntimeHealth`.
pub fn runtime_health_from_status(
    status: Option<&RouterStatusFast>,
    local_training_locked: bool,
    local_circuit_open: bool,
) -> RuntimeHealth {
    match status {
        Some(st) => {
            let training_active = local_training_locked || st.locked;
            RuntimeHealth {
                gpu_online: true,
                training_active,
                free_slots: if training_active { 0 } else { st.free_slots },
                circuit_open: local_circuit_open || st.circuit_open,
                live_slot_ctx_cap: st.slot_ctx_cap,
                backend_ready: st.backend_ready,
            }
        }
        None => RuntimeHealth {
            gpu_online: false,
            training_active: local_training_locked,
            free_slots: 0,
            circuit_open: local_circuit_open,
            live_slot_ctx_cap: None,
            backend_ready: false,
        },
    }
}

/// Builds live `(RuntimeHealth, Option<RouterStatusFast>)` in a single probe/cache read so
/// callers never invoke `fetch_router_status_fast_in` twice per hook call.
pub fn build_live_runtime_health_and_status(
    state_dir: &Path,
) -> (RuntimeHealth, Option<RouterStatusFast>) {
    let local_circuit_open = check_circuit_breaker_reason_in(state_dir).is_some();
    let local_training_locked = check_local_training_lock_for_state(state_dir).is_some();
    let status = fetch_router_status_fast_in(state_dir);
    let health = runtime_health_from_status(status.as_ref(), local_training_locked, local_circuit_open);
    (health, status)
}

/// Builds live `RuntimeHealth` using `<0.1 ms` local circuit-breaker + training-lock checks
/// and `<2 ms` warm `router-health-cache.json` (with parallel `<= 40 ms` probe on miss).
#[allow(dead_code)]
pub fn build_live_runtime_health(state_dir: &Path) -> RuntimeHealth {
    build_live_runtime_health_and_status(state_dir).0
}

/// Loads real `ActiveModelSelection` + `SlotConfig` from `oflo-config.json` into
/// `ModelCapabilityProfile::from_config(...)`, falling back to `default_healthy_32k()` ONLY
/// when `oflo-config.json` is absent (while always honoring `live_slot_ctx_cap`).
pub fn load_model_capability_profile(
    state_dir: &Path,
    live_slot_ctx_cap: Option<u32>,
) -> ModelCapabilityProfile {
    if let Some(cfg) = load_oflo_config_for_state_cached(state_dir) {
        if !cfg.active_model.tag.trim().is_empty() || cfg.slots.kv_per_slot_tokens > 0 {
            return ModelCapabilityProfile::from_config(
                &cfg.active_model,
                &cfg.slots,
                live_slot_ctx_cap,
            );
        }
    }

    // Fallback: check default user state dir if caller passed an isolated dir without oflo-config.json
    let mut profile = ModelCapabilityProfile::default_healthy_32k();
    if let Some(live_cap) = live_slot_ctx_cap.filter(|&c| c > 0) {
        profile.effective_kv_tokens = profile.effective_kv_tokens.min(live_cap).max(512);
    }
    profile
}

pub fn check_and_record_optout(ev: &NormalizedEvent) -> bool {
    let state_dir = resolve_state_dir();
    let optout_dir = state_dir.join("optout");
    let key = crate::dialect::session_key(ev).unwrap_or_else(|| "global".into());
    let file = optout_dir.join(format!("{key}.optout"));

    if !ev.prompt.is_empty() {
        let trimmed = ev.prompt.trim_start();
        if trimmed.to_ascii_lowercase().starts_with("/local-aide") {
            let after = &trimmed["/local-aide".len()..];
            if after.is_empty()
                || after.starts_with(char::is_whitespace)
                || matches!(after.chars().next(), Some(',' | ':' | ';' | '!' | '?'))
            {
                let _ = fs::create_dir_all(&optout_dir);
                let _ = fs::write(&file, Utc::now().to_rfc3339());
                return true;
            }
        }
    }

    if let Some(mt) = file_mtime_ms(&file) {
        if now_unix_ms() - mt <= OPTOUT_TTL_MS {
            return true;
        }
        let _ = fs::remove_file(&file);
    }
    false
}

pub fn log_hook_block(hook: &str, platform: &str, tool: &str, target: &str, reason: &str) {
    if is_test_isolated(env::var("LOCAL_AIDE_STATE_DIR").ok().as_deref()) {
        return;
    }
    let path = resolve_state_dir().join("hook-blocks.jsonl");
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut t_end = target.len().min(160);
    while t_end > 0 && !target.is_char_boundary(t_end) {
        t_end -= 1;
    }
    let mut r_end = reason.len().min(200);
    while r_end > 0 && !reason.is_char_boundary(r_end) {
        r_end -= 1;
    }
    let rec = json!({
        "ts": Utc::now().to_rfc3339(),
        "hook": hook,
        "platform": platform,
        "tool": tool,
        "target": &target[..t_end],
        "reason": &reason[..r_end]
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{rec}");
    }
}

pub fn local_git_script_path() -> String {
    find_jstack_root()
        .join("local-aide")
        .join("scripts")
        .join("local-git.mjs")
        .to_string_lossy()
        .into_owned()
}

pub fn jexec_script_path() -> String {
    find_jstack_root()
        .join("hooks")
        .join("jexec.mjs")
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_check_verifies_live_and_dead_processes() {
        let me = std::process::id();
        assert!(is_pid_alive(me));
        assert!(!is_pid_alive(0));
        assert!(!is_pid_alive(999_999_991));
    }

    #[test]
    fn local_training_lock_dir_honors_pid_and_paused_for_query() {
        let tmp = env::temp_dir().join(format!("jstack-fast-trainlock-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let my_pid = std::process::id();

        // Dead PID in training-status.json -> NOT locked
        fs::write(
            tmp.join("training-status.json"),
            json!({ "state": "running", "pid": 999_999_991u32 }).to_string(),
        )
        .unwrap();
        assert!(check_local_training_lock_dir(&tmp).is_none());

        // Live PID in training-status.json -> locked
        fs::write(
            tmp.join("training-status.json"),
            json!({ "state": "running", "stage": "train_lora", "pid": my_pid }).to_string(),
        )
        .unwrap();
        assert!(check_local_training_lock_dir(&tmp).is_some());

        // paused_for_query -> NOT locked
        fs::write(
            tmp.join("training-status.json"),
            json!({ "state": "paused_for_query", "continuousEnabled": true, "pid": 0 }).to_string(),
        )
        .unwrap();
        assert!(check_local_training_lock_dir(&tmp).is_none());

        // Live PID in run-lock.json -> locked
        fs::write(tmp.join("run-lock.json"), json!({ "pid": my_pid }).to_string()).unwrap();
        assert!(check_local_training_lock_dir(&tmp).is_some());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn router_identity_rejects_bare_ollama() {
        assert!(!is_verified_jstack_router(&json!({ "models": [] })));
        assert!(!is_verified_jstack_router(&json!({ "ok": true })));
        assert!(is_verified_jstack_router(&json!({ "ok": true, "router": "rust" })));
        assert!(is_verified_jstack_router(&json!({ "ok": true, "router": "node" })));
    }

    #[test]
    fn monitor_stats_lock_reads_top_level_fields() {
        // Stale trainingStatus.state="running" while top-level activeLocked=false & pidAlive=false -> NOT locked
        let stale = json!({
            "activeLocked": false,
            "pidAlive": false,
            "pausedForQuery": false,
            "trainingStatus": { "state": "running", "stage": "train_lora" }
        });
        assert!(parse_monitor_stats_lock(&stale).is_none());

        // Top-level pausedForQuery=true -> NOT locked
        let paused = json!({
            "activeLocked": false,
            "pidAlive": false,
            "pausedForQuery": true,
            "trainingStatus": { "state": "running", "stage": "train_lora" }
        });
        assert!(parse_monitor_stats_lock(&paused).is_none());

        // Top-level activeLocked=true & pidAlive=true -> locked
        let active = json!({
            "activeLocked": true,
            "pidAlive": true,
            "pausedForQuery": false,
            "trainingStatus": { "state": "running", "stage": "train_lora" }
        });
        assert!(parse_monitor_stats_lock(&active).unwrap().contains("train_lora"));
    }

    #[test]
    fn default_config_uses_loopback_and_rejects_tailscale_cgnat() {
        let def = JStackLocalConfig::default();
        assert_eq!(def.lan_hosts, vec!["127.0.0.1".to_string()]);
        assert!(def.tailscale_host.is_none());
        assert!(is_tailscale_cgnat_host("100.64.0.1"));
        assert!(is_tailscale_cgnat_host("100.127.255.254:11434"));
        assert!(!is_tailscale_cgnat_host("192.168.1.20"));
        assert!(!is_tailscale_cgnat_host("10.0.0.5"));
        assert!(!is_tailscale_cgnat_host("127.0.0.1"));
    }

    #[test]
    fn cluster_ethernet_and_lan_endpoint_priority_rules() {
        // 1. Role == Cluster: wired 192.168.137.x / 169.254.x.x FIRST, then LAN host, then loopback; CGNAT rejected
        let cluster_cfg = json!({
            "role": "Cluster",
            "lanHost": { "ip": "192.168.1.50" },
            "cluster": {
                "enabled": true,
                "manualPeerIps": ["100.88.1.2", "192.168.137.2", "169.254.10.5"]
            }
        });
        let hosts = prioritize_hosts_from_oflo_json(Some(&cluster_cfg), &[], &[]);
        assert_eq!(
            hosts,
            vec!["192.168.137.2", "169.254.10.5", "192.168.1.50", "127.0.0.1"]
        );

        // 2. cluster.enabled == true even with Host role -> wired/LAN cluster first, loopback fallback
        let cluster_flag = json!({
            "role": "Host",
            "cluster": { "enabled": true, "manualPeerIps": ["192.168.137.9"] }
        });
        let hosts_flag = prioritize_hosts_from_oflo_json(Some(&cluster_flag), &[], &[]);
        assert_eq!(hosts_flag, vec!["192.168.137.9", "127.0.0.1"]);

        // 3. Role == Client -> lanHost / lastKnownLanHost first, then loopback
        let client_cfg = json!({
            "role": "Client",
            "lanHost": { "ip": "192.168.1.40" },
            "lastKnownLanHost": { "ip": "192.168.1.41" }
        });
        let hosts_client = prioritize_hosts_from_oflo_json(Some(&client_cfg), &[], &[]);
        assert_eq!(hosts_client, vec!["192.168.1.40", "192.168.1.41", "127.0.0.1"]);

        // 4. networkLinkMode == "lan" with lanHost -> LAN first, then loopback
        let lan_mode = json!({
            "role": "Standalone",
            "networkLinkMode": "lan",
            "lastKnownLanHost": { "ip": "10.0.0.12" }
        });
        let hosts_lan = prioritize_hosts_from_oflo_json(Some(&lan_mode), &[], &[]);
        assert_eq!(hosts_lan, vec!["10.0.0.12", "127.0.0.1"]);

        // 5. Standalone without LAN mode/host -> loopback 127.0.0.1 FIRST
        let standalone = json!({
            "role": "Standalone",
            "networkLinkMode": "local"
        });
        let hosts_local =
            prioritize_hosts_from_oflo_json(Some(&standalone), &["192.168.1.99".into()], &[]);
        assert_eq!(hosts_local, vec!["127.0.0.1", "192.168.1.99"]);
    }

    #[test]
    fn circuit_breaker_checks_open_until_ms_strictly_not_last_error() {
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-cb-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::create_dir_all(&tmp);
        let cb_path = tmp.join("circuit-breaker.json");

        // Stale lastError with openUntilMs == 0 -> NOT open!
        fs::write(
            &cb_path,
            json!({ "openUntilMs": 0, "lastError": "previous timeout" }).to_string(),
        )
        .unwrap();
        assert!(check_circuit_breaker_reason_in(&tmp).is_none());

        // Expired openUntilMs < now -> NOT open!
        let past = now_unix_ms() - 5_000;
        fs::write(
            &cb_path,
            json!({ "openUntilMs": past, "lastError": "expired error" }).to_string(),
        )
        .unwrap();
        assert!(check_circuit_breaker_reason_in(&tmp).is_none());

        // Future openUntilMs > now -> OPEN!
        let future = now_unix_ms() + 30_000;
        fs::write(
            &cb_path,
            json!({ "openUntilMs": future, "lastError": "backend 503" }).to_string(),
        )
        .unwrap();
        let reason = check_circuit_breaker_reason_in(&tmp).expect("expected open circuit breaker");
        assert!(reason.contains("backend 503"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn router_health_cache_ttls_and_no_hardcoded_131072() {
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-hcache-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::create_dir_all(&tmp);

        // parse_router_status_value must NOT hardcode 131072 when slotCtxCap is absent
        let st_missing = parse_router_status_value(
            &json!({ "router": "rust", "locked": false, "freeSlots": 2, "totalSlots": 4, "backendReady": false }),
            "http://127.0.0.1:11434".into(),
        );
        assert_eq!(st_missing.slot_ctx_cap, None);
        assert!(!st_missing.backend_ready);
        let h_not_ready = runtime_health_from_status(Some(&st_missing), false, false);
        assert!(!h_not_ready.gpu_available());

        // Positive cache TTL = 5,000 ms
        let now = now_unix_ms();
        let pos = RouterHealthCacheRecord {
            checked_at_ms: now,
            gpu_online: true,
            backend_ready: true,
            locked: false,
            lock_reason: None,
            free_slots: 3,
            total_slots: 4,
            slot_ctx_cap: Some(4096),
            circuit_open: false,
            endpoint: "http://192.168.137.2:11434".into(),
        };
        write_router_health_cache(&tmp, &pos);
        assert!(read_router_health_cache(&tmp, now + 4_999).is_some());
        assert!(read_router_health_cache(&tmp, now + 5_001).is_none());

        // Negative cache TTL = 3,000 ms
        let neg = RouterHealthCacheRecord {
            checked_at_ms: now,
            gpu_online: false,
            backend_ready: false,
            locked: false,
            lock_reason: None,
            free_slots: 0,
            total_slots: 0,
            slot_ctx_cap: None,
            circuit_open: false,
            endpoint: String::new(),
        };
        write_router_health_cache(&tmp, &neg);
        assert!(read_router_health_cache(&tmp, now + 2_999).is_some());
        assert!(read_router_health_cache(&tmp, now + 3_001).is_none());

        // load_model_capability_profile honors live_slot_ctx_cap = 4096 even when config missing
        let prof = load_model_capability_profile(&tmp, Some(4096));
        assert_eq!(prof.effective_kv_tokens, 4096);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn negative_health_cache_skips_monitor_probe_and_ipv4_localhost_connects() {
        use std::net::TcpListener;

        // A06-05: Fresh negative router-health-cache entry returns None immediately without blocking on :11435/stats
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-neg-cache-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::create_dir_all(&tmp);
        write_router_health_cache(
            &tmp,
            &RouterHealthCacheRecord {
                checked_at_ms: now_unix_ms(),
                gpu_online: false,
                backend_ready: false,
                locked: false,
                lock_reason: None,
                free_slots: 0,
                total_slots: 0,
                slot_ctx_cap: None,
                circuit_open: false,
                endpoint: String::new(),
            },
        );
        let t0 = std::time::Instant::now();
        let res = get_local_ai_disabled_reason_with_train_dir(&tmp, None);
        assert!(res.is_none());
        assert!(
            t0.elapsed().as_millis() < 25,
            "fresh negative cache must skip blocking :11435/stats probes, took {:?}",
            t0.elapsed()
        );

        // A06-10: http_get_json_fast_timeouts fast-paths IpAddr and prefers IPv4 for `localhost`
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(
                        b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true}",
                    );
                }
            }
        });

        let v_ip = http_get_json_fast_timeouts("127.0.0.1", port, "/ping", 150, 150, None);
        assert_eq!(v_ip.as_ref().and_then(|v| v.get("ok")).and_then(Value::as_bool), Some(true));
        let v_host = http_get_json_fast_timeouts("localhost", port, "/ping", 150, 150, None);
        assert_eq!(v_host.as_ref().and_then(|v| v.get("ok")).and_then(Value::as_bool), Some(true));
        let _ = handle.join();

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn oflo_config_cache_reloads_when_file_changes() {
        let tmp = env::temp_dir().join(format!("jstack-fast-cfgcache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let cfg_path = tmp.join("oflo-config.json");
        fs::write(
            &cfg_path,
            r#"{ "schemaVersion": 2, "routing": { "mode": "low" } }"#,
        )
        .unwrap();
        let first = load_routing_config(&tmp);
        assert_eq!(first.mode, oflo_core::RoutingMode::Low);

        fs::write(
            &cfg_path,
            r#"{ "schemaVersion": 2, "routing": { "mode": "aggressive" } }"#,
        )
        .unwrap();
        let second = load_routing_config(&tmp);
        assert_eq!(
            second.mode,
            oflo_core::RoutingMode::Aggressive,
            "cached oflo-config.json must reload after the file changes"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
