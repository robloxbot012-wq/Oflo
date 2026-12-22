use crate::dialect::{find_jstack_root, NormalizedEvent};
use chrono::Utc;
use oflo_core::{OfloConfigStore, RoutingConfig, RoutingMode};
use serde_json::{json, Value};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const OPTOUT_TTL_MS: i64 = 2 * 60 * 60 * 1000;
pub const RESOLVED_ENDPOINT_TTL_MS: i64 = 15 * 1000;
pub const ROUTER_STATUS_TIMEOUT_MS: u64 = 150;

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
            monitor_port: 11435,
            model: "qwen4-35b-a3b:iq4xs".into(),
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
    pub free_slots: usize,
    pub total_slots: usize,
    pub slot_ctx_cap: u64,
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

fn load_oflo_config_json() -> Option<Value> {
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
}

pub fn load_jstack_local_config() -> JStackLocalConfig {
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
                if let Some(ts) = la.get("tailscaleHost").and_then(Value::as_str).map(str::trim) {
                    if !ts.is_empty() {
                        out.tailscale_host = Some(ts.to_string());
                    }
                }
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
        let role = oflo
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let host_ip = oflo
            .get("lanHost")
            .and_then(|l| l.get("ip"))
            .or_else(|| oflo.get("lastKnownLanHost").and_then(|l| l.get("ip")))
            .or_else(|| oflo.get("lan").and_then(|l| l.get("hostIp")))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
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
        let mut hosts = Vec::new();
        if role == "client" && !host_ip.is_empty() && !is_tailscale_cgnat_host(host_ip) {
            hosts.push(host_ip.to_string());
        }
        for existing in &out.lan_hosts {
            if !is_loopback_host(existing)
                && !is_tailscale_cgnat_host(existing)
                && !hosts.iter().any(|h| h == existing)
            {
                hosts.push(existing.clone());
            }
        }
        hosts.push("127.0.0.1".to_string());
        out.lan_hosts = hosts;
    }

    out
}

pub fn resolve_node_exe() -> String {
    if let Ok(n) = env::var("JSTACK_NODE_EXE") {
        let t = n.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let cfg = load_jstack_local_config();
    if cfg.node != "node" && Path::new(&cfg.node).is_file() {
        return cfg.node;
    }
    "node".into()
}

pub fn resolve_state_dir() -> PathBuf {
    if let Ok(d) = env::var("LOCAL_AIDE_STATE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    if env::var("LOCAL_AIDE_TEST").map(|v| v == "1").unwrap_or(false) {
        return user_home().join("local-aide").join("state");
    }
    let cfg = load_jstack_local_config();
    if let Some(sd) = cfg.state_dir {
        return sd;
    }
    user_home().join("local-aide").join("state")
}

/// Pure in-process (<1 ms, zero network I/O) loader for `RoutingConfig` from
/// `<stateDir>/oflo-config.json`, honoring `OFLO_ROUTING_MODE` env override for fast testing.
pub fn load_routing_config(state_dir: &Path) -> RoutingConfig {
    let mut cfg = OfloConfigStore::new(state_dir, None).load().routing;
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

pub fn check_circuit_breaker_reason() -> Option<String> {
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
        .unwrap_or_else(|| resolve_state_dir().join("circuit-breaker.json"));
    let raw = fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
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

fn is_verified_jstack_router(v: &Value) -> bool {
    matches!(
        v.get("router").and_then(Value::as_str),
        Some("rust") | Some("node")
    )
}

fn push_host_entry(raw: &str, non_loopback: &mut Vec<String>, has_loopback: &mut bool) {
    let t = raw.trim();
    if t.is_empty() {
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

    if let Some(oflo) = load_oflo_config_json() {
        let role = oflo
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let host_ip = oflo
            .get("lanHost")
            .and_then(|l| l.get("ip"))
            .or_else(|| oflo.get("lastKnownLanHost").and_then(|l| l.get("ip")))
            .or_else(|| oflo.get("lan").and_then(|l| l.get("hostIp")))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if role == "client" && !host_ip.is_empty() && !is_tailscale_cgnat_host(host_ip) {
            push_host_entry(host_ip, &mut non_loopback, &mut has_loopback);
        }
        // Preserve valid LAN routes from jstack.local.json and local-aide/config.json (never Tailscale)
        let jcfg = load_jstack_local_config();
        for h in &jcfg.lan_hosts {
            if !is_tailscale_cgnat_host(h) {
                push_host_entry(h, &mut non_loopback, &mut has_loopback);
            }
        }
        let cfg_path = user_home().join("local-aide").join("config.json");
        if let Ok(raw) = fs::read_to_string(cfg_path) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                if let Some(arr) = v.get("hosts").and_then(Value::as_array) {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if !is_tailscale_cgnat_host(s) {
                                push_host_entry(s, &mut non_loopback, &mut has_loopback);
                            }
                        }
                    }
                }
            }
        }
        non_loopback.push("127.0.0.1".into());
        return non_loopback;
    }

    let jcfg = load_jstack_local_config();
    for h in &jcfg.lan_hosts {
        if !is_tailscale_cgnat_host(h) {
            push_host_entry(h, &mut non_loopback, &mut has_loopback);
        }
    }

    let cfg_path = user_home().join("local-aide").join("config.json");
    if let Ok(raw) = fs::read_to_string(cfg_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(arr) = v.get("hosts").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !is_tailscale_cgnat_host(s) {
                            push_host_entry(s, &mut non_loopback, &mut has_loopback);
                        }
                    }
                }
            }
        }
    }

    // Always keep 127.0.0.1 LAST and strictly gated by /router/health identity verification
    non_loopback.push("127.0.0.1".into());
    non_loopback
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

pub fn http_get_json_fast(
    host: &str,
    port: u16,
    path: &str,
    timeout_ms: u64,
    bearer: Option<&str>,
) -> Option<Value> {
    let addr_str = format!("{host}:{port}");
    let addrs: Vec<SocketAddr> = addr_str.to_socket_addrs().ok()?.collect();
    let addr = *addrs.first()?;
    let dur = Duration::from_millis(timeout_ms);
    let mut stream = TcpStream::connect_timeout(&addr, dur).ok()?;
    let _ = stream.set_read_timeout(Some(dur));
    let _ = stream.set_write_timeout(Some(dur));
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
        .and_then(Value::as_u64)
        .unwrap_or(131072);

    RouterStatusFast {
        router,
        locked,
        lock_reason,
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
        // Never allow bare Main PC ollama.exe on 127.0.0.1 to hijack: require /router/health identity!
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

fn read_cached_resolved_endpoint() -> Option<Value> {
    let p = resolve_state_dir().join("resolved-endpoint.json");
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

pub fn fetch_router_status_fast() -> Option<RouterStatusFast> {
    let tok = env::var("LOCAL_AIDE_TOKEN").ok();

    // 1. Explicit LOCAL_AIDE_URL override (used by tests & cloud-gateway configs)
    if let Ok(url) = env::var("LOCAL_AIDE_URL") {
        let u = url.trim().trim_end_matches('/');
        if !u.is_empty() {
            if let Some((host, port)) = parse_http_url(u) {
                let strict_loopback = is_loopback_host(&host) && port == 11434;
                if let Some(st) = probe_endpoint_router_status(
                    &host,
                    port,
                    ROUTER_STATUS_TIMEOUT_MS,
                    tok.as_deref(),
                    strict_loopback,
                ) {
                    return Some(st);
                }
                // Compatibility for lightweight unit-test stubs on ephemeral ports serving only /api/tags
                if !strict_loopback
                    && http_get_json_fast(&host, port, "/api/tags", ROUTER_STATUS_TIMEOUT_MS, tok.as_deref()).is_some()
                {
                    return Some(RouterStatusFast {
                        router: "stub".into(),
                        locked: false,
                        lock_reason: None,
                        free_slots: 5,
                        total_slots: 5,
                        slot_ctx_cap: 131072,
                        endpoint: u.to_string(),
                    });
                }
            }
            return None;
        }
    }

    // 2. Shared state/resolved-endpoint.json (15s TTL — enables Rust HTTPS sharing!)
    if let Some(cached) = read_cached_resolved_endpoint() {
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
                if cached.get("hasAuth").and_then(Value::as_bool).unwrap_or(false) {
                    read_configured_remote_token()
                } else {
                    None
                }
            });

        if url_str.starts_with("https://") {
            let reachable = cached.get("reachable").and_then(Value::as_bool).unwrap_or(true);
            if reachable {
                return Some(parse_router_status_value(&cached, url_str.to_string()));
            }
            return None;
        }
        if let Some((host, port)) = parse_http_url(url_str) {
            let strict = is_loopback_host(&host);
            if let Some(st) = probe_endpoint_router_status(
                &host,
                port,
                ROUTER_STATUS_TIMEOUT_MS,
                cached_tok.as_deref(),
                strict,
            ) {
                return Some(st);
            }
        }
    }

    if env::var("LOCAL_AIDE_FORCE_REMOTE").map(|v| v == "1").unwrap_or(false) {
        return None;
    }

    // 3. Direct LAN -> Tailscale -> verified localhost probe (150ms budget per hop)
    let jcfg = load_jstack_local_config();
    let default_port = env::var("LOCAL_AIDE_OLLAMA_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(jcfg.router_port);

    for raw_entry in configured_hosts() {
        let (host, port) = parse_host_port(&raw_entry, default_port);
        let strict_loopback = is_loopback_host(&host);
        let timeout = if strict_loopback { 90 } else { ROUTER_STATUS_TIMEOUT_MS };
        if let Some(st) = probe_endpoint_router_status(&host, port, timeout, None, strict_loopback) {
            return Some(st);
        }
        // Fallback for remote non-loopback Ollama mode (never on 127.0.0.1!)
        if !strict_loopback
            && http_get_json_fast(&host, port, "/api/tags", timeout, None).is_some()
        {
            return Some(RouterStatusFast {
                router: "ollama".into(),
                locked: false,
                lock_reason: None,
                free_slots: 5,
                total_slots: 5,
                slot_ctx_cap: 131072,
                endpoint: format!("http://{host}:{port}"),
            });
        }
    }
    None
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

pub fn get_local_ai_disabled_reason() -> Option<String> {
    if env::var("LOCAL_AIDE_FORCE_TRAINING").map(|v| v == "1").unwrap_or(false) {
        return Some("LoRA training is currently active on Oflo host (running: forced_test)".into());
    }
    if env::var("LOCAL_AIDE_IGNORE_TRAINING").map(|v| v == "1").unwrap_or(false) {
        return None;
    }

    // Fast path on local GPU host: OS-verified PID check on training state dir
    let jcfg = load_jstack_local_config();
    let train_root = env::var("LOCAL_AIDE_TRAINING_DIR").unwrap_or(jcfg.lora_dir);
    let local_train_state = Path::new(&train_root).join("state");
    if local_train_state.is_dir() {
        return check_local_training_lock_dir(&local_train_state);
    }

    // Remote check via router /router/status first (authoritative PID-verified lock)
    if let Some(rs) = fetch_router_status_fast() {
        if rs.locked {
            let reason = rs.lock_reason.unwrap_or_else(|| "lora_training_active".into());
            return Some(format!("LoRA training is currently active on Oflo host ({reason})"));
        }
        return None;
    }

    // Fallback: Monitor :11435/stats (strictly PID-verified / activeLocked, never quiet hours)
    if env::var("LOCAL_AIDE_FORCE_REMOTE").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    let mon_port = jcfg.monitor_port;
    for raw_entry in configured_hosts() {
        let (host, _) = parse_host_port(&raw_entry, mon_port);
        let timeout = if is_loopback_host(&host) { 90 } else { ROUTER_STATUS_TIMEOUT_MS };
        if let Some(snap) = http_get_json_fast(&host, mon_port, "/stats", timeout, None) {
            return parse_monitor_stats_lock(&snap);
        }
    }
    None
}

pub fn get_guard_bypass_reason() -> Option<String> {
    if let Some(r) = get_local_ai_disabled_reason() {
        return Some(r);
    }
    check_circuit_breaker_reason()
}

pub fn is_ollama_reachable() -> bool {
    match fetch_router_status_fast() {
        Some(st) => !st.locked,
        None => false,
    }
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
}
