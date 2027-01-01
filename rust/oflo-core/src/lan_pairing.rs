use crate::config::{write_atomic, OfloConfigStore};
use crate::lan_policy;
use crate::models::{ActivePinInfo, PairClaimResponse, PairStartResponse, PairedClientRecord};
use chrono::{DateTime, Duration, Utc};
use rand::Rng;
use rustc_hash::FxHashMap;
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const PIN_TTL_SECS: i64 = 300;
pub const MAX_ATTEMPTS_PER_IP_PER_WINDOW: usize = 5;
pub const RATE_LIMIT_WINDOW_SECS: i64 = 60;
pub const MAX_TOTAL_FAILED_CLAIMS: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairClaimOutcome {
    Success,
    ForbiddenIp,
    RateLimited,
    NoActivePin,
    PinExpired,
    InvalidPin,
    PinRevoked,
}

#[derive(Debug, Clone)]
pub struct PairClaimResult {
    pub outcome: PairClaimOutcome,
    pub status_code: u16,
    pub error: String,
    pub response: Option<PairClaimResponse>,
    pub paired_client: Option<PairedClientRecord>,
    pub retry_after_seconds: Option<u64>,
}

struct PairingState {
    active_pin: Option<String>,
    pin_expires_at: Option<DateTime<Utc>>,
    failed_claim_count: u32,
    ip_attempt_windows: FxHashMap<String, VecDeque<DateTime<Utc>>>,
    paired_clients: Vec<PairedClientRecord>,
    revoked_client_ips: HashSet<String>,
}

/// Manages Host-side LAN pairing PIN lifecycle:
/// - CSPRNG 6-digit PIN (`OsRng`)
/// - 5-minute TTL
/// - Constant-time byte comparison
/// - Single-use immediate burn on success
/// - Per-IP sliding window 5 attempts / 60s -> HTTP 429 (`Retry-After`)
/// - 5 total failed attempts -> global PIN revocation
/// - DPAPI-backed 256-bit Bearer token issuance & rotation
pub struct LanPairingManager {
    config_store: Arc<OfloConfigStore>,
    paired_clients_path: PathBuf,
    revoked_clients_path: PathBuf,
    state: Mutex<PairingState>,
}

impl LanPairingManager {
    pub fn new(config_store: Arc<OfloConfigStore>) -> Self {
        let paired_clients_path = config_store.state_dir().join("paired-clients.json");
        let revoked_clients_path = config_store.state_dir().join("revoked-clients.json");
        let paired_clients = load_paired_clients(&paired_clients_path);
        let revoked_client_ips = load_revoked_client_ips(&revoked_clients_path);
        Self {
            config_store,
            paired_clients_path,
            revoked_clients_path,
            state: Mutex::new(PairingState {
                active_pin: None,
                pin_expires_at: None,
                failed_claim_count: 0,
                ip_attempt_windows: FxHashMap::default(),
                paired_clients,
                revoked_client_ips,
            }),
        }
    }

    pub fn is_pairing_open(&self) -> bool {
        self.is_pairing_open_at(Utc::now())
    }

    pub fn is_pairing_open_at(&self, now: DateTime<Utc>) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        expire_pin_if_needed(&mut st, now);
        st.active_pin.is_some()
    }

    pub fn get_active_pin_info(&self) -> ActivePinInfo {
        self.get_active_pin_info_at(Utc::now())
    }

    pub fn get_active_pin_info_at(&self, now: DateTime<Utc>) -> ActivePinInfo {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        expire_pin_if_needed(&mut st, now);
        let cfg = self.config_store.load();
        let lan_ips = if crate::config::allows_wired_link_local(&cfg) {
            let eff_mode = if cfg.cluster.transport_mode.allows_wired_link_local() {
                cfg.cluster.transport_mode
            } else {
                crate::cluster::models::ClusterTransportMode::Auto
            };
            lan_policy::get_local_cluster_ips(eff_mode, cfg.cluster.preferred_nic_name.as_deref())
        } else {
            lan_policy::get_local_lan_ips()
        };
        match &st.active_pin {
            Some(pin) => ActivePinInfo {
                active: true,
                pin: pin.clone(),
                expires_at_utc: st.pin_expires_at,
                remaining_attempts: MAX_TOTAL_FAILED_CLAIMS.saturating_sub(st.failed_claim_count),
                lan_ips,
            },
            None => ActivePinInfo {
                active: false,
                pin: String::new(),
                expires_at_utc: None,
                remaining_attempts: 0,
                lan_ips,
            },
        }
    }

    pub fn start_pairing(&self, router_port: u16, monitor_port: u16) -> PairStartResponse {
        self.start_pairing_at(router_port, monitor_port, Utc::now())
    }

    pub fn start_pairing_at(
        &self,
        router_port: u16,
        monitor_port: u16,
        now: DateTime<Utc>,
    ) -> PairStartResponse {
        let pin_num: u32 = rand::rngs::OsRng.gen_range(0..1_000_000);
        let pin = format!("{pin_num:06}");
        let expires_at = now + Duration::seconds(PIN_TTL_SECS);
        let _cfg = self.config_store.load();

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_pin = Some(pin.clone());
            st.pin_expires_at = Some(expires_at);
            st.failed_claim_count = 0;
        }

        let cfg = self.config_store.load();
        let lan_ips = if crate::config::allows_wired_link_local(&cfg) {
            let eff_mode = if cfg.cluster.transport_mode.allows_wired_link_local() {
                cfg.cluster.transport_mode
            } else {
                crate::cluster::models::ClusterTransportMode::Auto
            };
            lan_policy::get_local_cluster_ips(eff_mode, cfg.cluster.preferred_nic_name.as_deref())
        } else {
            lan_policy::get_local_lan_ips()
        };

        PairStartResponse {
            pin,
            expires_at_utc: expires_at,
            lan_ips,
            host_name: cfg.machine_name,
            monitor_port: if monitor_port > 0 {
                monitor_port
            } else {
                11435
            },
            router_port: if router_port > 0 { router_port } else { 11434 },
        }
    }

    pub fn cancel_pairing(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_pin = None;
        st.pin_expires_at = None;
        st.failed_claim_count = 0;
    }

    pub fn claim_pin(
        &self,
        remote_ip: IpAddr,
        submitted_pin: &str,
        client_name: &str,
        router_port: u16,
        monitor_port: u16,
    ) -> PairClaimResult {
        self.claim_pin_at(
            remote_ip,
            submitted_pin,
            client_name,
            router_port,
            monitor_port,
            Utc::now(),
        )
    }

    pub fn claim_pin_at(
        &self,
        remote_ip: IpAddr,
        submitted_pin: &str,
        client_name: &str,
        router_port: u16,
        monitor_port: u16,
        now: DateTime<Utc>,
    ) -> PairClaimResult {
        let norm_ip = lan_policy::normalize_ip(remote_ip);
        let cfg_for_policy = self.config_store.load();
        let allow_wired_ll = crate::config::allows_wired_link_local(&cfg_for_policy);
        let ip_allowed = lan_policy::is_trusted_lan_or_loopback(norm_ip)
            || (allow_wired_ll && lan_policy::is_trusted_cluster_peer_ip(norm_ip, true));
        if !ip_allowed {
            return PairClaimResult {
                outcome: PairClaimOutcome::ForbiddenIp,
                status_code: 403,
                error: "LAN-only pairing policy: remote address is outside private LAN / wired direct-Ethernet subnets."
                    .to_string(),
                response: None,
                paired_client: None,
                retry_after_seconds: None,
            };
        }

        let ip_key = norm_ip.to_string();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        // Per-IP sliding window rate limit: max 5 attempts / 60s -> HTTP 429
        let window_cutoff = now - Duration::seconds(RATE_LIMIT_WINDOW_SECS);
        let attempts = st.ip_attempt_windows.entry(ip_key.clone()).or_default();
        while let Some(&front) = attempts.front() {
            if front <= window_cutoff {
                attempts.pop_front();
            } else {
                break;
            }
        }
        if attempts.len() >= MAX_ATTEMPTS_PER_IP_PER_WINDOW {
            let oldest = *attempts.front().expect("non-empty");
            let retry_after = (oldest + Duration::seconds(RATE_LIMIT_WINDOW_SECS) - now)
                .num_seconds()
                .max(1) as u64;
            return PairClaimResult {
                outcome: PairClaimOutcome::RateLimited,
                status_code: 429,
                error: format!(
                    "Too many pairing attempts from {ip_key}. Try again in {retry_after}s."
                ),
                response: None,
                paired_client: None,
                retry_after_seconds: Some(retry_after),
            };
        }
        attempts.push_back(now);

        let Some(ref active_pin) = st.active_pin else {
            return PairClaimResult {
                outcome: PairClaimOutcome::NoActivePin,
                status_code: 401,
                error: "No active pairing PIN. Start pairing on the Host PC first.".to_string(),
                response: None,
                paired_client: None,
                retry_after_seconds: None,
            };
        };

        if st.pin_expires_at.is_some_and(|exp| now >= exp) {
            st.active_pin = None;
            st.pin_expires_at = None;
            st.failed_claim_count = 0;
            return PairClaimResult {
                outcome: PairClaimOutcome::PinExpired,
                status_code: 401,
                error: "Pairing PIN expired. Generate a new 6-digit PIN on the Host PC."
                    .to_string(),
                response: None,
                paired_client: None,
                retry_after_seconds: None,
            };
        }

        let candidate = normalize_submitted_pin(submitted_pin);
        if !constant_time_eq(active_pin.as_bytes(), candidate.as_bytes()) {
            st.failed_claim_count += 1;
            if st.failed_claim_count >= MAX_TOTAL_FAILED_CLAIMS {
                st.active_pin = None;
                st.pin_expires_at = None;
                st.failed_claim_count = 0;
                return PairClaimResult {
                    outcome: PairClaimOutcome::PinRevoked,
                    status_code: 401,
                    error: "Active pairing PIN revoked after 5 failed attempts.".to_string(),
                    response: None,
                    paired_client: None,
                    retry_after_seconds: None,
                };
            }
            let remaining = MAX_TOTAL_FAILED_CLAIMS.saturating_sub(st.failed_claim_count);
            return PairClaimResult {
                outcome: PairClaimOutcome::InvalidPin,
                status_code: 401,
                error: format!("Invalid pairing PIN ({remaining} attempts remaining)."),
                response: None,
                paired_client: None,
                retry_after_seconds: None,
            };
        }

        // Single-use burn immediately inside lock; valid claims clear rate-limit
        // and revocation state for this IP so rapid pair/unpair/re-pair stays open.
        st.active_pin = None;
        st.pin_expires_at = None;
        st.failed_claim_count = 0;
        st.ip_attempt_windows.remove(&ip_key);
        if st.revoked_client_ips.remove(&ip_key) {
            save_revoked_client_ips(&self.revoked_clients_path, &st.revoked_client_ips);
        }

        let mut token = self
            .config_store
            .ensure_host_auth_token()
            .unwrap_or_default();
        if token.len() < 64 {
            token = self
                .config_store
                .rotate_host_auth_token()
                .unwrap_or_default();
        }

        let mut norm_client = if client_name.trim().is_empty() {
            ip_key.clone()
        } else {
            client_name.trim().to_string()
        };
        if norm_client.len() > 80 {
            norm_client.truncate(80);
        }

        let record = upsert_paired_client(&mut st.paired_clients, &norm_client, &ip_key, now);
        save_paired_clients(&self.paired_clients_path, &st.paired_clients);

        let host_lan_ip = resolve_host_lan_ip_for_client(norm_ip);
        let mut host_lan_ips = lan_policy::get_local_cluster_ips(
            crate::cluster::models::ClusterTransportMode::Auto,
            None,
        );
        if !host_lan_ip.trim().is_empty()
            && !host_lan_ips
                .iter()
                .any(|ip| ip.eq_ignore_ascii_case(&host_lan_ip))
        {
            host_lan_ips.insert(0, host_lan_ip.clone());
        }
        let cfg = self.config_store.load();
        let resp = PairClaimResponse {
            token,
            host_name: cfg.machine_name.clone(),
            lan_ip: host_lan_ip,
            lan_ips: host_lan_ips,
            router_port: if router_port > 0 { router_port } else { 11434 },
            monitor_port: if monitor_port > 0 {
                monitor_port
            } else {
                11435
            },
            paired_at_utc: now,
            config: cfg,
        };

        PairClaimResult {
            outcome: PairClaimOutcome::Success,
            status_code: 200,
            error: String::new(),
            response: Some(resp),
            paired_client: Some(record),
            retry_after_seconds: None,
        }
    }

    pub fn get_expected_host_token(&self) -> Option<String> {
        let sec = self.config_store.load_secrets();
        if sec.host_auth_token.trim().len() >= 24 {
            return Some(sec.host_auth_token.trim().to_string());
        }
        let gw = self.config_store.state_dir().join("gateway-token.txt");
        if let Ok(raw) = fs::read_to_string(gw) {
            let trimmed = raw.trim();
            if trimmed.len() >= 24 {
                return Some(trimmed.to_string());
            }
        }
        None
    }

    /// Returns the Coordinator's bearer token saved during pairing (`secrets.paired_host_token`),
    /// kept strictly distinct from this machine's own local `host_auth_token`.
    pub fn get_paired_host_token(&self) -> Option<String> {
        let sec = self.config_store.load_secrets();
        let trimmed = sec.paired_host_token.trim();
        if trimmed.len() >= 24 {
            Some(trimmed.to_string())
        } else {
            None
        }
    }

    /// Validates a bearer token against the local Coordinator/Host token OR (when `allow_paired`
    /// is true, e.g. `WorkerWake` from Coordinator -> worker) against `paired_host_token`.
    pub fn validate_cluster_bearer_token(&self, provided: &str, allow_paired: bool) -> bool {
        let trimmed = provided.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(expected) = self.get_expected_host_token() {
            if constant_time_eq(trimmed.as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
        if allow_paired {
            if let Some(paired) = self.get_paired_host_token() {
                if constant_time_eq(trimmed.as_bytes(), paired.as_bytes()) {
                    return true;
                }
            }
        }
        false
    }

    pub fn validate_bearer_token(&self, provided: &str) -> bool {
        let trimmed = provided.trim();
        if trimmed.is_empty() {
            return false;
        }
        let Some(expected) = self.get_expected_host_token() else {
            return false;
        };
        constant_time_eq(trimmed.as_bytes(), expected.as_bytes())
    }

    pub fn get_paired_clients(&self) -> Vec<PairedClientRecord> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = st.paired_clients.clone();
        out.sort_by_key(|a| std::cmp::Reverse(a.last_seen_utc));
        out
    }

    pub fn touch_client_last_seen(&self, remote_ip: IpAddr) {
        let ip_str = lan_policy::normalize_ip(remote_ip).to_string();
        let now = Utc::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut updated = false;
        for client in &mut st.paired_clients {
            if client.remote_ip.eq_ignore_ascii_case(&ip_str)
                && now
                    .signed_duration_since(client.last_seen_utc)
                    .num_seconds()
                    >= 30
            {
                client.last_seen_utc = now;
                updated = true;
            }
        }
        if updated {
            save_paired_clients(&self.paired_clients_path, &st.paired_clients);
        }
    }

    pub fn revoke_all_clients(&self) -> usize {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let revoked = st.paired_clients.len();
        let revoked_ips: Vec<String> = st
            .paired_clients
            .iter()
            .map(|c| c.remote_ip.trim().to_string())
            .filter(|ip| !ip.is_empty())
            .collect();
        for ip in revoked_ips {
            st.revoked_client_ips.insert(ip);
        }
        st.paired_clients.clear();
        st.active_pin = None;
        st.pin_expires_at = None;
        st.failed_claim_count = 0;
        let _ = self.config_store.rotate_host_auth_token();
        save_paired_clients(&self.paired_clients_path, &st.paired_clients);
        save_revoked_client_ips(&self.revoked_clients_path, &st.revoked_client_ips);
        revoked
    }

    pub fn is_remote_ip_revoked(&self, remote_ip: IpAddr) -> bool {
        let ip_str = lan_policy::normalize_ip(remote_ip).to_string();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.revoked_client_ips.contains(&ip_str)
    }

    pub fn is_paired_remote_ip(&self, remote_ip: IpAddr) -> bool {
        let ip_str = lan_policy::normalize_ip(remote_ip).to_string();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.paired_clients
            .iter()
            .any(|c| c.remote_ip.eq_ignore_ascii_case(&ip_str))
    }

    /// Removes paired client records matching IP, name, or id.
    /// When `mark_ip_revoked` is true the IP stays blocked until a fresh PIN claim.
    pub fn remove_paired_client(
        &self,
        remote_ip: Option<&str>,
        client_name: Option<&str>,
        client_id: Option<&str>,
        mark_ip_revoked: bool,
    ) -> usize {
        let clean_ip = remote_ip.unwrap_or("").trim().to_string();
        let clean_ip = clean_ip
            .parse::<IpAddr>()
            .map(|ip| lan_policy::normalize_ip(ip).to_string())
            .unwrap_or(clean_ip);
        let clean_name = client_name.unwrap_or("").trim().to_string();
        let clean_id = client_id.unwrap_or("").trim().to_string();

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept = Vec::with_capacity(st.paired_clients.len());
        let mut removed = 0usize;
        let mut revoked_changed = false;
        let mut newly_revoked = Vec::new();
        for client in st.paired_clients.drain(..) {
            let matched = (!clean_id.is_empty() && client.id.eq_ignore_ascii_case(&clean_id))
                || (!clean_ip.is_empty() && client.remote_ip.eq_ignore_ascii_case(&clean_ip))
                || (!clean_name.is_empty() && client.client_name.eq_ignore_ascii_case(&clean_name));
            if matched {
                removed += 1;
                if mark_ip_revoked && !client.remote_ip.trim().is_empty() {
                    newly_revoked.push(client.remote_ip.trim().to_string());
                }
            } else {
                kept.push(client);
            }
        }
        st.paired_clients = kept;
        if !newly_revoked.is_empty() {
            for ip in newly_revoked {
                st.revoked_client_ips.insert(ip);
            }
            revoked_changed = true;
        }
        if mark_ip_revoked
            && !clean_ip.is_empty()
            && !clean_ip.eq_ignore_ascii_case("127.0.0.1")
            && st.revoked_client_ips.insert(clean_ip)
        {
            revoked_changed = true;
        }
        if removed > 0 {
            save_paired_clients(&self.paired_clients_path, &st.paired_clients);
        }
        if revoked_changed {
            save_revoked_client_ips(&self.revoked_clients_path, &st.revoked_client_ips);
        }
        removed
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn expire_pin_if_needed(st: &mut PairingState, now: DateTime<Utc>) {
    if st.active_pin.is_some() && st.pin_expires_at.is_some_and(|exp| now >= exp) {
        st.active_pin = None;
        st.pin_expires_at = None;
        st.failed_claim_count = 0;
    }
}

fn upsert_paired_client(
    clients: &mut Vec<PairedClientRecord>,
    client_name: &str,
    remote_ip: &str,
    now: DateTime<Utc>,
) -> PairedClientRecord {
    if let Some(existing) = clients.iter_mut().find(|c| {
        c.remote_ip.eq_ignore_ascii_case(remote_ip)
            && c.client_name.eq_ignore_ascii_case(client_name)
    }) {
        existing.paired_at_utc = now;
        existing.last_seen_utc = now;
        return existing.clone();
    }
    let rec = PairedClientRecord {
        id: uuid::Uuid::new_v4().simple().to_string()[..12].to_string(),
        client_name: client_name.to_string(),
        remote_ip: remote_ip.to_string(),
        paired_at_utc: now,
        last_seen_utc: now,
    };
    clients.push(rec.clone());
    rec
}

fn load_paired_clients(path: &PathBuf) -> Vec<PairedClientRecord> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default()
}

fn save_paired_clients(path: &std::path::Path, clients: &[PairedClientRecord]) {
    if let Ok(json) = serde_json::to_string_pretty(clients) {
        let _ = write_atomic(path, &(json + "\n"));
    }
}

fn load_revoked_client_ips(path: &PathBuf) -> HashSet<String> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<String>>(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default()
        .into_iter()
        .map(|ip| ip.trim().to_string())
        .filter(|ip| !ip.is_empty())
        .collect()
}

fn save_revoked_client_ips(path: &std::path::Path, ips: &HashSet<String>) {
    let mut list: Vec<&String> = ips.iter().collect();
    list.sort();
    if let Ok(json) = serde_json::to_string_pretty(&list) {
        let _ = write_atomic(path, &(json + "\n"));
    }
}

fn normalize_submitted_pin(pin: &str) -> String {
    pin.chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect()
}

fn resolve_host_lan_ip_for_client(client_ip: IpAddr) -> String {
    if lan_policy::is_loopback(client_ip) {
        let ips = lan_policy::get_local_cluster_ips(
            crate::cluster::models::ClusterTransportMode::Auto,
            None,
        );
        return ips
            .into_iter()
            .next()
            .unwrap_or_else(|| "127.0.0.1".to_string());
    }
    let matched = lan_policy::select_matching_local_cluster_ip(
        Some(client_ip),
        crate::cluster::models::ClusterTransportMode::Auto,
        None,
    );
    if matched.is_empty() {
        "127.0.0.1".to_string()
    } else {
        matched
    }
}

#[cfg(test)]
mod host_direct_ethernet_pairing_tests {
    use super::*;
    use crate::cluster::models::ClusterNetworkLinkMode;
    use crate::models::OfloRole;

    #[test]
    fn host_role_allows_direct_ethernet_169_254_pairing_and_blocks_tailscale_public_wifi() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));
        let mut cfg = store.load();
        cfg.role = OfloRole::Host;
        cfg.network_link_mode = ClusterNetworkLinkMode::Ethernet;
        store.save(cfg, false).unwrap();

        let mgr = LanPairingManager::new(Arc::clone(&store));
        let started = mgr.start_pairing(11434, 11435);

        // Tailscale and public IPs remain strictly blocked
        let ts_res = mgr.claim_pin(
            "100.64.5.1".parse().unwrap(),
            &started.pin,
            "TS",
            11434,
            11435,
        );
        assert_eq!(ts_res.outcome, PairClaimOutcome::ForbiddenIp);
        assert_eq!(ts_res.status_code, 403);

        let pub_res = mgr.claim_pin(
            "8.8.8.8".parse().unwrap(),
            &started.pin,
            "Pub",
            11434,
            11435,
        );
        assert_eq!(pub_res.outcome, PairClaimOutcome::ForbiddenIp);
        assert_eq!(pub_res.status_code, 403);

        // Direct Ethernet 169.254.x.x succeeds cleanly in Host mode!
        let ll_res = mgr.claim_pin(
            "169.254.42.11".parse().unwrap(),
            &started.pin,
            "DirectEthClient",
            11434,
            11435,
        );
        assert_eq!(ll_res.outcome, PairClaimOutcome::Success);
        assert_eq!(ll_res.status_code, 200);
        assert!(ll_res.response.is_some());

        // Switching Host to Wi-Fi-only blocks 169.254.x.x pairing claims
        let mut wifi_cfg = store.load();
        wifi_cfg.network_link_mode = ClusterNetworkLinkMode::Wifi;
        store.save(wifi_cfg, false).unwrap();
        let started2 = mgr.start_pairing(11434, 11435);
        let ll_blocked = mgr.claim_pin(
            "169.254.42.12".parse().unwrap(),
            &started2.pin,
            "WifiBlocked",
            11434,
            11435,
        );
        assert_eq!(ll_blocked.outcome, PairClaimOutcome::ForbiddenIp);
    }

    #[test]
    fn formatted_pin_claim_succeeds_and_rapid_repair_is_not_rate_limited() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));
        let mgr = LanPairingManager::new(Arc::clone(&store));
        let client_ip: std::net::IpAddr = "192.168.50.30".parse().unwrap();

        for i in 0..8 {
            let started = mgr.start_pairing(11434, 11435);
            let submitted = if i % 2 == 0 {
                format!("{} {}", &started.pin[..3], &started.pin[3..])
            } else {
                started.pin.clone()
            };
            let claimed = mgr.claim_pin(client_ip, &submitted, "DESKTOP-HOST", 11434, 11435);
            assert_eq!(
                claimed.outcome,
                PairClaimOutcome::Success,
                "cycle {i} claim failed: {}",
                claimed.error
            );
            assert_eq!(mgr.get_paired_clients().len(), 1);
            let removed =
                mgr.remove_paired_client(Some("192.168.50.30"), Some("DESKTOP-HOST"), None, false);
            assert_eq!(removed, 1);
            assert!(mgr.get_paired_clients().is_empty());
        }
    }

    #[test]
    fn server_unpair_revokes_ip_across_manager_reload() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));
        let mgr = LanPairingManager::new(Arc::clone(&store));
        let started = mgr.start_pairing(11434, 11435);
        let client_ip: std::net::IpAddr = "192.168.50.44".parse().unwrap();
        let claimed = mgr.claim_pin(client_ip, &started.pin, "Laptop-A", 11434, 11435);
        assert_eq!(claimed.outcome, PairClaimOutcome::Success);
        assert_eq!(
            mgr.remove_paired_client(Some("192.168.50.44"), Some("Laptop-A"), None, true),
            1
        );
        assert!(mgr.is_remote_ip_revoked(client_ip));
        assert!(!mgr.is_paired_remote_ip(client_ip));

        let reloaded = LanPairingManager::new(store);
        assert!(reloaded.is_remote_ip_revoked(client_ip));
        assert!(reloaded.get_paired_clients().is_empty());
    }
}
