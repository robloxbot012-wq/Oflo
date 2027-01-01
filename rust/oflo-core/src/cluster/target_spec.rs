//! Generalized cluster target discovery and endpoint specification (`ClusterTargetSpec`).
//!
//! Resolves local state, model directories, DPAPI-encrypted pairing secrets, and LAN peer
//! endpoints exclusively from:
//! 1. Explicit CLI overrides (`ClusterTargetOverrides`)
//! 2. Environment variables (`OFLO_CONFIG`, `OFLO_PEER_URLS`, `OFLO_MODEL_DIR`,
//!    `LOCAL_AIDE_STATE_DIR`)
//! 3. `OfloConfigStore::default_state_dir()` (`oflo-config.json` + DPAPI `oflo-secrets.bin`)
//! 4. Optional UDP `:11437` LAN beacon fallback (`LanDiscoveryService`)
//!
//! Contains zero hardcoded IPs, hostnames, drive letters, or usernames, and handles
//! 0-peer single-PC configurations cleanly (`single_pc_mode == true`).

use crate::cluster::models::{
    ClusterTransportMode, DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_RPC_GUARD_PORT,
};
use crate::config::{parse_oflo_config_tolerant, OfloConfigStore};
use crate::dpapi;
use crate::lan_discovery::{LanDiscoveryService, DISCOVERY_PORT};
use crate::lan_policy;
use crate::models::{DiscoveredLanHost, OfloConfig, OfloSecrets};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Environment variable overriding the path to `oflo-config.json` (or its parent state directory).
pub const ENV_OFLO_CONFIG: &str = "OFLO_CONFIG";
/// Environment variable supplying comma/semicolon/whitespace-separated peer URLs or `ip[:port]`.
pub const ENV_OFLO_PEER_URLS: &str = "OFLO_PEER_URLS";
/// Environment variable overriding the local model directory.
pub const ENV_OFLO_MODEL_DIR: &str = "OFLO_MODEL_DIR";

/// Default router inference port (`:11434`).
pub const DEFAULT_NODE_ROUTER_PORT: u16 = 11434;
/// Default monitor/control port (`:11435`).
pub const DEFAULT_NODE_MONITOR_PORT: u16 = 11435;
/// Default UDP beacon fallback scan window.
pub const DEFAULT_UDP_BEACON_TIMEOUT_MS: u64 = 1200;

/// Provenance of a resolved [`NodeEndpointSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EndpointSource {
    CliOverride,
    EnvOverride,
    ConfigStore,
    UdpBeacon,
    LocalHost,
}

/// Hardware- and host-agnostic network endpoint descriptor for a cluster node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeEndpointSpec {
    pub node_id: String,
    pub host_name: String,
    pub ip: String,
    pub status_port: u16,
    pub rpc_port: u16,
    pub router_port: u16,
    pub monitor_port: u16,
    pub source: EndpointSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_role: Option<String>,
}

impl NodeEndpointSpec {
    /// Returns the `:11438` (or configured) OfloNode status URL.
    pub fn status_url(&self) -> String {
        format!("http://{}:{}/oflo/node/status", self.ip, self.status_port)
    }

    /// Returns the `host:port` OFRP stage RPC socket address.
    pub fn rpc_addr(&self) -> String {
        format!("{}:{}", self.ip, self.rpc_port)
    }

    /// Returns the inference router base URL (`http://{ip}:{router_port}`).
    pub fn router_base_url(&self) -> String {
        format!("http://{}:{}", self.ip, self.router_port)
    }

    /// Parses a peer URL or `host[:port]` string (e.g. `http://<ip>:11438`, `<ip>:50052`, `<ip>`)
    /// into a validated [`NodeEndpointSpec`] without relying on any hardcoded hostnames or IPs.
    pub fn parse_url_or_host(
        raw: &str,
        default_status_port: u16,
        default_rpc_port: u16,
        allow_wired_link_local: bool,
        source: EndpointSource,
    ) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty peer endpoint".to_string());
        }
        let without_scheme = trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))
            .or_else(|| trimmed.strip_prefix("ofrp://"))
            .unwrap_or(trimmed);
        let authority = without_scheme.split('/').next().unwrap_or("").trim();
        if authority.is_empty() {
            return Err(format!("missing host in peer endpoint '{raw}'"));
        }

        let (host_part, explicit_port) = split_host_port(authority)?;
        let validated_ip =
            lan_policy::validate_cluster_peer_ip(host_part, allow_wired_link_local)?;

        let mut status_port = if default_status_port > 0 {
            default_status_port
        } else {
            DEFAULT_CLUSTER_DAEMON_PORT
        };
        let mut rpc_port = if default_rpc_port > 0 {
            default_rpc_port
        } else {
            DEFAULT_RPC_GUARD_PORT
        };
        let mut router_port = DEFAULT_NODE_ROUTER_PORT;

        if let Some(p) = explicit_port {
            if trimmed.starts_with("ofrp://") || p == DEFAULT_RPC_GUARD_PORT || p == 50053 {
                rpc_port = p;
            } else if p == DEFAULT_NODE_ROUTER_PORT {
                router_port = p;
            } else {
                status_port = p;
            }
        }

        Ok(Self {
            node_id: format!("peer-{validated_ip}"),
            host_name: validated_ip.clone(),
            ip: validated_ip,
            status_port,
            rpc_port,
            router_port,
            monitor_port: DEFAULT_NODE_MONITOR_PORT,
            source,
            preferred_role: None,
        })
    }
}

/// Optional CLI/programmatic overrides layered on top of environment variables and `OfloConfigStore`.
#[derive(Debug, Clone)]
pub struct ClusterTargetOverrides {
    pub config_path: Option<PathBuf>,
    pub peer_urls: Vec<String>,
    pub model_dir: Option<PathBuf>,
    pub enable_udp_beacon_fallback: bool,
    pub udp_beacon_timeout: Duration,
}

impl Default for ClusterTargetOverrides {
    fn default() -> Self {
        Self {
            config_path: None,
            peer_urls: Vec::new(),
            model_dir: None,
            enable_udp_beacon_fallback: false,
            udp_beacon_timeout: Duration::from_millis(DEFAULT_UDP_BEACON_TIMEOUT_MS),
        }
    }
}

/// Resolved, host-agnostic cluster target specification shared by `oflo-bench`, `oflo-engine`,
/// `oflo-node`, and `oflo-mcp`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTargetSpec {
    pub local_machine_name: String,
    pub state_dir: PathBuf,
    pub config_path: PathBuf,
    pub secrets_path: PathBuf,
    pub model_dir: PathBuf,
    pub transport_mode: ClusterTransportMode,
    /// DPAPI-decrypted auth token (`paired_host_token` or `host_auth_token`). Never serialized.
    #[serde(skip_serializing, default)]
    pub auth_token: Option<String>,
    pub peers: Vec<NodeEndpointSpec>,
    /// `true` when 0 remote peers are configured/discovered (single-PC local execution).
    pub single_pc_mode: bool,
}

impl ClusterTargetSpec {
    /// Synchronously resolves cluster targets from an explicit [`OfloConfigStore`] + DPAPI secrets
    /// + environment variables (`OFLO_PEER_URLS`, `OFLO_MODEL_DIR`) + CLI overrides.
    pub fn from_store(store: &OfloConfigStore, overrides: &ClusterTargetOverrides) -> Self {
        let cfg = store.load();
        let secrets = store.load_secrets();
        Self::build_from_parts(
            store.state_dir().to_path_buf(),
            store.config_path().to_path_buf(),
            store.secrets_path().to_path_buf(),
            &cfg,
            &secrets,
            store.resolve_default_ollama_models_dir(Some(&cfg)),
            overrides,
        )
    }

    /// Synchronously resolves cluster targets using `OFLO_CONFIG` (if set) or
    /// `OfloConfigStore::default_state_dir()`, plus `OFLO_PEER_URLS` and `OFLO_MODEL_DIR`.
    pub fn load_default() -> Self {
        Self::load_with_overrides(&ClusterTargetOverrides::default())
    }

    /// Synchronously resolves cluster targets with explicit CLI overrides layered over
    /// `OFLO_CONFIG` / `OfloConfigStore::default_state_dir()` + DPAPI `oflo-secrets.bin`.
    pub fn load_with_overrides(overrides: &ClusterTargetOverrides) -> Self {
        let effective_config_override = overrides
            .config_path
            .clone()
            .or_else(|| non_empty_env_path(ENV_OFLO_CONFIG));

        if let Some(cfg_override) = effective_config_override {
            let (state_dir, config_path) = if cfg_override.is_dir() {
                (cfg_override.clone(), cfg_override.join("oflo-config.json"))
            } else {
                let parent = cfg_override
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(OfloConfigStore::default_state_dir);
                (parent, cfg_override)
            };
            let secrets_path = state_dir.join("oflo-secrets.bin");
            let store = OfloConfigStore::new(&state_dir, None);
            let cfg = if config_path == store.config_path() {
                store.load()
            } else {
                load_oflo_config_file(&config_path).unwrap_or_default()
            };
            let secrets = if secrets_path == store.secrets_path() {
                store.load_secrets()
            } else {
                dpapi::load_secrets_file(&secrets_path)
            };
            let default_model_dir = store.resolve_default_ollama_models_dir(Some(&cfg));
            return Self::build_from_parts(
                state_dir,
                config_path,
                secrets_path,
                &cfg,
                &secrets,
                default_model_dir,
                overrides,
            );
        }

        let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
        Self::from_store(&store, overrides)
    }

    /// Resolves cluster targets from `OfloConfigStore` + overrides and, when `peers` is empty and
    /// `overrides.enable_udp_beacon_fallback` is `true`, performs a bounded UDP `:11437` beacon
    /// scan to discover LAN peers automatically.
    pub async fn discover_default(overrides: &ClusterTargetOverrides) -> Self {
        let mut spec = Self::load_with_overrides(overrides);
        if spec.peers.is_empty() && overrides.enable_udp_beacon_fallback {
            let disc = LanDiscoveryService::new(DISCOVERY_PORT);
            let timeout = if overrides.udp_beacon_timeout.is_zero() {
                Duration::from_millis(DEFAULT_UDP_BEACON_TIMEOUT_MS)
            } else {
                overrides.udp_beacon_timeout
            };
            let hosts = disc
                .scan_once_for_mode(timeout, spec.transport_mode, None)
                .await;
            spec.merge_discovered_hosts(&hosts, DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_RPC_GUARD_PORT);
        }
        spec
    }

    /// Merges UDP-discovered LAN hosts into `self.peers` (deduplicated by IP).
    pub fn merge_discovered_hosts(
        &mut self,
        hosts: &[DiscoveredLanHost],
        default_status_port: u16,
        default_rpc_port: u16,
    ) {
        let allow_ll = self.transport_mode.allows_wired_link_local();
        let mut seen: HashSet<String> = self.peers.iter().map(|p| p.ip.clone()).collect();
        for host in hosts {
            let Ok(ip) = lan_policy::validate_cluster_peer_ip(&host.lan_ip, allow_ll) else {
                continue;
            };
            if !seen.insert(ip.clone()) {
                continue;
            }
            let host_name = if host.host_name.trim().is_empty() {
                ip.clone()
            } else {
                host.host_name.trim().to_string()
            };
            self.peers.push(NodeEndpointSpec {
                node_id: format!("beacon-{ip}"),
                host_name,
                ip,
                status_port: host.cluster_port.unwrap_or(default_status_port),
                rpc_port: default_rpc_port,
                router_port: if host.router_port > 0 {
                    host.router_port
                } else {
                    DEFAULT_NODE_ROUTER_PORT
                },
                monitor_port: if host.monitor_port > 0 {
                    host.monitor_port
                } else {
                    DEFAULT_NODE_MONITOR_PORT
                },
                source: EndpointSource::UdpBeacon,
                preferred_role: None,
            });
        }
        self.single_pc_mode = self.peers.is_empty();
    }

    /// Returns `true` when 0 remote peers are configured/discovered.
    pub fn is_single_pc(&self) -> bool {
        self.peers.is_empty()
    }

    /// Returns all peer OFRP stage RPC `ip:port` addresses.
    pub fn peer_rpc_addrs(&self) -> Vec<String> {
        self.peers.iter().map(NodeEndpointSpec::rpc_addr).collect()
    }

    /// Returns all peer `:11438` `/oflo/node/status` URLs.
    pub fn peer_status_urls(&self) -> Vec<String> {
        self.peers.iter().map(NodeEndpointSpec::status_url).collect()
    }

    fn build_from_parts(
        state_dir: PathBuf,
        config_path: PathBuf,
        secrets_path: PathBuf,
        cfg: &OfloConfig,
        secrets: &OfloSecrets,
        default_model_dir: PathBuf,
        overrides: &ClusterTargetOverrides,
    ) -> Self {
        let transport_mode = cfg.cluster.transport_mode;
        let allow_ll = crate::config::allows_wired_link_local(cfg)
            || transport_mode.allows_wired_link_local();
        let default_status_port = if cfg.cluster.coordinator_port > 0 {
            cfg.cluster.coordinator_port
        } else {
            DEFAULT_CLUSTER_DAEMON_PORT
        };
        let default_rpc_port = if cfg.cluster.rpc_guard_port > 0 {
            cfg.cluster.rpc_guard_port
        } else {
            DEFAULT_RPC_GUARD_PORT
        };

        let mut peers: Vec<NodeEndpointSpec> = Vec::new();
        let mut seen_ips: HashSet<String> = HashSet::new();

        // 1. CLI peer URLs (highest priority)
        for raw in &overrides.peer_urls {
            if let Ok(ep) = NodeEndpointSpec::parse_url_or_host(
                raw,
                default_status_port,
                default_rpc_port,
                allow_ll,
                EndpointSource::CliOverride,
            ) {
                if seen_ips.insert(ep.ip.clone()) {
                    peers.push(ep);
                }
            }
        }

        // 2. OFLO_PEER_URLS environment variable
        if let Ok(env_peers) = env::var(ENV_OFLO_PEER_URLS) {
            for raw in split_peer_list(&env_peers) {
                if let Ok(ep) = NodeEndpointSpec::parse_url_or_host(
                    raw,
                    default_status_port,
                    default_rpc_port,
                    allow_ll,
                    EndpointSource::EnvOverride,
                ) {
                    if seen_ips.insert(ep.ip.clone()) {
                        peers.push(ep);
                    }
                }
            }
        }

        // 3. OfloConfigStore cluster.peer_overrides
        for ov in &cfg.cluster.peer_overrides {
            if ov
                .preferred_role
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case("disabled"))
            {
                continue;
            }
            if let Ok(mut ep) = NodeEndpointSpec::parse_url_or_host(
                &ov.lan_ip,
                default_status_port,
                default_rpc_port,
                allow_ll,
                EndpointSource::ConfigStore,
            ) {
                if !ov.node_id.trim().is_empty() {
                    ep.node_id = ov.node_id.trim().to_string();
                }
                ep.preferred_role = ov.preferred_role.clone();
                if seen_ips.insert(ep.ip.clone()) {
                    peers.push(ep);
                }
            }
        }

        // 4. OfloConfigStore cluster.manual_peer_ips
        for raw_ip in &cfg.cluster.manual_peer_ips {
            if let Ok(ep) = NodeEndpointSpec::parse_url_or_host(
                raw_ip,
                default_status_port,
                default_rpc_port,
                allow_ll,
                EndpointSource::ConfigStore,
            ) {
                if seen_ips.insert(ep.ip.clone()) {
                    peers.push(ep);
                }
            }
        }

        // 5. Paired lan_host / last_known_lan_host from OfloConfigStore
        for binding in cfg.lan_host.iter().chain(cfg.last_known_lan_host.iter()) {
            if let Ok(mut ep) = NodeEndpointSpec::parse_url_or_host(
                &binding.ip,
                default_status_port,
                default_rpc_port,
                allow_ll,
                EndpointSource::ConfigStore,
            ) {
                if !binding.host_name.trim().is_empty() {
                    ep.host_name = binding.host_name.trim().to_string();
                }
                if binding.router_port > 0 {
                    ep.router_port = binding.router_port;
                }
                if binding.monitor_port > 0 {
                    ep.monitor_port = binding.monitor_port;
                }
                if seen_ips.insert(ep.ip.clone()) {
                    peers.push(ep);
                }
            }
        }

        let model_dir = overrides
            .model_dir
            .clone()
            .or_else(|| non_empty_env_path(ENV_OFLO_MODEL_DIR))
            .unwrap_or(default_model_dir);

        let auth_token = first_non_empty(&[
            secrets.paired_host_token.as_str(),
            secrets.host_auth_token.as_str(),
        ]);

        let single_pc_mode = peers.is_empty();

        Self {
            local_machine_name: cfg.machine_name.clone(),
            state_dir,
            config_path,
            secrets_path,
            model_dir,
            transport_mode,
            auth_token,
            peers,
            single_pc_mode,
        }
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn first_non_empty(candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn split_peer_list(raw: &str) -> Vec<&str> {
    raw.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

fn split_host_port(authority: &str) -> Result<(&str, Option<u16>), String> {
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((host, tail)) = rest.split_once(']') else {
            return Err(format!("unclosed IPv6 bracket in '{authority}'"));
        };
        if tail.is_empty() {
            return Ok((host, None));
        }
        let port_str = tail
            .strip_prefix(':')
            .ok_or_else(|| format!("invalid port separator in '{authority}'"))?;
        let port = port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port '{port_str}' in '{authority}'"))?;
        return Ok((host, Some(port)));
    }
    if let Some((host, port_str)) = authority.rsplit_once(':') {
        if !host.contains(':') {
            let port = port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{port_str}' in '{authority}'"))?;
            return Ok((host, Some(port)));
        }
    }
    Ok((authority, None))
}

fn load_oflo_config_file(path: &Path) -> Option<OfloConfig> {
    let raw = fs::read(path).ok()?;
    parse_oflo_config_tolerant(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::ClusterPeerOverride;
    use crate::models::LanHostBinding;
    use chrono::Utc;
    use tempfile::TempDir;

    #[test]
    fn single_pc_zero_peer_config_loads_cleanly() {
        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path(), None);
        let cfg = OfloConfig::default();
        store.save(cfg, false).unwrap();

        let spec = ClusterTargetSpec::from_store(&store, &ClusterTargetOverrides::default());
        assert!(spec.is_single_pc());
        assert!(spec.single_pc_mode);
        assert!(spec.peers.is_empty());
        assert_eq!(spec.state_dir, tmp.path());
        assert_eq!(spec.config_path, tmp.path().join("oflo-config.json"));
        assert_eq!(spec.secrets_path, tmp.path().join("oflo-secrets.bin"));
    }

    #[test]
    fn resolves_paired_peers_dpapi_secrets_and_cli_overrides_with_dedup() {
        let tmp = TempDir::new().unwrap();
        let custom_models = tmp.path().join("models-custom");
        let store = OfloConfigStore::new(tmp.path(), None);

        let mut cfg = OfloConfig::default();
        cfg.cluster.peer_overrides.push(ClusterPeerOverride {
            node_id: "worker-a".into(),
            lan_ip: "10.0.0.12".into(),
            preferred_role: Some("backbone".into()),
            manual_wifi_override: false,
            contribute_host_hardware: Some(true),
        });
        cfg.cluster.peer_overrides.push(ClusterPeerOverride {
            node_id: "disabled-node".into(),
            lan_ip: "10.0.0.99".into(),
            preferred_role: Some("disabled".into()),
            manual_wifi_override: false,
            contribute_host_hardware: None,
        });
        cfg.lan_host = Some(LanHostBinding {
            ip: "10.0.0.12".into(),
            host_name: "peer-host".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        store.save(cfg, false).unwrap();

        let secrets = OfloSecrets {
            paired_host_token: "test-dpapi-token-abc".into(),
            ..OfloSecrets::default()
        };
        store.save_secrets(&secrets).unwrap();

        let overrides = ClusterTargetOverrides {
            peer_urls: vec!["http://10.0.0.25:11438".into()],
            model_dir: Some(custom_models.clone()),
            ..ClusterTargetOverrides::default()
        };
        let spec = ClusterTargetSpec::from_store(&store, &overrides);
        assert!(!spec.is_single_pc());
        assert_eq!(spec.model_dir, custom_models);
        assert_eq!(spec.auth_token.as_deref(), Some("test-dpapi-token-abc"));
        // 10.0.0.25 (CLI) + 10.0.0.12 (ConfigStore, deduped across peer_overrides & lan_host); 10.0.0.99 disabled.
        assert_eq!(spec.peers.len(), 2);
        assert_eq!(spec.peers[0].ip, "10.0.0.25");
        assert_eq!(spec.peers[0].source, EndpointSource::CliOverride);
        assert_eq!(spec.peers[1].ip, "10.0.0.12");
        assert_eq!(spec.peers[1].node_id, "worker-a");
        assert_eq!(spec.peers[1].source, EndpointSource::ConfigStore);

        // Auth token must never leak into serialized JSON.
        let json_str = serde_json::to_string(&spec).unwrap();
        assert!(!json_str.contains("test-dpapi-token-abc"));
    }

    #[test]
    fn rejects_tailscale_and_public_ips_in_peer_parsing() {
        assert!(NodeEndpointSpec::parse_url_or_host(
            "http://100.64.1.5:11438",
            11438,
            50052,
            false,
            EndpointSource::CliOverride,
        )
        .is_err());
        assert!(NodeEndpointSpec::parse_url_or_host(
            "http://8.8.8.8:11438",
            11438,
            50052,
            false,
            EndpointSource::CliOverride,
        )
        .is_err());
        // Direct-Ethernet 169.254.x.x allowed when wired link-local is permitted, while
        // Tailscale & public IPs remain blocked even when allow_wired_link_local=true.
        let direct = NodeEndpointSpec::parse_url_or_host(
            "http://169.254.42.10:11438",
            11438,
            50052,
            true,
            EndpointSource::CliOverride,
        )
        .expect("169.254.42.10 should be accepted when wired link-local is enabled");
        assert_eq!(direct.ip, "169.254.42.10");
        assert!(NodeEndpointSpec::parse_url_or_host(
            "http://100.64.1.5:11438",
            11438,
            50052,
            true,
            EndpointSource::CliOverride,
        )
        .is_err());
        assert!(NodeEndpointSpec::parse_url_or_host(
            "http://8.8.8.8:11438",
            11438,
            50052,
            true,
            EndpointSource::CliOverride,
        )
        .is_err());
    }

    #[test]
    fn host_role_direct_ethernet_target_spec_keeps_169_254_peer_and_blocks_tailscale() {
        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path(), None);
        let cfg = OfloConfig {
            role: crate::models::OfloRole::Host,
            network_link_mode: crate::cluster::models::ClusterNetworkLinkMode::Ethernet,
            lan_host: Some(LanHostBinding {
                ip: "169.254.42.10".into(),
                host_name: "DIRECT-HOST".into(),
                router_port: 11434,
                monitor_port: 11435,
                paired_at_utc: Utc::now(),
            }),
            ..OfloConfig::default()
        };
        store.save(cfg, false).unwrap();

        let overrides = ClusterTargetOverrides {
            peer_urls: vec![
                "http://169.254.42.11:11438".into(),
                "http://100.64.0.1:11438".into(),
                "http://8.8.8.8:11438".into(),
            ],
            ..ClusterTargetOverrides::default()
        };
        let spec = ClusterTargetSpec::from_store(&store, &overrides);
        assert_eq!(spec.peers.len(), 2);
        assert_eq!(spec.peers[0].ip, "169.254.42.11");
        assert_eq!(spec.peers[1].ip, "169.254.42.10");
    }

    #[test]
    fn udp_beacon_merge_adds_unique_peers_and_clears_single_pc_mode() {
        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path(), None);
        let mut spec = ClusterTargetSpec::from_store(&store, &ClusterTargetOverrides::default());
        assert!(spec.is_single_pc());

        let beacon = DiscoveredLanHost {
            host_name: "lan-worker".into(),
            lan_ip: "172.16.0.42".into(),
            router_port: 11434,
            monitor_port: 11435,
            gpu_name: "GPU".into(),
            vram_total_mb: 16384,
            active_model: String::new(),
            slots: 1,
            pairing_open: false,
            last_seen_utc: Utc::now(),
            cluster_capable: true,
            cluster_port: Some(11438),
            link_class: None,
        };
        spec.merge_discovered_hosts(&[beacon], 11438, 50052);
        assert!(!spec.is_single_pc());
        assert_eq!(spec.peers.len(), 1);
        assert_eq!(spec.peers[0].source, EndpointSource::UdpBeacon);
        assert_eq!(
            spec.peers[0].status_url(),
            "http://172.16.0.42:11438/oflo/node/status"
        );
        assert_eq!(spec.peers[0].rpc_addr(), "172.16.0.42:50052");
    }

    #[test]
    fn oflo_config_override_uses_tolerant_parser_for_csharp_model_dirs() {
        let tmp = TempDir::new().unwrap();
        let cfg_path = tmp.path().join("custom-oflo-config.json");
        fs::write(
            &cfg_path,
            r#"{
              "schemaVersion": 2,
              "role": "Cluster",
              "ggufModelDirs": ["C:\\ClusterModels"],
              "slots": { "mode": "Auto", "strataSummary": "unexpected-string" }
            }"#,
        )
        .unwrap();

        let loaded = load_oflo_config_file(&cfg_path).expect("tolerant override parse");
        assert_eq!(loaded.role, crate::models::OfloRole::Cluster);
        assert_eq!(loaded.model_dirs, vec!["C:\\ClusterModels".to_string()]);
    }
}
