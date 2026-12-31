use chrono::Utc;
use oflo_core::cluster::lease::resolve_lease_ttl_for_link;
use oflo_core::cluster::models::{
    ClusterMachineRole, ClusterTransportMode, LinkClass, WireLinkClass, WorkerPhase,
    DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_LEASE_TTL_SEC,
};
use oflo_core::cluster::rpc_guard;
use oflo_core::cluster::supervisor::{
    start_cluster_daemon, ClusterSupervisorState, NodeApplianceStatusDto, SweptProcessEntryDto,
};
use oflo_core::cluster::worker_agent::{
    parse_endpoint_ip, spawn_worker_agent, WorkerAgent, WorkerAgentConfig,
};
use oflo_core::lan_discovery::{LanDiscoveryService, BEACON_PROTOCOL, DISCOVERY_PORT};
use oflo_core::models::{LanBeaconPacket, OfloRole, ServerModeActionKind};
use oflo_core::{
    lan_policy, CrashWatchdog, CrashWatchdogConfig, LanPairingManager, OfloConfigStore,
    OfloControlClient, ServerModeController, WatchdogDecision,
};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

pub const OFLO_NODE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_SWEEP_INTERVAL_SECS: u64 = 120;
pub const DEFAULT_MONITOR_PORT: u16 = 11435;

/// Default bounded crash watchdog configuration for supervised `oflo-node` WorkerAgent tasks.
pub fn default_worker_watchdog_config() -> CrashWatchdogConfig {
    CrashWatchdogConfig {
        max_consecutive_crashes: 8,
        base_backoff: Duration::from_secs(2),
        max_backoff: Duration::from_secs(30),
        stable_run_reset: Duration::from_secs(60),
        circuit_open_cooldown: Duration::from_secs(120),
    }
}

/// Preferred RPC backend worker executable spawned behind `rpc_guard` (`:50052 -> :50053`),
/// defaulting to native Oflo v8 `oflo-rpc` with automatic fallback to `ggml-rpc-server`/`rpc-server`.
pub fn preferred_rpc_worker_binary_name() -> &'static str {
    if cfg!(windows) {
        "oflo-rpc.exe"
    } else {
        "oflo-rpc"
    }
}

/// Resolves the active RPC worker executable (`oflo-rpc.exe` first, then `rpc-server.exe` /
/// `ggml-rpc-server.exe`) for `oflo-node` backbone workers behind `rpc_guard` (`50052 -> 50053`).
pub fn resolve_node_rpc_exe(workspace_root: &Path, engine_dir: &Path) -> Option<PathBuf> {
    oflo_core::cluster::worker_agent::resolve_rpc_server_exe(workspace_root, engine_dir)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDaemonConfig {
    pub port: u16,
    pub bind_ip: IpAddr,
    /// Explicitly requested `--transport` override; `None` preserves the persisted `oflo-config.json` value.
    pub transport_mode: Option<ClusterTransportMode>,
    pub join_ip: Option<String>,
    pub join_pin: Option<String>,
    pub join_monitor_port: u16,
    pub headless: bool,
    pub dry_run: bool,
    pub no_server_mode: bool,
    pub server_mode_aggressive: bool,
    pub cluster_appliance_sweep: bool,
    pub sweep_interval_secs: u64,
    pub restore_server_mode: bool,
    pub restore_full: bool,
    pub self_test: bool,
    pub show_help: bool,
    pub show_version: bool,
    pub state_dir: Option<PathBuf>,
    pub server_mode_dir: Option<PathBuf>,
}

impl Default for NodeDaemonConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_CLUSTER_DAEMON_PORT,
            bind_ip: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            transport_mode: None,
            join_ip: None,
            join_pin: None,
            join_monitor_port: DEFAULT_MONITOR_PORT,
            headless: false,
            dry_run: false,
            no_server_mode: false,
            // Proprietary Server Mode Aggressive + ClusterAppliance sweeper ON by default!
            server_mode_aggressive: true,
            cluster_appliance_sweep: true,
            sweep_interval_secs: DEFAULT_SWEEP_INTERVAL_SECS,
            restore_server_mode: false,
            restore_full: false,
            self_test: false,
            show_help: false,
            show_version: false,
            state_dir: None,
            server_mode_dir: None,
        }
    }
}

impl NodeDaemonConfig {
    /// Returns the effective transport mode (defaulting to `Auto` when `--transport` was not specified).
    pub fn effective_transport_mode(&self) -> ClusterTransportMode {
        self.transport_mode.unwrap_or(ClusterTransportMode::Auto)
    }

    /// Returns `true` only when live periodic background process sweeping should run.
    /// Automatically disabled under `--dry-run` or `--no-server-mode` so CI/tests never kill processes.
    pub fn should_run_periodic_sweeper(&self) -> bool {
        !self.dry_run
            && !self.no_server_mode
            && self.server_mode_aggressive
            && self.cluster_appliance_sweep
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeSelfTestReport {
    pub ok: bool,
    pub app: String,
    pub version: String,
    pub server_mode_default: String,
    pub cluster_appliance_default: bool,
    pub transport_default: String,
    pub default_port: u16,
    pub sweep_interval_secs: u64,
    pub ethernet_direct_allowed: bool,
    pub rfc1918_allowed: bool,
    pub tailscale_blocked: bool,
    pub public_ip_blocked: bool,
    pub rpc_guard_verified: bool,
    pub loopback_status_verified: bool,
    pub training_capable: bool,
    pub status_endpoint: String,
    pub checked_at_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeDryRunReport {
    pub ok: bool,
    pub app: String,
    pub version: String,
    pub dry_run: bool,
    pub server_mode_default: String,
    pub cluster_appliance: bool,
    pub transport_mode: ClusterTransportMode,
    pub port: u16,
    pub would_kill_count: i32,
    pub estimated_reclaimed_mb: f64,
    pub swept_processes: Vec<SweptProcessEntryDto>,
    pub summary: String,
    pub mutations: String,
}

pub fn parse_transport_mode(raw: &str) -> Result<ClusterTransportMode, String> {
    ClusterTransportMode::parse_loose(raw).ok_or_else(|| {
        format!(
            "Invalid --transport '{}'. Expected one of: auto, ethernet-direct, ethernet-switch, mixed-lan, wifi-lan.",
            raw.trim()
        )
    })
}

/// Validates an explicit `--bind <ip>` against `oflo_core::lan_policy`.
/// Allows unspecified (`0.0.0.0`/`::`, which triggers safe private-LAN multi-bind),
/// loopback, RFC1918 private LAN, and wired link-local `169.254.0.0/16`.
/// Strictly rejects Tailscale/CGNAT `100.64.0.0/10` and public IPs.
pub fn validate_explicit_bind_ip(ip: IpAddr) -> Result<IpAddr, String> {
    if ip.is_unspecified() {
        return Ok(ip);
    }
    let norm = lan_policy::normalize_ip(ip);
    if lan_policy::is_tailscale_cgnat(norm) {
        return Err(format!(
            "Refusing --bind on Tailscale/CGNAT IP '{norm}'. Use a private RFC1918 LAN IP, loopback, wired 169.254/16, or 0.0.0.0."
        ));
    }
    if !lan_policy::is_trusted_cluster_peer_ip(norm, true) {
        return Err(format!(
            "Refusing --bind on untrusted/public IP '{norm}'. Only private RFC1918 LAN, loopback, wired 169.254/16, or 0.0.0.0 is permitted."
        ));
    }
    Ok(norm)
}

pub fn validate_bind_ip(raw: &str) -> Result<IpAddr, String> {
    let parsed = raw
        .trim()
        .parse::<IpAddr>()
        .map_err(|_| format!("Invalid --bind IP '{raw}'."))?;
    validate_explicit_bind_ip(parsed)
}

pub fn parse_cli_args(args: &[String]) -> Result<NodeDaemonConfig, String> {
    let mut cfg = NodeDaemonConfig::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: &mut usize, flag_name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag_name}."))
        };

        if arg == "--help" || arg == "-h" {
            cfg.show_help = true;
        } else if arg == "--version" || arg == "-v" || arg == "-V" {
            cfg.show_version = true;
        } else if arg == "--headless" {
            cfg.headless = true;
        } else if arg == "--dry-run" {
            cfg.dry_run = true;
        } else if arg == "--no-server-mode" {
            cfg.no_server_mode = true;
        } else if arg == "--restore-server-mode" {
            cfg.restore_server_mode = true;
        } else if arg == "--full" || arg == "--revert-boot-tier" {
            cfg.restore_full = true;
        } else if arg == "--self-test" {
            cfg.self_test = true;
        } else if arg == "--port" {
            let v = next_val(&mut i, "--port")?;
            cfg.port = v
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid --port '{v}'. Expected 1..65535."))?;
        } else if let Some(v) = arg.strip_prefix("--port=") {
            cfg.port = v
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid --port '{v}'. Expected 1..65535."))?;
        } else if arg == "--bind" {
            let v = next_val(&mut i, "--bind")?;
            cfg.bind_ip = validate_bind_ip(&v)?;
        } else if let Some(v) = arg.strip_prefix("--bind=") {
            cfg.bind_ip = validate_bind_ip(v)?;
        } else if arg == "--transport" {
            let v = next_val(&mut i, "--transport")?;
            cfg.transport_mode = Some(parse_transport_mode(&v)?);
        } else if let Some(v) = arg.strip_prefix("--transport=") {
            cfg.transport_mode = Some(parse_transport_mode(v)?);
        } else if arg == "--join" {
            cfg.join_ip = Some(next_val(&mut i, "--join")?);
        } else if let Some(v) = arg.strip_prefix("--join=") {
            cfg.join_ip = Some(v.to_string());
        } else if arg == "--pin" {
            cfg.join_pin = Some(next_val(&mut i, "--pin")?);
        } else if let Some(v) = arg.strip_prefix("--pin=") {
            cfg.join_pin = Some(v.to_string());
        } else if arg == "--monitor-port" {
            let v = next_val(&mut i, "--monitor-port")?;
            cfg.join_monitor_port = v
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid --monitor-port '{v}'."))?;
        } else if let Some(v) = arg.strip_prefix("--monitor-port=") {
            cfg.join_monitor_port = v
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid --monitor-port '{v}'."))?;
        } else if arg == "--sweep-interval" {
            let v = next_val(&mut i, "--sweep-interval")?;
            let secs = v
                .parse::<u64>()
                .map_err(|_| format!("Invalid --sweep-interval '{v}'."))?;
            cfg.sweep_interval_secs = secs.max(15);
        } else if let Some(v) = arg.strip_prefix("--sweep-interval=") {
            let secs = v
                .parse::<u64>()
                .map_err(|_| format!("Invalid --sweep-interval '{v}'."))?;
            cfg.sweep_interval_secs = secs.max(15);
        } else if arg == "--state-dir" {
            cfg.state_dir = Some(PathBuf::from(next_val(&mut i, "--state-dir")?));
        } else if let Some(v) = arg.strip_prefix("--state-dir=") {
            cfg.state_dir = Some(PathBuf::from(v));
        } else if arg == "--server-mode-dir" {
            cfg.server_mode_dir = Some(PathBuf::from(next_val(&mut i, "--server-mode-dir")?));
        } else if let Some(v) = arg.strip_prefix("--server-mode-dir=") {
            cfg.server_mode_dir = Some(PathBuf::from(v));
        } else {
            return Err(format!("Unknown argument '{arg}'. Run 'oflo-node --help' for usage."));
        }
        i += 1;
    }

    if let Some(ref pin) = cfg.join_pin {
        let digits: String = pin.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() != 6 {
            return Err("Invalid --pin: must be exactly 6 numeric digits.".to_string());
        }
        cfg.join_pin = Some(digits);
    }
    if cfg.join_pin.is_some() && cfg.join_ip.is_none() {
        return Err("--pin requires --join <coordinator-ip>.".to_string());
    }

    Ok(cfg)
}

pub fn resolve_server_mode_toolkit_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.join("server-mode.ps1").is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("server-mode");
            if beside.join("server-mode.ps1").is_file() {
                return Some(beside);
            }
            // Walk up to find repo server-mode/ when invoked from rust/target/ or rust/bin/
            let mut cursor = Some(dir);
            for _ in 0..5 {
                if let Some(cur) = cursor {
                    let cand = cur.join("server-mode");
                    if cand.join("server-mode.ps1").is_file() {
                        return Some(cand);
                    }
                    cursor = cur.parent();
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("server-mode");
        if cand.join("server-mode.ps1").is_file() {
            return Some(cand);
        }
    }
    None
}

fn print_help() {
    println!(
        "oflo-node v{OFLO_NODE_VERSION} — Dedicated Oflo LAN Cluster PC Appliance Daemon

Usage:
  oflo-node [options]

Defaults:
  Proprietary Server Mode Aggressive (DedicatedAI) + ClusterAppliance VRAM/RAM Sweeper: ON
  Periodic Background Sweeper Interval: {DEFAULT_SWEEP_INTERVAL_SECS}s (skipped in --dry-run / --no-server-mode)
  Control Plane & Appliance API Port: :{DEFAULT_CLUSTER_DAEMON_PORT}
  Transport Mode: auto (prefers physical wired Ethernet; supports direct Ethernet 169.254.0.0/16)

Options:
  --port <u16>                   Cluster worker & local appliance port (default: {DEFAULT_CLUSTER_DAEMON_PORT})
  --bind <ip>                    Bind IP address (default: 0.0.0.0)
  --transport <mode>             auto | ethernet-direct | ethernet-switch | mixed-lan
  --join <ip>                    Pair with Main Server PC Coordinator IP (RFC1918 or wired 169.254.x.x)
  --pin <6digits>                6-digit Coordinator pairing PIN (requires --join)
  --monitor-port <u16>           Coordinator pairing port (default: {DEFAULT_MONITOR_PORT})
  --sweep-interval <secs>        Periodic VRAM/RAM background sweep interval in seconds (default: {DEFAULT_SWEEP_INTERVAL_SECS})
  --headless                     Run headless daemon without launching GUI companion
  --dry-run                      Preview Aggressive + ClusterAppliance Server Mode (zero kills/mutations)
  --no-server-mode               Skip Server Mode apply and periodic sweeper
  --restore-server-mode          Restore normal desktop baseline from immutable baseline-snapshot.json
  --full                         With --restore-server-mode: revert boot-tier settings too
  --self-test                    Run isolated appliance smoke verification and output JSON
  --state-dir <path>             Override Oflo state directory
  --server-mode-dir <path>       Override server-mode toolkit directory
  --version, -v                  Print version
  --help, -h                     Show this help"
    );
}

async fn http_get_loopback_json(port: u16, path: &str) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write GET {path}: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|e| format!("read GET {path}: {e}"))?;
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let status_code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status_code, body.to_string()))
}

/// Runs an isolated, zero-mutation smoke verification covering:
/// - Aggressive + ClusterAppliance defaults
/// - Private LAN + physical wired Ethernet Direct (`169.254.0.0/16`) vs Tailscale/public IP rejection
/// - `rpc_guard` Coordinator-IP allowlist & deadman expiry policy
/// - Live ephemeral loopback `/oflo/node/status` JSON parity with `NodeApplianceModels.cs`
pub async fn run_self_test() -> Result<NodeSelfTestReport, String> {
    let defaults = NodeDaemonConfig::default();
    let defaults_ok = defaults.server_mode_aggressive
        && defaults.cluster_appliance_sweep
        && defaults.effective_transport_mode() == ClusterTransportMode::Auto
        && defaults.port == DEFAULT_CLUSTER_DAEMON_PORT
        && defaults.should_run_periodic_sweeper();

    let ethernet_direct_allowed =
        lan_policy::validate_cluster_peer_ip("169.254.42.10", true).is_ok();
    let rfc1918_allowed = lan_policy::validate_cluster_peer_ip("192.168.10.20", true).is_ok();
    let tailscale_blocked = lan_policy::validate_cluster_peer_ip("100.64.0.1", true).is_err()
        && lan_policy::validate_cluster_peer_ip("100.100.100.100", true).is_err();
    let public_ip_blocked = lan_policy::validate_cluster_peer_ip("8.8.8.8", true).is_err();

    let now = Instant::now();
    let future = now + Duration::from_secs(15);
    let past = now.checked_sub(Duration::from_secs(1)).unwrap_or(now);
    let coord_ll: IpAddr = IpAddr::V4(Ipv4Addr::new(169, 254, 42, 10));
    let other_lan: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 99));
    let ts_ip: IpAddr = IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1));
    let rpc_guard_verified = rpc_guard::is_peer_allowed(
        coord_ll,
        coord_ll,
        LinkClass::WiredEthernet,
        future,
        now,
    )
    .is_ok()
        && rpc_guard::is_peer_allowed(coord_ll, coord_ll, LinkClass::Wifi, future, now).is_err()
        && rpc_guard::is_peer_allowed(other_lan, coord_ll, LinkClass::WiredEthernet, future, now)
            .is_err()
        && rpc_guard::is_peer_allowed(ts_ip, coord_ll, LinkClass::WiredEthernet, future, now)
            .is_err()
        && rpc_guard::is_peer_allowed(coord_ll, coord_ll, LinkClass::WiredEthernet, past, now)
            .is_err();

    // Isolated ephemeral temp directory — NEVER mutates user workstation state!
    let unique = format!(
        "oflo-node-selftest-{}-{}",
        std::process::id(),
        Utc::now().timestamp_nanos_opt().unwrap_or(0)
    );
    let temp_state = std::env::temp_dir().join(unique);
    let _ = std::fs::create_dir_all(&temp_state);

    let loopback_status_verified = {
        let store = Arc::new(OfloConfigStore::new(&temp_state, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let toolkit = resolve_server_mode_toolkit_dir(None);
        let sm = Arc::new(ServerModeController::new(toolkit, Some(temp_state.clone())));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));

        let res = match start_cluster_daemon(sup, IpAddr::V4(Ipv4Addr::LOCALHOST), 0).await {
            Ok((addr, tx, handle)) => {
                let verified = match http_get_loopback_json(addr.port(), "/oflo/node/status").await {
                    Ok((200, body)) => {
                        match serde_json::from_str::<NodeApplianceStatusDto>(&body) {
                            Ok(dto) => {
                                dto.daemon_online
                                    && dto.training_capable
                                    && dto.ofrp_v2
                                    && dto.gpu_capabilities.is_some()
                                    && dto.server_mode.cluster_appliance
                                    && dto.network.transport_mode == ClusterTransportMode::Auto
                                    && !dto.operating_state.is_empty()
                            }
                            Err(_) => false,
                        }
                    }
                    _ => false,
                };
                let _ = tx.send(());
                let _ = handle.await;
                verified
            }
            Err(_) => false,
        };
        res
    };

    let _ = std::fs::remove_dir_all(&temp_state);

    let ok = defaults_ok
        && ethernet_direct_allowed
        && rfc1918_allowed
        && tailscale_blocked
        && public_ip_blocked
        && rpc_guard_verified
        && loopback_status_verified;

    Ok(NodeSelfTestReport {
        ok,
        app: "oflo-node".to_string(),
        version: OFLO_NODE_VERSION.to_string(),
        server_mode_default: "Aggressive".to_string(),
        cluster_appliance_default: defaults.cluster_appliance_sweep,
        transport_default: format!("{:?}", defaults.effective_transport_mode()),
        default_port: defaults.port,
        sweep_interval_secs: defaults.sweep_interval_secs,
        ethernet_direct_allowed,
        rfc1918_allowed,
        tailscale_blocked,
        public_ip_blocked,
        rpc_guard_verified,
        loopback_status_verified,
        training_capable: loopback_status_verified,
        status_endpoint: format!("http://127.0.0.1:{}/oflo/node/status", defaults.port),
        checked_at_utc: Utc::now().to_rfc3339(),
    })
}

pub async fn join_coordinator_with_pin(
    store: Arc<OfloConfigStore>,
    coordinator_ip: &str,
    pin: &str,
    transport_mode: ClusterTransportMode,
    monitor_port: u16,
) -> Result<String, String> {
    let allow_ll = transport_mode.allows_wired_link_local();
    let clean_ip = lan_policy::validate_cluster_peer_ip(coordinator_ip, allow_ll)?;
    let digits: String = pin.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() != 6 {
        return Err("Pairing PIN must be exactly 6 numeric digits.".to_string());
    }

    let mut cfg = store.load();
    cfg.cluster.set_transport_mode(transport_mode);
    let machine_name = cfg.machine_name.clone();
    let _ = store.save(cfg, false);

    let client = OfloControlClient::new(Some(store));
    let res = client
        .claim_cluster_pair(
            &clean_ip,
            &digits,
            Some(&machine_name),
            monitor_port,
            allow_ll,
            true,
        )
        .await;
    if !res.ok {
        return Err(format!(
            "Failed to pair with Coordinator {clean_ip}:{monitor_port} (HTTP {}): {}",
            res.status_code, res.error
        ));
    }
    let host_name = res
        .data
        .map(|d| d.host_name)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| clean_ip.clone());
    Ok(format!("Paired with Coordinator {host_name} ({clean_ip})."))
}

async fn run_restore_command(cli: &NodeDaemonConfig) -> i32 {
    let state_dir = cli
        .state_dir
        .clone()
        .unwrap_or_else(OfloConfigStore::default_state_dir);
    let toolkit = resolve_server_mode_toolkit_dir(cli.server_mode_dir.as_deref());
    let store = OfloConfigStore::new(&state_dir, None);
    let sm = ServerModeController::new(toolkit, None).with_repo_root(store.resolve_repo_root());
    let res = sm
        .execute_restore_action(cli.restore_full, cli.dry_run)
        .await;
    println!(
        "{}",
        serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
    );
    if res.ok {
        0
    } else {
        1
    }
}

async fn run_dry_run_preview(cli: &NodeDaemonConfig) -> i32 {
    let state_dir = cli
        .state_dir
        .clone()
        .unwrap_or_else(OfloConfigStore::default_state_dir);
    let toolkit = resolve_server_mode_toolkit_dir(cli.server_mode_dir.as_deref());
    let store = OfloConfigStore::new(&state_dir, None);
    let sm = ServerModeController::new(toolkit, None).with_repo_root(store.resolve_repo_root());

    let (ok, would_kill_count, estimated_reclaimed_mb, swept_processes, summary) =
        if !cli.no_server_mode && cli.server_mode_aggressive {
            let res = sm
                .execute_cluster_appliance_action(ServerModeActionKind::ApplyClusterAppliance, true)
                .await;
            let now_ts = Utc::now().to_rfc3339();
            let procs: Vec<SweptProcessEntryDto> = res
                .effective_swept_processes(true)
                .into_iter()
                .map(|p| SweptProcessEntryDto {
                    pid: p.pid,
                    name: p.name,
                    ram_mb: p.ram_mb,
                    vram_mb: p.vram_mb,
                    swept_at_utc: Some(now_ts.clone()),
                })
                .collect();
            (
                res.ok,
                res.effective_would_kill_count(),
                res.effective_estimated_reclaimed_mb(),
                procs,
                res.summary,
            )
        } else {
            (
                true,
                0,
                0.0,
                Vec::new(),
                "Dry-run preview complete (--no-server-mode set; zero Server Mode changes)."
                    .to_string(),
            )
        };

    let report = NodeDryRunReport {
        ok,
        app: "oflo-node".to_string(),
        version: OFLO_NODE_VERSION.to_string(),
        dry_run: true,
        server_mode_default: "Aggressive".to_string(),
        cluster_appliance: cli.cluster_appliance_sweep && !cli.no_server_mode,
        transport_mode: cli.effective_transport_mode(),
        port: cli.port,
        would_kill_count,
        estimated_reclaimed_mb,
        swept_processes,
        summary,
        mutations: "none".to_string(),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
    );
    if ok {
        0
    } else {
        1
    }
}

async fn run_daemon(cli: NodeDaemonConfig) -> i32 {
    if let Err(err) = validate_explicit_bind_ip(cli.bind_ip) {
        eprintln!("Error: {err}");
        return 2;
    }

    let state_dir = cli
        .state_dir
        .clone()
        .unwrap_or_else(OfloConfigStore::default_state_dir);
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let _ = store.ensure_host_auth_token();

    let effective_transport = {
        let mut cfg = store.load();
        cfg.role = OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.set_node_mode(ClusterMachineRole::Host);
        cfg.cluster.contribute_host_hardware = true;
        if let Some(explicit_transport) = cli.transport_mode {
            cfg.cluster.set_transport_mode(explicit_transport);
        }
        let resolved_transport = cfg.cluster.transport_mode;
        if let Some(ref join_ip) = cli.join_ip {
            let allow_ll = resolved_transport.allows_wired_link_local();
            match lan_policy::validate_cluster_peer_ip(join_ip, allow_ll) {
                Ok(norm) => {
                    cfg.cluster.manual_peer_ips.retain(|ip| ip != &norm);
                    cfg.cluster.manual_peer_ips.insert(0, norm);
                }
                Err(err) => {
                    eprintln!("Invalid --join Coordinator IP '{join_ip}': {err}");
                    return 2;
                }
            }
        }
        let _ = store.save(cfg, false);
        resolved_transport
    };

    if let (Some(ref join_ip), Some(ref pin)) = (&cli.join_ip, &cli.join_pin) {
        match join_coordinator_with_pin(
            Arc::clone(&store),
            join_ip,
            pin,
            effective_transport,
            cli.join_monitor_port,
        )
        .await
        {
            Ok(msg) => eprintln!("[oflo-node] {msg}"),
            Err(err) => {
                eprintln!("[oflo-node] {err}");
                return 1;
            }
        }
    }

    let toolkit = resolve_server_mode_toolkit_dir(cli.server_mode_dir.as_deref());
    let sm = Arc::new(
        ServerModeController::new(toolkit, None).with_repo_root(store.resolve_repo_root()),
    );

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let mut sup_inner = ClusterSupervisorState::new(
        Arc::clone(&store),
        Arc::clone(&pairing),
        Arc::clone(&sm),
    );
    sup_inner.training_capable = true;
    let sup = Arc::new(sup_inner);
    sup.enable_live_container_training(true);

    // Advertise dedicated cluster node over multi-NIC UDP :11437 (wired/direct-Ethernet + RFC1918)
    let discovery = LanDiscoveryService::new(DISCOVERY_PORT);
    let beacon_profile = sup
        .local_profile
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let cfg_now = store.load();
    let beacon_host_name = cfg_now.machine_name.clone();
    let beacon_gpu_name = beacon_profile
        .gpus
        .first()
        .map(|g| g.name.clone())
        .unwrap_or_default();
    let beacon_vram_mb = beacon_profile.total_vram_mb().min(i32::MAX as u64) as i32;
    let node_port = cli.port;

    let store_for_beacon = Arc::clone(&store);
    discovery.start_cluster_beacon_with_mode_provider(
        move || {
            let c = store_for_beacon.load();
            (
                c.cluster.transport_mode,
                c.cluster.preferred_nic_name.clone(),
            )
        },
        node_port,
        move |ip_str| LanBeaconPacket {
            proto: BEACON_PROTOCOL.to_string(),
            host_name: beacon_host_name.clone(),
            lan_ip: ip_str.to_string(),
            router_port: 11434,
            monitor_port: DEFAULT_MONITOR_PORT,
            gpu_name: beacon_gpu_name.clone(),
            vram_total_mb: beacon_vram_mb,
            active_model: "oflo-node".to_string(),
            slots: 1,
            pairing_open: false,
        },
    );

    // Bind strictly via resolve_cluster_bind_ips() BEFORE slow startup Server Mode Apply / Docker probe
    // so :11438 /oflo/node/status is immediately reachable for UI & auto-update health checks.
    let bind_ips = lan_policy::resolve_cluster_bind_ips(
        effective_transport,
        cfg_now.cluster.preferred_nic_name.as_deref(),
    );
    let (addr, shutdown_tx, server_handle) = if cli.bind_ip.is_unspecified() {
        match oflo_core::cluster::supervisor::start_cluster_daemon_multi_bind(
            Arc::clone(&sup),
            &bind_ips,
            cli.port,
        )
        .await
        {
            Ok((addrs, tx, handle)) => {
                let first = addrs
                    .first()
                    .copied()
                    .unwrap_or_else(|| std::net::SocketAddr::from(([127, 0, 0, 1], cli.port)));
                (first, tx, handle)
            }
            Err(e) => {
                eprintln!(
                    "[oflo-node] Failed to multi-bind cluster appliance daemon on :{}: {e}",
                    cli.port
                );
                discovery.stop_host_beacon();
                return 1;
            }
        }
    } else {
        match start_cluster_daemon(Arc::clone(&sup), cli.bind_ip, cli.port).await {
            Ok(x) => x,
            Err(e) => {
                eprintln!(
                    "[oflo-node] Failed to bind cluster appliance daemon on {}:{}: {e}",
                    cli.bind_ip, cli.port
                );
                discovery.stop_host_beacon();
                return 1;
            }
        }
    };

    // Run startup Server Mode Apply (Aggressive + ClusterAppliance) and Docker runtime probe
    // asynchronously after :11438 is bound so startup never blocks HTTP status/health checks.
    {
        let sm_startup = Arc::clone(&sm);
        let apply_server_mode = !cli.no_server_mode && cli.server_mode_aggressive;
        tokio::spawn(async move {
            if apply_server_mode {
                eprintln!(
                    "[oflo-node] Applying Proprietary Server Mode (Aggressive + ClusterAppliance)..."
                );
                let apply_res = sm_startup
                    .execute_cluster_appliance_action(
                        ServerModeActionKind::ApplyClusterAppliance,
                        false,
                    )
                    .await;
                if apply_res.ok {
                    eprintln!("[oflo-node] Server Mode active: {}", apply_res.summary);
                } else {
                    eprintln!(
                        "[oflo-node] Warning: Server Mode apply exited {} ({}); daemon continuing.",
                        apply_res.exit_code, apply_res.summary
                    );
                }
            }
            if let Ok((backend, mode, image)) = tokio::task::spawn_blocking(|| {
                let hw_probe = oflo_core::cluster::container_train::detect_local_hardware();
                let docker_probe = oflo_core::cluster::container_train::probe_docker_runtime(
                    hw_probe.primary_backend,
                    true,
                    false,
                );
                (
                    hw_probe.primary_backend.as_str().to_string(),
                    docker_probe.recommended_mode.as_str().to_string(),
                    docker_probe.image_tag,
                )
            })
            .await
            {
                eprintln!(
                    "[oflo-node] Container training ready (hardware={backend}, runtime={mode}, image={image})"
                );
            }
        });
    }

    // Periodic background VRAM/RAM sweeper (strictly skipped under --dry-run or --no-server-mode)
    let sweeper_handle = if cli.should_run_periodic_sweeper() {
        let sm_bg = Arc::clone(&sm);
        let interval_secs = cli.sweep_interval_secs;
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
            ticker.tick().await; // Skip immediate duplicate right after startup Apply
            loop {
                ticker.tick().await;
                let sweep = sm_bg
                    .execute_cluster_appliance_action(ServerModeActionKind::SweepProcesses, false)
                    .await;
                if sweep.ok && sweep.effective_would_kill_count() > 0 {
                    eprintln!("[oflo-node] Periodic sweep: {}", sweep.summary);
                }
            }
        }))
    } else {
        None
    };

    // Register supervised live WorkerAgent spawn factory so GUI pairing (POST /oflo/node/join)
    // spawns immediately, drains prior JoinHandles cleanly on re-pair, and restarts crashed/exited
    // WorkerAgent tasks via a bounded CrashWatchdog (exponential backoff + circuit breaker).
    let worker_watchdog = Arc::new(CrashWatchdog::new(
        "oflo-node/worker-agent",
        default_worker_watchdog_config(),
    ));

    type SupervisedWorkerSlot = (
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    );
    let worker_handles_slot: Arc<std::sync::Mutex<Option<SupervisedWorkerSlot>>> =
        Arc::new(std::sync::Mutex::new(None));
    {
        let sup_factory = Arc::clone(&sup);
        let store_factory = Arc::clone(&store);
        let state_dir_factory = state_dir.clone();
        let bound_port = addr.port();
        let slot_factory = Arc::clone(&worker_handles_slot);

        let build_worker_cfg = move |coord_url: &str, token: &str| {
            let cfg = store_factory.load();
            let route_wlc = lan_policy::select_matching_local_cluster_iface(
                parse_endpoint_ip(coord_url),
                cfg.cluster.transport_mode,
                cfg.cluster.preferred_nic_name.as_deref(),
            )
            .map(|c| {
                lan_policy::classify_wire_link_class(
                    IpAddr::V4(c.iface.address),
                    c.iface.link_class,
                )
            })
            .unwrap_or(WireLinkClass::LanWifi);
            let mut wcfg = WorkerAgentConfig::default_for_node(
                coord_url.to_string(),
                token.to_string(),
                sup_factory.node_id.clone(),
                cfg.machine_name.clone(),
                "node".to_string(),
                state_dir_factory.clone(),
                store_factory.resolve_engine_dir(),
            );
            for extra_ip in &cfg.cluster.manual_peer_ips {
                let trimmed = extra_ip.trim();
                if !trimmed.is_empty() {
                    let cand = format!("http://{trimmed}:{DEFAULT_CLUSTER_DAEMON_PORT}");
                    if !cand.eq_ignore_ascii_case(coord_url)
                        && !wcfg
                            .backup_coordinator_urls
                            .iter()
                            .any(|b| b.eq_ignore_ascii_case(&cand))
                    {
                        wcfg.backup_coordinator_urls.push(cand);
                    }
                }
            }
            for h in [&cfg.lan_host, &cfg.last_known_lan_host].into_iter().flatten() {
                let trimmed = h.ip.trim();
                if !trimmed.is_empty() {
                    let cand = format!("http://{trimmed}:{DEFAULT_CLUSTER_DAEMON_PORT}");
                    if !cand.eq_ignore_ascii_case(coord_url)
                        && !wcfg
                            .backup_coordinator_urls
                            .iter()
                            .any(|b| b.eq_ignore_ascii_case(&cand))
                    {
                        wcfg.backup_coordinator_urls.push(cand);
                    }
                }
            }
            wcfg.transport_mode = cfg.cluster.transport_mode;
            wcfg.preferred_nic_name = cfg.cluster.preferred_nic_name.clone();
            wcfg.contribute_hardware = cfg.cluster.contribute_host_hardware;
            wcfg.lease_ttl_sec = resolve_lease_ttl_for_link(
                route_wlc,
                Some(cfg.cluster.lease_ttl_sec),
                DEFAULT_LEASE_TTL_SEC,
            );
            wcfg.model_cache_cap_gb = cfg.cluster.model_cache_cap_gb;
            wcfg.local_daemon_port = bound_port;
            wcfg
        };
        let build_worker_cfg = Arc::new(build_worker_cfg);

        let wire_snapshot_cb = |agent: &Arc<oflo_core::cluster::worker_agent::WorkerAgent>,
                                sup_ref: &Arc<ClusterSupervisorState>| {
            let sup_cb = Arc::clone(sup_ref);
            agent.set_snapshot_callback(Arc::new(move |snap| {
                let throughput = if matches!(
                    snap.phase,
                    WorkerPhase::Training
                        | WorkerPhase::PullingShard
                        | WorkerPhase::UploadingDelta
                        | WorkerPhase::EvalOffload
                ) {
                    *sup_cb
                        .local_worker_throughput
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                } else {
                    None
                };
                sup_cb.set_local_worker_snapshot(
                    snap.phase,
                    snap.worker_error,
                    snap.sync_progress_pct,
                    throughput,
                    Some(snap.active_work_unit),
                );
            }));
        };

        let sup_spawn = Arc::clone(&sup);
        let store_spawn = Arc::clone(&store);
        let pairing_spawn = Arc::clone(&pairing);
        let watchdog_spawn = Arc::clone(&worker_watchdog);
        let spawn_fn = move |coord_url: String, token: String| {
            // Take and signal any prior supervised WorkerAgent immediately; its JoinHandle is
            // drained cleanly inside the new supervisor task BEFORE starting the new WorkerAgent.
            let prev_slot = slot_factory
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            let prev_handle = if let Some((old_stop_tx, old_sup_handle)) = prev_slot {
                let _ = old_stop_tx.send(());
                Some(old_sup_handle)
            } else {
                None
            };

            let wcfg = build_worker_cfg(&coord_url, &token);
            let agent = Arc::new(WorkerAgent::new(
                wcfg,
                Arc::clone(&sup_spawn.worker_wake_notify),
            ));
            let wc = agent.control_handle();
            wire_snapshot_cb(&agent, &sup_spawn);

            let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
            let sup_loop = Arc::clone(&sup_spawn);
            let store_loop = Arc::clone(&store_spawn);
            let pairing_loop = Arc::clone(&pairing_spawn);
            let build_cfg_loop = Arc::clone(&build_worker_cfg);
            let wd_loop = Arc::clone(&watchdog_spawn);
            let supervisor_handle = tokio::spawn(async move {
                if let Some(mut old_h) = prev_handle {
                    tokio::select! {
                        _ = &mut stop_rx => {
                            let _ = old_h.await;
                            return;
                        }
                        _ = &mut old_h => {}
                    }
                }

                let (mut current_wtx, w_rx) = tokio::sync::oneshot::channel::<()>();
                let mut current_agent = agent;
                let mut current_wh = tokio::spawn(Arc::clone(&current_agent).run_loop(w_rx));
                wd_loop.reset();
                wd_loop.record_start();

                loop {
                    tokio::select! {
                        _ = &mut stop_rx => {
                            let _ = current_wtx.send(());
                            let _ = current_wh.await;
                            break;
                        }
                        join_res = &mut current_wh => {
                            let reason = match join_res {
                                Ok(()) => "WorkerAgent task exited unexpectedly".to_string(),
                                Err(e) if e.is_panic() => "WorkerAgent task panicked".to_string(),
                                Err(e) => format!("WorkerAgent task failed: {e}"),
                            };
                            sup_loop.clear_worker_control();
                            current_agent.stop_active_workload().await;
                            let sleep_dur = match wd_loop.record_exit(reason.clone()) {
                                WatchdogDecision::RestartAfter {
                                    attempt,
                                    max_attempts,
                                    delay,
                                } => {
                                    let msg = format!(
                                        "{reason}; restarting WorkerAgent in {}ms (attempt {attempt}/{max_attempts})",
                                        delay.as_millis()
                                    );
                                    eprintln!("[oflo-node] {msg}");
                                    sup_loop.set_local_worker_snapshot(
                                        WorkerPhase::Error,
                                        Some(msg),
                                        None,
                                        None,
                                        None,
                                    );
                                    delay
                                }
                                WatchdogDecision::CircuitOpen {
                                    cooldown,
                                    reason: cb_reason,
                                    ..
                                } => {
                                    eprintln!("[oflo-node] {cb_reason}");
                                    sup_loop.set_local_worker_snapshot(
                                        WorkerPhase::Error,
                                        Some(cb_reason),
                                        None,
                                        None,
                                        None,
                                    );
                                    cooldown
                                }
                            };
                            tokio::select! {
                                _ = &mut stop_rx => break,
                                _ = tokio::time::sleep(sleep_dur) => {}
                            }

                            // Reload current coordinator URL & paired_host_token so re-pairs are preserved across restarts.
                            let latest_cfg = store_loop.load();
                            let next_coord_url = latest_cfg
                                .cluster
                                .manual_peer_ips
                                .first()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    latest_cfg
                                        .lan_host
                                        .as_ref()
                                        .map(|h| h.ip.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                })
                                .map(|ip| format!("http://{ip}:{DEFAULT_CLUSTER_DAEMON_PORT}"))
                                .unwrap_or_else(|| coord_url.clone());
                            let next_token = pairing_loop
                                .get_paired_host_token()
                                .filter(|t| !t.trim().is_empty())
                                .unwrap_or_else(|| token.clone());
                            let next_cfg = build_cfg_loop(&next_coord_url, &next_token);
                            let (next_agent, next_wtx, next_wh) = spawn_worker_agent(
                                next_cfg,
                                Arc::clone(&sup_loop.worker_wake_notify),
                            );
                            wire_snapshot_cb(&next_agent, &sup_loop);
                            sup_loop.attach_worker_control(next_agent.control_handle());
                            let _ = &current_agent;
                            current_agent = next_agent;
                            current_wtx = next_wtx;
                            current_wh = next_wh;
                            wd_loop.record_start();
                        }
                    }
                }
            });

            *slot_factory.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((stop_tx, supervisor_handle));
            Some(wc)
        };
        let spawn_arc: oflo_core::cluster::supervisor::WorkerSpawnFactory = Arc::new(spawn_fn);
        sup.set_worker_spawn_factory(Arc::clone(&spawn_arc));

        // Resolve coordinator IP: cli.join_ip -> manual_peer_ips[0] -> cfg.lan_host.ip
        let cfg = store.load();
        let coord_ip = cli
            .join_ip
            .clone()
            .or_else(|| cfg.cluster.manual_peer_ips.first().cloned())
            .or_else(|| {
                cfg.lan_host
                    .as_ref()
                    .map(|h| h.ip.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        if let Some(ip) = coord_ip {
            // Read paired_host_token (never send this node's own local host_auth_token!).
            let token = pairing
                .get_paired_host_token()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_default();
            if !token.is_empty() {
                if let Some(wc) =
                    spawn_arc(format!("http://{ip}:{DEFAULT_CLUSTER_DAEMON_PORT}"), token)
                {
                    sup.attach_worker_control(wc);
                }
            }
        }
    }

    eprintln!(
        "[oflo-node] v{OFLO_NODE_VERSION} listening on http://{addr} (transport={:?}, headless={}, serverModeAggressive={}, periodicSweep={})",
        effective_transport,
        cli.headless,
        cli.server_mode_aggressive && !cli.no_server_mode,
        cli.should_run_periodic_sweeper()
    );

    let mut server_handle = server_handle;
    let mut server_exited_early = false;
    let mut exit_code = 0;
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            eprintln!("[oflo-node] Shutting down cluster appliance daemon cleanly...");
        }
        res = &mut server_handle => {
            server_exited_early = true;
            exit_code = 1;
            match res {
                Ok(()) => {
                    eprintln!("[oflo-node] Cluster appliance HTTP server exited unexpectedly.");
                }
                Err(e) => {
                    eprintln!("[oflo-node] Cluster appliance HTTP server task failed: {e}");
                }
            }
        }
    }

    let worker_handle = worker_handles_slot
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some((stop_tx, sup_handle)) = worker_handle {
        let _ = stop_tx.send(());
        let _ = sup_handle.await;
    }
    discovery.stop_host_beacon();
    if let Some(h) = sweeper_handle {
        h.abort();
    }
    if !server_exited_early {
        let _ = shutdown_tx.send(());
        let _ = server_handle.await;
    }
    exit_code
}

#[tokio::main]
async fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_cli_args(&raw_args) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(2);
        }
    };

    if cli.show_help {
        print_help();
        return;
    }
    if cli.show_version {
        println!("oflo-node {OFLO_NODE_VERSION}");
        return;
    }
    if cli.self_test {
        match run_self_test().await {
            Ok(report) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
                std::process::exit(if report.ok { 0 } else { 1 });
            }
            Err(err) => {
                eprintln!("{{\"ok\":false,\"app\":\"oflo-node\",\"error\":\"{err}\"}}");
                std::process::exit(1);
            }
        }
    }
    if cli.restore_server_mode {
        std::process::exit(run_restore_command(&cli).await);
    }
    if cli.dry_run {
        std::process::exit(run_dry_run_preview(&cli).await);
    }

    std::process::exit(run_daemon(cli).await);
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use axum::{Json, Router};
    use oflo_core::models::{OfloConfig, PairClaimRequest, PairClaimResponse};
    use tempfile::TempDir;

    #[test]
    fn default_config_enables_aggressive_server_mode_and_cluster_appliance() {
        let cfg = NodeDaemonConfig::default();
        assert_eq!(cfg.port, 11438);
        assert_eq!(cfg.transport_mode, None);
        assert_eq!(cfg.effective_transport_mode(), ClusterTransportMode::Auto);
        assert!(cfg.server_mode_aggressive);
        assert!(cfg.cluster_appliance_sweep);
        assert_eq!(cfg.sweep_interval_secs, 120);
        assert!(cfg.should_run_periodic_sweeper());

        let mut dry = cfg.clone();
        dry.dry_run = true;
        assert!(!dry.should_run_periodic_sweeper());

        let mut no_sm = cfg;
        no_sm.no_server_mode = true;
        assert!(!no_sm.should_run_periodic_sweeper());
    }

    #[test]
    fn cli_parser_handles_all_flags_and_rejects_invalid_inputs() {
        let parsed = parse_cli_args(&[
            "--port".into(),
            "11450".into(),
            "--transport".into(),
            "ethernet-direct".into(),
            "--join".into(),
            "169.254.42.10".into(),
            "--pin".into(),
            "482915".into(),
            "--headless".into(),
            "--dry-run".into(),
            "--sweep-interval=60".into(),
        ])
        .expect("valid flags");
        assert_eq!(parsed.port, 11450);
        assert_eq!(parsed.transport_mode, Some(ClusterTransportMode::EthernetDirect));
        assert_eq!(parsed.join_ip.as_deref(), Some("169.254.42.10"));
        assert_eq!(parsed.join_pin.as_deref(), Some("482915"));
        assert!(parsed.headless);
        assert!(parsed.dry_run);
        assert_eq!(parsed.sweep_interval_secs, 60);

        let restore = parse_cli_args(&[
            "--restore-server-mode".into(),
            "--full".into(),
            "--dry-run".into(),
        ])
        .expect("restore flags");
        assert!(restore.restore_server_mode);
        assert!(restore.restore_full);
        assert!(restore.dry_run);

        assert!(parse_cli_args(&["--transport".into(), "public-wan".into()]).is_err());
        assert!(parse_cli_args(&["--pin".into(), "123".into(), "--join".into(), "192.168.1.2".into()]).is_err());
        assert!(parse_cli_args(&["--pin".into(), "123456".into()]).is_err());
        assert!(parse_cli_args(&["--unknown-flag".into()]).is_err());
    }

    #[tokio::test]
    async fn self_test_verifies_defaults_lan_boundaries_rpc_guard_and_loopback_node_status() {
        let report = run_self_test().await.expect("self test report");
        assert!(report.ok);
        assert_eq!(report.app, "oflo-node");
        assert_eq!(report.server_mode_default, "Aggressive");
        assert!(report.cluster_appliance_default);
        assert_eq!(report.transport_default, "Auto");
        assert!(report.ethernet_direct_allowed);
        assert!(report.rfc1918_allowed);
        assert!(report.tailscale_blocked);
        assert!(report.public_ip_blocked);
        assert!(report.rpc_guard_verified);
        assert!(report.loopback_status_verified);
        assert!(report.training_capable);
    }

    #[tokio::test]
    async fn live_loopback_node_status_matches_node_appliance_models_camel_case_wire_contract() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));

        let (addr, tx, handle) = start_cluster_daemon(sup, IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .expect("bind loopback daemon");

        let resp = reqwest::get(format!("http://{addr}/oflo/node/status"))
            .await
            .expect("GET /oflo/node/status");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let raw_val: serde_json::Value = resp.json().await.expect("valid JSON");

        // Verify exact camelCase keys consumed by local-aide/oflo-node-ui/Models/NodeApplianceModels.cs
        assert_eq!(raw_val.get("daemonOnline").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            raw_val.get("trainingCapable").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            raw_val.get("trainingActive").and_then(|v| v.as_bool()),
            Some(false)
        );
        assert_eq!(
            raw_val.get("trainingRound").and_then(|v| v.as_u64()),
            Some(0)
        );
        assert!(raw_val.get("operatingState").and_then(|v| v.as_str()).is_some());
        assert!(raw_val.get("coordinator").is_some());
        assert!(raw_val.get("network").and_then(|n| n.get("transportMode")).is_some());
        assert_eq!(
            raw_val
                .get("serverMode")
                .and_then(|s| s.get("clusterAppliance"))
                .and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            raw_val
                .get("serverMode")
                .and_then(|s| s.get("rollbackAvailable"))
                .and_then(|v| v.as_bool()),
            Some(true)
        );

        assert_eq!(
            raw_val.get("ofrpV2").and_then(|v| v.as_bool()),
            Some(true)
        );
        let gpu_caps = raw_val
            .get("gpuCapabilities")
            .expect("additive gpuCapabilities object present");
        assert!(gpu_caps.get("smTrack").and_then(|v| v.as_str()).is_some());
        assert!(gpu_caps.get("totalVramMb").and_then(|v| v.as_u64()).is_some());
        assert!(gpu_caps.get("freeVramMb").and_then(|v| v.as_u64()).is_some());
        assert!(gpu_caps.get("cpuFallback").and_then(|v| v.as_bool()).is_some());

        let dto: NodeApplianceStatusDto =
            serde_json::from_value(raw_val).expect("deserialize NodeApplianceStatusDto");
        assert!(dto.daemon_online);
        assert!(dto.training_capable);
        assert!(dto.ofrp_v2);
        assert!(dto.gpu_capabilities.is_some());
        assert!(!dto.training_active);
        assert!(dto.server_mode.cluster_appliance);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn join_coordinator_claims_real_pin_over_loopback_and_rejects_tailscale_and_bad_pin() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));

        // Tailscale CGNAT and public IPs rejected before touching the network
        let ts_err = join_coordinator_with_pin(
            Arc::clone(&store),
            "100.64.0.10",
            "482915",
            ClusterTransportMode::EthernetDirect,
            11435,
        )
        .await
        .unwrap_err();
        assert!(!ts_err.is_empty());

        let pub_err = join_coordinator_with_pin(
            Arc::clone(&store),
            "8.8.8.8",
            "482915",
            ClusterTransportMode::Auto,
            11435,
        )
        .await
        .unwrap_err();
        assert!(!pub_err.is_empty());

        // Mock Coordinator /pair/claim accepting PIN 482915
        let app = Router::new().route(
            "/pair/claim",
            post(|Json(req): Json<PairClaimRequest>| async move {
                if req.pin == "482915" {
                    (
                        axum::http::StatusCode::OK,
                        Json(serde_json::to_value(PairClaimResponse {
                            lan_ip: "127.0.0.1".to_string(),
                            lan_ips: vec!["127.0.0.1".to_string()],
                            token: "a".repeat(64),
                            host_name: "MAIN-SERVER".to_string(),
                            router_port: 11434,
                            monitor_port: 11435,
                            paired_at_utc: Utc::now(),
                            config: OfloConfig::default(),
                        })
                        .unwrap()),
                    )
                } else {
                    (
                        axum::http::StatusCode::UNAUTHORIZED,
                        Json(serde_json::json!({ "ok": false, "error": "invalid_pin" })),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Wrong PIN fails cleanly
        assert!(join_coordinator_with_pin(
            Arc::clone(&store),
            "127.0.0.1",
            "000000",
            ClusterTransportMode::Auto,
            port,
        )
        .await
        .is_err());

        // Valid PIN claims token & persists OfloRole::Cluster (worker)
        let ok_msg = join_coordinator_with_pin(
            Arc::clone(&store),
            "127.0.0.1",
            "482915",
            ClusterTransportMode::Auto,
            port,
        )
        .await
        .expect("valid PIN join must succeed");
        assert!(ok_msg.contains("MAIN-SERVER"));
        let saved = store.load();
        assert_eq!(saved.role, OfloRole::Cluster);
        assert!(saved.cluster.enabled);
        assert!(!saved.cluster.is_coordinator);
        assert_eq!(store.load_secrets().paired_host_token, "a".repeat(64));

        srv.abort();
    }

    #[tokio::test]
    async fn node_appliance_executes_container_train_worker_and_handles_drain_restore_rpcs() {
        use oflo_core::cluster::container_train::{
            BoxFuture, ContainerLaunchSpec, ContainerProcessLauncher, InferenceDrainHooks,
            InferenceDrainResult, WorkerDrainTarget,
        };
        use oflo_core::cluster::models::{
            HeartbeatDirective, InferenceRole, LeaseState, TrainingTier, WorkUnitSpec,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountedDrain {
            drain_calls: Arc<AtomicUsize>,
        }
        impl InferenceDrainHooks for CountedDrain {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                let c = Arc::clone(&self.drain_calls);
                Box::pin(async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    InferenceDrainResult {
                        node_id: "node-appliance".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["rpc-server.exe".into()],
                        vram_free_mb_after: Some(11_800),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                Box::pin(async move {
                    InferenceDrainResult {
                        node_id: t.node_id,
                        target_ip: Some(t.peer_ip),
                        ok: true,
                        stopped_processes: Vec::new(),
                        vram_free_mb_after: None,
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async { Ok(()) })
            }
            fn restore_remote_worker(&self, _: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async { Ok(()) })
            }
        }

        struct NoopWorkerLaunch {
            launches: Arc<AtomicUsize>,
        }
        impl ContainerProcessLauncher for NoopWorkerLaunch {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                _log_file: &Path,
            ) -> Result<Option<oflo_core::cluster::supervisor::ZeroZombieChildGuard>, String> {
                self.launches.fetch_add(1, Ordering::SeqCst);
                Ok(None)
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir.clone())));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));

        let drain_calls = Arc::new(AtomicUsize::new(0));
        let launches = Arc::new(AtomicUsize::new(0));
        let wcfg = WorkerAgentConfig::default_for_node(
            "http://127.0.0.1:11438".into(),
            "0123456789abcdef0123456789abcdef".into(),
            sup.node_id.clone(),
            "APPLIANCE-NODE".into(),
            "node".into(),
            state_dir,
            tmp.path().join("engine"),
        );
        let agent = Arc::new(oflo_core::cluster::worker_agent::WorkerAgent::new_with_workspace(
            wcfg,
            tmp.path().join("workspace"),
            100_000_000_000,
            Arc::clone(&sup.worker_wake_notify),
        ));
        agent.set_container_hooks(
            Arc::new(NoopWorkerLaunch {
                launches: Arc::clone(&launches),
            }),
            Arc::new(CountedDrain {
                drain_calls: Arc::clone(&drain_calls),
            }),
        );
        sup.attach_worker_control(agent.control_handle());

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();

        // 1. Coordinator pre-flight drain RPC drains local inference on the appliance
        let client = reqwest::Client::new();
        let drain_resp: serde_json::Value = client
            .post(format!("http://{addr}/oflo/cluster/worker/drain-inference"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(drain_resp["ok"], true);
        assert_eq!(drain_resp["drained"], true);
        assert_eq!(drain_calls.load(Ordering::SeqCst), 1);

        // 2. Appliance WorkerAgent executes WorkUnitSpec::ContainerTrainWorker directive
        let dir = HeartbeatDirective {
            ok: true,
            cluster_epoch: 2,
            lease_state: LeaseState::Active,
            lease_ttl_sec: 12,
            expires_utc: Utc::now() + chrono::Duration::seconds(12),
            next_heartbeat_sec: 3,
            assigned_training_tier: TrainingTier::FullGpu,
            assigned_inference_role: InferenceRole::Offline,
            work_unit_id: Some("node-ct-1".into()),
            work_unit: WorkUnitSpec::ContainerTrainWorker {
                run_id: "node-ct-1".into(),
                coordinator_host: "169.254.42.10".into(),
                coordinator_backup_hosts: Vec::new(),
                control_port: 29500,
                tensor_port: 29510,
                expected_nodes: 2,
                model_id: None,
                workload: "grpo".into(),
                trainer_backend: "native".into(),
                parallelism_mode: "weighted_diloco".into(),
                cluster_token: "abcdef0123456789abcdef0123456789".into(),
                image_tag: None,
                runtime_mode: Some("docker_nat".into()),
                advertise_ip: Some("169.254.42.11".into()),
                drain_inference_before_launch: true,
                continuous: false,
                steps_per_round: 20,
                max_rounds: 0,
                max_consecutive_restarts: 5,
                restart_backoff_base_ms: 2000,
                restart_backoff_max_ms: 30000,
                rollback_eval_tolerance: 0.05,
                restart_epoch: 0,
            },
            training_bundle_version: None,
            engine_bundle_version: None,
            desired_model_digest: None,
            desired_model_tag: None,
            coordinator_base_url: None,
            coordinator_endpoints: Vec::new(),
            observed_peer_ip: None,
            effective_link_class: Some(WireLinkClass::EthernetDirect),
            preferred_delta_format: None,
            message: "launch container train".into(),
        };
        agent.apply_directive(&dir).await;
        assert_eq!(agent.snapshot().phase, WorkerPhase::Training);
        assert_eq!(drain_calls.load(Ordering::SeqCst), 2);
        assert_eq!(launches.load(Ordering::SeqCst), 1);

        // 3. Coordinator post-training restore RPC stops training container & readies appliance
        let restore_resp: serde_json::Value = client
            .post(format!("http://{addr}/oflo/cluster/worker/restore-inference"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(restore_resp["ok"], true);
        assert_eq!(restore_resp["restored"], true);
        assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[test]
    fn bind_ip_validation_rejects_tailscale_and_public_ips_and_allows_private_lan() {
        // Tailscale / CGNAT 100.64.0.0/10 must be rejected via both --bind <ip> and --bind=<ip>.
        let ts1 = parse_cli_args(&["--bind".into(), "100.64.0.5".into()]).unwrap_err();
        assert!(ts1.contains("Tailscale") || ts1.contains("CGNAT"), "unexpected err: {ts1}");
        assert!(parse_cli_args(&["--bind=100.127.255.1".into()]).is_err());

        // Public IPv4 and IPv6 addresses must be rejected.
        assert!(parse_cli_args(&["--bind".into(), "8.8.8.8".into()]).is_err());
        assert!(parse_cli_args(&["--bind=203.0.113.10".into()]).is_err());
        assert!(parse_cli_args(&["--bind".into(), "2001:db8::1".into()]).is_err());

        // Safe private LAN, loopback, wired link-local, and unspecified 0.0.0.0 are permitted.
        for allowed in [
            "0.0.0.0",
            "127.0.0.1",
            "::1",
            "192.168.1.25",
            "10.0.0.4",
            "172.16.5.9",
            "169.254.42.11",
        ] {
            let parsed = parse_cli_args(&["--bind".into(), allowed.into()])
                .unwrap_or_else(|e| panic!("expected --bind {allowed} to succeed, got: {e}"));
            assert_eq!(parsed.bind_ip, allowed.parse::<IpAddr>().unwrap());
        }
    }

    #[test]
    fn resolve_node_rpc_exe_prefers_oflo_rpc_behind_rpc_guard_with_legacy_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let eng = tmp.path().join("engine");
        let bin = eng.join("bin");
        std::fs::create_dir_all(&bin).unwrap();

        // Legacy ggml-rpc-server fallback works when oflo-rpc is absent
        let legacy_name = if cfg!(windows) {
            "ggml-rpc-server.exe"
        } else {
            "ggml-rpc-server"
        };
        std::fs::write(bin.join(legacy_name), b"legacy").unwrap();
        assert_eq!(resolve_node_rpc_exe(&ws, &eng), Some(bin.join(legacy_name)));

        // Native Oflo v8 oflo-rpc takes priority once staged
        let v8_name = preferred_rpc_worker_binary_name();
        std::fs::write(bin.join(v8_name), b"oflo-v8-rpc").unwrap();
        assert_eq!(resolve_node_rpc_exe(&ws, &eng), Some(bin.join(v8_name)));
    }

    #[test]
    fn worker_crash_watchdog_bounds_restarts_and_trips_circuit_breaker() {
        let wd = CrashWatchdog::new("oflo-node/worker-agent", default_worker_watchdog_config());
        let t0 = Instant::now();
        for i in 1..=8 {
            wd.record_start_at(t0);
            let dec = wd.record_exit_at(t0 + Duration::from_secs(1), "boom");
            assert!(
                matches!(dec, WatchdogDecision::RestartAfter { attempt, .. } if attempt == i),
                "expected RestartAfter attempt {i}, got {dec:?}"
            );
        }
        // 9th consecutive crash trips circuit breaker open with OFLO_ERR_WATCHDOG_OPEN
        wd.record_start_at(t0);
        let dec = wd.record_exit_at(t0 + Duration::from_secs(1), "boom");
        match dec {
            WatchdogDecision::CircuitOpen {
                cooldown, reason, ..
            } => {
                assert_eq!(cooldown, Duration::from_secs(120));
                assert!(reason.contains("OFLO_ERR_WATCHDOG_OPEN"));
            }
            other => panic!("expected CircuitOpen, got {other:?}"),
        }
    }
}
