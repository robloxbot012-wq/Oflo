use crate::cluster::models::{
    ClusterMachineRole, ClusterTrainingActionResponse, ClusterTrainingPlan,
    ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot, HostContributionReport,
    HostContributionResponse, NodeHardwareProfile, PlacementPlan, DEFAULT_CLUSTER_DAEMON_PORT,
};
use crate::cluster::supervisor::{
    ClusterActionResponse, ClusterPlanRequest, ClusterRebalanceRequest, ClusterRoleUpdateRequest,
    ClusterStatusSnapshot, WorkerLeaseRequest, WorkerLeaseResponse,
};
use crate::config::{allows_wired_link_local, merge_remote_host_config, OfloConfigStore};
use crate::lan_policy;
use crate::models::{
    EngineApplyResult, LanHostBinding, ModelPullState, OfloApplyModelRequest,
    OfloApplySlotsRequest, OfloConfig, OfloHostInfo, OfloModelPullRequest,
    OfloModelPullStartResponse, OfloModelsResponse, OfloRole, OfloRoutingConfigResponse,
    OfloTrainingConfigResponse, PairClaimRequest, PairClaimResponse, RoutingConfig,
    ServerModeActionKind, ServerModeActionRequest, ServerModeOperationResult, ServerModeSnapshot,
    StatsSnapshot, TrainingAdvisorRecommendation, TrainingSelectionConfig,
};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct OfloApiResult<T> {
    pub ok: bool,
    pub status_code: u16,
    pub data: Option<T>,
    pub error: String,
}

impl<T> OfloApiResult<T> {
    pub fn success(data: T, status_code: u16) -> Self {
        Self {
            ok: true,
            status_code,
            data: Some(data),
            error: String::new(),
        }
    }

    pub fn fail(status_code: u16, error: impl Into<String>) -> Self {
        Self {
            ok: false,
            status_code,
            data: None,
            error: error.into(),
        }
    }
}

/// Authenticated LAN-only HTTP control client targeting `http://<lanIp>:11435` with Bearer token
/// stored in Windows DPAPI. Strictly enforces `lan_policy` BEFORE issuing any HTTP request
/// (Tailscale `100.64.0.0/10` and public IPs immediately return `403`).
pub struct OfloControlClient {
    config_store: Option<Arc<OfloConfigStore>>,
    http: reqwest::Client,
}

impl OfloControlClient {
    pub fn new(config_store: Option<Arc<OfloConfigStore>>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(125))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_max_idle_per_host(8)
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .expect("reqwest client build");
        Self { config_store, http }
    }

    fn resolve_target(
        &self,
        host_ip_override: Option<&str>,
        monitor_port_override: Option<u16>,
        bearer_override: Option<&str>,
    ) -> Result<(String, Option<String>), String> {
        let mut raw_ip = host_ip_override.map(str::to_string);
        let mut port = monitor_port_override.unwrap_or(0);
        let mut allow_wired_link_local = false;

        if let Some(ref store) = self.config_store {
            let cfg = store.load();
            allow_wired_link_local = allows_wired_link_local(&cfg);
            if raw_ip.as_deref().unwrap_or("").trim().is_empty() {
                if let Some(ref lh) = cfg.lan_host {
                    raw_ip = Some(lh.ip.clone());
                    if port == 0 {
                        port = lh.monitor_port;
                    }
                }
            }
        }
        if port == 0 {
            port = 11435;
        }
        let norm_ip = if allow_wired_link_local {
            lan_policy::validate_cluster_peer_ip(raw_ip.as_deref().unwrap_or(""), true)?
        } else {
            lan_policy::validate_manual_lan_ip(raw_ip.as_deref().unwrap_or(""))?
        };
        let base_url = format!("http://{norm_ip}:{port}");

        let token = if let Some(b) = bearer_override.filter(|s| !s.trim().is_empty()) {
            Some(b.trim().to_string())
        } else if let Some(ref store) = self.config_store {
            let stored = store.load_secrets().paired_host_token;
            (!stored.trim().is_empty()).then_some(stored.trim().to_string())
        } else {
            None
        };

        Ok((base_url, token))
    }

    pub async fn get_info(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
    ) -> OfloApiResult<OfloHostInfo> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/info",
            Option::<&()>::None,
            false,
            host_ip,
            monitor_port,
            None,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_stats(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
    ) -> OfloApiResult<StatsSnapshot> {
        self.send_json(
            reqwest::Method::GET,
            "/stats",
            Option::<&()>::None,
            false,
            host_ip,
            monitor_port,
            None,
            Duration::from_secs(5),
        )
        .await
    }

    pub async fn claim_pair(
        &self,
        host_ip: &str,
        pin: &str,
        client_name: Option<&str>,
        monitor_port: u16,
        persist_to_store: bool,
    ) -> OfloApiResult<PairClaimResponse> {
        let allow_ll = self
            .config_store
            .as_ref()
            .map(|s| {
                let cfg = s.load();
                allows_wired_link_local(&cfg)
                    || (cfg.role == OfloRole::Standalone
                        && cfg.network_link_mode
                            != crate::cluster::models::ClusterNetworkLinkMode::Wifi
                        && lan_policy::get_local_cluster_interfaces(
                            crate::cluster::models::ClusterTransportMode::EthernetDirect,
                            None,
                        )
                        .iter()
                        .any(|c| {
                            c.is_link_local
                                && c.iface.link_class
                                    == crate::cluster::models::LinkClass::WiredEthernet
                        }))
            })
            .unwrap_or(false);
        let norm_ip = match if allow_ll {
            lan_policy::validate_cluster_peer_ip(host_ip, true)
        } else {
            lan_policy::validate_manual_lan_ip(host_ip)
        } {
            Ok(ip) => ip,
            Err(err) => return OfloApiResult::fail(403, err),
        };
        let cname = client_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                std::env::var("COMPUTERNAME").unwrap_or_else(|_| "oflo-client".to_string())
            });
        let req_payload = PairClaimRequest {
            pin: pin.trim().to_string(),
            client_name: cname,
        };
        let port = if monitor_port > 0 { monitor_port } else { 11435 };

        let res: OfloApiResult<PairClaimResponse> = self
            .send_cluster_json(
                reqwest::Method::POST,
                "/pair/claim",
                Some(&req_payload),
                false,
                &norm_ip,
                port,
                None,
                allow_ll,
                Duration::from_secs(8),
            )
            .await;

        if res.ok && persist_to_store {
            if let (Some(ref claimed), Some(ref store)) = (&res.data, &self.config_store) {
                let mut sec = store.load_secrets();
                sec.paired_host_token = claimed.token.clone();
                let _ = store.save_secrets(&sec);

                let local = store.load();
                let mut merged = merge_remote_host_config(&local, &claimed.config);
                merged.role = OfloRole::Client;
                if norm_ip
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(lan_policy::is_rfc3927_link_local)
                {
                    merged.network_link_mode =
                        crate::cluster::models::ClusterNetworkLinkMode::Ethernet;
                    if !merged.cluster.transport_mode.allows_wired_link_local() {
                        merged.cluster.set_transport_mode(
                            crate::cluster::models::ClusterTransportMode::EthernetDirect,
                        );
                    }
                }
                let binding = LanHostBinding {
                    ip: norm_ip.clone(),
                    host_name: if claimed.host_name.trim().is_empty() {
                        norm_ip
                    } else {
                        claimed.host_name.clone()
                    },
                    router_port: if claimed.router_port > 0 {
                        claimed.router_port
                    } else {
                        11434
                    },
                    monitor_port: if claimed.monitor_port > 0 {
                        claimed.monitor_port
                    } else {
                        port
                    },
                    paired_at_utc: claimed.paired_at_utc,
                };
                merged.lan_host = Some(binding.clone());
                merged.last_known_lan_host = Some(binding);
                let _ = store.save(merged, true);
            }
        }
        res
    }

    /// Cluster-aware PIN pairing against Coordinator `POST /pair/claim`:
    /// - Validates `host_ip` via `validate_cluster_peer_ip(host_ip, allow_wired_link_local)`
    ///   (permitting RFC1918 + physical wired-NIC `169.254.0.0/16` while strictly rejecting Tailscale & public IPs).
    /// - Enforces strict 6-digit numeric PIN (`400` if malformed).
    /// - Preserves `OfloRole::Cluster` (`cluster.enabled = true, cluster.is_coordinator = false`)
    ///   and persists `paired_host_token` + `lan_host` ONLY on real HTTP 200 claim success.
    pub async fn claim_cluster_pair(
        &self,
        host_ip: &str,
        pin: &str,
        client_name: Option<&str>,
        monitor_port: u16,
        allow_wired_link_local: bool,
        persist_to_store: bool,
    ) -> OfloApiResult<PairClaimResponse> {
        let norm_ip = match lan_policy::validate_cluster_peer_ip(host_ip, allow_wired_link_local) {
            Ok(ip) => ip,
            Err(err) => return OfloApiResult::fail(403, err),
        };
        let clean_pin = pin.trim();
        if clean_pin.len() != 6 || !clean_pin.bytes().all(|b| b.is_ascii_digit()) {
            return OfloApiResult::fail(400, "Pairing PIN must be exactly 6 numeric digits.");
        }
        let cname = client_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                std::env::var("COMPUTERNAME").unwrap_or_else(|_| "oflo-node".to_string())
            });
        let req_payload = PairClaimRequest {
            pin: clean_pin.to_string(),
            client_name: cname,
        };
        let port = if monitor_port > 0 { monitor_port } else { 11435 };

        let res: OfloApiResult<PairClaimResponse> = self
            .send_cluster_json(
                reqwest::Method::POST,
                "/pair/claim",
                Some(&req_payload),
                false,
                &norm_ip,
                port,
                None,
                allow_wired_link_local,
                Duration::from_secs(8),
            )
            .await;

        if res.ok && persist_to_store {
            if let (Some(ref claimed), Some(ref store)) = (&res.data, &self.config_store) {
                let mut sec = store.load_secrets();
                sec.paired_host_token = claimed.token.clone();
                let _ = store.save_secrets(&sec);

                let local = store.load();
                let mut merged = merge_remote_host_config(&local, &claimed.config);
                merged.role = OfloRole::Cluster;
                merged.cluster.enabled = true;
                merged.cluster.set_node_mode(ClusterMachineRole::Host);
                if norm_ip
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(lan_policy::is_rfc3927_link_local)
                {
                    merged.network_link_mode =
                        crate::cluster::models::ClusterNetworkLinkMode::Ethernet;
                    if !merged.cluster.transport_mode.allows_wired_link_local() {
                        merged.cluster.set_transport_mode(
                            crate::cluster::models::ClusterTransportMode::EthernetDirect,
                        );
                    }
                }
                let binding = LanHostBinding {
                    ip: norm_ip.clone(),
                    host_name: if claimed.host_name.trim().is_empty() {
                        norm_ip
                    } else {
                        claimed.host_name.clone()
                    },
                    router_port: if claimed.router_port > 0 {
                        claimed.router_port
                    } else {
                        11434
                    },
                    monitor_port: if claimed.monitor_port > 0 {
                        claimed.monitor_port
                    } else {
                        port
                    },
                    paired_at_utc: claimed.paired_at_utc,
                };
                merged.lan_host = Some(binding.clone());
                merged.last_known_lan_host = Some(binding.clone());
                merged
                    .cluster
                    .manual_peer_ips
                    .retain(|ip| !ip.eq_ignore_ascii_case(&binding.ip));
                merged.cluster.manual_peer_ips.insert(0, binding.ip.clone());
                for extra_ip in &claimed.lan_ips {
                    if let Ok(clean_extra) =
                        lan_policy::validate_cluster_peer_ip(extra_ip, allow_wired_link_local)
                    {
                        if !merged
                            .cluster
                            .manual_peer_ips
                            .iter()
                            .any(|ip| ip.eq_ignore_ascii_case(&clean_extra))
                        {
                            merged.cluster.manual_peer_ips.push(clean_extra);
                        }
                    }
                }
                let _ = store.save(merged, false);
            }
        }
        res
    }

    pub async fn get_config(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<OfloConfig> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/config",
            Option::<&()>::None,
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_routing_config(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<RoutingConfig> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/routing",
            Option::<&()>::None,
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn set_routing_mode(
        &self,
        routing: &RoutingConfig,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<OfloRoutingConfigResponse> {
        self.send_json(
            reqwest::Method::POST,
            "/oflo/routing",
            Some(routing),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_models(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<OfloModelsResponse> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/models",
            Option::<&()>::None,
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(15),
        )
        .await
    }

    pub async fn trigger_model_pull(
        &self,
        tag: &str,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<OfloModelPullStartResponse> {
        let body = OfloModelPullRequest {
            tag: tag.trim().to_string(),
        };
        self.send_json(
            reqwest::Method::POST,
            "/oflo/models/pull",
            Some(&body),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_pull_status(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<ModelPullState> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/models/pull-status",
            Option::<&()>::None,
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn apply_model(
        &self,
        req: &OfloApplyModelRequest,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<EngineApplyResult> {
        self.send_json(
            reqwest::Method::POST,
            "/oflo/model",
            Some(req),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(125),
        )
        .await
    }

    pub async fn apply_slots(
        &self,
        req: &OfloApplySlotsRequest,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<EngineApplyResult> {
        self.send_json(
            reqwest::Method::POST,
            "/oflo/slots",
            Some(req),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(125),
        )
        .await
    }

    pub async fn get_training_advisor(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<TrainingAdvisorRecommendation> {
        self.send_json(
            reqwest::Method::GET,
            "/oflo/training/advisor",
            Option::<&()>::None,
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn apply_training_config(
        &self,
        training: &TrainingSelectionConfig,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<OfloTrainingConfigResponse> {
        self.send_json(
            reqwest::Method::POST,
            "/oflo/training/config",
            Some(training),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_server_mode_status(
        &self,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
    ) -> OfloApiResult<ServerModeSnapshot> {
        self.send_json(
            reqwest::Method::GET,
            "/server-mode/status",
            Option::<&()>::None,
            false,
            host_ip,
            monitor_port,
            None,
            Duration::from_secs(6),
        )
        .await
    }

    pub async fn run_server_mode_action(
        &self,
        action: ServerModeActionKind,
        host_ip: Option<&str>,
        monitor_port: Option<u16>,
        bearer: Option<&str>,
    ) -> OfloApiResult<ServerModeOperationResult> {
        let action_str = match action {
            ServerModeActionKind::ApplySafe => "ApplySafe",
            ServerModeActionKind::ApplyDedicatedAi => "ApplyDedicatedAI",
            ServerModeActionKind::ApplyClusterAppliance => "ApplyClusterAppliance",
            ServerModeActionKind::SweepProcesses => "SweepProcesses",
            ServerModeActionKind::RestoreLive => "RestoreLive",
            ServerModeActionKind::RestoreFull => "RestoreFull",
            ServerModeActionKind::Reconcile => "Reconcile",
        };
        let body = ServerModeActionRequest {
            action: action_str.to_string(),
        };
        self.send_json(
            reqwest::Method::POST,
            "/server-mode/action",
            Some(&body),
            true,
            host_ip,
            monitor_port,
            bearer,
            Duration::from_secs(95),
        )
        .await
    }

    // ========================================================================
    // LAN Cluster Control Plane Client Methods (:11438 / proxied :11435)
    // ========================================================================

    pub async fn get_cluster_status(
        &self,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterStatusSnapshot> {
        self.send_cluster_json(
            reqwest::Method::GET,
            "/oflo/cluster/status",
            Option::<&()>::None,
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn get_cluster_profile(
        &self,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<NodeHardwareProfile> {
        self.send_cluster_json(
            reqwest::Method::GET,
            "/oflo/cluster/profile",
            Option::<&()>::None,
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn post_cluster_plan(
        &self,
        req: &ClusterPlanRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<PlacementPlan> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/plan",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(12),
        )
        .await
    }

    pub async fn post_cluster_start(
        &self,
        req: &ClusterPlanRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/start",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(20),
        )
        .await
    }

    pub async fn post_cluster_stop(
        &self,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/stop",
            Option::<&()>::None,
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(12),
        )
        .await
    }

    pub async fn post_cluster_rebalance(
        &self,
        req: &ClusterRebalanceRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/rebalance",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(12),
        )
        .await
    }

    pub async fn post_cluster_role(
        &self,
        req: &ClusterRoleUpdateRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/role",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(8),
        )
        .await
    }

    /// Reports a paired Cluster Host PC's live GPU contribution state (`contributeHostHardware = true`
    /// to join/refresh with 30s TTL, or `false` to immediately remove) to the Main Server PC's
    /// `POST /oflo/cluster/peers/contribute` endpoint (`:11435` or `:11438`).
    pub async fn report_host_contribution(
        &self,
        report: &HostContributionReport,
        host_ip: Option<&str>,
        port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: Option<bool>,
    ) -> OfloApiResult<HostContributionResponse> {
        let mut resolved_ip = host_ip.map(str::trim).unwrap_or("").to_string();
        let mut resolved_port = port.unwrap_or(0);
        let mut cfg_allow_ll = false;

        if let Some(ref store) = self.config_store {
            let cfg = store.load();
            cfg_allow_ll = allows_wired_link_local(&cfg);
            if resolved_ip.is_empty() {
                if let Some(ref lh) = cfg.lan_host {
                    resolved_ip = lh.ip.clone();
                    if resolved_port == 0 {
                        resolved_port = lh.monitor_port;
                    }
                }
            }
        }
        if resolved_port == 0 {
            resolved_port = 11435;
        }
        let allow_ll = allow_wired_link_local.unwrap_or(cfg_allow_ll);

        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/peers/contribute",
            Some(report),
            true,
            &resolved_ip,
            resolved_port,
            bearer,
            allow_ll,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn post_worker_lease(
        &self,
        req: &WorkerLeaseRequest,
        peer_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<WorkerLeaseResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/worker/lease",
            Some(req),
            true,
            peer_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(8),
        )
        .await
    }

    // ========================================================================
    // Multi-GPU / Multi-PC Cluster Training Control Plane Client Methods
    // ========================================================================

    pub async fn get_cluster_train_status(
        &self,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterTrainingStatusSnapshot> {
        self.send_cluster_json(
            reqwest::Method::GET,
            "/oflo/cluster/train/status",
            Option::<&()>::None,
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(8),
        )
        .await
    }

    pub async fn post_cluster_train_plan(
        &self,
        req: &ClusterTrainingPlanRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterTrainingPlan> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/train/plan",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(12),
        )
        .await
    }

    pub async fn post_cluster_train_start(
        &self,
        req: &ClusterTrainingPlanRequest,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterTrainingActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/train/start",
            Some(req),
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(20),
        )
        .await
    }

    pub async fn post_cluster_train_stop(
        &self,
        host_ip: &str,
        cluster_port: Option<u16>,
        bearer: Option<&str>,
        allow_wired_link_local: bool,
    ) -> OfloApiResult<ClusterTrainingActionResponse> {
        self.send_cluster_json(
            reqwest::Method::POST,
            "/oflo/cluster/train/stop",
            Option::<&()>::None,
            true,
            host_ip,
            cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT),
            bearer,
            allow_wired_link_local,
            Duration::from_secs(12),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_cluster_json<B: Serialize, R: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        route: &str,
        body: Option<&B>,
        include_bearer: bool,
        peer_ip: &str,
        port: u16,
        bearer_override: Option<&str>,
        allow_wired_link_local: bool,
        timeout: Duration,
    ) -> OfloApiResult<R> {
        let norm_ip = match lan_policy::validate_cluster_peer_ip(peer_ip, allow_wired_link_local) {
            Ok(ip) => ip,
            Err(err) => return OfloApiResult::fail(403, err),
        };
        let token = if !include_bearer {
            None
        } else if let Some(b) = bearer_override.filter(|s| !s.trim().is_empty()) {
            Some(b.trim().to_string())
        } else if let Some(ref store) = self.config_store {
            let sec = store.load_secrets();
            let candidate = if !sec.paired_host_token.trim().is_empty() {
                sec.paired_host_token
            } else {
                sec.host_auth_token
            };
            (!candidate.trim().is_empty()).then_some(candidate.trim().to_string())
        } else {
            None
        };

        let url = format!("http://{norm_ip}:{port}{route}");
        let resp = match send_with_stale_link_retry(|| {
            let mut req = self.http.request(method.clone(), &url).timeout(timeout);
            if let Some(ref tok) = token {
                req = req.bearer_auth(tok);
            }
            if let Some(b) = body {
                req = req.json(b);
            }
            req
        })
        .await
        {
            Ok(r) => r,
            Err(e) => {
                let code = if e.is_timeout() { 408 } else { 0 };
                return OfloApiResult::fail(code, e.to_string());
            }
        };
        let code = resp.status().as_u16();
        let ok = resp.status().is_success();
        let text = resp.text().await.unwrap_or_default();
        if !ok {
            let err_msg = extract_error_msg(&text, &format!("HTTP {code}"));
            return OfloApiResult::fail(code, err_msg);
        }
        match serde_json::from_str::<R>(&text) {
            Ok(parsed) => OfloApiResult::success(parsed, code),
            Err(e) => OfloApiResult::fail(code, format!("Failed to parse cluster JSON: {e}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_json<B: Serialize, R: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        route: &str,
        body: Option<&B>,
        include_bearer: bool,
        host_ip_override: Option<&str>,
        monitor_port_override: Option<u16>,
        bearer_override: Option<&str>,
        timeout: Duration,
    ) -> OfloApiResult<R> {
        let (base_url, token) =
            match self.resolve_target(host_ip_override, monitor_port_override, bearer_override) {
                Ok(t) => t,
                Err(err) => return OfloApiResult::fail(403, err),
            };
        let url = format!("{base_url}{route}");
        let resp = match send_with_stale_link_retry(|| {
            let mut req = self.http.request(method.clone(), &url).timeout(timeout);
            if include_bearer {
                if let Some(ref tok) = token {
                    req = req.bearer_auth(tok);
                }
            }
            if let Some(b) = body {
                req = req.json(b);
            }
            req
        })
        .await
        {
            Ok(r) => r,
            Err(e) => {
                let code = if e.is_timeout() { 408 } else { 0 };
                return OfloApiResult::fail(code, e.to_string());
            }
        };
        let code = resp.status().as_u16();
        let ok = resp.status().is_success();
        let text = resp.text().await.unwrap_or_default();
        if !ok {
            let err_msg = extract_error_msg(&text, &format!("HTTP {code}"));
            return OfloApiResult::fail(code, err_msg);
        }
        match serde_json::from_str::<R>(&text) {
            Ok(parsed) => OfloApiResult::success(parsed, code),
            Err(e) => OfloApiResult::fail(code, format!("Failed to parse Host JSON: {e}")),
        }
    }
}

async fn send_with_stale_link_retry<F>(
    mut build_req: F,
) -> Result<reqwest::Response, reqwest::Error>
where
    F: FnMut() -> reqwest::RequestBuilder,
{
    match build_req().send().await {
        Err(err) if crate::http_clients::is_retryable_connect_error(&err) => {
            tokio::time::sleep(Duration::from_millis(25)).await;
            build_req().send().await
        }
        other => other,
    }
}

fn extract_error_msg(raw: &str, fallback: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
        if let Some(e) = v.get("error").and_then(|x| x.as_str()) {
            if !e.trim().is_empty() {
                return e.to_string();
            }
        }
        if let Some(m) = v.get("message").and_then(|x| x.as_str()) {
            if !m.trim().is_empty() {
                return m.to_string();
            }
        }
    }
    if raw.trim().is_empty() {
        fallback.to_string()
    } else {
        raw.chars().take(240).collect()
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::cluster::models::ClusterTransportMode;
    use chrono::Utc;
    use tempfile::TempDir;

    #[test]
    fn resolve_target_allows_wired_link_local_only_for_cluster_host_and_blocks_tailscale() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));

        // 1. Cluster Host with EthernetDirect allows 169.254.x.x and RFC1918, rejects Tailscale/public
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.set_node_mode(ClusterMachineRole::Host);
        cfg.cluster.set_transport_mode(ClusterTransportMode::EthernetDirect);
        cfg.lan_host = Some(LanHostBinding {
            ip: "169.254.42.10".into(),
            host_name: "SERVER-DIRECT".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        store.save(cfg.clone(), false).unwrap();

        let client = OfloControlClient::new(Some(Arc::clone(&store)));
        let (url, _) = client.resolve_target(None, None, None).unwrap();
        assert_eq!(url, "http://169.254.42.10:11435");
        assert!(client.resolve_target(Some("192.168.1.10"), None, None).is_ok());
        assert!(client.resolve_target(Some("100.64.0.1"), None, None).is_err());
        assert!(client.resolve_target(Some("8.8.8.8"), None, None).is_err());

        // 2. Switching Cluster Host to EthernetSwitch still permits wired Ethernet + 169.254/16;
        //    switching to WifiLan strictly rejects wired 169.254.x.x link-local.
        let mut sw = store.load();
        sw.cluster.set_transport_mode(ClusterTransportMode::EthernetSwitch);
        store.save(sw, false).unwrap();
        assert!(client.resolve_target(Some("169.254.42.10"), None, None).is_ok());
        assert!(client.resolve_target(Some("192.168.1.10"), None, None).is_ok());

        let mut wifi = store.load();
        wifi.cluster.set_transport_mode(ClusterTransportMode::WifiLan);
        store.save(wifi, false).unwrap();
        assert!(client.resolve_target(Some("169.254.42.10"), None, None).is_err());
        assert!(client.resolve_target(Some("192.168.1.10"), None, None).is_ok());

        // 3. Regular Client role in Wifi mode strictly rejects 169.254.x.x, while
        //    Host and Client roles in Ethernet mode allow Direct-Ethernet 169.254.x.x
        //    and still strictly reject Tailscale & public IPs.
        let mut cl = OfloConfig::default();
        cl.role = OfloRole::Client;
        cl.network_link_mode = crate::cluster::models::ClusterNetworkLinkMode::Wifi;
        store.save(cl, false).unwrap();
        assert!(client.resolve_target(Some("169.254.42.10"), None, None).is_err());

        let mut host_eth = OfloConfig::default();
        host_eth.role = OfloRole::Host;
        host_eth.network_link_mode = crate::cluster::models::ClusterNetworkLinkMode::Ethernet;
        store.save(host_eth, false).unwrap();
        assert!(client.resolve_target(Some("169.254.42.10"), None, None).is_ok());
        assert!(client.resolve_target(Some("100.64.0.1"), None, None).is_err());
        assert!(client.resolve_target(Some("8.8.8.8"), None, None).is_err());
    }

    #[tokio::test]
    async fn send_retries_once_on_dropped_keep_alive() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts = Arc::new(AtomicU64::new(0));
        let attempts_server = Arc::clone(&attempts);
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let n = attempts_server.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 1 {
                    drop(stream);
                    continue;
                }
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let body = r#"{"app":"oflo","hostName":"retry-host","role":"Host","lanIps":["127.0.0.1"],"routerPort":11434,"monitorPort":11435,"gpuName":"none","vramTotalMb":0,"activeModel":"","slots":1,"pairingOpen":false,"configVersion":1}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });

        let client = OfloControlClient::new(None);
        let res = client
            .get_info(Some("127.0.0.1"), Some(addr.port()))
            .await;
        assert!(res.ok, "dropped first socket must be retried: {}", res.error);
        assert_eq!(res.status_code, 200);
        let data = res.data.expect("host info");
        assert_eq!(data.host_name, "retry-host");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        server.await.unwrap();
    }
}
