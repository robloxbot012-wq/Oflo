use crate::config::{merge_remote_host_config, OfloConfigStore};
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

        if raw_ip.as_deref().unwrap_or("").trim().is_empty() {
            if let Some(ref store) = self.config_store {
                let cfg = store.load();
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
        let norm_ip = lan_policy::validate_manual_lan_ip(raw_ip.as_deref().unwrap_or(""))?;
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
        let norm_ip = match lan_policy::validate_manual_lan_ip(host_ip) {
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

        let res: OfloApiResult<PairClaimResponse> = self
            .send_json(
                reqwest::Method::POST,
                "/pair/claim",
                Some(&req_payload),
                false,
                Some(&norm_ip),
                Some(monitor_port),
                None,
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
                        monitor_port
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
        let mut req = self.http.request(method, &url).timeout(timeout);
        if include_bearer {
            if let Some(ref tok) = token {
                req = req.bearer_auth(tok);
            }
        }
        if let Some(b) = body {
            req = req.json(b);
        }

        let resp = match req.send().await {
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
