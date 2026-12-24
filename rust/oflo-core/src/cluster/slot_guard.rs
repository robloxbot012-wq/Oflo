use crate::cluster::models::{LinkClass, DEFAULT_CLUSTER_LEASE_TTL_MS};
use crate::cluster::supervisor::ZeroZombieChildGuard;
use crate::lan_policy;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::Router;
use futures_util::TryStreamExt;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, Notify};

#[derive(Debug, Clone)]
pub struct SlotGuardConfig {
    pub bind_addr: SocketAddr,
    pub backend_addr: SocketAddr,
    pub coordinator_ip: IpAddr,
    pub coordinator_link_class: LinkClass,
    pub auth_token: String,
    pub lease_ttl: Duration,
}

impl SlotGuardConfig {
    pub fn with_default_ttl(
        bind_addr: SocketAddr,
        backend_addr: SocketAddr,
        coordinator_ip: IpAddr,
        coordinator_link_class: LinkClass,
        auth_token: String,
    ) -> Self {
        Self {
            bind_addr,
            backend_addr,
            coordinator_ip,
            coordinator_link_class,
            auth_token,
            lease_ttl: Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SlotGuardStatsSnapshot {
    pub accepted_requests: u64,
    pub rejected_ip: u64,
    pub rejected_auth: u64,
    pub rejected_expired: u64,
    pub deadman_triggered: bool,
}

struct SlotGuardState {
    backend_base_url: String,
    coordinator_ip: IpAddr,
    coordinator_link_class: LinkClass,
    auth_token: String,
    client: reqwest::Client,
    deadline: Mutex<Instant>,
    deadman_triggered: AtomicBool,
    deadman_notify: Arc<Notify>,
    child_guard: Mutex<Option<ZeroZombieChildGuard>>,
    accepted_requests: AtomicU64,
    rejected_ip: AtomicU64,
    rejected_auth: AtomicU64,
    rejected_expired: AtomicU64,
}

pub struct SlotGuardHandle {
    local_addr: SocketAddr,
    state: Arc<SlotGuardState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_task: Option<tokio::task::JoinHandle<()>>,
    watchdog_task: tokio::task::JoinHandle<()>,
}

impl SlotGuardHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn renew_lease(&self, ttl: Duration) -> bool {
        if self.state.deadman_triggered.load(Ordering::SeqCst) {
            return false;
        }
        let clamped = ttl.min(Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS));
        let mut dl = self.state.deadline.lock().unwrap_or_else(|e| e.into_inner());
        *dl = Instant::now() + clamped;
        true
    }

    pub fn attach_child(&self, child: ZeroZombieChildGuard) {
        let mut guard = self.state.child_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut old) = guard.take() {
            old.terminate_now();
        }
        *guard = Some(child);
    }

    pub fn is_deadman_triggered(&self) -> bool {
        self.state.deadman_triggered.load(Ordering::SeqCst)
    }

    pub async fn wait_deadman(&self) {
        while !self.is_deadman_triggered() {
            self.state.deadman_notify.notified().await;
        }
    }

    pub fn stats(&self) -> SlotGuardStatsSnapshot {
        SlotGuardStatsSnapshot {
            accepted_requests: self.state.accepted_requests.load(Ordering::Relaxed),
            rejected_ip: self.state.rejected_ip.load(Ordering::Relaxed),
            rejected_auth: self.state.rejected_auth.load(Ordering::Relaxed),
            rejected_expired: self.state.rejected_expired.load(Ordering::Relaxed),
            deadman_triggered: self.is_deadman_triggered(),
        }
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.watchdog_task.abort();
        if let Some(st) = self.server_task.take() {
            let _ = st.await;
        }
        if let Some(mut child) = self
            .state
            .child_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            child.terminate_now();
        }
    }
}

impl Drop for SlotGuardHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.watchdog_task.abort();
        if let Some(mut child) = self
            .state
            .child_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            child.terminate_now();
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_bearer(headers: &HeaderMap, expected: &str) -> bool {
    let exp = expected.trim();
    if exp.is_empty() {
        return true;
    }
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");
    !provided.is_empty() && constant_time_eq(provided.as_bytes(), exp.as_bytes())
}

pub async fn start_slot_guard(cfg: SlotGuardConfig) -> io::Result<SlotGuardHandle> {
    if !lan_policy::is_loopback(cfg.backend_addr.ip()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("slot_guard backend_addr '{}' MUST be loopback", cfg.backend_addr),
        ));
    }
    let coord_ip = lan_policy::normalize_ip(cfg.coordinator_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(coord_ip, cfg.coordinator_link_class) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("slot_guard coordinator_ip '{coord_ip}' violates LanAddressPolicy"),
        ));
    }
    let listener = tokio::net::TcpListener::bind(cfg.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
    let ttl = cfg.lease_ttl.min(Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS));
    let state = Arc::new(SlotGuardState {
        backend_base_url: format!("http://{}", cfg.backend_addr),
        coordinator_ip: coord_ip,
        coordinator_link_class: cfg.coordinator_link_class,
        auth_token: cfg.auth_token,
        client,
        deadline: Mutex::new(Instant::now() + ttl),
        deadman_triggered: AtomicBool::new(false),
        deadman_notify: Arc::new(Notify::new()),
        child_guard: Mutex::new(None),
        accepted_requests: AtomicU64::new(0),
        rejected_ip: AtomicU64::new(0),
        rejected_auth: AtomicU64::new(0),
        rejected_expired: AtomicU64::new(0),
    });

    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let (deadman_shutdown_tx, deadman_shutdown_rx) = oneshot::channel::<()>();

    let wd_state = Arc::clone(&state);
    let watchdog_task = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(100));
        let mut stop_tx = Some(deadman_shutdown_tx);
        loop {
            tick.tick().await;
            let expired = {
                let dl = wd_state.deadline.lock().unwrap_or_else(|e| e.into_inner());
                Instant::now() >= *dl
            };
            if expired {
                wd_state.deadman_triggered.store(true, Ordering::SeqCst);
                if let Some(mut child) = wd_state
                    .child_guard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    child.terminate_now();
                }
                wd_state.deadman_notify.notify_waiters();
                if let Some(tx) = stop_tx.take() {
                    let _ = tx.send(());
                }
                break;
            }
        }
    });

    let router = Router::new()
        .fallback(any(handle_slot_proxy))
        .with_state(Arc::clone(&state))
        .into_make_service_with_connect_info::<SocketAddr>();

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = &mut shutdown_rx => {}
                    _ = deadman_shutdown_rx => {}
                }
            })
            .await;
    });

    Ok(SlotGuardHandle {
        local_addr,
        state,
        shutdown_tx: Some(shutdown_tx),
        server_task: Some(server_task),
        watchdog_task,
    })
}

async fn handle_slot_proxy(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    State(st): State<Arc<SlotGuardState>>,
    req: Request,
) -> Response {
    if st.deadman_triggered.load(Ordering::SeqCst) {
        st.rejected_expired.fetch_add(1, Ordering::Relaxed);
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({ "ok": false, "error": "slot_guard_lease_expired" })),
        )
            .into_response();
    }
    let remote_ip = lan_policy::normalize_ip(peer.ip());
    let allowed_ip = remote_ip == st.coordinator_ip || lan_policy::is_loopback(remote_ip);
    if !allowed_ip || !lan_policy::is_trusted_cluster_lan_ip(remote_ip, st.coordinator_link_class) {
        st.rejected_ip.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::FORBIDDEN, axum::Json(serde_json::json!({ "ok": false, "error": "forbidden_coordinator_ip" }))).into_response();
    }
    if !lan_policy::is_loopback(remote_ip) && !check_bearer(req.headers(), &st.auth_token) {
        st.rejected_auth.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::UNAUTHORIZED, axum::Json(serde_json::json!({ "ok": false, "error": "unauthorized_slot_guard" }))).into_response();
    }
    st.accepted_requests.fetch_add(1, Ordering::Relaxed);
    let method = req.method().clone();
    let pq = req.uri().path_and_query().map(|x| x.as_str()).unwrap_or("/");
    let target_url = format!("{}{}", st.backend_base_url, pq);
    let req_method = match reqwest::Method::from_bytes(method.as_str().as_bytes()) {
        Ok(m) => m,
        Err(_) => return StatusCode::BAD_REQUEST.into_response(),
    };
    let mut out_req = st.client.request(req_method, &target_url);
    for (name, val) in req.headers() {
        if name == header::HOST || name == header::AUTHORIZATION || name == header::CONNECTION { continue; }
        out_req = out_req.header(name, val);
    }
    let body_bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => return StatusCode::PAYLOAD_TOO_LARGE.into_response(),
    };
    if !body_bytes.is_empty() { out_req = out_req.body(body_bytes); }
    let upstream = match out_req.send().await {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_GATEWAY, axum::Json(serde_json::json!({ "ok": false, "error": e.to_string() }))).into_response(),
    };
    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut builder = Response::builder().status(status);
    for (name, val) in upstream.headers() {
        if name == header::TRANSFER_ENCODING || name == header::CONNECTION { continue; }
        builder = builder.header(name, val);
    }
    let stream = upstream.bytes_stream().map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()));
    builder.body(Body::from_stream(stream)).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;

    #[tokio::test]
    async fn slot_guard_rejects_non_loopback_backend_and_proxies_streaming_with_deadman() {
        let bad_cfg = SlotGuardConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            backend_addr: "192.168.1.50:11436".parse().unwrap(),
            coordinator_ip: "127.0.0.1".parse().unwrap(),
            coordinator_link_class: LinkClass::WiredEthernet,
            auth_token: "test-token-12345678901234567890".into(),
            lease_ttl: Duration::from_secs(5),
        };
        assert!(start_slot_guard(bad_cfg).await.is_err());

        let backend_app = Router::new().route("/health", get(|| async { "ok-slot-backend" }));
        let bl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = bl.local_addr().unwrap();
        let bt = tokio::spawn(async move { let _ = axum::serve(bl, backend_app).await; });

        let guard = start_slot_guard(SlotGuardConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            backend_addr,
            coordinator_ip: "127.0.0.1".parse().unwrap(),
            coordinator_link_class: LinkClass::WiredEthernet,
            auth_token: "secret-slot-token-1234567890123456".into(),
            lease_ttl: Duration::from_millis(600),
        }).await.expect("slot guard starts");

        let client = reqwest::Client::new();
        let resp = client.get(format!("http://{}/health", guard.local_addr())).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.text().await.unwrap(), "ok-slot-backend");
        assert!(guard.stats().accepted_requests >= 1);
        tokio::time::timeout(Duration::from_secs(2), guard.wait_deadman()).await.expect("deadman fires");
        assert!(guard.is_deadman_triggered());
        assert!(!guard.renew_lease(Duration::from_secs(5)));
        guard.shutdown().await;
        bt.abort();
    }
}
