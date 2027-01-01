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
use std::fmt;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Notify};

#[derive(Clone)]
pub struct SlotGuardConfig {
    pub bind_addr: SocketAddr,
    pub backend_addr: SocketAddr,
    pub coordinator_ip: IpAddr,
    pub coordinator_ips: Vec<IpAddr>,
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
        let norm = lan_policy::normalize_ip(coordinator_ip);
        Self {
            bind_addr,
            backend_addr,
            coordinator_ip: norm,
            coordinator_ips: vec![norm],
            coordinator_link_class,
            auth_token,
            lease_ttl: Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS),
        }
    }

    pub fn effective_coordinator_ips(&self) -> Vec<IpAddr> {
        let mut out = Vec::new();
        let primary = lan_policy::normalize_ip(self.coordinator_ip);
        out.push(primary);
        for &ip in &self.coordinator_ips {
            let norm = lan_policy::normalize_ip(ip);
            if !out.contains(&norm) {
                out.push(norm);
            }
        }
        out
    }
}

impl fmt::Debug for SlotGuardConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlotGuardConfig")
            .field("bind_addr", &self.bind_addr)
            .field("backend_addr", &self.backend_addr)
            .field("coordinator_ip", &self.coordinator_ip)
            .field("coordinator_ips", &self.coordinator_ips)
            .field("coordinator_link_class", &self.coordinator_link_class)
            .field(
                "auth_token",
                &crate::models::secret_debug_flag(&self.auth_token),
            )
            .field("lease_ttl", &self.lease_ttl)
            .finish()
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
    coordinator_ips: Vec<IpAddr>,
    coordinator_link_class: LinkClass,
    auth_token: String,
    client: reqwest::Client,
    deadline: Mutex<Instant>,
    deadline_tx: watch::Sender<Instant>,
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
        let next_deadline = Instant::now() + clamped;
        let mut dl = self.state.deadline.lock().unwrap_or_else(|e| e.into_inner());
        *dl = next_deadline;
        let _ = self.state.deadline_tx.send(next_deadline);
        true
    }

    pub fn attach_child(&self, child: ZeroZombieChildGuard) {
        let mut guard = self.state.child_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut old) = guard.take() {
            old.terminate_now();
        }
        *guard = Some(child);
    }

    pub fn is_child_alive(&self) -> bool {
        let mut guard = self.state.child_guard.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut() {
            Some(child) => child.is_alive(),
            None => true,
        }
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
        // Terminate child BEFORE awaiting server_task so active streaming handlers close immediately.
        if let Some(mut child) = self
            .state
            .child_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            child.terminate_now();
        }
        if let Some(st) = self.server_task.take() {
            let abort_h = st.abort_handle();
            if tokio::time::timeout(Duration::from_secs(2), st).await.is_err() {
                abort_h.abort();
            }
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
    // Fail closed: an unconfigured / too-short host token must not skip handshake auth.
    if exp.len() < 24 {
        return false;
    }
    let Some(provided) = lan_policy::extract_bearer_token(headers) else {
        return false;
    };
    constant_time_eq(provided.as_bytes(), exp.as_bytes())
}

/// Normalizes IPv4-mapped IPv6 peer addresses (`::ffff:192.168.137.1` -> `192.168.137.1`)
/// before verifying against the pinned Coordinator IP allowlist and LAN trust policy.
pub fn is_slot_peer_allowed(
    peer_ip: IpAddr,
    pinned_coordinator_ip: IpAddr,
    coordinator_link_class: LinkClass,
) -> bool {
    is_slot_peer_allowed_any(peer_ip, &[pinned_coordinator_ip], coordinator_link_class)
}

/// Multi-NIC allowlist check for dual-homed Coordinators (e.g. direct Ethernet + Wi-Fi LAN).
pub fn is_slot_peer_allowed_any(
    peer_ip: IpAddr,
    allowed_coordinator_ips: &[IpAddr],
    coordinator_link_class: LinkClass,
) -> bool {
    let remote_ip = lan_policy::normalize_ip(peer_ip);
    let allowed_ip = lan_policy::is_loopback(remote_ip)
        || allowed_coordinator_ips
            .iter()
            .any(|ip| lan_policy::normalize_ip(*ip) == remote_ip);
    allowed_ip && lan_policy::is_trusted_cluster_lan_ip(remote_ip, coordinator_link_class)
}

pub fn bind_tuned_tcp_listener(
    addr: SocketAddr,
    socket_buf_bytes: Option<u32>,
) -> io::Result<tokio::net::TcpListener> {
    let sock = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    let _ = sock.set_reuseaddr(true);
    let _ = sock.set_nodelay(true);
    if let Some(buf) = socket_buf_bytes {
        let _ = sock.set_recv_buffer_size(buf);
        let _ = sock.set_send_buffer_size(buf);
    }
    sock.bind(addr)?;
    sock.listen(1024)
}

struct NoDelayTcpListener(tokio::net::TcpListener);

#[derive(Clone, Copy, Debug)]
struct PeerAddr(SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, NoDelayTcpListener>>
    for PeerAddr
{
    fn connect_info(stream: axum::serve::IncomingStream<'_, NoDelayTcpListener>) -> Self {
        Self(*stream.remote_addr())
    }
}

impl axum::serve::Listener for NoDelayTcpListener {
    type Io = tokio::net::TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.0.accept().await {
                Ok((stream, addr)) => {
                    let _ = crate::cluster::rpc_guard::configure_rpc_tcp_nodelay(&stream);
                    return (stream, addr);
                }
                Err(err) => {
                    if matches!(
                        err.kind(),
                        io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::ConnectionReset
                    ) {
                        continue;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.0.local_addr()
    }
}

pub async fn start_slot_guard(cfg: SlotGuardConfig) -> io::Result<SlotGuardHandle> {
    if !lan_policy::is_loopback(cfg.backend_addr.ip()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("slot_guard backend_addr '{}' MUST be loopback", cfg.backend_addr),
        ));
    }
    let coordinator_ips = cfg.effective_coordinator_ips();
    for &coord_ip in &coordinator_ips {
        if !lan_policy::is_trusted_cluster_lan_ip(coord_ip, cfg.coordinator_link_class) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("slot_guard coordinator_ip '{coord_ip}' violates LanAddressPolicy"),
            ));
        }
    }
    let listener = bind_tuned_tcp_listener(cfg.bind_addr, Some(4 * 1024 * 1024))?;
    let local_addr = listener.local_addr()?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .http1_only()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .no_proxy()
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(16)
        .build()
        .map_err(|e| io::Error::other(e.to_string()))?;
    let max_ttl = Duration::from_secs(crate::cluster::models::MAX_WIFI_LEASE_TTL_SEC);
    let ttl = cfg.lease_ttl.min(max_ttl);
    let initial_deadline = Instant::now() + ttl;
    let (deadline_tx, mut deadline_rx) = watch::channel(initial_deadline);
    let state = Arc::new(SlotGuardState {
        backend_base_url: format!("http://{}", cfg.backend_addr),
        coordinator_ips,
        coordinator_link_class: cfg.coordinator_link_class,
        auth_token: cfg.auth_token,
        client,
        deadline: Mutex::new(initial_deadline),
        deadline_tx,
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
        let mut stop_tx = Some(deadman_shutdown_tx);
        loop {
            let target = *deadline_rx.borrow_and_update();
            let now = Instant::now();
            if now >= target {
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
            tokio::select! {
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(target)) => {}
                changed = deadline_rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
            }
        }
    });

    let router = Router::new()
        .fallback(any(handle_slot_proxy))
        .with_state(Arc::clone(&state))
        .into_make_service_with_connect_info::<PeerAddr>();

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(NoDelayTcpListener(listener), router)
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
    ConnectInfo(PeerAddr(peer)): ConnectInfo<PeerAddr>,
    State(st): State<Arc<SlotGuardState>>,
    req: Request,
) -> Response {
    let lease_expired = st.deadman_triggered.load(Ordering::SeqCst) || {
        let dl = st.deadline.lock().unwrap_or_else(|e| e.into_inner());
        Instant::now() >= *dl
    };
    if lease_expired {
        st.deadman_triggered.store(true, Ordering::SeqCst);
        st.rejected_expired.fetch_add(1, Ordering::Relaxed);
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({ "ok": false, "error": "slot_guard_lease_expired" })),
        )
            .into_response();
    }
    let remote_ip = lan_policy::normalize_ip(peer.ip());
    if !is_slot_peer_allowed_any(remote_ip, &st.coordinator_ips, st.coordinator_link_class) {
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
        if name == header::HOST
            || name == header::AUTHORIZATION
            || name == header::CONNECTION
            || name == header::TRANSFER_ENCODING
            || name == header::CONTENT_LENGTH
            || name == header::ACCEPT_ENCODING
        {
            continue;
        }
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
    let mut is_streaming_ct = false;
    let mut has_cache_control = false;
    let mut has_accel_buffering = false;
    for (name, val) in upstream.headers() {
        if name == header::TRANSFER_ENCODING || name == header::CONNECTION {
            continue;
        }
        if name == header::CONTENT_TYPE {
            if let Ok(s) = val.to_str() {
                let lower = s.to_ascii_lowercase();
                if lower.contains("text/event-stream") || lower.contains("ndjson") {
                    is_streaming_ct = true;
                }
            }
        } else if name == header::CACHE_CONTROL {
            has_cache_control = true;
        } else if name.as_str().eq_ignore_ascii_case("x-accel-buffering") {
            has_accel_buffering = true;
        }
        builder = builder.header(name, val);
    }
    if is_streaming_ct {
        if !has_cache_control {
            builder = builder.header(header::CACHE_CONTROL, "no-cache");
        }
        if !has_accel_buffering {
            builder = builder.header("x-accel-buffering", "no");
        }
    }
    let stream = upstream.bytes_stream().map_err(|e| io::Error::other(e.to_string()));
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
            coordinator_ips: vec!["127.0.0.1".parse().unwrap()],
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
            coordinator_ips: vec!["127.0.0.1".parse().unwrap()],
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

    #[test]
    fn slot_guard_bearer_handshake_fails_closed_and_accepts_case_insensitive_scheme() {
        use axum::http::{HeaderMap, HeaderValue};

        let expected = "secret-slot-token-1234567890123456";
        let mut missing = HeaderMap::new();
        assert!(!check_bearer(&missing, expected));
        assert!(!check_bearer(&missing, ""));
        assert!(!check_bearer(&missing, "short"));

        missing.insert(
            "authorization",
            HeaderValue::from_static("Bearer not-the-token-0000000000"),
        );
        assert!(!check_bearer(&missing, expected));

        let mut ok = HeaderMap::new();
        ok.insert(
            "authorization",
            HeaderValue::from_str(&format!("BEARER  {expected}")).unwrap(),
        );
        assert!(check_bearer(&ok, expected));

        let mut custom = HeaderMap::new();
        custom.insert(
            "x-local-aide-token",
            HeaderValue::from_str(expected).unwrap(),
        );
        assert!(check_bearer(&custom, expected));
    }

    #[test]
    fn slot_guard_ipv4_mapped_ipv6_coordinator_check() {
        let coord_v4: IpAddr = "192.168.137.1".parse().unwrap();
        let coord_mapped: IpAddr = "::ffff:192.168.137.1".parse().unwrap();
        assert!(is_slot_peer_allowed(coord_mapped, coord_v4, LinkClass::WiredEthernet));
        assert!(is_slot_peer_allowed(coord_v4, coord_mapped, LinkClass::WiredEthernet));
        assert!(is_slot_peer_allowed(
            "::ffff:127.0.0.1".parse().unwrap(),
            coord_v4,
            LinkClass::WiredEthernet
        ));
        assert!(!is_slot_peer_allowed(
            "::ffff:192.168.137.99".parse().unwrap(),
            coord_v4,
            LinkClass::WiredEthernet
        ));
        assert!(!is_slot_peer_allowed(
            "::ffff:100.64.0.1".parse().unwrap(),
            "::ffff:100.64.0.1".parse().unwrap(),
            LinkClass::WiredEthernet
        ));

        let cfg = SlotGuardConfig::with_default_ttl(
            "127.0.0.1:0".parse().unwrap(),
            "127.0.0.1:11436".parse().unwrap(),
            coord_mapped,
            LinkClass::WiredEthernet,
            "tok".into(),
        );
        assert_eq!(cfg.coordinator_ip, coord_v4);

        // Dual-homed Direct-Ethernet 169.254.x.x + RFC1918 Coordinator allowlist
        let ll_coord: IpAddr = "169.254.42.10".parse().unwrap();
        let dual_coords = vec![coord_v4, ll_coord];
        assert!(is_slot_peer_allowed_any(coord_v4, &dual_coords, LinkClass::WiredEthernet));
        assert!(is_slot_peer_allowed_any(ll_coord, &dual_coords, LinkClass::WiredEthernet));
        assert!(!is_slot_peer_allowed_any(ll_coord, &dual_coords, LinkClass::Wifi));
        assert!(!is_slot_peer_allowed_any("100.64.0.1".parse().unwrap(), &dual_coords, LinkClass::WiredEthernet));
        assert!(!is_slot_peer_allowed_any("8.8.8.8".parse().unwrap(), &dual_coords, LinkClass::WiredEthernet));
    }

    #[tokio::test]
    async fn slot_guard_flushes_streaming_sse_chunks_with_zero_buffering_delay() {
        use futures_util::StreamExt;
        use tokio::sync::mpsc;

        let release_second = Arc::new(Notify::new());
        let release_srv = Arc::clone(&release_second);

        let backend_app = Router::new().route(
            "/v1/chat/completions",
            get(move || {
                let release_srv = Arc::clone(&release_srv);
                async move {
                    let (tx, mut rx) = mpsc::channel::<Result<axum::body::Bytes, io::Error>>(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(axum::body::Bytes::from_static(
                                b"data: {\"delta\":\"chunk1\"}\n\n",
                            )))
                            .await;
                        // Hold stream open until client proves it already received chunk 1!
                        release_srv.notified().await;
                        let _ = tx
                            .send(Ok(axum::body::Bytes::from_static(
                                b"data: {\"delta\":\"chunk2\"}\n\ndata: [DONE]\n\n",
                            )))
                            .await;
                    });
                    let s = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                        .body(Body::from_stream(s))
                        .unwrap()
                }
            }),
        );
        let bl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = bl.local_addr().unwrap();
        let bt = tokio::spawn(async move {
            let _ = axum::serve(bl, backend_app).await;
        });

        let guard = start_slot_guard(SlotGuardConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            backend_addr,
            coordinator_ip: "::ffff:127.0.0.1".parse().unwrap(),
            coordinator_ips: vec!["::ffff:127.0.0.1".parse().unwrap()],
            coordinator_link_class: LinkClass::WiredEthernet,
            auth_token: "stream-secret-token-1234567890".into(),
            lease_ttl: Duration::from_secs(5),
        })
        .await
        .expect("slot guard starts");

        let client = reqwest::Client::builder().tcp_nodelay(true).build().unwrap();
        let resp = client
            .get(format!("http://{}/v1/chat/completions", guard.local_addr()))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-accel-buffering")
                .and_then(|v| v.to_str().ok()),
            Some("no")
        );
        assert_eq!(
            resp.headers()
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );

        let mut stream = resp.bytes_stream();
        // Chunk 1 MUST arrive immediately while chunk 2 is still blocked on `release_second`
        let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("chunk 1 must flush immediately without waiting for EOF")
            .expect("stream yielded item")
            .expect("chunk 1 ok");
        assert!(
            String::from_utf8_lossy(&first).contains("chunk1"),
            "unexpected first chunk: {:?}",
            String::from_utf8_lossy(&first)
        );

        // Now release chunk 2 and verify stream finishes cleanly
        release_second.notify_one();
        let mut rest = String::new();
        while let Some(item) = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("chunk 2 must arrive promptly")
        {
            let b = item.unwrap();
            rest.push_str(&String::from_utf8_lossy(&b));
        }
        assert!(rest.contains("chunk2"));
        assert!(rest.contains("[DONE]"));

        guard.shutdown().await;
        bt.abort();
    }
}
