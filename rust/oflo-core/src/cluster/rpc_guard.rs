use crate::cluster::models::{LinkClass, DEFAULT_CLUSTER_LEASE_TTL_MS};
use crate::lan_policy;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::watch;

/// 256 KiB L2-hot userspace relay buffers + 4 MiB kernel TCP windows eliminate connect-time
/// page-fault overhead while saturating 2.5GbE/10GbE tensor bursts without TCP window stalls.
const RPC_COPY_BUF_BYTES: usize = 256 * 1024;
const RPC_SOCKET_BUF_BYTES: u32 = 4 * 1024 * 1024;

#[cfg(windows)]
pub(crate) fn disable_windows_delayed_ack(stream: &TcpStream) {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAIoctl, SOCKET};
    const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x9800_0017;
    let freq: i32 = 1;
    let mut bytes_returned: u32 = 0;
    unsafe {
        let _ = WSAIoctl(
            stream.as_raw_socket() as SOCKET,
            SIO_TCP_SET_ACK_FREQUENCY,
            &freq as *const i32 as *const _,
            std::mem::size_of::<i32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
            None,
        );
    }
}

#[cfg(not(windows))]
pub(crate) fn disable_windows_delayed_ack(_stream: &TcpStream) {}

async fn connect_rpc_backend(addr: SocketAddr) -> io::Result<TcpStream> {
    let sock = if addr.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    let _ = sock.set_nodelay(true);
    let _ = sock.set_recv_buffer_size(RPC_SOCKET_BUF_BYTES);
    let _ = sock.set_send_buffer_size(RPC_SOCKET_BUF_BYTES);
    let stream = sock.connect(addr).await?;
    let _ = configure_rpc_tcp_nodelay(&stream);
    Ok(stream)
}

/// Enables `TCP_NODELAY` and 30s TCP keepalive on an RPC socket so small ggml-rpc frames
/// are flushed immediately and dead LAN peers are detected promptly.
pub(crate) fn configure_rpc_tcp_nodelay(stream: &TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    disable_windows_delayed_ack(stream);
    let sock_ref = socket2::SockRef::from(stream);
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    let _ = sock_ref.set_tcp_keepalive(&ka);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcGuardConfig {
    pub listen_addr: SocketAddr,
    pub backend_addr: SocketAddr,
    pub coordinator_ip: IpAddr,
    pub coordinator_ips: Vec<IpAddr>,
    pub bind_link_class: LinkClass,
    pub lease_ttl: Duration,
    pub cluster_epoch: u64,
}

impl RpcGuardConfig {
    pub fn new(
        listen_addr: SocketAddr,
        backend_addr: SocketAddr,
        coordinator_ip: IpAddr,
        bind_link_class: LinkClass,
    ) -> Self {
        let norm = lan_policy::normalize_ip(coordinator_ip);
        Self {
            listen_addr,
            backend_addr,
            coordinator_ip: norm,
            coordinator_ips: vec![norm],
            bind_link_class,
            lease_ttl: Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS),
            cluster_epoch: 1,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RpcGuardStatsSnapshot {
    pub accepted_streams: u64,
    pub rejected_ip: u64,
    pub rejected_expired: u64,
    pub active_streams: usize,
    pub deadman_triggered: bool,
}

#[derive(Debug, Clone)]
struct GuardPolicyState {
    coordinator_ips: Vec<IpAddr>,
    cluster_epoch: u64,
    bind_link_class: LinkClass,
    lease_expires_at: Instant,
    shutdown: bool,
}

struct GuardMetrics {
    accepted_streams: AtomicU64,
    rejected_ip: AtomicU64,
    rejected_expired: AtomicU64,
    active_streams: AtomicUsize,
}

pub struct RpcGuardHandle {
    local_addr: SocketAddr,
    policy_tx: watch::Sender<GuardPolicyState>,
    deadman_rx: watch::Receiver<bool>,
    metrics: Arc<GuardMetrics>,
    task: tokio::task::JoinHandle<()>,
}

impl RpcGuardHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn renew_lease(&self, ttl: Duration) -> Result<(), String> {
        if self.is_deadman_triggered() {
            return Err("rpc_guard deadman lease already expired".to_string());
        }
        if self.policy_tx.is_closed() {
            return Err("rpc_guard policy channel closed".to_string());
        }
        let mut already_shutdown = false;
        let new_deadline = Instant::now() + ttl;
        self.policy_tx.send_if_modified(|state| {
            if state.shutdown {
                already_shutdown = true;
                return false;
            }
            state.lease_expires_at = new_deadline;
            true
        });
        if already_shutdown {
            return Err("rpc_guard has already shut down".to_string());
        }
        Ok(())
    }

    pub fn update_coordinator(
        &self,
        coordinator_ip: IpAddr,
        cluster_epoch: u64,
        bind_link_class: LinkClass,
        ttl: Duration,
    ) -> Result<(), String> {
        let norm = lan_policy::normalize_ip(coordinator_ip);
        if !lan_policy::is_trusted_cluster_lan_ip(norm, bind_link_class) {
            return Err(format!(
                "Refusing to pin untrusted Coordinator IP '{norm}' on link class {bind_link_class:?}"
            ));
        }
        if self.is_deadman_triggered() {
            return Err("rpc_guard deadman lease already expired".to_string());
        }
        if self.policy_tx.is_closed() {
            return Err("rpc_guard policy channel closed".to_string());
        }
        let mut err: Option<String> = None;
        let new_deadline = Instant::now() + ttl;
        self.policy_tx.send_if_modified(|state| {
            if state.shutdown {
                err = Some("rpc_guard has already shut down".to_string());
                return false;
            }
            if cluster_epoch < state.cluster_epoch {
                err = Some(format!(
                    "Stale cluster_epoch {cluster_epoch} < current {}",
                    state.cluster_epoch
                ));
                return false;
            }
            state.coordinator_ips = vec![norm];
            state.cluster_epoch = cluster_epoch;
            state.bind_link_class = bind_link_class;
            state.lease_expires_at = new_deadline;
            true
        });
        if let Some(msg) = err {
            return Err(msg);
        }
        Ok(())
    }

    pub fn is_deadman_triggered(&self) -> bool {
        *self.deadman_rx.borrow()
    }

    pub async fn wait_deadman(&mut self) {
        while !*self.deadman_rx.borrow() {
            if self.deadman_rx.changed().await.is_err() {
                break;
            }
        }
    }

    pub fn stats(&self) -> RpcGuardStatsSnapshot {
        RpcGuardStatsSnapshot {
            accepted_streams: self.metrics.accepted_streams.load(Ordering::Relaxed),
            rejected_ip: self.metrics.rejected_ip.load(Ordering::Relaxed),
            rejected_expired: self.metrics.rejected_expired.load(Ordering::Relaxed),
            active_streams: self.metrics.active_streams.load(Ordering::Relaxed),
            deadman_triggered: self.is_deadman_triggered(),
        }
    }

    pub async fn shutdown(self) {
        let mut next = self.policy_tx.borrow().clone();
        next.shutdown = true;
        let _ = self.policy_tx.send(next);
        let abort_h = self.task.abort_handle();
        if tokio::time::timeout(Duration::from_secs(2), self.task)
            .await
            .is_err()
        {
            abort_h.abort();
        }
    }
}

/// Validates whether `peer_ip` is permitted to connect to `rpc_guard` given the pinned
/// Coordinator IP allowlist, link class, and active lease expiry.
pub fn is_peer_allowed(
    peer_ip: IpAddr,
    pinned_coordinator_ip: IpAddr,
    bind_link_class: LinkClass,
    lease_expires_at: Instant,
    now: Instant,
) -> Result<(), &'static str> {
    is_peer_allowed_any(peer_ip, &[pinned_coordinator_ip], bind_link_class, lease_expires_at, now)
}

/// Multi-NIC allowlist check for dual-homed Coordinators (e.g. direct Ethernet + Wi-Fi LAN).
pub fn is_peer_allowed_any(
    peer_ip: IpAddr,
    allowed_coordinator_ips: &[IpAddr],
    bind_link_class: LinkClass,
    lease_expires_at: Instant,
    now: Instant,
) -> Result<(), &'static str> {
    if now >= lease_expires_at {
        return Err("lease_expired");
    }
    let norm_peer = lan_policy::normalize_ip(peer_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(norm_peer, bind_link_class) {
        return Err("untrusted_ip");
    }
    if !allowed_coordinator_ips
        .iter()
        .any(|ip| lan_policy::normalize_ip(*ip) == norm_peer)
    {
        return Err("non_coordinator_ip");
    }
    Ok(())
}

/// Starts the Coordinator-IP-pinned TCP forwarder (`<LAN_IP>:50052 -> 127.0.0.1:50053`)
/// with a strict deadman lease timer (default 15s) that drops active & incoming streams
/// automatically if Coordinator heartbeats stop.
pub async fn start_rpc_guard(cfg: RpcGuardConfig) -> io::Result<RpcGuardHandle> {
    let coordinator_ips = cfg.effective_coordinator_ips();
    for &coord_ip in &coordinator_ips {
        if !lan_policy::is_trusted_cluster_lan_ip(coord_ip, cfg.bind_link_class) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "Coordinator IP {coord_ip} is not a trusted cluster LAN address for {:?}",
                    cfg.bind_link_class
                ),
            ));
        }
    }
    if !lan_policy::is_loopback(cfg.backend_addr.ip()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rpc_guard backend_addr MUST be loopback (127.0.0.1:50053)",
        ));
    }

    let listener = crate::cluster::slot_guard::bind_tuned_tcp_listener(
        cfg.listen_addr,
        Some(RPC_SOCKET_BUF_BYTES),
    )?;
    let local_addr = listener.local_addr()?;
    let (policy_tx, mut policy_rx) = watch::channel(GuardPolicyState {
        coordinator_ips,
        cluster_epoch: cfg.cluster_epoch,
        bind_link_class: cfg.bind_link_class,
        lease_expires_at: Instant::now() + cfg.lease_ttl,
        shutdown: false,
    });
    let (deadman_tx, deadman_rx) = watch::channel(false);
    let metrics = Arc::new(GuardMetrics {
        accepted_streams: AtomicU64::new(0),
        rejected_ip: AtomicU64::new(0),
        rejected_expired: AtomicU64::new(0),
        active_streams: AtomicUsize::new(0),
    });

    let metrics_loop = Arc::clone(&metrics);
    let backend_addr = cfg.backend_addr;

    let task = tokio::spawn(async move {
        loop {
            let state = policy_rx.borrow_and_update().clone();
            if state.shutdown {
                break;
            }
            let now = Instant::now();
            if now >= state.lease_expires_at {
                let _ = deadman_tx.send(true);
                break;
            }
            let remaining = state.lease_expires_at.saturating_duration_since(now);
            tokio::select! {
                _ = tokio::time::sleep(remaining) => {
                    let latest = policy_rx.borrow().clone();
                    if Instant::now() >= latest.lease_expires_at {
                        let _ = deadman_tx.send(true);
                        break;
                    }
                }
                changed = policy_rx.changed() => {
                    if changed.is_err() || policy_rx.borrow().shutdown {
                        break;
                    }
                }
                accepted = listener.accept() => {
                    let (inbound, peer) = match accepted {
                        Ok(pair) => pair,
                        Err(e) => {
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::ConnectionRefused
                                    | std::io::ErrorKind::ConnectionAborted
                                    | std::io::ErrorKind::ConnectionReset
                                    | std::io::ErrorKind::Interrupted
                            ) {
                                continue;
                            }
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    let norm_peer_ip = lan_policy::normalize_ip(peer.ip());
                    let cur = policy_rx.borrow().clone();
                    match is_peer_allowed_any(peer.ip(), &cur.coordinator_ips, cur.bind_link_class, cur.lease_expires_at, Instant::now()) {
                        Ok(()) => {
                            let _ = configure_rpc_tcp_nodelay(&inbound);
                            metrics_loop.accepted_streams.fetch_add(1, Ordering::Relaxed);
                            let m = Arc::clone(&metrics_loop);
                            let mut cancel_policy = policy_rx.clone();
                            let mut cancel_deadman = deadman_tx.subscribe();
                            tokio::spawn(async move {
                                m.active_streams.fetch_add(1, Ordering::Relaxed);
                                let outbound_res = tokio::select! {
                                    biased;
                                    res = connect_rpc_backend(backend_addr) => Some(res),
                                    _ = cancel_deadman.wait_for(|&dead| dead) => None,
                                    _ = cancel_policy.wait_for(|p| p.shutdown || !p.coordinator_ips.contains(&norm_peer_ip) || p.cluster_epoch != cur.cluster_epoch) => None,
                                };
                                if let Some(Ok(outbound)) = outbound_res {
                                    let (mut in_r, mut in_w) = inbound.into_split();
                                    let (mut out_r, mut out_w) = outbound.into_split();
                                    let mut t_fwd = tokio::spawn(async move {
                                        let mut buf = vec![0u8; RPC_COPY_BUF_BYTES].into_boxed_slice();
                                        loop {
                                            match in_r.read(&mut buf).await {
                                                Ok(0) | Err(_) => {
                                                    let _ = out_w.shutdown().await;
                                                    break;
                                                }
                                                Ok(n) => {
                                                    if out_w.write_all(&buf[..n]).await.is_err() {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    });
                                    let mut t_rev = tokio::spawn(async move {
                                        let mut buf = vec![0u8; RPC_COPY_BUF_BYTES].into_boxed_slice();
                                        loop {
                                            match out_r.read(&mut buf).await {
                                                Ok(0) | Err(_) => {
                                                    let _ = in_w.shutdown().await;
                                                    break;
                                                }
                                                Ok(n) => {
                                                    if in_w.write_all(&buf[..n]).await.is_err() {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    });
                                    let fwd_abort = t_fwd.abort_handle();
                                    let rev_abort = t_rev.abort_handle();
                                    tokio::select! {
                                        _ = async { let _ = tokio::join!(&mut t_fwd, &mut t_rev); } => {}
                                        _ = cancel_deadman.wait_for(|&dead| dead) => {
                                            fwd_abort.abort();
                                            rev_abort.abort();
                                        }
                                        _ = cancel_policy.wait_for(|p| p.shutdown || !p.coordinator_ips.contains(&norm_peer_ip) || p.cluster_epoch != cur.cluster_epoch) => {
                                            fwd_abort.abort();
                                            rev_abort.abort();
                                        }
                                    }
                                }
                                m.active_streams.fetch_sub(1, Ordering::Relaxed);
                            });
                        }
                        Err("lease_expired") => {
                            metrics_loop.rejected_expired.fetch_add(1, Ordering::Relaxed);
                            drop(inbound);
                            let _ = deadman_tx.send(true);
                            break;
                        }
                        Err(_) => {
                            metrics_loop.rejected_ip.fetch_add(1, Ordering::Relaxed);
                            drop(inbound);
                        }
                    }
                }
            }
        }
    });

    Ok(RpcGuardHandle {
        local_addr,
        policy_tx,
        deadman_rx,
        metrics,
        task,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn rpc_guard_ip_allowlist_enforces_coordinator_pin_and_rejects_cgnat_public_expired() {
        let now = Instant::now();
        let valid_exp = now + Duration::from_secs(15);
        let expired = now - Duration::from_millis(1);
        let coord: IpAddr = "192.168.1.10".parse().unwrap();

        // Exact pinned Coordinator IP passes
        assert!(is_peer_allowed(coord, coord, LinkClass::WiredEthernet, valid_exp, now).is_ok());

        // Non-Coordinator RFC1918 peer rejected
        let other_lan: IpAddr = "192.168.1.99".parse().unwrap();
        assert_eq!(
            is_peer_allowed(other_lan, coord, LinkClass::WiredEthernet, valid_exp, now),
            Err("non_coordinator_ip")
        );

        // Tailscale CGNAT & public IPs rejected
        let ts: IpAddr = "100.64.0.1".parse().unwrap();
        let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();
        assert_eq!(
            is_peer_allowed(ts, coord, LinkClass::WiredEthernet, valid_exp, now),
            Err("untrusted_ip")
        );
        assert_eq!(
            is_peer_allowed(pub_ip, coord, LinkClass::WiredEthernet, valid_exp, now),
            Err("untrusted_ip")
        );

        // Physical wired-NIC RFC 3927 link-local allowed ONLY on WiredEthernet
        let ll_coord: IpAddr = "169.254.10.1".parse().unwrap();
        assert!(is_peer_allowed(ll_coord, ll_coord, LinkClass::WiredEthernet, valid_exp, now).is_ok());
        assert_eq!(
            is_peer_allowed(ll_coord, ll_coord, LinkClass::Wifi, valid_exp, now),
            Err("untrusted_ip")
        );

        // Expired deadman lease rejected even for Coordinator IP
        assert_eq!(
            is_peer_allowed(coord, coord, LinkClass::WiredEthernet, expired, now),
            Err("lease_expired")
        );

        // Dual-homed Coordinator allowlist (RFC1918 + Direct-Ethernet 169.254.x.x)
        let dual_coords = vec![coord, ll_coord];
        assert!(is_peer_allowed_any(coord, &dual_coords, LinkClass::WiredEthernet, valid_exp, now).is_ok());
        assert!(is_peer_allowed_any(ll_coord, &dual_coords, LinkClass::WiredEthernet, valid_exp, now).is_ok());
        assert_eq!(
            is_peer_allowed_any(ll_coord, &dual_coords, LinkClass::Wifi, valid_exp, now),
            Err("untrusted_ip")
        );
        assert_eq!(
            is_peer_allowed_any(ts, &dual_coords, LinkClass::WiredEthernet, valid_exp, now),
            Err("untrusted_ip")
        );
        assert_eq!(
            is_peer_allowed_any(pub_ip, &dual_coords, LinkClass::WiredEthernet, valid_exp, now),
            Err("untrusted_ip")
        );
    }

    #[tokio::test]
    async fn rpc_guard_forwards_pinned_coordinator_rejects_others_and_enforces_deadman_lease() {
        // 1. Start mock loopback rpc-server echo backend
        let backend_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = backend_listener.local_addr().unwrap();
        let backend_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = backend_listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 256];
                    loop {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if sock.write_all(&buf[..n]).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });

        // Non-loopback backend_addr must be refused
        let bad_backend_cfg = RpcGuardConfig::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            "192.168.1.5:50053".parse().unwrap(),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            LinkClass::Loopback,
        );
        assert!(start_rpc_guard(bad_backend_cfg).await.is_err());

        // 2. Non-Coordinator client rejected immediately (guard pinned to 192.168.1.99, client is 127.0.0.1)
        let reject_cfg = RpcGuardConfig::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            backend_addr,
            "192.168.1.99".parse().unwrap(),
            LinkClass::WiredEthernet,
        );
        let reject_guard = start_rpc_guard(reject_cfg).await.unwrap();
        let mut rejected_stream = TcpStream::connect(reject_guard.local_addr()).await.unwrap();
        let mut rbuf = [0u8; 16];
        let _ = rejected_stream.write_all(b"ping").await;
        let read_res = tokio::time::timeout(Duration::from_millis(500), rejected_stream.read(&mut rbuf)).await;
        // Peer socket closes cleanly with 0 bytes or reset
        assert!(
            matches!(read_res, Ok(Ok(0)) | Ok(Err(_))),
            "Non-Coordinator peer must be dropped immediately, got {read_res:?}"
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(reject_guard.stats().rejected_ip >= 1);
        assert_eq!(reject_guard.stats().accepted_streams, 0);
        reject_guard.shutdown().await;

        // 3. Pinned Coordinator forwards cleanly, lease renewal extends life, and deadman expiry tears down active streams!
        let mut cfg = RpcGuardConfig::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            backend_addr,
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            LinkClass::Loopback,
        );
        cfg.lease_ttl = Duration::from_millis(200);
        let mut guard = start_rpc_guard(cfg).await.unwrap();

        let mut client = TcpStream::connect(guard.local_addr()).await.unwrap();
        client.write_all(b"oflo-rpc-ok").await.unwrap();
        let mut echo = [0u8; 11];
        client.read_exact(&mut echo).await.unwrap();
        assert_eq!(&echo, b"oflo-rpc-ok");

        // Renew lease before expiry and verify forwarding keeps working
        tokio::time::sleep(Duration::from_millis(120)).await;
        guard.renew_lease(Duration::from_millis(220)).unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(!guard.is_deadman_triggered());
        client.write_all(b"renewed-ok!").await.unwrap();
        client.read_exact(&mut echo).await.unwrap();
        assert_eq!(&echo, b"renewed-ok!");

        // Stop renewing -> deadman fires and tears down active stream!
        tokio::time::timeout(Duration::from_secs(2), guard.wait_deadman())
            .await
            .expect("deadman lease must trigger after TTL");
        assert!(guard.is_deadman_triggered());

        let mut after_buf = [0u8; 8];
        let _ = client.write_all(b"dead").await;
        let closed_res = tokio::time::timeout(Duration::from_millis(500), client.read(&mut after_buf)).await;
        assert!(
            matches!(closed_res, Ok(Ok(0)) | Ok(Err(_))),
            "Active stream must be torn down when deadman expires, got {closed_res:?}"
        );
        assert_eq!(guard.stats().accepted_streams, 1);

        guard.shutdown().await;
        backend_task.abort();
    }

    #[test]
    fn rpc_guard_ipv4_mapped_ipv6_coordinator_match_and_rejects_spoofed_mapped() {
        let now = Instant::now();
        let valid_exp = now + Duration::from_secs(15);

        let coord_v4: IpAddr = "192.168.137.1".parse().unwrap();
        let coord_v6_mapped: IpAddr = "::ffff:192.168.137.1".parse().unwrap();

        // Dual-stack Windows socket peer ::ffff:192.168.137.1 matches pinned IPv4 192.168.137.1
        assert!(
            is_peer_allowed(coord_v6_mapped, coord_v4, LinkClass::WiredEthernet, valid_exp, now)
                .is_ok()
        );
        // Symmetric: pinned IPv4-mapped IPv6 coordinator matches IPv4 peer
        assert!(
            is_peer_allowed(coord_v4, coord_v6_mapped, LinkClass::WiredEthernet, valid_exp, now)
                .is_ok()
        );
        // Direct-cable APIPA IPv4-mapped IPv6 allowed ONLY on WiredEthernet
        let ll_v4: IpAddr = "169.254.10.1".parse().unwrap();
        let ll_v6_mapped: IpAddr = "::ffff:169.254.10.1".parse().unwrap();
        assert!(
            is_peer_allowed(ll_v6_mapped, ll_v4, LinkClass::WiredEthernet, valid_exp, now).is_ok()
        );
        assert_eq!(
            is_peer_allowed(ll_v6_mapped, ll_v4, LinkClass::Wifi, valid_exp, now),
            Err("untrusted_ip")
        );
        // Wrong IPv4-mapped LAN peer and Tailscale IPv4-mapped CGNAT remain rejected
        let other_mapped: IpAddr = "::ffff:192.168.137.99".parse().unwrap();
        let ts_mapped: IpAddr = "::ffff:100.64.0.1".parse().unwrap();
        assert_eq!(
            is_peer_allowed(other_mapped, coord_v4, LinkClass::WiredEthernet, valid_exp, now),
            Err("non_coordinator_ip")
        );
        assert_eq!(
            is_peer_allowed(ts_mapped, coord_v4, LinkClass::WiredEthernet, valid_exp, now),
            Err("untrusted_ip")
        );

        // RpcGuardConfig::new normalizes IPv4-mapped coordinator IP to canonical IPv4
        let cfg = RpcGuardConfig::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 50053),
            coord_v6_mapped,
            LinkClass::WiredEthernet,
        );
        assert_eq!(cfg.coordinator_ip, coord_v4);
    }

    #[tokio::test]
    async fn rpc_guard_sets_tcp_nodelay_and_preserves_active_stream_across_lease_renewals() {
        // 1. Prove configure_rpc_tcp_nodelay enables TCP_NODELAY on BOTH inbound and outbound TCP sockets
        let probe_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let probe_addr = probe_listener.local_addr().unwrap();
        let (outbound_res, inbound_res) =
            tokio::join!(TcpStream::connect(probe_addr), probe_listener.accept());
        let outbound = outbound_res.unwrap();
        let (inbound, _) = inbound_res.unwrap();
        configure_rpc_tcp_nodelay(&inbound).unwrap();
        configure_rpc_tcp_nodelay(&outbound).unwrap();
        assert!(inbound.nodelay().unwrap(), "inbound RPC socket must have TCP_NODELAY=true");
        assert!(outbound.nodelay().unwrap(), "outbound RPC socket must have TCP_NODELAY=true");
        drop(inbound);
        drop(outbound);
        drop(probe_listener);

        // 2. Live echo backend + rpc_guard initialized with IPv4-mapped IPv6 coordinator (::ffff:127.0.0.1)
        let backend_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = backend_listener.local_addr().unwrap();
        let backend_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = backend_listener.accept().await {
                let _ = sock.set_nodelay(true);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    loop {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if sock.write_all(&buf[..n]).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut cfg = RpcGuardConfig {
            listen_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            backend_addr,
            coordinator_ip: "::ffff:127.0.0.1".parse().unwrap(),
            coordinator_ips: vec!["::ffff:127.0.0.1".parse().unwrap()],
            bind_link_class: LinkClass::Loopback,
            lease_ttl: Duration::from_millis(160),
            cluster_epoch: 1,
        };
        cfg.cluster_epoch = 2;
        let mut guard = start_rpc_guard(cfg).await.unwrap();

        let mut client = TcpStream::connect(guard.local_addr()).await.unwrap();
        client.set_nodelay(true).unwrap();

        // Repeated heartbeat lease renewals across > 3x initial TTL must NEVER drop the active stream
        for round in 0u8..5 {
            let payload = [round.wrapping_add(0x41); 256];
            client.write_all(&payload).await.unwrap();
            let mut echo = [0u8; 256];
            client.read_exact(&mut echo).await.unwrap();
            assert_eq!(echo, payload);
            assert_eq!(guard.stats().active_streams, 1);

            tokio::time::sleep(Duration::from_millis(90)).await;
            guard
                .renew_lease(Duration::from_millis(180))
                .expect("lease renewal while active must succeed");
            assert!(!guard.is_deadman_triggered());
        }
        assert_eq!(guard.stats().accepted_streams, 1);
        assert_eq!(guard.stats().active_streams, 1);

        // Once heartbeats stop, deadman fires and further renew_lease() fails cleanly
        tokio::time::timeout(Duration::from_secs(2), guard.wait_deadman())
            .await
            .expect("deadman must fire when heartbeat stops");
        assert!(guard.renew_lease(Duration::from_secs(5)).is_err());

        guard.shutdown().await;
        backend_task.abort();
    }
}
