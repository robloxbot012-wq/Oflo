use crate::cluster::models::{LinkClass, DEFAULT_CLUSTER_LEASE_TTL_MS};
use crate::lan_policy;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::copy_bidirectional;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcGuardConfig {
    pub listen_addr: SocketAddr,
    pub backend_addr: SocketAddr,
    pub coordinator_ip: IpAddr,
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
        Self {
            listen_addr,
            backend_addr,
            coordinator_ip: lan_policy::normalize_ip(coordinator_ip),
            bind_link_class,
            lease_ttl: Duration::from_millis(DEFAULT_CLUSTER_LEASE_TTL_MS),
            cluster_epoch: 1,
        }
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
    coordinator_ip: IpAddr,
    cluster_epoch: u64,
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
        let mut next = self.policy_tx.borrow().clone();
        if next.shutdown {
            return Err("rpc_guard has already shut down".to_string());
        }
        next.lease_expires_at = Instant::now() + ttl;
        self.policy_tx
            .send(next)
            .map_err(|_| "rpc_guard policy channel closed".to_string())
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
        let mut next = self.policy_tx.borrow().clone();
        if cluster_epoch < next.cluster_epoch {
            return Err(format!(
                "Stale cluster_epoch {cluster_epoch} < current {}",
                next.cluster_epoch
            ));
        }
        next.coordinator_ip = norm;
        next.cluster_epoch = cluster_epoch;
        next.lease_expires_at = Instant::now() + ttl;
        self.policy_tx
            .send(next)
            .map_err(|_| "rpc_guard policy channel closed".to_string())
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
        let _ = self.task.await;
    }
}

/// Validates whether `peer_ip` is permitted to connect to `rpc_guard` given the pinned
/// Coordinator IP, link class, and active lease expiry.
pub fn is_peer_allowed(
    peer_ip: IpAddr,
    pinned_coordinator_ip: IpAddr,
    bind_link_class: LinkClass,
    lease_expires_at: Instant,
    now: Instant,
) -> Result<(), &'static str> {
    if now >= lease_expires_at {
        return Err("lease_expired");
    }
    let norm_peer = lan_policy::normalize_ip(peer_ip);
    let norm_coord = lan_policy::normalize_ip(pinned_coordinator_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(norm_peer, bind_link_class) {
        return Err("untrusted_ip");
    }
    if norm_peer != norm_coord {
        return Err("non_coordinator_ip");
    }
    Ok(())
}

/// Starts the Coordinator-IP-pinned TCP forwarder (`<LAN_IP>:50052 -> 127.0.0.1:50053`)
/// with a strict deadman lease timer (default 15s) that drops active & incoming streams
/// automatically if Coordinator heartbeats stop.
pub async fn start_rpc_guard(cfg: RpcGuardConfig) -> io::Result<RpcGuardHandle> {
    let coord_ip = lan_policy::normalize_ip(cfg.coordinator_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(coord_ip, cfg.bind_link_class) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "Coordinator IP {coord_ip} is not a trusted cluster LAN address for {:?}",
                cfg.bind_link_class
            ),
        ));
    }
    if !lan_policy::is_loopback(cfg.backend_addr.ip()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rpc_guard backend_addr MUST be loopback (127.0.0.1:50053)",
        ));
    }

    let listener = TcpListener::bind(cfg.listen_addr).await?;
    let local_addr = listener.local_addr()?;
    let (policy_tx, mut policy_rx) = watch::channel(GuardPolicyState {
        coordinator_ip: coord_ip,
        cluster_epoch: cfg.cluster_epoch,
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
    let bind_link_class = cfg.bind_link_class;

    let task = tokio::spawn(async move {
        loop {
            let state = policy_rx.borrow().clone();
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
                    let Ok((mut inbound, peer)) = accepted else { break; };
                    let cur = policy_rx.borrow().clone();
                    match is_peer_allowed(peer.ip(), cur.coordinator_ip, bind_link_class, cur.lease_expires_at, Instant::now()) {
                        Ok(()) => {
                            metrics_loop.accepted_streams.fetch_add(1, Ordering::Relaxed);
                            let m = Arc::clone(&metrics_loop);
                            let mut cancel_policy = policy_rx.clone();
                            let mut cancel_deadman = deadman_tx.subscribe();
                            tokio::spawn(async move {
                                m.active_streams.fetch_add(1, Ordering::Relaxed);
                                if let Ok(mut outbound) = TcpStream::connect(backend_addr).await {
                                    let _ = inbound.set_nodelay(true);
                                    let _ = outbound.set_nodelay(true);
                                    tokio::select! {
                                        _ = copy_bidirectional(&mut inbound, &mut outbound) => {}
                                        _ = cancel_deadman.wait_for(|&dead| dead) => {}
                                        _ = cancel_policy.wait_for(|p| p.shutdown || p.coordinator_ip != cur.coordinator_ip) => {}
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
}
