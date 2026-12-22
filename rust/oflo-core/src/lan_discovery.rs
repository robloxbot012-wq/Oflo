use crate::lan_policy;
use crate::models::{DiscoveredLanHost, LanBeaconPacket};
use chrono::{DateTime, Duration, Utc};
use rustc_hash::FxHashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use tokio::net::UdpSocket;
use tokio::sync::watch;

pub const DISCOVERY_PORT: u16 = 11437;
pub const BEACON_PROTOCOL: &str = "oflo-lan-v1";
pub const PROBE_PROTOCOL: &str = "oflo-probe-v1";
pub const BEACON_INTERVAL_SECS: u64 = 3;
pub const HOST_EXPIRY_SECS: i64 = 12;
const MAX_DATAGRAM_BYTES: usize = 4096;

/// Validates and parses a raw UDP beacon datagram. Strictly rejects Tailscale CGNAT (`100.64.0.0/10`)
/// and all non-RFC1918 sender/payload addresses.
pub fn try_parse_beacon_datagram(
    datagram: &[u8],
    sender_ip: IpAddr,
    now_utc: DateTime<Utc>,
    allow_loopback_for_test: bool,
) -> Option<DiscoveredLanHost> {
    if datagram.is_empty() || datagram.len() > MAX_DATAGRAM_BYTES {
        return None;
    }
    let sender = lan_policy::normalize_ip(sender_ip);
    if lan_policy::is_tailscale_cgnat(sender) {
        return None;
    }
    let sender_allowed = lan_policy::is_rfc1918_lan(sender)
        || (allow_loopback_for_test && lan_policy::is_loopback(sender));
    if !sender_allowed {
        return None;
    }

    let pkt: LanBeaconPacket = serde_json::from_slice(datagram).ok()?;
    if pkt.proto != BEACON_PROTOCOL {
        return None;
    }

    let normalized_lan_ip = if pkt.lan_ip.trim().is_empty() {
        sender.to_string()
    } else {
        let advertised: IpAddr = pkt.lan_ip.trim().parse().ok()?;
        let adv = lan_policy::normalize_ip(advertised);
        if lan_policy::is_tailscale_cgnat(adv) {
            return None;
        }
        let adv_allowed = lan_policy::is_rfc1918_lan(adv)
            || (allow_loopback_for_test && lan_policy::is_loopback(adv));
        if !adv_allowed {
            return None;
        }
        adv.to_string()
    };

    Some(DiscoveredLanHost {
        host_name: if pkt.host_name.trim().is_empty() {
            normalized_lan_ip.clone()
        } else {
            pkt.host_name.trim().to_string()
        },
        lan_ip: normalized_lan_ip,
        router_port: if pkt.router_port > 0 {
            pkt.router_port
        } else {
            11434
        },
        monitor_port: if pkt.monitor_port > 0 {
            pkt.monitor_port
        } else {
            11435
        },
        gpu_name: pkt.gpu_name.trim().to_string(),
        vram_total_mb: pkt.vram_total_mb.max(0),
        active_model: pkt.active_model.trim().to_string(),
        slots: pkt.slots.clamp(1, 8),
        pairing_open: pkt.pairing_open,
        last_seen_utc: now_utc,
    })
}

pub fn is_valid_probe_datagram(
    datagram: &[u8],
    sender_ip: IpAddr,
    allow_loopback_for_test: bool,
) -> bool {
    if datagram.is_empty() || datagram.len() > 512 {
        return false;
    }
    let sender = lan_policy::normalize_ip(sender_ip);
    if lan_policy::is_tailscale_cgnat(sender) {
        return false;
    }
    let allowed = lan_policy::is_rfc1918_lan(sender)
        || (allow_loopback_for_test && lan_policy::is_loopback(sender));
    if !allowed {
        return false;
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(datagram) else {
        return false;
    };
    v.get("proto")
        .and_then(|p| p.as_str())
        .is_some_and(|p| p == PROBE_PROTOCOL)
}

pub struct LanDiscoveryService {
    port: u16,
    discovered: Arc<Mutex<FxHashMap<String, DiscoveredLanHost>>>,
    host_stop: Mutex<Option<watch::Sender<bool>>>,
    client_stop: Mutex<Option<watch::Sender<bool>>>,
}

impl LanDiscoveryService {
    pub fn new(port: u16) -> Self {
        Self {
            port: if port > 0 { port } else { DISCOVERY_PORT },
            discovered: Arc::new(Mutex::new(FxHashMap::default())),
            host_stop: Mutex::new(None),
            client_stop: Mutex::new(None),
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn get_discovered_hosts(&self, now_override: Option<DateTime<Utc>>) -> Vec<DiscoveredLanHost> {
        let now = now_override.unwrap_or_else(Utc::now);
        let cutoff = now - Duration::seconds(HOST_EXPIRY_SECS);
        let mut guard = self.discovered.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, h| h.last_seen_utc >= cutoff);
        let mut list: Vec<DiscoveredLanHost> = guard.values().cloned().collect();
        list.sort_by(|a, b| {
            b.pairing_open
                .cmp(&a.pairing_open)
                .then_with(|| a.host_name.to_ascii_lowercase().cmp(&b.host_name.to_ascii_lowercase()))
                .then_with(|| a.lan_ip.cmp(&b.lan_ip))
        });
        list
    }

    pub fn start_host_beacon<F>(&self, packet_factory: F)
    where
        F: Fn(&str) -> LanBeaconPacket + Send + Sync + 'static,
    {
        self.stop_host_beacon();
        let (tx, mut rx) = watch::channel(false);
        *self.host_stop.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);

        let factory = Arc::new(packet_factory);
        let port = self.port;
        let factory_bcast = Arc::clone(&factory);
        let mut rx_bcast = rx.clone();

        tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(std::time::Duration::from_secs(BEACON_INTERVAL_SECS));
            loop {
                tokio::select! {
                    _ = rx_bcast.changed() => {
                        if *rx_bcast.borrow() { break; }
                    }
                    _ = interval.tick() => {
                        let ifaces = lan_policy::get_local_rfc1918_interfaces();
                        for iface in ifaces {
                            let ip_str = iface.address.to_string();
                            let mut pkt = factory_bcast(&ip_str);
                            pkt.proto = BEACON_PROTOCOL.to_string();
                            pkt.lan_ip = ip_str;
                            if let Ok(payload) = serde_json::to_vec(&pkt) {
                                if payload.len() <= MAX_DATAGRAM_BYTES {
                                    if let Ok(sock) = UdpSocket::bind(SocketAddr::new(IpAddr::V4(iface.address), 0)).await {
                                        let _ = sock.set_broadcast(true);
                                        let target = SocketAddr::new(IpAddr::V4(iface.broadcast), port);
                                        let _ = sock.send_to(&payload, target).await;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        // Probe responder
        tokio::spawn(async move {
            let Ok(sock) = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port)).await else {
                return;
            };
            let mut buf = [0u8; MAX_DATAGRAM_BYTES];
            loop {
                tokio::select! {
                    _ = rx.changed() => {
                        if *rx.borrow() { break; }
                    }
                    recv = sock.recv_from(&mut buf) => {
                        if let Ok((len, peer)) = recv {
                            if is_valid_probe_datagram(&buf[..len], peer.ip(), false) {
                                let reply_ip = lan_policy::select_matching_local_lan_ip(Some(peer.ip()));
                                if !reply_ip.is_empty() {
                                    let mut pkt = factory(&reply_ip);
                                    pkt.proto = BEACON_PROTOCOL.to_string();
                                    pkt.lan_ip = reply_ip;
                                    if let Ok(payload) = serde_json::to_vec(&pkt) {
                                        let _ = sock.send_to(&payload, peer).await;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    pub fn stop_host_beacon(&self) {
        if let Some(tx) = self.host_stop.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = tx.send(true);
        }
    }

    pub fn stop_client_listener(&self) {
        if let Some(tx) = self
            .client_stop
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = tx.send(true);
        }
    }

    pub async fn scan_once(&self, timeout: std::time::Duration) -> Vec<DiscoveredLanHost> {
        let probe_payload = format!(r#"{{"proto":"{PROBE_PROTOCOL}"}}"#).into_bytes();
        let ifaces = lan_policy::get_local_rfc1918_interfaces();
        let mut handles = Vec::new();
        let window = timeout.max(std::time::Duration::from_millis(250));

        for iface in ifaces {
            let discovered = Arc::clone(&self.discovered);
            let payload = probe_payload.clone();
            let port = self.port;
            handles.push(tokio::spawn(async move {
                let Ok(sock) =
                    UdpSocket::bind(SocketAddr::new(IpAddr::V4(iface.address), 0)).await
                else {
                    return;
                };
                let _ = sock.set_broadcast(true);
                let target = SocketAddr::new(IpAddr::V4(iface.broadcast), port);
                let _ = sock.send_to(&payload, target).await;

                let deadline = tokio::time::Instant::now() + window;
                let mut buf = [0u8; MAX_DATAGRAM_BYTES];
                loop {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
                        Ok(Ok((len, peer))) => {
                            if let Some(host) =
                                try_parse_beacon_datagram(&buf[..len], peer.ip(), Utc::now(), false)
                            {
                                if let Ok(mut g) = discovered.lock() {
                                    g.insert(host.lan_ip.clone(), host);
                                }
                            }
                        }
                        _ => break,
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.await;
        }
        self.get_discovered_hosts(None)
    }
}

impl Drop for LanDiscoveryService {
    fn drop(&mut self) {
        self.stop_host_beacon();
        self.stop_client_listener();
    }
}
