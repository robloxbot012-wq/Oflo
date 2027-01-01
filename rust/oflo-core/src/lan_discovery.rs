use crate::cluster::models::{ClusterTransportMode, LinkClass};
use crate::lan_policy;
use crate::models::{DiscoveredLanHost, LanBeaconPacket};
use chrono::{DateTime, Duration, Utc};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use socket2::{Domain, Protocol, Socket, Type};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::{Arc, Mutex};
use tokio::net::UdpSocket;
use tokio::sync::watch;

pub const DISCOVERY_PORT: u16 = 11437;
pub const BEACON_PROTOCOL: &str = "oflo-lan-v1";
pub const PROBE_PROTOCOL: &str = "oflo-probe-v1";
pub const BEACON_INTERVAL_SECS: u64 = 3;
pub const HOST_EXPIRY_SECS: i64 = 12;
const MAX_DATAGRAM_BYTES: usize = 4096;

#[cfg(windows)]
fn disable_windows_udp_connreset(sock: &Socket) {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAIoctl, SIO_UDP_CONNRESET};
    let mut enabled: u32 = 0;
    let mut bytes_returned: u32 = 0;
    unsafe {
        let _ = WSAIoctl(
            sock.as_raw_socket() as usize,
            SIO_UDP_CONNRESET,
            &mut enabled as *mut u32 as *const _,
            std::mem::size_of::<u32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
            None,
        );
    }
}

#[cfg(not(windows))]
fn disable_windows_udp_connreset(_sock: &Socket) {}

/// Binds a shared IPv4 UDP listener on `0.0.0.0:<port>` with `SO_REUSEADDR` (and Windows
/// `SIO_UDP_CONNRESET` disabled) so Rust daemons (`oflo-mcp` / `oflo-node`) and C# Monitor
/// (`LanDiscoveryService`) can coexist peacefully on UDP `:11437` without blocking each other.
pub fn bind_shared_udp_listener(port: u16) -> std::io::Result<UdpSocket> {
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    sock.set_reuse_address(true)?;
    let _ = sock.set_broadcast(true);
    disable_windows_udp_connreset(&sock);
    sock.bind(&SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port).into())?;
    sock.set_nonblocking(true)?;
    let std_sock: std::net::UdpSocket = sock.into();
    UdpSocket::from_std(std_sock)
}

/// Binds an outbound IPv4 UDP socket on a specific local interface IP with `SO_BROADCAST`
/// and Windows `SIO_UDP_CONNRESET` disabled so ICMP Port Unreachable cannot poison receive loops.
pub fn bind_broadcast_udp_socket(local_ip: Ipv4Addr) -> std::io::Result<UdpSocket> {
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    let _ = sock.set_broadcast(true);
    disable_windows_udp_connreset(&sock);
    sock.bind(&SocketAddrV4::new(local_ip, 0).into())?;
    sock.set_nonblocking(true)?;
    let std_sock: std::net::UdpSocket = sock.into();
    UdpSocket::from_std(std_sock)
}

/// Validates and parses a raw UDP beacon datagram. Strictly rejects Tailscale CGNAT (`100.64.0.0/10`)
/// and all non-RFC1918 sender/payload addresses (preserving existing non-cluster behavior).
pub fn try_parse_beacon_datagram(
    datagram: &[u8],
    sender_ip: IpAddr,
    now_utc: DateTime<Utc>,
    allow_loopback_for_test: bool,
) -> Option<DiscoveredLanHost> {
    try_parse_beacon_datagram_with_policy(
        datagram,
        sender_ip,
        now_utc,
        allow_loopback_for_test,
        false,
        LinkClass::Unknown,
    )
}

/// Cluster-aware UDP beacon parser permitting physical wired-NIC RFC 3927 `169.254.0.0/16`
/// link-local beacons when `allow_wired_link_local == true` and `rx_link_class == WiredEthernet`,
/// while strictly rejecting Tailscale `100.64.0.0/10` and public IPs.
pub fn try_parse_beacon_datagram_with_policy(
    datagram: &[u8],
    sender_ip: IpAddr,
    now_utc: DateTime<Utc>,
    allow_loopback_for_test: bool,
    allow_wired_link_local: bool,
    rx_link_class: LinkClass,
) -> Option<DiscoveredLanHost> {
    if datagram.is_empty() || datagram.len() > MAX_DATAGRAM_BYTES {
        return None;
    }
    let sender = lan_policy::normalize_ip(sender_ip);
    if lan_policy::is_tailscale_cgnat(sender) {
        return None;
    }
    let sender_allowed = lan_policy::is_rfc1918_lan(sender)
        || (allow_wired_link_local
            && rx_link_class == LinkClass::WiredEthernet
            && lan_policy::is_rfc3927_link_local(sender))
        || (allow_loopback_for_test && lan_policy::is_loopback(sender));
    if !sender_allowed {
        return None;
    }

    let raw_val: serde_json::Value = serde_json::from_slice(datagram).ok()?;
    let pkt: LanBeaconPacket = serde_json::from_value(raw_val.clone()).ok()?;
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
            || (allow_wired_link_local
                && rx_link_class == LinkClass::WiredEthernet
                && lan_policy::is_rfc3927_link_local(adv))
            || (allow_loopback_for_test && lan_policy::is_loopback(adv));
        if !adv_allowed {
            return None;
        }
        adv.to_string()
    };

    let cluster_capable = raw_val
        .get("clusterCapable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let cluster_port = raw_val
        .get("clusterPort")
        .and_then(|v| v.as_u64())
        .and_then(|p| u16::try_from(p).ok())
        .filter(|&p| p > 0);
    let pkt_link_class = raw_val
        .get("linkClass")
        .and_then(|v| serde_json::from_value::<LinkClass>(v.clone()).ok())
        .or_else(|| (rx_link_class != LinkClass::Unknown).then_some(rx_link_class));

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
        cluster_capable,
        cluster_port,
        link_class: pkt_link_class,
    })
}

/// Encodes a backward-compatible `oflo-lan-v1` beacon payload enriched with optional cluster
/// capability tags (`clusterCapable`, `clusterPort`, `linkClass`).
pub fn encode_cluster_beacon_datagram(
    pkt: &LanBeaconPacket,
    cluster_capable: bool,
    cluster_port: Option<u16>,
    link_class: LinkClass,
) -> Option<Vec<u8>> {
    let mut val = serde_json::to_value(pkt).ok()?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "clusterCapable".to_string(),
            serde_json::json!(cluster_capable),
        );
        if let Some(port) = cluster_port.filter(|&p| p > 0) {
            obj.insert("clusterPort".to_string(), serde_json::json!(port));
        }
        if let Ok(lc) = serde_json::to_value(link_class) {
            obj.insert("linkClass".to_string(), lc);
        }
    }
    serde_json::to_vec(&val).ok()
}

#[derive(Deserialize)]
struct ProbeMsg<'a> {
    proto: &'a str,
}

fn local_has_wired_link_local() -> bool {
    lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, None)
        .iter()
        .any(|c| c.is_link_local && c.iface.link_class == LinkClass::WiredEthernet)
}

fn discovered_host_is_self(host: &DiscoveredLanHost) -> bool {
    let Ok(ip) = host.lan_ip.parse::<IpAddr>() else {
        return false;
    };
    if lan_policy::is_loopback(ip) {
        return true;
    }
    lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, None)
        .iter()
        .any(|c| IpAddr::V4(c.iface.address) == lan_policy::normalize_ip(ip))
}

fn has_probe_protocol(datagram: &[u8]) -> bool {
    serde_json::from_slice::<ProbeMsg<'_>>(datagram)
        .map(|msg| msg.proto == PROBE_PROTOCOL)
        .unwrap_or(false)
}

pub fn is_valid_probe_datagram(
    datagram: &[u8],
    sender_ip: IpAddr,
    allow_loopback_for_test: bool,
) -> bool {
    is_valid_probe_datagram_with_policy(datagram, sender_ip, allow_loopback_for_test, false)
}

/// Cluster / Direct-Ethernet aware UDP `:11437` probe validator.
/// Permits RFC1918 LAN plus `169.254.0.0/16` when `allow_wired_link_local == true`,
/// while strictly rejecting Tailscale `100.64.0.0/10` and public IPs.
pub fn is_valid_probe_datagram_with_policy(
    datagram: &[u8],
    sender_ip: IpAddr,
    allow_loopback_for_test: bool,
    allow_wired_link_local: bool,
) -> bool {
    if datagram.is_empty() || datagram.len() > 512 {
        return false;
    }
    let sender = lan_policy::normalize_ip(sender_ip);
    if lan_policy::is_tailscale_cgnat(sender) {
        return false;
    }
    let allowed = lan_policy::is_rfc1918_lan(sender)
        || (allow_wired_link_local && lan_policy::is_rfc3927_link_local(sender))
        || (allow_loopback_for_test && lan_policy::is_loopback(sender));
    if !allowed {
        return false;
    }
    has_probe_protocol(datagram)
}

pub struct LanDiscoveryService {
    port: u16,
    discovered: Arc<Mutex<FxHashMap<String, DiscoveredLanHost>>>,
    host_stop: Mutex<Option<watch::Sender<bool>>>,
}

impl LanDiscoveryService {
    pub fn new(port: u16) -> Self {
        Self {
            port: if port > 0 { port } else { DISCOVERY_PORT },
            discovered: Arc::new(Mutex::new(FxHashMap::default())),
            host_stop: Mutex::new(None),
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn get_discovered_hosts(
        &self,
        now_override: Option<DateTime<Utc>>,
    ) -> Vec<DiscoveredLanHost> {
        let now = now_override.unwrap_or_else(Utc::now);
        let cutoff = now - Duration::seconds(HOST_EXPIRY_SECS);
        let mut guard = self.discovered.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, h| h.last_seen_utc >= cutoff);
        let mut list: Vec<DiscoveredLanHost> = guard.values().cloned().collect();
        list.sort_by(|a, b| {
            b.pairing_open
                .cmp(&a.pairing_open)
                .then_with(|| {
                    a.host_name
                        .to_ascii_lowercase()
                        .cmp(&b.host_name.to_ascii_lowercase())
                })
                .then_with(|| a.lan_ip.cmp(&b.lan_ip))
        });
        list
    }

    pub fn stop_host_beacon(&self) {
        if let Some(tx) = self
            .host_stop
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = tx.send(true);
        }
    }

    pub async fn scan_once(&self, timeout: std::time::Duration) -> Vec<DiscoveredLanHost> {
        self.scan_once_for_mode(timeout, ClusterTransportMode::MixedLan, None)
            .await
    }

    /// Multi-NIC cluster-aware UDP `:11437` scan broadcasting across physical wired Ethernet and
    /// direct-cable RFC 3927 `169.254.0.0/16` adapters when permitted by `mode`.
    pub async fn scan_once_for_mode(
        &self,
        timeout: std::time::Duration,
        mode: ClusterTransportMode,
        preferred_nic: Option<&str>,
    ) -> Vec<DiscoveredLanHost> {
        self.scan_once_for_mode_with_hints(timeout, mode, preferred_nic, &[])
            .await
    }

    /// Multi-NIC cluster-aware UDP `:11437` scan with optional unicast hint IPs (e.g. previously
    /// known peer IPs or direct-cable neighbors) plus dual subnet + limited broadcast on wired NICs.
    pub async fn scan_once_for_mode_with_hints(
        &self,
        timeout: std::time::Duration,
        mode: ClusterTransportMode,
        preferred_nic: Option<&str>,
        hint_ips: &[String],
    ) -> Vec<DiscoveredLanHost> {
        let probe_payload = format!(r#"{{"proto":"{PROBE_PROTOCOL}"}}"#).into_bytes();
        let cluster_ifaces = lan_policy::get_local_cluster_interfaces(mode, preferred_nic);
        let allow_ll = mode.allows_wired_link_local();
        let valid_hints: Vec<Ipv4Addr> = hint_ips
            .iter()
            .filter_map(|raw| lan_policy::validate_cluster_peer_ip(raw, allow_ll).ok())
            .filter_map(|s| s.parse::<Ipv4Addr>().ok())
            .filter(|ip| !ip.is_loopback())
            .collect();
        let mut handles = Vec::new();
        let window = timeout.max(std::time::Duration::from_millis(250));

        // Passive :11437 listener catches periodic host broadcasts that never reply
        // to our ephemeral-port probes (C# ScanAsync already does this).
        {
            let discovered = Arc::clone(&self.discovered);
            let port = self.port;
            handles.push(tokio::spawn(async move {
                let Ok(sock) = bind_shared_udp_listener(port) else {
                    return;
                };
                let deadline = tokio::time::Instant::now() + window;
                let mut buf = [0u8; MAX_DATAGRAM_BYTES];
                loop {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
                        Ok(Ok((len, peer))) => {
                            let rx_class = if allow_ll
                                && lan_policy::is_rfc3927_link_local(peer.ip())
                                && local_has_wired_link_local()
                            {
                                LinkClass::WiredEthernet
                            } else {
                                LinkClass::Unknown
                            };
                            if let Some(host) = try_parse_beacon_datagram_with_policy(
                                &buf[..len],
                                peer.ip(),
                                Utc::now(),
                                false,
                                allow_ll,
                                rx_class,
                            ) {
                                if discovered_host_is_self(&host) {
                                    continue;
                                }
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

        for ciface in cluster_ifaces {
            let iface = ciface.iface;
            let discovered = Arc::clone(&self.discovered);
            let payload = probe_payload.clone();
            let hints = valid_hints.clone();
            let port = self.port;
            handles.push(tokio::spawn(async move {
                let Ok(sock) = bind_broadcast_udp_socket(iface.address) else {
                    return;
                };
                let target = SocketAddr::new(IpAddr::V4(iface.broadcast), port);
                let _ = sock.send_to(&payload, target).await;
                if iface.link_class == LinkClass::WiredEthernet
                    && iface.broadcast != Ipv4Addr::BROADCAST
                {
                    let _ = sock
                        .send_to(
                            &payload,
                            SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), port),
                        )
                        .await;
                }
                for hint in hints.iter().take(16) {
                    let _ = sock
                        .send_to(&payload, SocketAddr::new(IpAddr::V4(*hint), port))
                        .await;
                }

                let deadline = tokio::time::Instant::now() + window;
                let mut buf = [0u8; MAX_DATAGRAM_BYTES];
                loop {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
                        Ok(Ok((len, peer))) => {
                            if let Some(host) = try_parse_beacon_datagram_with_policy(
                                &buf[..len],
                                peer.ip(),
                                Utc::now(),
                                false,
                                allow_ll,
                                iface.link_class,
                            ) {
                                if discovered_host_is_self(&host) {
                                    continue;
                                }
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

    /// Starts multi-NIC cluster-aware UDP `:11437` host beacon across physical wired Ethernet
    /// (including `169.254.0.0/16` direct cables when `mode` permits) and optional cluster tags.
    pub fn start_cluster_beacon<F>(
        &self,
        mode: ClusterTransportMode,
        preferred_nic: Option<String>,
        cluster_port: u16,
        packet_factory: F,
    ) where
        F: Fn(&str) -> LanBeaconPacket + Send + Sync + 'static,
    {
        self.start_cluster_beacon_with_mode_provider(
            move || (mode, preferred_nic.clone()),
            cluster_port,
            packet_factory,
        );
    }

    /// Starts multi-NIC cluster-aware UDP `:11437` host beacon reading the active
    /// `(ClusterTransportMode, preferred_nic)` dynamically on each tick and probe so live
    /// transport switches take effect immediately without restarting the daemon.
    pub fn start_cluster_beacon_with_mode_provider<M, F>(
        &self,
        mode_provider: M,
        cluster_port: u16,
        packet_factory: F,
    ) where
        M: Fn() -> (ClusterTransportMode, Option<String>) + Send + Sync + 'static,
        F: Fn(&str) -> LanBeaconPacket + Send + Sync + 'static,
    {
        self.stop_host_beacon();
        let (tx, mut rx) = watch::channel(false);
        *self.host_stop.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);

        let factory = Arc::new(packet_factory);
        let provider = Arc::new(mode_provider);
        let port = self.port;
        let factory_bcast = Arc::clone(&factory);
        let provider_bcast = Arc::clone(&provider);
        let mut rx_bcast = rx.clone();

        tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(std::time::Duration::from_secs(BEACON_INTERVAL_SECS));
            let mut socket_cache: HashMap<Ipv4Addr, UdpSocket> = HashMap::new();
            loop {
                tokio::select! {
                    _ = rx_bcast.changed() => {
                        if *rx_bcast.borrow() { break; }
                    }
                    _ = interval.tick() => {
                        let (mode, pref_nic) = provider_bcast();
                        let ifaces = lan_policy::get_local_cluster_interfaces(mode, pref_nic.as_deref());
                        let active_ips: Vec<Ipv4Addr> = ifaces.iter().map(|c| c.iface.address).collect();
                        socket_cache.retain(|ip, _| active_ips.contains(ip));
                        for cif in ifaces {
                            let iface = cif.iface;
                            let ip_str = iface.address.to_string();
                            let mut pkt = factory_bcast(&ip_str);
                            pkt.proto = BEACON_PROTOCOL.to_string();
                            pkt.lan_ip = ip_str;
                            if let Some(payload) = encode_cluster_beacon_datagram(
                                &pkt,
                                true,
                                Some(cluster_port),
                                iface.link_class,
                            ) {
                                if payload.len() <= MAX_DATAGRAM_BYTES {
                                    if let std::collections::hash_map::Entry::Vacant(e) =
                                        socket_cache.entry(iface.address)
                                    {
                                        if let Ok(sock) = bind_broadcast_udp_socket(iface.address) {
                                            e.insert(sock);
                                        }
                                    }
                                    if let Some(sock) = socket_cache.get(&iface.address) {
                                        let target = SocketAddr::new(IpAddr::V4(iface.broadcast), port);
                                        let mut send_err = sock.send_to(&payload, target).await.is_err();
                                        if iface.link_class == LinkClass::WiredEthernet
                                            && iface.broadcast != Ipv4Addr::BROADCAST
                                            && sock
                                                .send_to(
                                                    &payload,
                                                    SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), port),
                                                )
                                                .await
                                                .is_err()
                                        {
                                            send_err = true;
                                        }
                                        if send_err {
                                            socket_cache.remove(&iface.address);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        // Self-healing shared probe responder supporting wired link-local peers when active mode allows it
        tokio::spawn(async move {
            let mut backoff_ms: u64 = 250;
            loop {
                if *rx.borrow() {
                    break;
                }
                let sock = match bind_shared_udp_listener(port) {
                    Ok(s) => {
                        backoff_ms = 250;
                        s
                    }
                    Err(_) => {
                        tokio::select! {
                            _ = rx.changed() => {
                                if *rx.borrow() { break; }
                            }
                            _ = tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)) => {}
                        }
                        backoff_ms = (backoff_ms * 2).min(2000);
                        continue;
                    }
                };
                let mut buf = [0u8; MAX_DATAGRAM_BYTES];
                let mut consecutive_err: u32 = 0;
                loop {
                    tokio::select! {
                        _ = rx.changed() => {
                            if *rx.borrow() { return; }
                        }
                        recv = sock.recv_from(&mut buf) => {
                            match recv {
                                Ok((len, peer)) => {
                                    consecutive_err = 0;
                                    let (mode, pref_nic) = provider();
                                    let allow_ll = mode.allows_wired_link_local();
                                    let peer_ip = lan_policy::normalize_ip(peer.ip());
                                    let probe_ok = is_valid_probe_datagram_with_policy(
                                        &buf[..len],
                                        peer_ip,
                                        false,
                                        allow_ll,
                                    );
                                    if probe_ok {
                                        if lan_policy::is_rfc3927_link_local(peer_ip)
                                            && !local_has_wired_link_local()
                                        {
                                            continue;
                                        }
                                        let ifaces = lan_policy::get_local_cluster_interfaces(mode, pref_nic.as_deref());
                                        if let Some(chosen) = lan_policy::select_matching_local_cluster_iface_from(
                                            &ifaces,
                                            Some(peer_ip),
                                            mode,
                                        ) {
                                            let reply_ip = chosen.iface.address.to_string();
                                            let mut pkt = factory(&reply_ip);
                                            pkt.proto = BEACON_PROTOCOL.to_string();
                                            pkt.lan_ip = reply_ip;
                                            if let Some(payload) = encode_cluster_beacon_datagram(
                                                &pkt,
                                                true,
                                                Some(cluster_port),
                                                chosen.iface.link_class,
                                            ) {
                                                // For direct-Ethernet 169.254/16 peers on multi-homed Windows hosts,
                                                // send via an interface-bound socket so the reply exits the exact
                                                // physical Ethernet NIC instead of being misrouted over Wi-Fi.
                                                let sent_via_iface = if chosen.is_link_local {
                                                    if let Ok(iface_sock) =
                                                        bind_broadcast_udp_socket(chosen.iface.address)
                                                    {
                                                        iface_sock.send_to(&payload, peer).await.is_ok()
                                                    } else {
                                                        false
                                                    }
                                                } else {
                                                    false
                                                };
                                                if !sent_via_iface {
                                                    let _ = sock.send_to(&payload, peer).await;
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(_) => {
                                    consecutive_err = consecutive_err.saturating_add(1);
                                    if consecutive_err >= 5 {
                                        break; // Rebind socket cleanly
                                    }
                                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}

impl Drop for LanDiscoveryService {
    fn drop(&mut self) {
        self.stop_host_beacon();
    }
}

#[cfg(test)]
mod cluster_beacon_tests {
    use super::*;

    #[test]
    fn cluster_beacon_allows_wired_link_local_and_rejects_wifi_link_local_and_tailscale() {
        let base_pkt = LanBeaconPacket {
            proto: BEACON_PROTOCOL.to_string(),
            host_name: "CLUSTER-HOST".to_string(),
            lan_ip: "169.254.10.1".to_string(),
            router_port: 11434,
            monitor_port: 11435,
            gpu_name: "RTX 5080".to_string(),
            vram_total_mb: 16384,
            active_model: "glm-4.5-air".to_string(),
            slots: 4,
            pairing_open: true,
        };
        let bytes =
            encode_cluster_beacon_datagram(&base_pkt, true, Some(11438), LinkClass::WiredEthernet)
                .unwrap();

        let ll_sender: IpAddr = "169.254.10.1".parse().unwrap();
        let ts_sender: IpAddr = "100.64.0.1".parse().unwrap();

        // Standard non-cluster parser rejects 169.254.x.x (preserving legacy behavior!)
        assert!(try_parse_beacon_datagram(&bytes, ll_sender, Utc::now(), false).is_none());

        // Cluster policy allows 169.254.x.x on WiredEthernet with cluster tags populated
        let parsed = try_parse_beacon_datagram_with_policy(
            &bytes,
            ll_sender,
            Utc::now(),
            false,
            true,
            LinkClass::WiredEthernet,
        )
        .expect("wired link-local cluster beacon must parse");
        assert!(parsed.cluster_capable);
        assert_eq!(parsed.cluster_port, Some(11438));
        assert_eq!(parsed.link_class, Some(LinkClass::WiredEthernet));

        // Wi-Fi 169.254.x.x and Tailscale 100.64.x.x strictly rejected
        assert!(try_parse_beacon_datagram_with_policy(
            &bytes,
            ll_sender,
            Utc::now(),
            false,
            true,
            LinkClass::Wifi,
        )
        .is_none());
        assert!(try_parse_beacon_datagram_with_policy(
            &bytes,
            ts_sender,
            Utc::now(),
            false,
            true,
            LinkClass::WiredEthernet,
        )
        .is_none());
    }

    #[tokio::test]
    async fn shared_udp_listener_allows_concurrent_coexistence_on_same_port() {
        let s1 = bind_shared_udp_listener(0).expect("first shared UDP bind");
        let port = s1.local_addr().unwrap().port();
        let s2 = bind_shared_udp_listener(port)
            .expect("second shared UDP listener on same port must succeed with SO_REUSEADDR");
        assert_eq!(s2.local_addr().unwrap().port(), port);
    }

    #[test]
    fn discovered_host_is_self_rejects_loopback_and_local_addresses() {
        let loopback = DiscoveredLanHost {
            host_name: "self".into(),
            lan_ip: "127.0.0.1".into(),
            router_port: 11434,
            monitor_port: 11435,
            gpu_name: String::new(),
            vram_total_mb: 0,
            active_model: String::new(),
            slots: 1,
            pairing_open: false,
            last_seen_utc: Utc::now(),
            cluster_capable: false,
            cluster_port: None,
            link_class: None,
        };
        assert!(discovered_host_is_self(&loopback));

        let remote = DiscoveredLanHost {
            lan_ip: "192.168.50.10".into(),
            ..loopback.clone()
        };
        // Remote RFC1918 is self only when this machine actually owns that address.
        let owns_remote =
            lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, None)
                .iter()
                .any(|c| c.iface.address.to_string() == remote.lan_ip);
        assert_eq!(discovered_host_is_self(&remote), owns_remote);
    }

    #[test]
    fn probe_validator_allows_wired_link_local_when_enabled_and_blocks_tailscale_public() {
        let probe = format!(r#"{{"proto":"{PROBE_PROTOCOL}"}}"#).into_bytes();
        let ll: IpAddr = "169.254.42.10".parse().unwrap();
        let rfc: IpAddr = "192.168.1.20".parse().unwrap();
        let ts: IpAddr = "100.64.0.1".parse().unwrap();
        let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();

        assert!(is_valid_probe_datagram(&probe, rfc, false));
        assert!(!is_valid_probe_datagram(&probe, ll, false));
        assert!(is_valid_probe_datagram_with_policy(&probe, ll, false, true));
        assert!(!is_valid_probe_datagram_with_policy(
            &probe, ts, false, true
        ));
        assert!(!is_valid_probe_datagram_with_policy(
            &probe, pub_ip, false, true
        ));
    }
}
