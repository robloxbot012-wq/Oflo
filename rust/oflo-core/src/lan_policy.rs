use crate::cluster::models::{ClusterTransportMode, LinkClass, WireLinkClass};
use std::net::{IpAddr, Ipv4Addr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalLanInterface {
    pub address: Ipv4Addr,
    pub broadcast: Ipv4Addr,
    pub link_class: LinkClass,
    pub link_speed_mbps: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterLanInterface {
    pub iface: LocalLanInterface,
    pub adapter_name: String,
    pub description: String,
    pub is_link_local: bool,
}

pub fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                IpAddr::V4(v4)
            } else {
                IpAddr::V6(v6)
            }
        }
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

pub fn is_loopback(ip: IpAddr) -> bool {
    normalize_ip(ip).is_loopback()
}

/// Returns true for Tailscale / CGNAT shared address space `100.64.0.0/10` (`100.64.*`..`100.127.*`).
pub fn is_tailscale_cgnat(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let b = v4.octets();
            b[0] == 100 && (64..=127).contains(&b[1])
        }
        IpAddr::V6(_) => false,
    }
}

/// Returns true strictly for RFC1918 private LAN IPv4 ranges (`10/8`, `172.16/12`, `192.168/16`).
pub fn is_rfc1918_lan(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let b = v4.octets();
            b[0] == 10
                || (b[0] == 172 && (16..=31).contains(&b[1]))
                || (b[0] == 192 && b[1] == 168)
        }
        IpAddr::V6(_) => false,
    }
}

/// Returns true for RFC 3927 APIPA link-local IPv4 range `169.254.0.0/16` (used for zero-config
/// direct PC-to-PC Ethernet cables when no DHCP router is present).
pub fn is_rfc3927_link_local(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let b = v4.octets();
            b[0] == 169 && b[1] == 254
        }
        IpAddr::V6(_) => false,
    }
}

/// Returns true for Windows ICS direct-Ethernet subnet `192.168.137.0/24`.
/// NOTE: Must ALWAYS be combined with a physical wired NIC check (`LinkClass::WiredEthernet`)
/// before ranking as `WireLinkClass::EthernetDirect` so Wi-Fi routers are never misclassified.
pub fn is_ics_direct_ethernet(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let b = v4.octets();
            b[0] == 192 && b[1] == 168 && b[2] == 137
        }
        IpAddr::V6(_) => false,
    }
}

/// Returns true iff `ip` is a direct-cable subnet (`169.254.0.0/16` or `192.168.137.0/24`)
/// verified on a physical wired Ethernet adapter (`LinkClass::WiredEthernet`).
pub fn is_physical_wired_direct_ethernet_ip(ip: IpAddr, adapter_link_class: LinkClass) -> bool {
    if adapter_link_class != LinkClass::WiredEthernet {
        return false;
    }
    let norm = normalize_ip(ip);
    is_rfc3927_link_local(norm) || is_ics_direct_ethernet(norm)
}

/// Classifies an interface into the canonical `WireLinkClass` (`ethernetDirect` > `ethernetSwitch` > `lanWifi`),
/// strictly enforcing a physical wired NIC check for both `169.254.0.0/16` and `192.168.137.0/24`.
pub fn classify_wire_link_class(ip: IpAddr, adapter_link_class: LinkClass) -> WireLinkClass {
    let norm = normalize_ip(ip);
    if is_physical_wired_direct_ethernet_ip(norm, adapter_link_class) {
        WireLinkClass::EthernetDirect
    } else if adapter_link_class == LinkClass::WiredEthernet {
        WireLinkClass::EthernetSwitch
    } else {
        WireLinkClass::LanWifi
    }
}

/// Unified strict per-mode transport policy shared across NIC binding, discovery, pairing,
/// routing, and Strata RPC peer selection.
///
/// - `EthernetDirect` / `EthernetSwitch`: strictly physical wired Ethernet ONLY (accepts BOTH
///   direct-cable `169.254/16` + `192.168.137/24` AND router/switch RFC1918 wired; blocks Wi-Fi).
/// - `WifiLan`: strictly Wi-Fi ONLY (blocks wired Ethernet and wired link-local).
/// - `MixedLan` / `Auto`: BOTH physical wired Ethernet (incl. `169.254/16`) AND Wi-Fi simultaneously
///   (wired ranked first, Wi-Fi failover).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportFilter {
    pub mode: ClusterTransportMode,
}

impl TransportFilter {
    pub const fn new(mode: ClusterTransportMode) -> Self {
        Self { mode }
    }

    pub const fn allows_wired_ethernet(self) -> bool {
        !matches!(self.mode, ClusterTransportMode::WifiLan)
    }

    pub const fn allows_wifi(self) -> bool {
        matches!(
            self.mode,
            ClusterTransportMode::Auto
                | ClusterTransportMode::MixedLan
                | ClusterTransportMode::WifiLan
        )
    }

    pub fn allows_wired_link_local(self) -> bool {
        self.mode.allows_wired_link_local()
    }

    pub fn accepts_interface(self, link_class: LinkClass, is_link_local: bool) -> bool {
        match link_class {
            LinkClass::WiredEthernet => {
                self.allows_wired_ethernet()
                    && (!is_link_local || self.allows_wired_link_local())
            }
            LinkClass::Wifi => self.allows_wifi() && !is_link_local,
            LinkClass::Loopback | LinkClass::Unknown => false,
        }
    }

    pub fn accepts_wire_link_class(self, wlc: WireLinkClass) -> bool {
        match wlc {
            WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch => {
                self.allows_wired_ethernet()
            }
            WireLinkClass::LanWifi => self.allows_wifi(),
        }
    }
}

/// Returns true when an adapter/IP belongs to a virtual bridge (Hyper-V/WSL/Docker/VMware/VirtualBox),
/// Bluetooth PAN, VPN/Tailscale tunnel, loopback, multicast, or non-private IP range.
pub fn is_virtual_or_vpn_adapter(adapter_name: &str, description: &str, ip: IpAddr) -> bool {
    let norm_ip = normalize_ip(ip);
    if is_loopback(norm_ip) || is_tailscale_cgnat(norm_ip) {
        return true;
    }
    if let IpAddr::V4(v4) = norm_ip {
        let b = v4.octets();
        if (b[0] == 172 && b[1] == 17) || v4.is_multicast() || v4.is_unspecified() || v4.is_broadcast() {
            return true;
        }
    }
    if !is_rfc1918_lan(norm_ip) && !is_rfc3927_link_local(norm_ip) {
        return true;
    }

    let combined = format!("{adapter_name} {description}").to_ascii_lowercase();
    for needle in [
        "vethernet",
        "hyper-v",
        "wsl",
        "docker",
        "virtualbox",
        "vmware",
        "tailscale",
        "wireguard",
        "zerotier",
        "openvpn",
        "wintun",
        "nordlynx",
        "tap-windows",
        "cloudflare warp",
        "mullvad",
        "anyconnect",
        "vpn",
        "hamachi",
        "radmin",
        "bluetooth",
        "npcap",
        "loopback",
        "awdl",
        "apple wireless direct",
        "iphone usb",
        "ipad usb",
    ] {
        if combined.contains(needle) {
            return true;
        }
    }
    let name_lower = adapter_name.trim().to_ascii_lowercase();
    for prefix in [
        "docker",
        "veth",
        "br-",
        "virbr",
        "tailscale",
        "wg",
        "zt",
        "tun",
        "tap",
        "utun",
        "awdl",
        "llw",
        "anpi",
        "vmnet",
    ] {
        if name_lower.starts_with(prefix) {
            return true;
        }
    }
    // macOS Internet Sharing AP (`ap0`/`ap1`) — not `apple*` Windows adapter names.
    let base = name_lower.split([':', '@']).next().unwrap_or(name_lower.as_str());
    if base == "ap"
        || (base.starts_with("ap")
            && base.len() > 2
            && base.as_bytes()[2].is_ascii_digit())
    {
        return true;
    }
    false
}

/// Resolves the set of private bind IPs for `:11438` strictly respecting `ClusterTransportMode`
/// (excluding Tailscale `100.64.0.0/10`, CGNAT, virtual adapters, and public IPs) plus `127.0.0.1`.
pub fn resolve_cluster_bind_ips(
    mode: ClusterTransportMode,
    preferred_nic_name: Option<&str>,
) -> Vec<IpAddr> {
    let mut ips = Vec::new();
    let ordered = get_local_cluster_interfaces(mode, preferred_nic_name);
    for cand in ordered {
        let ip = IpAddr::V4(cand.iface.address);
        if is_trusted_cluster_lan_ip(ip, cand.iface.link_class)
            && !is_loopback(ip)
            && !ips.contains(&ip)
        {
            ips.push(ip);
        }
    }
    let lo = IpAddr::V4(Ipv4Addr::LOCALHOST);
    if !ips.contains(&lo) {
        ips.push(lo);
    }
    ips
}

/// Returns true when `ip` is a trusted peer IP for cluster endpoints:
/// - Loopback or RFC1918 LAN (`10/8`, `172.16/12`, `192.168/16`)
/// - Verified wired `169.254.0.0/16` when `allow_wired_link_local == true`
/// - Strictly rejects Tailscale `100.64.0.0/10`, CGNAT, multicast, and public IPs.
pub fn is_trusted_cluster_peer_ip(ip: IpAddr, allow_wired_link_local: bool) -> bool {
    let lc = if allow_wired_link_local {
        LinkClass::WiredEthernet
    } else {
        LinkClass::Unknown
    };
    is_trusted_cluster_lan_ip(ip, lc)
}

/// Pure helper that chooses the exact matching local `ClusterLanInterface` from a list of
/// candidate interfaces to reach `remote_ip`:
/// - Strict private LAN filter (RFC1918 + physical wired `169.254/16` only; never `100.64/10`
///   Tailscale/CGNAT, Wi-Fi `169.254/16`, or public IPs).
/// - Matching precedence: exact `/24` -> exact `/16` -> wired-first fallback.
/// - Within any matched subnet tier, physical wired Ethernet ranks ahead of Wi-Fi.
pub fn select_matching_local_cluster_iface_from(
    ifaces: &[ClusterLanInterface],
    remote_ip: Option<IpAddr>,
    mode: ClusterTransportMode,
) -> Option<ClusterLanInterface> {
    if ifaces.is_empty() {
        return None;
    }
    let norm_remote = remote_ip.map(normalize_ip);
    if let Some(rip) = norm_remote {
        if is_tailscale_cgnat(rip) {
            return None;
        }
        if !is_loopback(rip) && !is_rfc1918_lan(rip) && !is_rfc3927_link_local(rip) {
            return None;
        }
    }

    let mut trusted: Vec<ClusterLanInterface> = ifaces
        .iter()
        .filter(|c| {
            let ip = IpAddr::V4(c.iface.address);
            is_trusted_cluster_lan_ip(ip, c.iface.link_class) && !is_loopback(ip)
        })
        .cloned()
        .collect();
    if trusted.is_empty() {
        return None;
    }

    // Sort mode-compatible NICs first, then wired-first so WifiLan prefers Wi-Fi on a shared /24
    // while Auto/Ethernet/MixedLan prefer physical wired Ethernet.
    let filter = TransportFilter::new(mode);
    trusted.sort_by(|a, b| {
        filter
            .accepts_interface(b.iface.link_class, b.is_link_local)
            .cmp(&filter.accepts_interface(a.iface.link_class, a.is_link_local))
            .then_with(|| {
                b.iface
                    .link_class
                    .priority_rank()
                    .cmp(&a.iface.link_class.priority_rank())
            })
            .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.iface.address.cmp(&b.iface.address))
    });

    if let Some(IpAddr::V4(remote_v4)) = norm_remote {
        if !remote_v4.is_loopback() {
            let rb = remote_v4.octets();
            // 1. Exact /24 match (wired-first on ties)
            if let Some(m) = trusted.iter().find(|c| {
                let ab = c.iface.address.octets();
                ab[0] == rb[0] && ab[1] == rb[1] && ab[2] == rb[2]
            }) {
                return Some(m.clone());
            }
            // 2. Exact /16 match (wired-first on ties)
            if let Some(m) = trusted.iter().find(|c| {
                let ab = c.iface.address.octets();
                ab[0] == rb[0] && ab[1] == rb[1]
            }) {
                return Some(m.clone());
            }
        }
    }

    // 3. Wired-first fallback honoring ClusterTransportMode
    let raw: Vec<LocalLanInterface> = trusted.iter().map(|c| c.iface).collect();
    if let Some(selected) = select_ethernet_first_interface(&raw, mode, norm_remote) {
        if let Some(found) = trusted
            .iter()
            .find(|c| c.iface.address == selected.address && c.iface.link_class == selected.link_class)
        {
            return Some(found.clone());
        }
    }
    trusted.into_iter().next()
}

/// Selects the exact local trusted `ClusterLanInterface` matching `remote_ip`
/// (`/24` -> `/16` -> wired-first, strictly RFC1918 + physical wired `169.254/16`, never `100.64/10`).
pub fn select_matching_local_cluster_iface(
    remote_ip: Option<IpAddr>,
    mode: ClusterTransportMode,
    preferred_nic_name: Option<&str>,
) -> Option<ClusterLanInterface> {
    let ifaces = get_local_cluster_interfaces(ClusterTransportMode::Auto, preferred_nic_name);
    select_matching_local_cluster_iface_from(&ifaces, remote_ip, mode)
}

/// Pure helper that chooses the best local cluster IP from a list of candidate interfaces
/// to reach `remote_ip`, matching exact `/24` -> `/16` -> wired-first across all trusted interfaces
/// so reply URLs and guard allowlists always stay routable on dual-homed PCs.
pub fn select_matching_local_cluster_ip_from(
    ifaces: &[ClusterLanInterface],
    remote_ip: Option<IpAddr>,
    mode: ClusterTransportMode,
) -> Option<String> {
    select_matching_local_cluster_iface_from(ifaces, remote_ip, mode)
        .map(|c| c.iface.address.to_string())
}

/// Selects the local trusted cluster IP matching `remote_ip` (RFC1918 + wired `169.254/16`).
pub fn select_matching_local_cluster_ip(
    remote_ip: Option<IpAddr>,
    mode: ClusterTransportMode,
    preferred_nic_name: Option<&str>,
) -> String {
    select_matching_local_cluster_iface(remote_ip, mode, preferred_nic_name)
        .map(|c| c.iface.address.to_string())
        .unwrap_or_default()
}

/// Returns all trusted local cluster IPv4 addresses (wired Ethernet incl. 169.254/16 + Wi-Fi LAN).
pub fn get_local_cluster_ips(mode: ClusterTransportMode, preferred_nic_name: Option<&str>) -> Vec<String> {
    get_local_cluster_interfaces(mode, preferred_nic_name)
        .into_iter()
        .map(|c| c.iface.address.to_string())
        .collect()
}

/// Per-connection accept-filter policy for `0.0.0.0`-bound `:11438` and `:11434` servers.
///
/// - Permits loopback (`127.0.0.1`, `::1`), RFC1918 private LAN (`10/8`, `172.16/12`, `192.168/16`),
///   and (when `allow_wired_link_local == true` and a physical wired NIC is present or explicitly enabled)
///   RFC 3927 `169.254.0.0/16` direct Ethernet.
/// - Hard-rejects Tailscale/CGNAT (`100.64.0.0/10`), WAN/public IPs, multicast, and non-mapped IPv6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanAddressPolicy {
    pub allow_lan_peers: bool,
    pub allow_wired_link_local: bool,
}

impl Default for LanAddressPolicy {
    fn default() -> Self {
        Self {
            allow_lan_peers: true,
            allow_wired_link_local: true,
        }
    }
}

impl LanAddressPolicy {
    pub const fn loopback_only() -> Self {
        Self {
            allow_lan_peers: false,
            allow_wired_link_local: false,
        }
    }

    pub const fn private_lan_and_direct_ethernet() -> Self {
        Self {
            allow_lan_peers: true,
            allow_wired_link_local: true,
        }
    }

    pub fn permits_peer_ip(self, remote_ip: IpAddr) -> bool {
        let norm = normalize_ip(remote_ip);
        if is_tailscale_cgnat(norm) {
            return false;
        }
        if is_loopback(norm) {
            return true;
        }
        if !self.allow_lan_peers {
            return false;
        }
        if is_rfc1918_lan(norm) {
            return true;
        }
        self.allow_wired_link_local && is_rfc3927_link_local(norm)
    }

    pub fn check_http_peer(self, remote_ip: IpAddr) -> Result<(), axum::response::Response> {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::Json;
        if self.permits_peer_ip(remote_ip) {
            Ok(())
        } else {
            Err((
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "ok": false,
                    "error": "forbidden",
                    "detail": "Peer IP rejected by Oflo LanAddressPolicy (loopback, RFC1918, and physical direct Ethernet only; Tailscale/WAN denied)."
                })),
            )
                .into_response())
        }
    }
}

/// Checks standard private LAN + loopback boundary for HTTP endpoints (rejects `100.64.0.0/10` + WAN).
pub fn check_lan_boundary(remote_ip: IpAddr) -> Result<(), axum::response::Response> {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    if !is_trusted_lan_or_loopback(remote_ip) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "ok": false, "error": "forbidden" })),
        )
            .into_response());
    }
    Ok(())
}

/// Checks loopback-only boundary for local-only administrative endpoints.
pub fn check_loopback_only(remote_ip: IpAddr) -> Result<(), axum::response::Response> {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    if !is_loopback(remote_ip) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "ok": false, "error": "loopback_only" })),
        )
            .into_response());
    }
    Ok(())
}

/// Extracts Bearer token from `Authorization: Bearer <tok>` or `X-Local-Aide-Token`.
pub fn extract_bearer_token(headers: &axum::http::HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            return Some(tok.trim().to_string());
        }
    }
    headers
        .get("x-local-aide-token")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
}

/// Strict LAN boundary + loopback-or-Bearer-token check migrated out of legacy `lan_server.rs`.
pub fn check_strict_oflo_auth(
    remote_ip: IpAddr,
    headers: &axum::http::HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), axum::response::Response> {
    check_lan_boundary(remote_ip)?;
    verify_loopback_or_bearer(remote_ip, headers, expected_token)
}

/// Strict policy-checked boundary (allowing physical wired `169.254/16` when configured) +
/// loopback-or-Bearer-token verification.
pub fn check_policy_oflo_auth(
    policy: LanAddressPolicy,
    remote_ip: IpAddr,
    headers: &axum::http::HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), axum::response::Response> {
    policy.check_http_peer(remote_ip)?;
    verify_loopback_or_bearer(remote_ip, headers, expected_token)
}

pub fn verify_loopback_or_bearer(
    remote_ip: IpAddr,
    headers: &axum::http::HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), axum::response::Response> {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    if is_loopback(remote_ip) {
        return Ok(());
    }
    let expected = expected_token.unwrap_or("").trim();
    if expected.len() < 24 {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "ok": false, "error": "host_token_not_configured" })),
        )
            .into_response());
    }
    let provided = extract_bearer_token(headers).unwrap_or_default();
    if provided.is_empty() {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "ok": false, "error": "bearer_token_required" })),
        )
            .into_response());
    }
    if !crate::lan_pairing::constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "ok": false, "error": "invalid_bearer_token" })),
        )
            .into_response());
    }
    Ok(())
}

/// Enumerates local IPv4 addresses belonging to virtual adapters (WSL, Hyper-V, Docker, VMware,
/// VirtualBox, VPN/Tailscale) so peer advertisement and manual peer lists can filter them out
/// (e.g. Windows WSL `vEthernet (WSL)` `172.25.32.1`).
#[cfg(windows)]
pub fn enumerate_virtual_adapter_ipv4s() -> Vec<Ipv4Addr> {
    use windows_sys::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, NO_ERROR};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetAdaptersAddresses, GAA_FLAG_INCLUDE_PREFIX, IP_ADAPTER_ADDRESSES_LH,
    };
    use windows_sys::Win32::Networking::WinSock::{AF_INET, SOCKADDR_IN};

    let mut out = Vec::new();
    let mut buf_len: u32 = 16 * 1024;
    let mut buf: Vec<u8> = vec![0u8; buf_len as usize];
    for _ in 0..3 {
        let rc = unsafe {
            GetAdaptersAddresses(
                AF_INET as u32,
                GAA_FLAG_INCLUDE_PREFIX,
                std::ptr::null(),
                buf.as_mut_ptr() as *mut IP_ADAPTER_ADDRESSES_LH,
                &mut buf_len,
            )
        };
        if rc == NO_ERROR {
            break;
        }
        if rc == ERROR_BUFFER_OVERFLOW && buf_len > 0 && buf_len < 4 * 1024 * 1024 {
            buf.resize(buf_len as usize, 0);
            continue;
        }
        return out;
    }

    let mut cur = buf.as_ptr() as *const IP_ADAPTER_ADDRESSES_LH;
    while !cur.is_null() {
        let adapter = unsafe { &*cur };
        let desc = unsafe { wide_ptr_to_string(adapter.Description) };
        let name = unsafe { wide_ptr_to_string(adapter.FriendlyName) };
        let mut uni = adapter.FirstUnicastAddress;
        while !uni.is_null() {
            let ua = unsafe { &*uni };
            if !ua.Address.lpSockaddr.is_null() {
                let sa_family = unsafe { (*ua.Address.lpSockaddr).sa_family };
                if sa_family == AF_INET {
                    let sin = unsafe { &*(ua.Address.lpSockaddr as *const SOCKADDR_IN) };
                    let raw_u32 = unsafe { sin.sin_addr.S_un.S_addr };
                    let ip = Ipv4Addr::from(raw_u32.to_ne_bytes());
                    if !ip.is_loopback()
                        && is_virtual_or_vpn_adapter(&name, &desc, IpAddr::V4(ip))
                        && !out.contains(&ip)
                    {
                        out.push(ip);
                    }
                }
            }
            uni = ua.Next;
        }
        cur = adapter.Next;
    }
    out
}

#[cfg(target_os = "macos")]
pub fn enumerate_virtual_adapter_ipv4s() -> Vec<Ipv4Addr> {
    enumerate_macos_virtual_ipv4s_from(
        &macos_cmd_stdout("ifconfig", &["-a"]),
        &macos_cmd_stdout("networksetup", &["-listallhardwareports"]),
    )
}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn enumerate_virtual_adapter_ipv4s() -> Vec<Ipv4Addr> {
    Vec::new()
}

/// Filters candidate peer IPs to exclude virtual NICs (WSL/Hyper-V/Docker), Tailscale `100.64/10`,
/// and non-private WAN addresses.
pub fn filter_advertisable_peer_ips(
    candidates: &[String],
    allow_wired_link_local: bool,
) -> Vec<String> {
    let virtual_ips = enumerate_virtual_adapter_ipv4s();
    let mut out = Vec::new();
    for raw in candidates {
        let trimmed = raw.trim();
        let Ok(ip) = trimmed.parse::<IpAddr>() else {
            continue;
        };
        let norm = normalize_ip(ip);
        if is_loopback(norm) || is_tailscale_cgnat(norm) {
            continue;
        }
        if let IpAddr::V4(v4) = norm {
            let b = v4.octets();
            if b[0] == 172 && b[1] == 17 {
                continue;
            }
            if virtual_ips.contains(&v4) {
                continue;
            }
        }
        if !is_trusted_cluster_peer_ip(norm, allow_wired_link_local) {
            continue;
        }
        let s = norm.to_string();
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// Permits loopback and RFC1918 private LAN; explicitly rejects Tailscale `100.64.0.0/10`,
/// APIPA link-local `169.254.0.0/16`, multicast, and all public IPv4/IPv6 addresses.
pub fn is_trusted_lan_or_loopback(ip: IpAddr) -> bool {
    let norm = normalize_ip(ip);
    if is_tailscale_cgnat(norm) {
        return false;
    }
    is_loopback(norm) || is_rfc1918_lan(norm)
}

/// Cluster-specific private LAN boundary policy (Invariant #8):
/// - Permits loopback and RFC1918 private LAN (`10/8`, `172.16/12`, `192.168/16`).
/// - Permits RFC 3927 `169.254.0.0/16` link-local EXCLUSIVELY on verified physical wired Ethernet
///   adapters (`LinkClass::WiredEthernet`) for direct PC-to-PC Ethernet cables.
/// - Strictly rejects public IPs, Tailscale/CGNAT `100.64.0.0/10`, Wi-Fi/Unknown `169.254/16`,
///   multicast, and non-mapped IPv6 addresses.
pub fn is_trusted_cluster_lan_ip(ip: IpAddr, link_class: LinkClass) -> bool {
    let norm = normalize_ip(ip);
    if is_tailscale_cgnat(norm) {
        return false;
    }
    if is_loopback(norm) || is_rfc1918_lan(norm) {
        return true;
    }
    link_class == LinkClass::WiredEthernet && is_rfc3927_link_local(norm)
}

pub fn validate_manual_lan_ip(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(
            "Enter a private LAN IPv4 address (e.g. 192.168.1.20 or 10.0.0.5).".to_string(),
        );
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Ok("127.0.0.1".to_string());
    }
    let ip: IpAddr = trimmed
        .parse()
        .map_err(|_| format!("'{trimmed}' is not a valid IPv4 address."))?;
    let norm = normalize_ip(ip);
    if is_tailscale_cgnat(norm) {
        return Err(format!(
            "Tailscale address '{norm}' is disabled in Oflo. Use a private LAN IPv4 address instead."
        ));
    }
    if !is_trusted_lan_or_loopback(norm) {
        return Err(format!(
            "Address '{norm}' is outside private RFC1918 LAN ranges (10/8, 172.16/12, 192.168/16)."
        ));
    }
    Ok(norm.to_string())
}

/// Validates a manual cluster peer IP. Allows RFC1918 + loopback, plus RFC 3927 `169.254.0.0/16`
/// when `allow_wired_link_local == true` (direct Ethernet-to-Ethernet cable mode). Strictly rejects
/// Tailscale `100.64.0.0/10` and public IPs.
pub fn validate_cluster_peer_ip(raw: &str, allow_wired_link_local: bool) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Enter a private LAN or direct-Ethernet IPv4 address.".to_string());
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Ok("127.0.0.1".to_string());
    }
    let ip: IpAddr = trimmed
        .parse()
        .map_err(|_| format!("'{trimmed}' is not a valid IPv4 address."))?;
    let norm = normalize_ip(ip);
    if is_tailscale_cgnat(norm) {
        return Err(format!(
            "Tailscale / CGNAT address '{norm}' is forbidden in Oflo LAN Cluster."
        ));
    }
    let lc = if allow_wired_link_local {
        LinkClass::WiredEthernet
    } else {
        LinkClass::Unknown
    };
    if !is_trusted_cluster_lan_ip(norm, lc) {
        return Err(format!(
            "Address '{norm}' is outside trusted private cluster LAN ranges."
        ));
    }
    Ok(norm.to_string())
}

/// Classifies an adapter using IANA `IfType` (`6` = Ethernet CSMA/CD, `71` = IEEE 802.11 Wi-Fi)
/// plus adapter description/name heuristics, returning `(LinkClass, is_vpn_or_tunnel)`.
pub fn classify_adapter_link_class(
    if_type: u32,
    description: &str,
    friendly_name: &str,
) -> (LinkClass, bool) {
    const IANA_ETHERNET_CSMACD: u32 = 6;
    const IANA_LOOPBACK: u32 = 24;
    const IANA_IEEE80211: u32 = 71;
    const IANA_TUNNEL: u32 = 131;

    let combined = format!("{description} {friendly_name}").to_ascii_lowercase();
    let is_vpn = if_type == IANA_TUNNEL
        || combined.contains("tailscale")
        || combined.contains("wireguard")
        || combined.contains("zerotier")
        || combined.contains("openvpn")
        || combined.contains("wintun")
        || combined.contains("nordlynx")
        || combined.contains("tap-windows")
        || combined.contains("cloudflare warp")
        || combined.contains("mullvad")
        || combined.contains("anyconnect")
        || combined.contains("vpn")
        || combined.contains("hamachi")
        || combined.contains("radmin");
    if is_vpn {
        return (LinkClass::Unknown, true);
    }

    if if_type == IANA_LOOPBACK {
        return (LinkClass::Loopback, false);
    }

    let looks_wireless = if_type == IANA_IEEE80211
        || combined.contains("wi-fi")
        || combined.contains("wifi")
        || combined.contains("wireless")
        || combined.contains("802.11")
        || combined.contains("wlan");
    if looks_wireless {
        return (LinkClass::Wifi, false);
    }

    let is_virtual_non_physical = combined.contains("bluetooth")
        || combined.contains("hyper-v")
        || combined.contains("vethernet")
        || combined.contains("wsl")
        || combined.contains("docker")
        || combined.contains("npcap")
        || combined.contains("virtualbox")
        || combined.contains("vmware");
    if is_virtual_non_physical {
        return (LinkClass::Unknown, true);
    }

    if if_type == IANA_ETHERNET_CSMACD
        || combined.contains("ethernet")
        || combined.contains("gbe")
        || combined.contains("thunderbolt")
        || combined.contains("usb gigabit")
        || combined.contains("usb 2.5g")
        || combined.contains("rtl815")
        || combined.contains("ax88179")
    {
        return (LinkClass::WiredEthernet, false);
    }

    (LinkClass::Unknown, false)
}

/// Classifies a Linux `/sys/class/net/<iface>` adapter from its sysfs metadata.
pub fn classify_linux_sysfs_adapter(
    iface_name: &str,
    sys_type: u32,
    has_wireless_dir: bool,
    speed_mbps: i64,
) -> (LinkClass, u64, bool /*skip_vpn*/) {
    let lower = iface_name.to_ascii_lowercase();
    let is_vpn = lower.starts_with("tailscale")
        || lower.starts_with("wg")
        || lower.starts_with("zt")
        || lower.starts_with("tun")
        || lower.starts_with("tap")
        || lower.starts_with("docker")
        || lower.starts_with("veth")
        || lower.starts_with("br-")
        || lower.starts_with("virbr");
    if is_vpn {
        return (LinkClass::Unknown, 0, true);
    }
    let speed = if speed_mbps > 0 {
        speed_mbps as u64
    } else {
        0
    };
    if lower == "lo" || sys_type == 772 {
        return (LinkClass::Loopback, speed, false);
    }
    if has_wireless_dir || lower.starts_with("wl") {
        return (LinkClass::Wifi, speed, false);
    }
    // ARPHRD_ETHER == 1
    if sys_type == 1 {
        return (LinkClass::WiredEthernet, speed, false);
    }
    (LinkClass::Unknown, speed, false)
}

/// Returns true for macOS virtual / non-LAN interface names (`awdl0`, `llw0`, `utun*`, `ap1`, …).
/// `bridge0` (Thunderbolt Bridge) is physical Mac-to-Mac networking and is **not** virtual.
pub fn is_macos_virtual_iface_name(iface_name: &str) -> bool {
    let n = iface_name.trim().to_ascii_lowercase();
    let base = n.split([':', '@']).next().unwrap_or(n.as_str());
    if base == "lo" || base == "lo0" {
        return true;
    }
    if base == "ap"
        || (base.starts_with("ap")
            && base.len() > 2
            && base.as_bytes()[2].is_ascii_digit())
    {
        return true;
    }
    for prefix in [
        "awdl", "llw", "utun", "gif", "stf", "p2p", "anpi", "vlan", "ipsec", "ppp", "ip6tnl",
        "vmnet",
    ] {
        if base == prefix || base.starts_with(prefix) {
            return true;
        }
    }
    false
}

/// Parses link speed from a macOS `ifconfig` `media:` line (`1000baseT`, `10Gbase-T`, …).
pub fn parse_macos_media_speed_mbps(media: &str) -> u64 {
    let m = media.to_ascii_lowercase();
    const PATTERNS: &[(&str, u64)] = &[
        ("40000base", 40000),
        ("40gbase", 40000),
        ("25000base", 25000),
        ("25gbase", 25000),
        ("10000base", 10000),
        ("10gbase", 10000),
        ("5000base", 5000),
        ("5gbase", 5000),
        ("2500base", 2500),
        ("2.5gbase", 2500),
        ("1000base", 1000),
        ("100base", 100),
        ("10base", 10),
    ];
    for (pat, speed) in PATTERNS {
        if m.contains(pat) {
            return *speed;
        }
    }
    0
}

/// Classifies a macOS BSD interface using `networksetup` hardware-port labels plus `ifconfig`
/// media. Unlike Linux, **`en*` is not Ethernet** — MacBook `en0` is typically Wi-Fi.
pub fn classify_macos_adapter(
    iface_name: &str,
    hardware_port: &str,
    media: &str,
) -> (LinkClass, u64, bool /*skip_vpn*/) {
    let name = iface_name.trim();
    let port = hardware_port.trim();
    let media = media.trim();
    let speed = parse_macos_media_speed_mbps(media);
    let name_l = name.to_ascii_lowercase();
    let port_l = port.to_ascii_lowercase();
    let media_l = media.to_ascii_lowercase();

    if is_macos_virtual_iface_name(name)
        || port_l.contains("iphone")
        || port_l.contains("ipad")
        || port_l.contains("bluetooth")
        || port_l.contains("vpn")
        || name_l.contains("vpn")
    {
        return (LinkClass::Unknown, speed, true);
    }

    let looks_wifi = port_l.contains("wi-fi")
        || port_l.contains("wifi")
        || port_l.contains("airport")
        || port_l.contains("wireless")
        || media_l.contains("802.11")
        || media_l.contains("wifi");
    if looks_wifi {
        return (LinkClass::Wifi, speed, false);
    }

    let looks_wired = port_l.contains("ethernet")
        || port_l.contains("thunderbolt")
        || port_l.contains("gigabit")
        || port_l.contains("gbe")
        || port_l.contains("1000")
        || port_l.contains("2.5")
        || (port_l.contains("usb") && (port_l.contains("lan") || port_l.contains("ethernet")))
        || media_l.contains("baset")
        || media_l.contains("base-t")
        || media_l.contains("gbase")
        || media_l.contains("ethernet")
        || name_l.starts_with("bridge");
    if looks_wired {
        return (LinkClass::WiredEthernet, speed, false);
    }

    // MacBook `en0` is typically Wi-Fi. Never assume `en*` is Ethernet (that is the Linux udev name).
    if name_l.starts_with("en") {
        return (LinkClass::Wifi, speed, false);
    }
    (LinkClass::Unknown, speed, false)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacosIfconfigIface {
    pub name: String,
    pub flags: String,
    pub address: Option<Ipv4Addr>,
    pub netmask: Option<u32>,
    pub broadcast: Option<Ipv4Addr>,
    pub media: String,
    pub status: String,
}

fn macos_flags_has(flags: &str, token: &str) -> bool {
    let needle = token.to_ascii_uppercase();
    flags
        .to_ascii_uppercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|t| t == needle)
}

fn parse_macos_ifconfig_header(line: &str) -> Option<String> {
    if line.starts_with('\t') || line.starts_with(' ') {
        return None;
    }
    let (name, rest) = line.split_once(':')?;
    if rest.trim_start().starts_with("flags=") && !name.is_empty() && !name.contains(' ') {
        Some(name.to_string())
    } else {
        None
    }
}

fn parse_macos_netmask(raw: &str) -> Option<u32> {
    let t = raw.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u32::from_str_radix(hex, 16).ok();
    }
    if t.contains('.') {
        let ip: Ipv4Addr = t.parse().ok()?;
        return Some(u32::from_be_bytes(ip.octets()));
    }
    t.parse::<u32>().ok()
}

fn parse_macos_inet_line(rest: &str, iface: &mut MacosIfconfigIface) {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.is_empty() {
        return;
    }
    let ip_s = parts[0].split('/').next().unwrap_or(parts[0]);
    let Ok(ip) = ip_s.parse::<Ipv4Addr>() else {
        return;
    };
    iface.address = Some(ip);
    let mut i = 1usize;
    while i < parts.len() {
        match parts[i] {
            "-->" => i += 2,
            "netmask" if i + 1 < parts.len() => {
                iface.netmask = parse_macos_netmask(parts[i + 1]);
                i += 2;
            }
            "broadcast" if i + 1 < parts.len() => {
                iface.broadcast = parts[i + 1].parse().ok();
                i += 2;
            }
            _ => i += 1,
        }
    }
}

/// Parses `ifconfig -a` text (BSD/macOS format) into per-interface IPv4 + media/status.
pub fn parse_macos_ifconfig_output(text: &str) -> Vec<MacosIfconfigIface> {
    let mut out = Vec::new();
    let mut cur: Option<MacosIfconfigIface> = None;
    for line in text.lines() {
        if let Some(name) = parse_macos_ifconfig_header(line) {
            if let Some(iface) = cur.take() {
                out.push(iface);
            }
            let flags = line
                .split_once("flags=")
                .map(|(_, rest)| rest.trim().to_string())
                .unwrap_or_default();
            cur = Some(MacosIfconfigIface {
                name,
                flags,
                address: None,
                netmask: None,
                broadcast: None,
                media: String::new(),
                status: String::new(),
            });
            continue;
        }
        let Some(iface) = cur.as_mut() else {
            continue;
        };
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("inet ") {
            if iface.address.is_none() {
                parse_macos_inet_line(rest, iface);
            }
        } else if let Some(rest) = trimmed.strip_prefix("media:") {
            iface.media = rest.trim().to_string();
        } else if let Some(rest) = trimmed.strip_prefix("status:") {
            iface.status = rest.trim().to_ascii_lowercase();
        }
    }
    if let Some(iface) = cur.take() {
        out.push(iface);
    }
    out
}

/// Parses `networksetup -listallhardwareports` into `device -> Hardware Port` labels.
pub fn parse_macos_hardware_ports(text: &str) -> rustc_hash::FxHashMap<String, String> {
    let mut map = rustc_hash::FxHashMap::default();
    let mut port = String::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            port.clear();
            continue;
        }
        if let Some(rest) = t.strip_prefix("Hardware Port:") {
            port = rest.trim().to_string();
        } else if let Some(rest) = t.strip_prefix("Device:") {
            let device = rest.trim().to_string();
            if !device.is_empty() && !port.is_empty() {
                map.insert(device, port.clone());
            }
        }
    }
    map
}

/// Builds cluster-eligible macOS interfaces from `ifconfig -a` + `networksetup -listallhardwareports`.
pub fn enumerate_macos_interfaces_from(
    ifconfig_text: &str,
    hardware_ports_text: &str,
    include_wired_link_local: bool,
) -> Vec<ClusterLanInterface> {
    let ports = parse_macos_hardware_ports(hardware_ports_text);
    let mut results = Vec::new();
    for raw in parse_macos_ifconfig_output(ifconfig_text) {
        if macos_flags_has(&raw.flags, "LOOPBACK") || macos_flags_has(&raw.flags, "POINTOPOINT") {
            continue;
        }
        if !macos_flags_has(&raw.flags, "UP") {
            continue;
        }
        if !raw.status.is_empty() && raw.status != "active" {
            continue;
        }
        let Some(ip) = raw.address else {
            continue;
        };
        if ip.is_loopback() {
            continue;
        }
        let hw = ports.get(&raw.name).map(String::as_str).unwrap_or("");
        let (link_class, speed_mbps, skip) = classify_macos_adapter(&raw.name, hw, &raw.media);
        if skip || matches!(link_class, LinkClass::Loopback | LinkClass::Unknown) {
            continue;
        }
        let ip_addr = IpAddr::V4(ip);
        if is_virtual_or_vpn_adapter(&raw.name, hw, ip_addr) {
            continue;
        }
        let is_ll = is_rfc3927_link_local(ip_addr);
        let allowed = is_rfc1918_lan(ip_addr)
            || (include_wired_link_local && is_ll && link_class == LinkClass::WiredEthernet);
        if !allowed {
            continue;
        }
        let mask = raw.netmask.unwrap_or(if is_ll { 0xffff_0000 } else { 0xffff_ff00 });
        let ip_u32 = u32::from_be_bytes(ip.octets());
        let broadcast = raw
            .broadcast
            .unwrap_or_else(|| Ipv4Addr::from((ip_u32 | !mask).to_be_bytes()));
        if !results
            .iter()
            .any(|x: &ClusterLanInterface| x.iface.address == ip)
        {
            results.push(ClusterLanInterface {
                iface: LocalLanInterface {
                    address: ip,
                    broadcast,
                    link_class,
                    link_speed_mbps: speed_mbps,
                },
                adapter_name: if hw.is_empty() {
                    raw.name.clone()
                } else {
                    hw.to_string()
                },
                description: raw.name.clone(),
                is_link_local: is_ll,
            });
        }
    }
    results.sort_by(|a, b| {
        b.iface
            .link_class
            .priority_rank()
            .cmp(&a.iface.link_class.priority_rank())
            .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.iface.address.cmp(&b.iface.address))
    });
    results
}

/// IPv4s on macOS virtual adapters (AirDrop `awdl`, `utun` VPN, iPhone USB, Internet Sharing `ap*`).
pub fn enumerate_macos_virtual_ipv4s_from(
    ifconfig_text: &str,
    hardware_ports_text: &str,
) -> Vec<Ipv4Addr> {
    let ports = parse_macos_hardware_ports(hardware_ports_text);
    let mut out = Vec::new();
    for raw in parse_macos_ifconfig_output(ifconfig_text) {
        let Some(ip) = raw.address else {
            continue;
        };
        if ip.is_loopback() {
            continue;
        }
        let hw = ports.get(&raw.name).map(String::as_str).unwrap_or("");
        let (_, _, skip) = classify_macos_adapter(&raw.name, hw, &raw.media);
        if skip || is_virtual_or_vpn_adapter(&raw.name, hw, IpAddr::V4(ip)) {
            if !out.contains(&ip) {
                out.push(ip);
            }
        }
    }
    out
}

/// Sorts interfaces Ethernet-first: `WiredEthernet` > highest `link_speed_mbps` > RFC1918 before
/// link-local > `Wifi` > `Unknown`.
pub fn sort_interfaces_ethernet_first(ifaces: &mut [LocalLanInterface]) {
    ifaces.sort_by(|a, b| {
        b.link_class
            .priority_rank()
            .cmp(&a.link_class.priority_rank())
            .then_with(|| b.link_speed_mbps.cmp(&a.link_speed_mbps))
            .then_with(|| {
                let a_ll = is_rfc3927_link_local(IpAddr::V4(a.address));
                let b_ll = is_rfc3927_link_local(IpAddr::V4(b.address));
                a_ll.cmp(&b_ll)
            })
            .then_with(|| a.address.cmp(&b.address))
    });
}

/// Selects the best interface for a given `ClusterTransportMode` and optional remote peer IP,
/// strictly preferring physical wired Ethernet NICs over Wi-Fi on dual-homed hosts.
pub fn select_ethernet_first_interface(
    ifaces: &[LocalLanInterface],
    mode: ClusterTransportMode,
    remote_ip: Option<IpAddr>,
) -> Option<LocalLanInterface> {
    let filter = TransportFilter::new(mode);
    let mut candidates: Vec<LocalLanInterface> = ifaces
        .iter()
        .copied()
        .filter(|i| {
            let ip = IpAddr::V4(i.address);
            if !is_trusted_cluster_lan_ip(ip, i.link_class) {
                return false;
            }
            let is_ll = is_rfc3927_link_local(ip);
            filter.accepts_interface(i.link_class, is_ll)
        })
        .collect();

    if candidates.is_empty() {
        return None;
    }

    sort_interfaces_ethernet_first(&mut candidates);

    // If a specific remote IP is given, prefer an interface in the same /24 or /16 subnet
    // while keeping Ethernet-first ordering intact.
    if let Some(IpAddr::V4(remote_v4)) = remote_ip.map(normalize_ip) {
        let rb = remote_v4.octets();
        if let Some(m) = candidates.iter().find(|i| {
            let ab = i.address.octets();
            ab[0] == rb[0] && ab[1] == rb[1] && ab[2] == rb[2]
        }) {
            return Some(*m);
        }
        if let Some(m) = candidates.iter().find(|i| {
            let ab = i.address.octets();
            ab[0] == rb[0] && ab[1] == rb[1]
        }) {
            return Some(*m);
        }
    }

    // In EthernetDirect mode, prefer a physical wired direct-cable NIC (`169.254/16` or wired `192.168.137/24`).
    if mode == ClusterTransportMode::EthernetDirect {
        if let Some(direct) = candidates
            .iter()
            .find(|i| is_physical_wired_direct_ethernet_ip(IpAddr::V4(i.address), i.link_class))
        {
            return Some(*direct);
        }
    }

    candidates.first().copied()
}

/// Enumerates active local cluster-eligible IPv4 network interfaces (skipping Loopback, Tunnel,
/// Tailscale, WireGuard, ZeroTier, and VPN adapters). Includes physical wired-NIC RFC 3927
/// `169.254.0.0/16` when `include_wired_link_local == true`.
#[cfg(windows)]
fn enumerate_windows_interfaces(include_wired_link_local: bool) -> Vec<ClusterLanInterface> {
    use windows_sys::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, NO_ERROR};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetAdaptersAddresses, GAA_FLAG_INCLUDE_PREFIX, IF_TYPE_SOFTWARE_LOOPBACK, IF_TYPE_TUNNEL,
        IP_ADAPTER_ADDRESSES_LH,
    };
    use windows_sys::Win32::Networking::WinSock::{AF_INET, SOCKADDR_IN};

    let mut results: Vec<ClusterLanInterface> = Vec::new();
    let mut buf_len: u32 = 16 * 1024;
    let mut buf: Vec<u8> = vec![0u8; buf_len as usize];

    for _ in 0..3 {
        let rc = unsafe {
            GetAdaptersAddresses(
                AF_INET as u32,
                GAA_FLAG_INCLUDE_PREFIX,
                std::ptr::null(),
                buf.as_mut_ptr() as *mut IP_ADAPTER_ADDRESSES_LH,
                &mut buf_len,
            )
        };
        if rc == NO_ERROR {
            break;
        }
        if rc == ERROR_BUFFER_OVERFLOW && buf_len > 0 && buf_len < 4 * 1024 * 1024 {
            buf.resize(buf_len as usize, 0);
            continue;
        }
        return results;
    }

    let mut cur = buf.as_ptr() as *const IP_ADAPTER_ADDRESSES_LH;
    while !cur.is_null() {
        let adapter = unsafe { &*cur };
        // OperStatus == 1 means IfOperStatusUp
        let is_up = adapter.OperStatus == 1;
        let skip_type =
            adapter.IfType == IF_TYPE_SOFTWARE_LOOPBACK || adapter.IfType == IF_TYPE_TUNNEL;

        if is_up && !skip_type {
            let desc = unsafe { wide_ptr_to_string(adapter.Description) };
            let name = unsafe { wide_ptr_to_string(adapter.FriendlyName) };
            let (link_class, is_vpn) = classify_adapter_link_class(adapter.IfType, &desc, &name);
            let link_speed_mbps = if adapter.TransmitLinkSpeed != u64::MAX {
                adapter.TransmitLinkSpeed / 1_000_000
            } else {
                0
            };

            if !is_vpn {
                let mut uni = adapter.FirstUnicastAddress;
                while !uni.is_null() {
                    let ua = unsafe { &*uni };
                    if !ua.Address.lpSockaddr.is_null() {
                        let sa_family = unsafe { (*ua.Address.lpSockaddr).sa_family };
                        if sa_family == AF_INET {
                            let sin = unsafe { &*(ua.Address.lpSockaddr as *const SOCKADDR_IN) };
                            let raw_u32 = unsafe { sin.sin_addr.S_un.S_addr };
                            let octets = raw_u32.to_ne_bytes();
                            let ip = Ipv4Addr::from(octets);
                            let ip_addr = IpAddr::V4(ip);
                            let is_ll = is_rfc3927_link_local(ip_addr);
                            let allowed = is_rfc1918_lan(ip_addr)
                                || (include_wired_link_local
                                    && is_ll
                                    && link_class == LinkClass::WiredEthernet);

                            if allowed {
                                let prefix_len = ua.OnLinkPrefixLength.min(32);
                                let mask: u32 = if prefix_len == 0 {
                                    0
                                } else {
                                    u32::MAX.checked_shl(32 - prefix_len as u32).unwrap_or(0)
                                };
                                let ip_u32 = u32::from_be_bytes(octets);
                                let bcast_u32 = ip_u32 | !mask;
                                let broadcast = Ipv4Addr::from(bcast_u32.to_be_bytes());
                                if !results.iter().any(|x| x.iface.address == ip) {
                                    results.push(ClusterLanInterface {
                                        iface: LocalLanInterface {
                                            address: ip,
                                            broadcast,
                                            link_class,
                                            link_speed_mbps,
                                        },
                                        adapter_name: name.clone(),
                                        description: desc.clone(),
                                        is_link_local: is_ll,
                                    });
                                }
                            }
                        }
                    }
                    uni = ua.Next;
                }
            }
        }
        cur = adapter.Next;
    }

    results.sort_by(|a, b| {
        b.iface
            .link_class
            .priority_rank()
            .cmp(&a.iface.link_class.priority_rank())
            .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.iface.address.cmp(&b.iface.address))
    });
    results
}

#[cfg(windows)]
unsafe fn wide_ptr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while len < 512 && *ptr.add(len) != 0 {
        len += 1;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    String::from_utf16_lossy(slice)
}

#[cfg(target_os = "linux")]
fn probe_linux_sysfs_link(iface_name: &str) -> (LinkClass, u64, bool) {
    let base = std::path::Path::new("/sys/class/net").join(iface_name);
    let operstate = std::fs::read_to_string(base.join("operstate"))
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if operstate != "up" && operstate != "unknown" {
        return (LinkClass::Unknown, 0, true);
    }
    let sys_type = std::fs::read_to_string(base.join("type"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let has_wireless = base.join("wireless").is_dir();
    let speed = std::fs::read_to_string(base.join("speed"))
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0);
    classify_linux_sysfs_adapter(iface_name, sys_type, has_wireless, speed)
}

#[cfg(target_os = "linux")]
fn enumerate_linux_interfaces(include_wired_link_local: bool) -> Vec<ClusterLanInterface> {
    let mut results = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/net") else {
        return results;
    };
    // Parse IPv4 local addresses via `ip -4 -o addr show` if present (zero extra crates).
    let output = std::process::Command::new("ip")
        .args(["-4", "-o", "addr", "show"])
        .output()
        .ok();
    let mut iface_addrs: rustc_hash::FxHashMap<String, Vec<(Ipv4Addr, u8)>> =
        rustc_hash::FxHashMap::default();
    if let Some(out) = output {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    let name = parts[1].to_string();
                    if let Some((ip_s, prefix_s)) = parts[3].split_once('/') {
                        if let (Ok(ip), Ok(prefix)) =
                            (ip_s.parse::<Ipv4Addr>(), prefix_s.parse::<u8>())
                        {
                            iface_addrs.entry(name).or_default().push((ip, prefix));
                        }
                    }
                }
            }
        }
    }

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let (link_class, speed_mbps, skip) = probe_linux_sysfs_link(&name);
        if skip || link_class == LinkClass::Loopback {
            continue;
        }
        let Some(addrs) = iface_addrs.get(&name) else {
            continue;
        };
        for &(ip, prefix_len) in addrs {
            let ip_addr = IpAddr::V4(ip);
            let is_ll = is_rfc3927_link_local(ip_addr);
            let allowed = is_rfc1918_lan(ip_addr)
                || (include_wired_link_local && is_ll && link_class == LinkClass::WiredEthernet);
            if !allowed {
                continue;
            }
            let mask: u32 = if prefix_len == 0 {
                0
            } else {
                u32::MAX
                    .checked_shl(32 - prefix_len.min(32) as u32)
                    .unwrap_or(0)
            };
            let ip_u32 = u32::from_be_bytes(ip.octets());
            let broadcast = Ipv4Addr::from((ip_u32 | !mask).to_be_bytes());
            if !results.iter().any(|x: &ClusterLanInterface| x.iface.address == ip) {
                results.push(ClusterLanInterface {
                    iface: LocalLanInterface {
                        address: ip,
                        broadcast,
                        link_class,
                        link_speed_mbps: speed_mbps,
                    },
                    adapter_name: name.clone(),
                    description: name.clone(),
                    is_link_local: is_ll,
                });
            }
        }
    }
    results.sort_by(|a, b| {
        b.iface
            .link_class
            .priority_rank()
            .cmp(&a.iface.link_class.priority_rank())
            .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.iface.address.cmp(&b.iface.address))
    });
    results
}

#[cfg(target_os = "macos")]
fn macos_cmd_stdout(cmd: &str, args: &[&str]) -> String {
    std::process::Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

#[cfg(target_os = "macos")]
fn enumerate_macos_interfaces(include_wired_link_local: bool) -> Vec<ClusterLanInterface> {
    enumerate_macos_interfaces_from(
        &macos_cmd_stdout("ifconfig", &["-a"]),
        &macos_cmd_stdout("networksetup", &["-listallhardwareports"]),
        include_wired_link_local,
    )
}

type NicSnapshotEntry = (std::time::Instant, Vec<ClusterLanInterface>);
static NIC_SNAPSHOT_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<NicSnapshotEntry>>> =
    std::sync::OnceLock::new();

const NIC_SNAPSHOT_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(3);

/// Invalidates the shared 3-second OS NIC snapshot cache (invoked on hot-plug or network refresh).
pub fn invalidate_interface_cache() {
    if let Some(lock) = NIC_SNAPSHOT_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            *guard = None;
        }
    }
}

fn enumerate_all_physical_cluster_interfaces_cached() -> Vec<ClusterLanInterface> {
    let lock = NIC_SNAPSHOT_CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() < NIC_SNAPSHOT_CACHE_TTL {
                return cached.clone();
            }
        }
    }

    #[cfg(windows)]
    let raw = enumerate_windows_interfaces(true);
    #[cfg(target_os = "linux")]
    let raw = enumerate_linux_interfaces(true);
    #[cfg(target_os = "macos")]
    let raw = enumerate_macos_interfaces(true);
    #[cfg(all(not(windows), not(target_os = "linux"), not(target_os = "macos")))]
    let raw: Vec<ClusterLanInterface> = Vec::new();

    let filtered: Vec<ClusterLanInterface> = raw
        .into_iter()
        .filter(|c| !is_virtual_or_vpn_adapter(&c.adapter_name, &c.description, IpAddr::V4(c.iface.address)))
        .collect();

    if let Ok(mut guard) = lock.lock() {
        *guard = Some((std::time::Instant::now(), filtered.clone()));
    }
    filtered
}

/// Enumerates active local RFC1918 IPv4 network interfaces (skipping Loopback, Tunnel, Tailscale,
/// WireGuard, and ZeroTier adapters) sorted Ethernet-first, together with `link_class` and
/// `link_speed_mbps`.
pub fn get_local_rfc1918_interfaces() -> Vec<LocalLanInterface> {
    enumerate_all_physical_cluster_interfaces_cached()
        .into_iter()
        .filter(|c| !c.is_link_local)
        .map(|c| c.iface)
        .collect()
}

/// Enumerates cluster-eligible local interfaces strictly respecting `TransportFilter(mode)` and
/// optional preferred NIC name pinning.
pub fn get_local_cluster_interfaces(
    mode: ClusterTransportMode,
    preferred_nic: Option<&str>,
) -> Vec<ClusterLanInterface> {
    let filter = TransportFilter::new(mode);
    let mut list = enumerate_all_physical_cluster_interfaces_cached();
    list.retain(|c| filter.accepts_interface(c.iface.link_class, c.is_link_local));

    // Always sort interfaces fastest-wired-first (`DirectEthernet > WiredEthernet > Wifi`,
    // highest link speed first) in Auto, MixedLan, EthernetDirect, and EthernetSwitch modes.
    list.sort_by(|a, b| {
        if mode == ClusterTransportMode::WifiLan {
            return b
                .iface
                .link_speed_mbps
                .cmp(&a.iface.link_speed_mbps)
                .then_with(|| a.iface.address.cmp(&b.iface.address));
        }
        let a_direct = is_physical_wired_direct_ethernet_ip(IpAddr::V4(a.iface.address), a.iface.link_class);
        let b_direct = is_physical_wired_direct_ethernet_ip(IpAddr::V4(b.iface.address), b.iface.link_class);
        b.iface
            .link_class
            .priority_rank()
            .cmp(&a.iface.link_class.priority_rank())
            .then_with(|| b_direct.cmp(&a_direct))
            .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.iface.address.cmp(&b.iface.address))
    });

    if let Some(pref) = preferred_nic.map(str::trim).filter(|s| !s.is_empty()) {
        let pref_l = pref.to_ascii_lowercase();
        list.sort_by(|a, b| {
            let a_match = a.adapter_name.to_ascii_lowercase().contains(&pref_l)
                || a.description.to_ascii_lowercase().contains(&pref_l);
            let b_match = b.adapter_name.to_ascii_lowercase().contains(&pref_l)
                || b.description.to_ascii_lowercase().contains(&pref_l);
            b_match
                .cmp(&a_match)
                .then_with(|| {
                    if mode == ClusterTransportMode::EthernetDirect {
                        let a_direct = is_physical_wired_direct_ethernet_ip(IpAddr::V4(a.iface.address), a.iface.link_class);
                        let b_direct = is_physical_wired_direct_ethernet_ip(IpAddr::V4(b.iface.address), b.iface.link_class);
                        b_direct.cmp(&a_direct)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| {
                    b.iface
                        .link_class
                        .priority_rank()
                        .cmp(&a.iface.link_class.priority_rank())
                })
                .then_with(|| b.iface.link_speed_mbps.cmp(&a.iface.link_speed_mbps))
        });
    }
    list
}

pub fn get_local_lan_ips() -> Vec<String> {
    get_local_rfc1918_interfaces()
        .into_iter()
        .map(|i| i.address.to_string())
        .collect()
}

pub fn select_matching_local_lan_ip(remote_ip: Option<IpAddr>) -> String {
    let ifaces = get_local_rfc1918_interfaces();
    if ifaces.is_empty() {
        return String::new();
    }
    if let Some(selected) =
        select_ethernet_first_interface(&ifaces, ClusterTransportMode::MixedLan, remote_ip)
    {
        return selected.address.to_string();
    }
    ifaces[0].address.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_lan_ip_policy_allows_rfc1918_and_wired_link_local_only() {
        let rfc1918: IpAddr = "192.168.10.5".parse().unwrap();
        let link_local: IpAddr = "169.254.42.7".parse().unwrap();
        let tailscale: IpAddr = "100.64.12.34".parse().unwrap();
        let tailscale_hi: IpAddr = "100.127.255.254".parse().unwrap();
        let public_ip: IpAddr = "8.8.8.8".parse().unwrap();
        let loopback: IpAddr = "127.0.0.1".parse().unwrap();

        // Existing RFC1918 / non-cluster policy remains 100% strict (rejects 169.254.x.x)
        assert!(is_rfc1918_lan(rfc1918));
        assert!(!is_rfc1918_lan(link_local));
        assert!(!is_trusted_lan_or_loopback(link_local));
        assert!(!is_trusted_lan_or_loopback(tailscale));
        assert!(!is_trusted_lan_or_loopback(public_ip));

        // Cluster policy allows 169.254.0.0/16 EXCLUSIVELY on physical WiredEthernet
        assert!(is_rfc3927_link_local(link_local));
        assert!(is_trusted_cluster_lan_ip(link_local, LinkClass::WiredEthernet));
        assert!(!is_trusted_cluster_lan_ip(link_local, LinkClass::Wifi));
        assert!(!is_trusted_cluster_lan_ip(link_local, LinkClass::Unknown));

        // RFC1918 and loopback allowed on cluster links
        assert!(is_trusted_cluster_lan_ip(rfc1918, LinkClass::WiredEthernet));
        assert!(is_trusted_cluster_lan_ip(rfc1918, LinkClass::Wifi));
        assert!(is_trusted_cluster_lan_ip(loopback, LinkClass::Loopback));

        // Public & Tailscale CGNAT strictly forbidden on ALL link classes (even WiredEthernet)
        for lc in [
            LinkClass::WiredEthernet,
            LinkClass::Wifi,
            LinkClass::Loopback,
            LinkClass::Unknown,
        ] {
            assert!(!is_trusted_cluster_lan_ip(tailscale, lc));
            assert!(!is_trusted_cluster_lan_ip(tailscale_hi, lc));
            assert!(!is_trusted_cluster_lan_ip(public_ip, lc));
        }

        // Manual validation
        assert!(validate_cluster_peer_ip("169.254.1.2", true).is_ok());
        assert!(validate_cluster_peer_ip("169.254.1.2", false).is_err());
        assert!(validate_cluster_peer_ip("100.64.0.1", true).is_err());
        assert!(validate_cluster_peer_ip("1.1.1.1", true).is_err());
    }

    #[test]
    fn adapter_classification_distinguishes_wired_wifi_and_vpns() {
        assert_eq!(
            classify_adapter_link_class(6, "Realtek PCIe 2.5GbE Family Controller", "Ethernet"),
            (LinkClass::WiredEthernet, false)
        );
        assert_eq!(
            classify_adapter_link_class(71, "Intel(R) Wi-Fi 6E AX211 160MHz", "Wi-Fi"),
            (LinkClass::Wifi, false)
        );
        assert_eq!(
            classify_adapter_link_class(6, "Tailscale Tunnel", "Tailscale"),
            (LinkClass::Unknown, true)
        );
        assert_eq!(
            classify_adapter_link_class(131, "WireGuard Tunnel", "wg0"),
            (LinkClass::Unknown, true)
        );
        assert_eq!(
            classify_linux_sysfs_adapter("enp5s0", 1, false, 2500),
            (LinkClass::WiredEthernet, 2500, false)
        );
        assert_eq!(
            classify_linux_sysfs_adapter("wlp3s0", 1, true, 866),
            (LinkClass::Wifi, 866, false)
        );
        assert_eq!(
            classify_linux_sysfs_adapter("tailscale0", 65534, false, -1),
            (LinkClass::Unknown, 0, true)
        );
    }

    #[test]
    fn macos_adapter_classification_does_not_treat_en0_as_ethernet() {
        // MacBook Wi-Fi is `en0` — Linux udev `en*` = Ethernet must not leak onto macOS.
        assert_eq!(
            classify_macos_adapter("en0", "Wi-Fi", "autoselect"),
            (LinkClass::Wifi, 0, false)
        );
        assert_eq!(
            classify_macos_adapter(
                "en8",
                "USB 10/100/1000 LAN",
                "autoselect (1000baseT <full-duplex>)"
            ),
            (LinkClass::WiredEthernet, 1000, false)
        );
        assert_eq!(
            classify_macos_adapter("bridge0", "Thunderbolt Bridge", "autoselect"),
            (LinkClass::WiredEthernet, 0, false)
        );
        assert_eq!(
            classify_macos_adapter("en9", "iPhone USB", "autoselect"),
            (LinkClass::Unknown, 0, true)
        );
        assert_eq!(
            classify_macos_adapter("awdl0", "", "autoselect"),
            (LinkClass::Unknown, 0, true)
        );
        assert_eq!(
            classify_macos_adapter("utun4", "", ""),
            (LinkClass::Unknown, 0, true)
        );
        assert_eq!(
            classify_macos_adapter("ap1", "Wi-Fi", "autoselect"),
            (LinkClass::Unknown, 0, true)
        );
        // Unlabeled MacBook `en0` with no hardware-port map still must not become WiredEthernet.
        assert_eq!(
            classify_macos_adapter("en0", "", "autoselect"),
            (LinkClass::Wifi, 0, false)
        );
        assert_eq!(
            parse_macos_media_speed_mbps("autoselect (2500base-T <full-duplex>)"),
            2500
        );
        assert_eq!(
            parse_macos_media_speed_mbps("autoselect (10Gbase-T <full-duplex>)"),
            10000
        );
        assert!(is_macos_virtual_iface_name("awdl0"));
        assert!(is_macos_virtual_iface_name("llw0"));
        assert!(is_macos_virtual_iface_name("ap1"));
        assert!(!is_macos_virtual_iface_name("bridge0"));
        assert!(!is_macos_virtual_iface_name("en0"));
        assert!(is_virtual_or_vpn_adapter(
            "awdl0",
            "Apple Wireless Direct Link",
            "192.168.1.20".parse().unwrap()
        ));
        assert!(!is_virtual_or_vpn_adapter(
            "en0",
            "Wi-Fi",
            "192.168.1.20".parse().unwrap()
        ));
    }

    #[test]
    fn macos_ifconfig_enumeration_picks_wifi_usb_ethernet_and_thunderbolt_skips_virtual() {
        const IFCONFIG: &str = "\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
	inet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
	inet 192.168.1.20 netmask 0xffffff00 broadcast 192.168.1.255
	media: autoselect
	status: active
en8: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
	inet 169.254.10.2 netmask 0xffff0000 broadcast 169.254.255.255
	media: autoselect (1000baseT <full-duplex>)
	status: active
en9: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
	inet 172.20.10.2 netmask 0xfffffff0 broadcast 172.20.10.15
	media: autoselect
	status: active
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
	inet 169.254.42.1 netmask 0xffff0000 broadcast 169.254.255.255
	media: autoselect
	status: active
awdl0: flags=8902<BROADCAST,PROMISC,SIMPLEX,MULTICAST> mtu 1500
	inet 192.168.1.99 netmask 0xffffff00 broadcast 192.168.1.255
	media: autoselect
	status: inactive
utun4: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1380
	inet 100.64.1.2 --> 100.64.1.2 netmask 0xffffffff
ap1: flags=8843<UP,BROADCAST,RUNNING,SIMPLEX,MULTICAST> mtu 1500
	inet 192.168.2.1 netmask 0xffffff00 broadcast 192.168.2.255
	status: active
";
        const PORTS: &str = "\
Hardware Port: Wi-Fi
Device: en0
Ethernet Address: aa:bb:cc:dd:ee:01

Hardware Port: USB 10/100/1000 LAN
Device: en8
Ethernet Address: aa:bb:cc:dd:ee:08

Hardware Port: iPhone USB
Device: en9
Ethernet Address: aa:bb:cc:dd:ee:09

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: aa:bb:cc:dd:ee:b0
";
        let ifaces = enumerate_macos_interfaces_from(IFCONFIG, PORTS, true);
        let addrs: Vec<_> = ifaces.iter().map(|i| i.iface.address).collect();
        assert!(addrs.contains(&Ipv4Addr::new(192, 168, 1, 20)));
        assert!(addrs.contains(&Ipv4Addr::new(169, 254, 10, 2)));
        assert!(addrs.contains(&Ipv4Addr::new(169, 254, 42, 1)));
        assert!(!addrs.contains(&Ipv4Addr::new(172, 20, 10, 2)));
        assert!(!addrs.contains(&Ipv4Addr::new(192, 168, 1, 99)));
        assert!(!addrs.contains(&Ipv4Addr::new(100, 64, 1, 2)));
        assert!(!addrs.contains(&Ipv4Addr::new(192, 168, 2, 1)));
        assert!(!addrs.contains(&Ipv4Addr::new(127, 0, 0, 1)));

        let wifi = ifaces
            .iter()
            .find(|i| i.iface.address == Ipv4Addr::new(192, 168, 1, 20))
            .expect("wifi");
        assert_eq!(wifi.iface.link_class, LinkClass::Wifi);
        assert_eq!(wifi.adapter_name, "Wi-Fi");

        let usb = ifaces
            .iter()
            .find(|i| i.iface.address == Ipv4Addr::new(169, 254, 10, 2))
            .expect("usb ethernet");
        assert_eq!(usb.iface.link_class, LinkClass::WiredEthernet);
        assert!(usb.is_link_local);
        assert_eq!(usb.iface.link_speed_mbps, 1000);

        let tb = ifaces
            .iter()
            .find(|i| i.iface.address == Ipv4Addr::new(169, 254, 42, 1))
            .expect("thunderbolt bridge");
        assert_eq!(tb.iface.link_class, LinkClass::WiredEthernet);
        assert_eq!(tb.adapter_name, "Thunderbolt Bridge");

        let virtual_ips = enumerate_macos_virtual_ipv4s_from(IFCONFIG, PORTS);
        assert!(virtual_ips.contains(&Ipv4Addr::new(172, 20, 10, 2)));
        assert!(virtual_ips.contains(&Ipv4Addr::new(100, 64, 1, 2)));
        assert!(virtual_ips.contains(&Ipv4Addr::new(192, 168, 2, 1)));
        assert!(!virtual_ips.contains(&Ipv4Addr::new(192, 168, 1, 20)));
        assert!(!virtual_ips.contains(&Ipv4Addr::new(169, 254, 10, 2)));
    }

    #[test]
    fn ethernet_first_nic_selection_prefers_wired_over_wifi_and_handles_direct_cable() {
        let wifi = LocalLanInterface {
            address: Ipv4Addr::new(192, 168, 1, 50),
            broadcast: Ipv4Addr::new(192, 168, 1, 255),
            link_class: LinkClass::Wifi,
            link_speed_mbps: 1200,
        };
        let wired_1g = LocalLanInterface {
            address: Ipv4Addr::new(192, 168, 1, 20),
            broadcast: Ipv4Addr::new(192, 168, 1, 255),
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 1000,
        };
        let wired_2_5g = LocalLanInterface {
            address: Ipv4Addr::new(10, 0, 0, 10),
            broadcast: Ipv4Addr::new(10, 0, 0, 255),
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
        };
        let direct_ll = LocalLanInterface {
            address: Ipv4Addr::new(169, 254, 42, 2),
            broadcast: Ipv4Addr::new(169, 254, 255, 255),
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
        };

        let all = [wifi, wired_1g, wired_2_5g, direct_ll];

        // Auto prefers fastest wired RFC1918 NIC over Wi-Fi
        let auto_pick = select_ethernet_first_interface(&all, ClusterTransportMode::Auto, None)
            .expect("auto pick");
        assert_eq!(auto_pick.address, Ipv4Addr::new(10, 0, 0, 10));

        // Direct Ethernet-to-Ethernet mode prefers wired link-local when present
        let direct_pick =
            select_ethernet_first_interface(&all, ClusterTransportMode::EthernetDirect, None)
                .expect("direct pick");
        assert_eq!(direct_pick.address, Ipv4Addr::new(169, 254, 42, 2));

        // EthernetSwitch allows physical wired (both switch RFC1918 and direct-cable 169.254/16) and rejects Wi-Fi
        let switch_only = [wifi, direct_ll];
        let switch_pick = select_ethernet_first_interface(
            &switch_only,
            ClusterTransportMode::EthernetSwitch,
            None,
        )
        .expect("switch mode accepts wired link-local");
        assert_eq!(switch_pick.address, Ipv4Addr::new(169, 254, 42, 2));

        // WifiLan strictly selects Wi-Fi and rejects wired Ethernet and 169.254/16
        let wifi_pick = select_ethernet_first_interface(
            &all,
            ClusterTransportMode::WifiLan,
            None,
        )
        .expect("wifi pick");
        assert_eq!(wifi_pick.address, Ipv4Addr::new(192, 168, 1, 50));
        assert!(select_ethernet_first_interface(
            &[wired_1g, direct_ll],
            ClusterTransportMode::WifiLan,
            None
        )
        .is_none());

        // MixedLan accepts BOTH wired (incl. 169.254/16) and Wi-Fi, prioritizing wired
        let mixed_pick = select_ethernet_first_interface(
            &switch_only,
            ClusterTransportMode::MixedLan,
            None,
        )
        .expect("mixed pick");
        assert_eq!(mixed_pick.address, Ipv4Addr::new(169, 254, 42, 2));

        // Remote subnet affinity still chooses wired over Wi-Fi on 192.168.1.x
        let peer_pick = select_ethernet_first_interface(
            &all,
            ClusterTransportMode::Auto,
            Some("192.168.1.99".parse().unwrap()),
        )
        .expect("subnet pick");
        assert_eq!(peer_pick.address, Ipv4Addr::new(192, 168, 1, 20));
        assert_eq!(peer_pick.link_class, LinkClass::WiredEthernet);
    }

    #[test]
    fn physical_wired_nic_check_gates_ethernet_direct_for_both_apipa_and_ics() {
        let apipa: IpAddr = "169.254.10.2".parse().unwrap();
        let ics: IpAddr = "192.168.137.1".parse().unwrap();
        let switch_lan: IpAddr = "192.168.1.50".parse().unwrap();

        // Physical wired NIC -> EthernetDirect for both 169.254/16 and 192.168.137/24
        assert_eq!(
            classify_wire_link_class(apipa, LinkClass::WiredEthernet),
            WireLinkClass::EthernetDirect
        );
        assert_eq!(
            classify_wire_link_class(ics, LinkClass::WiredEthernet),
            WireLinkClass::EthernetDirect
        );
        assert_eq!(
            classify_wire_link_class(switch_lan, LinkClass::WiredEthernet),
            WireLinkClass::EthernetSwitch
        );

        // Wi-Fi NIC must NEVER be ranked as EthernetDirect even on 192.168.137.0/24 or 169.254.0.0/16
        assert_eq!(
            classify_wire_link_class(ics, LinkClass::Wifi),
            WireLinkClass::LanWifi
        );
        assert_eq!(
            classify_wire_link_class(apipa, LinkClass::Wifi),
            WireLinkClass::LanWifi
        );
        assert!(!is_physical_wired_direct_ethernet_ip(ics, LinkClass::Wifi));
        assert!(!is_physical_wired_direct_ethernet_ip(apipa, LinkClass::Unknown));
    }

    #[test]
    fn cluster_peer_policy_and_matching_local_ip_multi_nic() {
        let rfc: IpAddr = "192.168.1.29".parse().unwrap();
        let ll: IpAddr = "169.254.10.1".parse().unwrap();
        let ts: IpAddr = "100.68.207.44".parse().unwrap();
        let pub_ip: IpAddr = "1.1.1.1".parse().unwrap();

        assert!(is_trusted_cluster_peer_ip(rfc, false));
        assert!(!is_trusted_cluster_peer_ip(ll, false));
        assert!(is_trusted_cluster_peer_ip(ll, true));
        assert!(!is_trusted_cluster_peer_ip(ts, true));
        assert!(!is_trusted_cluster_peer_ip(pub_ip, true));

        let ifaces = vec![
            ClusterLanInterface {
                iface: LocalLanInterface {
                    address: Ipv4Addr::new(192, 168, 137, 2),
                    broadcast: Ipv4Addr::new(192, 168, 137, 255),
                    link_class: LinkClass::WiredEthernet,
                    link_speed_mbps: 2500,
                },
                adapter_name: "Ethernet".into(),
                description: "Realtek 2.5GbE".into(),
                is_link_local: false,
            },
            ClusterLanInterface {
                iface: LocalLanInterface {
                    address: Ipv4Addr::new(192, 168, 1, 28),
                    broadcast: Ipv4Addr::new(192, 168, 1, 255),
                    link_class: LinkClass::Wifi,
                    link_speed_mbps: 2400,
                },
                adapter_name: "Wi-Fi".into(),
                description: "Wi-Fi 7".into(),
                is_link_local: false,
            },
        ];
        assert_eq!(
            select_matching_local_cluster_ip_from(&ifaces, Some(rfc), ClusterTransportMode::EthernetDirect).as_deref(),
            Some("192.168.1.28")
        );
        assert_eq!(
            select_matching_local_cluster_ip_from(&ifaces, Some("192.168.137.1".parse().unwrap()), ClusterTransportMode::Auto).as_deref(),
            Some("192.168.137.2")
        );
        let bind_ips = resolve_cluster_bind_ips(ClusterTransportMode::Auto, None);
        assert!(bind_ips.contains(&IpAddr::V4(Ipv4Addr::LOCALHOST)));
        for ip in &bind_ips {
            assert!(!is_tailscale_cgnat(*ip));
        }
    }

    #[test]
    fn select_matching_local_cluster_iface_matches_24_then_16_then_wired_and_rejects_untrusted() {
        let wired_ics = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(192, 168, 137, 1),
                broadcast: Ipv4Addr::new(192, 168, 137, 255),
                link_class: LinkClass::WiredEthernet,
                link_speed_mbps: 2500,
            },
            adapter_name: "Ethernet".into(),
            description: "Realtek 2.5GbE".into(),
            is_link_local: false,
        };
        let wifi_home = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(192, 168, 1, 10),
                broadcast: Ipv4Addr::new(192, 168, 1, 255),
                link_class: LinkClass::Wifi,
                link_speed_mbps: 1200,
            },
            adapter_name: "Wi-Fi".into(),
            description: "Intel Wi-Fi 6E".into(),
            is_link_local: false,
        };
        let wired_slash16 = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(10, 20, 1, 5),
                broadcast: Ipv4Addr::new(10, 20, 1, 255),
                link_class: LinkClass::WiredEthernet,
                link_speed_mbps: 1000,
            },
            adapter_name: "Ethernet 2".into(),
            description: "Intel 1GbE".into(),
            is_link_local: false,
        };
        let wired_apipa = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(169, 254, 42, 1),
                broadcast: Ipv4Addr::new(169, 254, 255, 255),
                link_class: LinkClass::WiredEthernet,
                link_speed_mbps: 2500,
            },
            adapter_name: "DirectEth".into(),
            description: "USB-C 2.5GbE".into(),
            is_link_local: true,
        };
        let wifi_apipa_illegal = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(169, 254, 42, 99),
                broadcast: Ipv4Addr::new(169, 254, 255, 255),
                link_class: LinkClass::Wifi,
                link_speed_mbps: 866,
            },
            adapter_name: "Wi-Fi Bad".into(),
            description: "Wi-Fi APIPA".into(),
            is_link_local: true,
        };
        let tailscale_illegal = ClusterLanInterface {
            iface: LocalLanInterface {
                address: Ipv4Addr::new(100, 64, 5, 1),
                broadcast: Ipv4Addr::new(100, 64, 5, 255),
                link_class: LinkClass::Unknown,
                link_speed_mbps: 1000,
            },
            adapter_name: "Tailscale".into(),
            description: "Tailscale".into(),
            is_link_local: false,
        };

        let all = vec![
            wired_ics.clone(),
            wifi_home.clone(),
            wired_slash16.clone(),
            wired_apipa.clone(),
            wifi_apipa_illegal,
            tailscale_illegal,
        ];

        // 1. Exact /24 match returns exact Wi-Fi NIC for Wi-Fi peer
        let m_wifi = select_matching_local_cluster_iface_from(
            &all,
            Some("192.168.1.44".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .expect("wifi /24 match");
        assert_eq!(m_wifi.iface.address, Ipv4Addr::new(192, 168, 1, 10));
        assert_eq!(m_wifi.iface.link_class, LinkClass::Wifi);

        // 2. Exact /24 match returns wired ICS NIC for wired peer
        let m_ics = select_matching_local_cluster_iface_from(
            &all,
            Some("192.168.137.2".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .expect("ics /24 match");
        assert_eq!(m_ics.iface.address, Ipv4Addr::new(192, 168, 137, 1));
        assert_eq!(m_ics.iface.link_class, LinkClass::WiredEthernet);

        // 3. /16 fallback matches 10.20.1.5 for 10.20.99.4
        let m_16 = select_matching_local_cluster_iface_from(
            &all,
            Some("10.20.99.4".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .expect("/16 fallback match");
        assert_eq!(m_16.iface.address, Ipv4Addr::new(10, 20, 1, 5));

        // 4. Physical wired 169.254/16 matches in Auto; Wi-Fi 169.254/16 is strictly excluded
        let m_apipa = select_matching_local_cluster_iface_from(
            &all,
            Some("169.254.42.99".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .expect("wired apipa match");
        assert_eq!(m_apipa.iface.address, Ipv4Addr::new(169, 254, 42, 1));
        assert_eq!(m_apipa.iface.link_class, LinkClass::WiredEthernet);

        // 5. Tailscale 100.64/10 remote peer is strictly rejected (returns None, never matches any NIC)
        assert!(select_matching_local_cluster_iface_from(
            &all,
            Some("100.64.5.9".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .is_none());
        // Public IP remote peer is strictly rejected too
        assert!(select_matching_local_cluster_iface_from(
            &all,
            Some("8.8.8.8".parse().unwrap()),
            ClusterTransportMode::Auto,
        )
        .is_none());

        // 6. If ONLY Tailscale and Wi-Fi 169.254 exist, selector returns None
        let only_bad = vec![
            ClusterLanInterface {
                iface: LocalLanInterface {
                    address: Ipv4Addr::new(100, 64, 5, 1),
                    broadcast: Ipv4Addr::new(100, 64, 5, 255),
                    link_class: LinkClass::WiredEthernet,
                    link_speed_mbps: 1000,
                },
                adapter_name: "ts".into(),
                description: "ts".into(),
                is_link_local: false,
            },
            ClusterLanInterface {
                iface: LocalLanInterface {
                    address: Ipv4Addr::new(169, 254, 1, 2),
                    broadcast: Ipv4Addr::new(169, 254, 255, 255),
                    link_class: LinkClass::Wifi,
                    link_speed_mbps: 866,
                },
                adapter_name: "wifi-ll".into(),
                description: "wifi-ll".into(),
                is_link_local: true,
            },
        ];
        assert!(select_matching_local_cluster_iface_from(
            &only_bad,
            Some("100.64.5.2".parse().unwrap()),
            ClusterTransportMode::Auto
        )
        .is_none());
    }
}
