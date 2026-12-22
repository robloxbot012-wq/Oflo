use std::net::{IpAddr, Ipv4Addr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalLanInterface {
    pub address: Ipv4Addr,
    pub broadcast: Ipv4Addr,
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

/// Permits loopback and RFC1918 private LAN; explicitly rejects Tailscale `100.64.0.0/10`,
/// APIPA link-local `169.254.0.0/16`, multicast, and all public IPv4/IPv6 addresses.
pub fn is_trusted_lan_or_loopback(ip: IpAddr) -> bool {
    let norm = normalize_ip(ip);
    if is_tailscale_cgnat(norm) {
        return false;
    }
    is_loopback(norm) || is_rfc1918_lan(norm)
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

/// Enumerates active local RFC1918 IPv4 network interfaces (skipping Loopback, Tunnel, Tailscale,
/// WireGuard, and ZeroTier adapters) together with their subnet broadcast addresses.
#[cfg(windows)]
pub fn get_local_rfc1918_interfaces() -> Vec<LocalLanInterface> {
    use windows_sys::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, NO_ERROR};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetAdaptersAddresses, GAA_FLAG_INCLUDE_PREFIX, IF_TYPE_SOFTWARE_LOOPBACK, IF_TYPE_TUNNEL,
        IP_ADAPTER_ADDRESSES_LH,
    };
    use windows_sys::Win32::Networking::WinSock::{AF_INET, SOCKADDR_IN};

    let mut results = Vec::new();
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
            let combined = format!("{desc} {name}").to_ascii_lowercase();
            let is_vpn = combined.contains("tailscale")
                || combined.contains("wireguard")
                || combined.contains("zerotier");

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
                            if is_rfc1918_lan(IpAddr::V4(ip)) {
                                let prefix_len = ua.OnLinkPrefixLength.min(32);
                                let mask: u32 = if prefix_len == 0 {
                                    0
                                } else {
                                    u32::MAX.checked_shl(32 - prefix_len as u32).unwrap_or(0)
                                };
                                let ip_u32 = u32::from_be_bytes(octets);
                                let bcast_u32 = ip_u32 | !mask;
                                let broadcast = Ipv4Addr::from(bcast_u32.to_be_bytes());
                                if !results.iter().any(|x: &LocalLanInterface| x.address == ip) {
                                    results.push(LocalLanInterface {
                                        address: ip,
                                        broadcast,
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

#[cfg(not(windows))]
pub fn get_local_rfc1918_interfaces() -> Vec<LocalLanInterface> {
    Vec::new()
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
    if let Some(ip) = remote_ip.map(normalize_ip) {
        if let IpAddr::V4(v4) = ip {
            let rb = v4.octets();
            if let Some(m) = ifaces.iter().find(|i| {
                let ab = i.address.octets();
                ab[0] == rb[0] && ab[1] == rb[1] && ab[2] == rb[2]
            }) {
                return m.address.to_string();
            }
            if let Some(m) = ifaces.iter().find(|i| {
                let ab = i.address.octets();
                ab[0] == rb[0] && ab[1] == rb[1]
            }) {
                return m.address.to_string();
            }
        }
    }
    ifaces[0].address.to_string()
}
