//! Shared, pre-tuned `reqwest::Client` singletons for LAN and local inference calls.
//!
//! All clients disable system proxy/WPAD auto-detection (`no_proxy()`), enable `TCP_NODELAY`,
//! and maintain 90s keep-alive connection pools so prompts and cluster control calls skip
//! cold TCP handshakes and Windows proxy stalls.

use std::sync::OnceLock;
use std::time::Duration;

static FAST_LAN_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
static LOOPBACK_HEALTH_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
static INFERENCE_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// Fast LAN/loopback client with 500ms connect timeout for health probes, RPC control,
/// and cluster heartbeats.
pub fn fast_lan_client() -> &'static reqwest::Client {
    FAST_LAN_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(500))
            .timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(16)
            .http1_only()
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .no_proxy()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Ultra-fast loopback health probe client (100ms connect timeout) avoiding Windows
/// 500ms-2000ms SYN retry stalls when polling booting local servers.
pub fn loopback_health_client() -> &'static reqwest::Client {
    LOOPBACK_HEALTH_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(120))
            .timeout(Duration::from_millis(900))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(6)
            .http1_only()
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .no_proxy()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Long-lived streaming inference client with 3s connect timeout, no overall request timeout,
/// and 32 pooled keep-alive sockets per host.
pub fn inference_client() -> &'static reqwest::Client {
    INFERENCE_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(32)
            .http1_only()
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .no_proxy()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Stale keep-alive / connect failures that are safe to retry once before giving up.
pub fn is_retryable_connect_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_request()
}
