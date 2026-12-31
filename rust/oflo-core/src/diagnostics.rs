//! Structured diagnostic error codes (`OFLO_ERR_*`) and actionable remediation hints
//! shared across the Oflo cluster control plane, node daemon, router, and RPC layer.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Machine-readable diagnostic error codes emitted in HTTP/JSON and RPC error payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OfloErrorCode {
    EngineUnavailable,
    EngineSpawnFailed,
    PortSquatter,
    StalePid,
    WatchdogOpen,
    ConfigCorrupt,
    AuthRequired,
    AuthInvalid,
    ForbiddenPeer,
    ClusterConflict,
    PairingFailed,
    RpcDisconnected,
    RpcTimeout,
    RpcStaleEpoch,
    BadRequest,
    Internal,
}

impl OfloErrorCode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EngineUnavailable => "OFLO_ERR_ENGINE_UNAVAILABLE",
            Self::EngineSpawnFailed => "OFLO_ERR_ENGINE_SPAWN_FAILED",
            Self::PortSquatter => "OFLO_ERR_PORT_SQUATTER",
            Self::StalePid => "OFLO_ERR_STALE_PID",
            Self::WatchdogOpen => "OFLO_ERR_WATCHDOG_OPEN",
            Self::ConfigCorrupt => "OFLO_ERR_CONFIG_CORRUPT",
            Self::AuthRequired => "OFLO_ERR_AUTH_REQUIRED",
            Self::AuthInvalid => "OFLO_ERR_AUTH_INVALID",
            Self::ForbiddenPeer => "OFLO_ERR_FORBIDDEN_PEER",
            Self::ClusterConflict => "OFLO_ERR_CLUSTER_CONFLICT",
            Self::PairingFailed => "OFLO_ERR_PAIRING_FAILED",
            Self::RpcDisconnected => "OFLO_ERR_RPC_DISCONNECTED",
            Self::RpcTimeout => "OFLO_ERR_RPC_TIMEOUT",
            Self::RpcStaleEpoch => "OFLO_ERR_RPC_STALE_EPOCH",
            Self::BadRequest => "OFLO_ERR_BAD_REQUEST",
            Self::Internal => "OFLO_ERR_INTERNAL",
        }
    }

    #[inline]
    pub const fn default_hint(self) -> &'static str {
        match self {
            Self::EngineUnavailable => {
                "Wait a few seconds for oflo-engine to finish loading or restart the local engine stack via Oflo."
            }
            Self::EngineSpawnFailed => {
                "Verify the oflo-engine/jstack-router/oflo-rpc binary exists, check state logs, and ensure required GPU/DLL dependencies are present."
            }
            Self::PortSquatter => {
                "Stop the external process occupying the required port or reconfigure the port in engine-config.json."
            }
            Self::StalePid => {
                "Remove the stale *.pid file in the Oflo state directory and retry starting the service."
            }
            Self::WatchdogOpen => {
                "Repeated crashes tripped the self-healing circuit breaker; inspect service logs before the cooldown probe retries automatically."
            }
            Self::ConfigCorrupt => {
                "Corrupt JSON was quarantined to *.corrupt.<ts> and recovered automatically; review your settings if defaults were restored."
            }
            Self::AuthRequired => {
                "Provide a valid `Authorization: Bearer <token>` header using the paired host or cluster token."
            }
            Self::AuthInvalid => {
                "Re-pair this node with the Coordinator using a fresh 6-digit PIN so bearer tokens match."
            }
            Self::ForbiddenPeer => {
                "Connect over a private RFC1918 LAN, loopback, or wired Ethernet Direct (169.254.0.0/16) interface; Tailscale/public IPs are blocked."
            }
            Self::ClusterConflict => {
                "Wait for the active cluster run or lease transition to settle, then retry with the latest cluster epoch."
            }
            Self::PairingFailed => {
                "Confirm the Coordinator daemon (:11435/:11438) is reachable on the LAN and generate a new 6-digit pairing PIN."
            }
            Self::RpcDisconnected => {
                "Verify the remote oflo-rpc worker is online and check the LAN/Ethernet cable; the client will reconnect on the next epoch."
            }
            Self::RpcTimeout => {
                "Remote oflo-rpc worker did not respond before the socket timeout; check network congestion or worker GPU load."
            }
            Self::RpcStaleEpoch => {
                "Advance the client cluster_epoch to match the server's current lease epoch and retry."
            }
            Self::BadRequest => {
                "Check the request JSON schema and required parameters before retrying."
            }
            Self::Internal => {
                "Inspect the Oflo daemon logs for the underlying I/O or system error and retry."
            }
        }
    }

    #[inline]
    pub const fn default_retryable(self) -> bool {
        matches!(
            self,
            Self::EngineUnavailable
                | Self::WatchdogOpen
                | Self::ClusterConflict
                | Self::RpcDisconnected
                | Self::RpcTimeout
                | Self::RpcStaleEpoch
        )
    }
}

/// Structured diagnostic error payload with `OFLO_ERR_*` code and remediation hint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloDiagnosticError {
    pub error_code: String,
    pub error: String,
    pub message: String,
    pub hint: String,
    pub retryable: bool,
}

impl OfloDiagnosticError {
    pub fn new(
        code: OfloErrorCode,
        error_key: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            error_code: code.as_str().to_string(),
            error: error_key.into(),
            message: message.into(),
            hint: code.default_hint().to_string(),
            retryable: code.default_retryable(),
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = hint.into();
        self
    }

    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    /// Formats a backward-compatible JSON body containing both legacy `"error"` and new
    /// `"errorCode"` (`OFLO_ERR_*`) + `"hint"` + `"retryable"` fields.
    pub fn to_http_json(&self) -> Value {
        json!({
            "ok": false,
            "error": self.error,
            "errorCode": self.error_code,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_error_codes_have_oflo_prefix_and_actionable_hints() {
        let all = [
            OfloErrorCode::EngineUnavailable,
            OfloErrorCode::EngineSpawnFailed,
            OfloErrorCode::PortSquatter,
            OfloErrorCode::StalePid,
            OfloErrorCode::WatchdogOpen,
            OfloErrorCode::ConfigCorrupt,
            OfloErrorCode::AuthRequired,
            OfloErrorCode::AuthInvalid,
            OfloErrorCode::ForbiddenPeer,
            OfloErrorCode::ClusterConflict,
            OfloErrorCode::PairingFailed,
            OfloErrorCode::RpcDisconnected,
            OfloErrorCode::RpcTimeout,
            OfloErrorCode::RpcStaleEpoch,
            OfloErrorCode::BadRequest,
            OfloErrorCode::Internal,
        ];
        for code in all {
            assert!(
                code.as_str().starts_with("OFLO_ERR_"),
                "expected OFLO_ERR_ prefix for {code:?}"
            );
            assert!(
                !code.default_hint().trim().is_empty(),
                "expected non-empty hint for {code:?}"
            );
        }
    }

    #[test]
    fn http_json_preserves_legacy_error_and_emits_structured_fields() {
        let diag = OfloDiagnosticError::new(
            OfloErrorCode::PortSquatter,
            "port_in_use",
            "Port 11436 is held by postgres.exe (PID 4242)",
        )
        .with_hint("Stop PID 4242 or change enginePort in engine-config.json.");

        let v = diag.to_http_json();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "port_in_use");
        assert_eq!(v["errorCode"], "OFLO_ERR_PORT_SQUATTER");
        assert!(v["hint"].as_str().unwrap().contains("4242"));
        assert_eq!(v["retryable"], false);
    }
}
