"""Security primitives: 256-bit tokens, constant-time HMAC-SHA256, and LAN allowlists."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

TOKEN_NUM_BYTES = 32
TOKEN_MIN_CHARS = 32
DEFAULT_TOKEN_ENV_VAR = "OFLO_CLUSTER_TOKEN"
LEGACY_TOKEN_ENV_VARS: tuple[str, ...] = ("OFLO_CLUSTER_TOKEN", "OFLO_TRAIN_TOKEN")
DEFAULT_TOKEN_FILE_ENV_VAR = "OFLO_CLUSTER_TOKEN_FILE"
LEGACY_TOKEN_FILE_ENV_VARS: tuple[str, ...] = (
    "OFLO_CLUSTER_TOKEN_FILE",
    "OFLO_TRAIN_TOKEN_FILE",
)

HANDSHAKE_MAGIC = b"OFH1"
HANDSHAKE_VERSION = 1
HANDSHAKE_SIZE = 64
HANDSHAKE_HEADER_STRUCT = struct.Struct("!4sHHII16s")  # 32 bytes
HANDSHAKE_HMAC_SIZE = 32

ROLE_CLIENT = 0
ROLE_SERVER = 1

# Strict private/local IPv4 allowlist: RFC1918 + 127.0.0.0/8 + 169.254.0.0/16.
ALLOWED_PRIVATE_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
)

# Container / hypervisor default bridge CIDRs that are not routable across peer PCs.
CONTAINER_BRIDGE_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("172.17.0.0/16"),  # Docker default docker0 bridge
    ipaddress.ip_network("192.168.122.0/24"),  # libvirt virbr0 default bridge
)

_CONTAINER_BRIDGE_NIC_RE = re.compile(
    r"(?:"
    r"^(?:docker\d*|br-[0-9a-f]+|veth[\w-]*|cni\d*|flannel[\w.-]*|podman\d*"
    r"|virbr\d*|lxcbr\d*|kube-[\w-]*|cali[\w-]*|cilium[\w-]*|wsl[\w-]*"
    r"|tailscale\d*|wg\d*|utun\d*|tun\d*|tap\d*|zt[\w]*|vboxnet\d*|vmnet\d*|lo)$"
    r"|vethernet\b|hyper-?v\b|loopback\b|pseudo-interface|bluetooth|wireguard|openvpn|tailscale|zerotier|hamachi|teredo|isatap|wintun"
    r")",
    re.IGNORECASE,
)

_WIFI_NIC_RE = re.compile(r"(?:wi-?fi|wlan|wl[psx]\d|wireless|airport|en0\b)", re.IGNORECASE)


class SecurityError(ValueError):
    """Base error for authentication, token, and network boundary violations."""


class HandshakeAuthError(SecurityError):
    """Raised when binary TCP or HTTP HMAC-SHA256 authentication fails."""


class InvalidEndpointError(SecurityError):
    """Raised when an advertised endpoint IP is non-private or a container bridge."""


@dataclass(frozen=True)
class HandshakePayload:
    """Decoded 64-byte mutual HMAC-SHA256 TCP handshake packet."""

    version: int
    role: int
    flags: int
    peer_rank: int
    timestamp: int
    nonce: bytes


def generate_cluster_token() -> str:
    """Generate a 256-bit CSPRNG cluster token encoded as 64 lowercase hex chars."""
    return secrets.token_hex(TOKEN_NUM_BYTES)


def validate_token_format(token: str) -> str:
    """Validate token entropy/format without echoing the secret on failure."""
    if not isinstance(token, str):
        raise SecurityError("Cluster token must be a string.")
    cleaned = token.strip()
    if len(cleaned) < TOKEN_MIN_CHARS:
        raise SecurityError(
            f"Cluster token must be at least {TOKEN_MIN_CHARS} characters (256-bit recommended)."
        )
    if any(ch.isspace() or ord(ch) < 33 or ord(ch) > 126 for ch in cleaned):
        raise SecurityError("Cluster token contains invalid whitespace or non-ASCII characters.")
    return cleaned


def _parse_token_file_content(raw: str, env_keys: tuple[str, ...]) -> str:
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" in stripped:
            key, _, val = stripped.partition("=")
            if key.strip() in env_keys:
                return val.strip().strip('"').strip("'")
            continue
        return stripped
    raise SecurityError("Token file did not contain a cluster token.")


def load_cluster_token(
    *,
    token_file: str | Path | None = None,
    read_stdin: bool = False,
    token_env_var: str = DEFAULT_TOKEN_ENV_VAR,
    token_file_env_var: str = DEFAULT_TOKEN_FILE_ENV_VAR,
) -> str:
    """Load cluster token from env-file, stdin, or environment (never CLI argv)."""
    env_keys = tuple(dict.fromkeys((token_env_var, *LEGACY_TOKEN_ENV_VARS)))
    file_env_keys = tuple(dict.fromkeys((token_file_env_var, *LEGACY_TOKEN_FILE_ENV_VARS)))

    file_candidate: str | Path | None = token_file
    if not file_candidate:
        for fvar in file_env_keys:
            if os.environ.get(fvar):
                file_candidate = os.environ[fvar]
                break
    if file_candidate:
        path = Path(file_candidate)
        if not path.is_file():
            raise SecurityError(f"Cluster token file not found: {path}")
        raw = path.read_text(encoding="utf-8")
        return validate_token_format(_parse_token_file_content(raw, env_keys))

    if read_stdin:
        line = sys.stdin.readline()
        if not line:
            raise SecurityError("Expected cluster token on stdin, received EOF.")
        return validate_token_format(_parse_token_file_content(line, env_keys))

    for evar in env_keys:
        env_val = os.environ.get(evar)
        if env_val:
            return validate_token_format(env_val)

    raise SecurityError(
        f"No cluster token provided. Set {token_file_env_var}, pass a token env-file, "
        f"pipe via stdin, or set {token_env_var}."
    )


def write_token_env_file(path: str | Path, token: str, env_key: str = DEFAULT_TOKEN_ENV_VAR) -> Path:
    """Write a cluster token env-file with restrictive owner-only permissions."""
    validated = validate_token_format(token)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{env_key}={validated}\n", encoding="utf-8")
    try:
        os.chmod(out, 0o600)
    except OSError:
        pass
    return out


def compute_hmac(token: str, message: bytes) -> bytes:
    """Compute raw 32-byte HMAC-SHA256."""
    key = validate_token_format(token).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).digest()


def verify_hmac(token: str, message: bytes, signature: bytes) -> bool:
    """Constant-time HMAC-SHA256 verification."""
    if not isinstance(signature, (bytes, bytearray)) or len(signature) != HANDSHAKE_HMAC_SIZE:
        return False
    expected = compute_hmac(token, message)
    return hmac.compare_digest(expected, bytes(signature))


def verify_bearer_token(expected_token: str, authorization_header: str | None) -> bool:
    """Constant-time validation of an `Authorization: Bearer <token>` header."""
    if not authorization_header:
        return False
    scheme, _, provided = authorization_header.strip().partition(" ")
    if scheme.lower() != "bearer" or not provided:
        return False
    try:
        exp = validate_token_format(expected_token)
    except SecurityError:
        return False
    return hmac.compare_digest(exp.encode("utf-8"), provided.strip().encode("utf-8"))


def _canonical_http_message(
    method: str, path: str, body: bytes, timestamp: str, nonce: str
) -> bytes:
    body_sha = hashlib.sha256(body).hexdigest()
    return f"{method.upper()}\n{path}\n{timestamp}\n{nonce}\n{body_sha}".encode("utf-8")


def sign_http_request(
    token: str,
    method: str,
    path: str,
    body: bytes = b"",
    *,
    timestamp: int | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    """Generate HMAC-SHA256 authentication headers for control-plane HTTP requests."""
    ts_str = str(int(time.time()) if timestamp is None else int(timestamp))
    nonce_str = secrets.token_hex(16) if nonce is None else nonce
    msg = _canonical_http_message(method, path, body, ts_str, nonce_str)
    sig_hex = compute_hmac(token, msg).hex()
    return {
        "X-Oflo-Timestamp": ts_str,
        "X-Oflo-Nonce": nonce_str,
        "X-Oflo-Signature": sig_hex,
    }


def verify_http_request(
    token: str,
    method: str,
    path: str,
    body: bytes,
    headers: Mapping[str, str],
    *,
    max_skew_sec: int = 300,
    now: float | None = None,
) -> tuple[bool, str]:
    """Verify HMAC-SHA256 signed HTTP request headers in constant time."""
    lowered = {k.lower(): v for k, v in headers.items()}
    ts_str = lowered.get("x-oflo-timestamp", "").strip()
    nonce_str = lowered.get("x-oflo-nonce", "").strip()
    sig_hex = lowered.get("x-oflo-signature", "").strip()

    if not ts_str or not nonce_str or not sig_hex:
        return False, "Missing X-Oflo-Timestamp, X-Oflo-Nonce, or X-Oflo-Signature header."

    try:
        ts_val = int(ts_str)
    except ValueError:
        return False, "Invalid X-Oflo-Timestamp header."

    current_ts = time.time() if now is None else now
    if abs(current_ts - ts_val) > max_skew_sec:
        return False, f"Timestamp skew exceeds {max_skew_sec}s window."

    try:
        provided_sig = bytes.fromhex(sig_hex)
    except ValueError:
        return False, "Malformed hex signature."

    msg = _canonical_http_message(method, path, body, ts_str, nonce_str)
    if not verify_hmac(token, msg, provided_sig):
        return False, "HMAC-SHA256 signature mismatch."
    return True, "ok"


def build_tcp_handshake(
    token: str,
    *,
    role: int,
    peer_rank: int,
    flags: int = 0,
    nonce: bytes | None = None,
    challenge_nonce: bytes | None = None,
    timestamp: int | None = None,
) -> bytes:
    """Build a fixed 64-byte authenticated binary TCP handshake packet."""
    if role not in (ROLE_CLIENT, ROLE_SERVER):
        raise SecurityError(f"Invalid handshake role: {role}")
    pkt_nonce = os.urandom(16) if nonce is None else bytes(nonce)
    if len(pkt_nonce) != 16:
        raise SecurityError("Handshake nonce must be exactly 16 bytes.")
    ts = int(time.time()) & 0xFFFFFFFF if timestamp is None else int(timestamp) & 0xFFFFFFFF
    role_and_flags = ((flags & 0x7FFF) << 1) | (role & 0x1)
    header = HANDSHAKE_HEADER_STRUCT.pack(
        HANDSHAKE_MAGIC,
        HANDSHAKE_VERSION,
        role_and_flags,
        peer_rank & 0xFFFFFFFF,
        ts,
        pkt_nonce,
    )
    mac_input = header + (bytes(challenge_nonce) if challenge_nonce is not None else b"")
    mac = compute_hmac(token, mac_input)
    packet = header + mac
    assert len(packet) == HANDSHAKE_SIZE
    return packet


def verify_tcp_handshake(
    token: str,
    packet: bytes,
    *,
    expected_role: int | None = None,
    challenge_nonce: bytes | None = None,
    max_skew_sec: int = 300,
    now: float | None = None,
) -> HandshakePayload:
    """Verify a 64-byte binary TCP handshake packet in constant time."""
    if len(packet) != HANDSHAKE_SIZE:
        raise HandshakeAuthError(
            f"Expected {HANDSHAKE_SIZE}-byte handshake, got {len(packet)} bytes."
        )
    header = packet[:32]
    mac = packet[32:]
    magic, version, role_and_flags, peer_rank, ts, pkt_nonce = HANDSHAKE_HEADER_STRUCT.unpack(
        header
    )
    if magic != HANDSHAKE_MAGIC:
        raise HandshakeAuthError("Invalid handshake magic.")
    if version != HANDSHAKE_VERSION:
        raise HandshakeAuthError(f"Unsupported handshake version {version}.")

    role = role_and_flags & 0x1
    flags = (role_and_flags >> 1) & 0x7FFF
    if expected_role is not None and role != expected_role:
        raise HandshakeAuthError(f"Unexpected handshake role {role} (expected {expected_role}).")

    current_ts = int(time.time()) if now is None else int(now)
    if max_skew_sec > 0 and abs(current_ts - ts) > max_skew_sec:
        raise HandshakeAuthError(f"Handshake timestamp skew exceeds {max_skew_sec}s.")

    mac_input = header + (bytes(challenge_nonce) if challenge_nonce is not None else b"")
    if not verify_hmac(token, mac_input, mac):
        raise HandshakeAuthError("TCP handshake HMAC-SHA256 verification failed.")

    return HandshakePayload(
        version=version,
        role=role,
        flags=flags,
        peer_rank=peer_rank,
        timestamp=ts,
        nonce=pkt_nonce,
    )


def is_container_bridge_nic(nic_name: str | None) -> bool:
    """Return True if the interface name indicates a container, hypervisor, or VPN bridge."""
    if not nic_name:
        return False
    return bool(_CONTAINER_BRIDGE_NIC_RE.match(nic_name.strip()))


def is_container_bridge_ip(ip_str: str, nic_name: str | None = None) -> bool:
    """Return True if an IP or interface belongs to a local container/hypervisor bridge."""
    if is_container_bridge_nic(nic_name):
        return True
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    if not isinstance(addr, ipaddress.IPv4Address):
        return False
    return any(addr in net for net in CONTAINER_BRIDGE_NETWORKS)


def is_private_lan_ip(ip_str: str) -> bool:
    """Return True iff ip_str is inside RFC1918, 127.0.0.0/8, or 169.254.0.0/16."""
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    if not isinstance(addr, ipaddress.IPv4Address):
        return False
    if addr.is_unspecified or addr.is_multicast:
        return False
    return any(addr in net for net in ALLOWED_PRIVATE_NETWORKS)


def parse_http_endpoint(raw: str) -> tuple[str, int | None]:
    """Extract ``(host, optional_port)`` from an IP, ``host:port``, or ``http(s)://`` URL.

    Handles uppercase schemes, trailing paths, bracketed IPv6, and pasted readout
    suffixes such as ``192.168.1.10:11435 (Ethernet · 2.5 Gbps)``.
    """
    text = (raw or "").strip()
    if not text:
        raise InvalidEndpointError("Empty coordinator endpoint.")
    lowered = text.lower()
    for prefix in ("http://", "https://", "ofrp://"):
        if lowered.startswith(prefix):
            text = text[len(prefix) :]
            lowered = text.lower()
            break
    for sep in ("/", " ", "\t", "\r", "\n", "("):
        cut = text.find(sep)
        if cut >= 0:
            text = text[:cut]
    text = text.strip().rstrip("/")
    if not text:
        raise InvalidEndpointError(f"Missing host in coordinator endpoint {raw!r}.")

    host: str
    port: int | None = None
    if text.startswith("["):
        close = text.find("]")
        if close < 0:
            raise InvalidEndpointError(f"Unclosed IPv6 bracket in {raw!r}.")
        host = text[1:close]
        tail = text[close + 1 :]
        if tail:
            if not tail.startswith(":"):
                raise InvalidEndpointError(f"Invalid port separator in {raw!r}.")
            try:
                parsed_port = int(tail[1:])
            except ValueError as exc:
                raise InvalidEndpointError(f"Invalid port in {raw!r}.") from exc
            if not 1 <= parsed_port <= 65535:
                raise InvalidEndpointError(f"Port out of range in {raw!r}.")
            port = parsed_port
    elif text.count(":") == 1:
        host, port_s = text.rsplit(":", 1)
        try:
            parsed_port = int(port_s)
        except ValueError:
            host, port = text, None
        else:
            if 1 <= parsed_port <= 65535:
                port = parsed_port
            else:
                raise InvalidEndpointError(f"Port out of range in {raw!r}.")
    else:
        host = text

    host = host.strip().strip("[]")
    if host.lower() == "localhost":
        host = "127.0.0.1"
    if not host:
        raise InvalidEndpointError(f"Missing host in coordinator endpoint {raw!r}.")
    return host, port


def validate_private_lan_ip(
    ip_str: str,
    nic_name: str | None = None,
    *,
    reject_bridge: bool = True,
) -> str:
    """Validate that an endpoint IP is on the private LAN allowlist and not a container bridge."""
    try:
        cleaned, _ = parse_http_endpoint(ip_str)
    except InvalidEndpointError:
        cleaned = ip_str.strip()
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise InvalidEndpointError(f"Invalid IP address: {ip_str!r}") from exc

    if not isinstance(addr, ipaddress.IPv4Address):
        raise InvalidEndpointError(
            f"Endpoint {cleaned} rejected: only IPv4 RFC1918, 127/8, and 169.254/16 are allowed."
        )

    if not any(addr in net for net in ALLOWED_PRIVATE_NETWORKS):
        raise InvalidEndpointError(
            f"Endpoint {cleaned} rejected: address is outside allowed private LAN CIDRs "
            "(10/8, 172.16/12, 192.168/16, 127/8, 169.254/16)."
        )

    if reject_bridge and is_container_bridge_ip(cleaned, nic_name):
        nic_note = f" on interface {nic_name!r}" if nic_name else ""
        raise InvalidEndpointError(
            f"Endpoint {cleaned}{nic_note} rejected: container/hypervisor bridge address."
        )

    return str(addr)


def classify_link_class(
    ip_str: str,
    nic_name: str = "",
    *,
    link_speed_mbps: float | None = None,
    is_wifi: bool = False,
) -> Literal["direct_ethernet", "lan_ethernet", "wifi"]:
    """Classify a validated private LAN interface into direct_ethernet, lan_ethernet, or wifi."""
    if is_wifi or (nic_name and _WIFI_NIC_RE.search(nic_name)):
        return "wifi"
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return "lan_ethernet"
    if isinstance(addr, ipaddress.IPv4Address) and (
        addr in ipaddress.ip_network("169.254.0.0/16")
        or addr in ipaddress.ip_network("192.168.137.0/24")
    ):
        return "direct_ethernet"
    if link_speed_mbps is not None and link_speed_mbps >= 2000.0:
        return "direct_ethernet"
    return "lan_ethernet"


__all__ = [
    "TOKEN_NUM_BYTES",
    "TOKEN_MIN_CHARS",
    "DEFAULT_TOKEN_ENV_VAR",
    "DEFAULT_TOKEN_FILE_ENV_VAR",
    "HANDSHAKE_MAGIC",
    "HANDSHAKE_VERSION",
    "HANDSHAKE_SIZE",
    "ROLE_CLIENT",
    "ROLE_SERVER",
    "ALLOWED_PRIVATE_NETWORKS",
    "CONTAINER_BRIDGE_NETWORKS",
    "SecurityError",
    "HandshakeAuthError",
    "InvalidEndpointError",
    "HandshakePayload",
    "generate_cluster_token",
    "validate_token_format",
    "load_cluster_token",
    "write_token_env_file",
    "compute_hmac",
    "verify_hmac",
    "verify_bearer_token",
    "sign_http_request",
    "verify_http_request",
    "build_tcp_handshake",
    "verify_tcp_handshake",
    "is_container_bridge_nic",
    "is_container_bridge_ip",
    "is_private_lan_ip",
    "validate_private_lan_ip",
    "classify_link_class",
]
