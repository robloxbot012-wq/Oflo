"""Control-plane HTTP client with multi-homed link auto-upgrade and 1 Hz telemetry heartbeat."""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from oflo_train.schemas import (
    AdvertisedEndpoint,
    ClusterPlan,
    DiagnosticError,
    LinkClass,
    ModelParityDigest,
    NodeCapability,
    NodeTelemetry,
)
from oflo_train.security import sign_http_request, validate_private_lan_ip, validate_token_format

_LINK_PRIORITY: dict[LinkClass, int] = {
    "direct_ethernet": 3,
    "lan_ethernet": 2,
    "wifi": 1,
}


class ControlClientError(RuntimeError):
    """Raised when an HTTP control-plane RPC fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class LinkProbeMetrics:
    """Measured pairwise RTT and sustained goodput to the coordinator."""

    endpoint_ip: str
    control_port: int
    link_class: LinkClass
    rtt_ms: float
    goodput_mbps: float


def rank_endpoints(endpoints: Sequence[AdvertisedEndpoint]) -> list[AdvertisedEndpoint]:
    """Order candidate coordinator endpoints: direct_ethernet > lan_ethernet > wifi, fastest first."""
    return sorted(
        endpoints,
        key=lambda ep: (
            _LINK_PRIORITY.get(ep.link_class, 0),
            ep.link_speed_mbps,
            -(ep.rtt_ms if ep.rtt_ms is not None else 9999.0),
        ),
        reverse=True,
    )


class ControlClient:
    """HMAC-authenticated control-plane client supporting multi-homed auto-upgrade and 1 Hz heartbeats."""

    def __init__(
        self,
        *,
        token: str,
        node_id: str,
        endpoints: Sequence[AdvertisedEndpoint],
        timeout_sec: float = 30.0,
    ) -> None:
        if not endpoints:
            raise ValueError("ControlClient requires at least one AdvertisedEndpoint.")
        self._token = validate_token_format(token)
        self._node_id = node_id
        self._candidates: list[AdvertisedEndpoint] = rank_endpoints(endpoints)
        for ep in self._candidates:
            validate_private_lan_ip(ep.ip, ep.nic_name, reject_bridge=True)
        self._timeout = float(timeout_sec)

        self._ep_lock = threading.RLock()
        self._active: AdvertisedEndpoint = self._candidates[0]

        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._upgrade_count: int = 0

    @property
    def active_endpoint(self) -> AdvertisedEndpoint:
        with self._ep_lock:
            return self._active

    @property
    def upgrade_count(self) -> int:
        with self._ep_lock:
            return self._upgrade_count

    def _raw_request(
        self,
        endpoint: AdvertisedEndpoint,
        method: str,
        path: str,
        body: bytes = b"",
        *,
        signed: bool = True,
        content_type: str = "application/json",
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers: dict[str, str] = {"Connection": "close"}
        if body:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        if signed:
            headers.update(sign_http_request(self._token, method, path, body))
        conn = http.client.HTTPConnection(
            endpoint.ip,
            endpoint.port,
            timeout=self._timeout if timeout is None else float(timeout),
        )
        try:
            conn.request(method, path, body=body if body else None, headers=headers)
            resp = conn.getresponse()
            resp_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, resp_body
        finally:
            conn.close()

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        signed: bool = True,
        timeout: float | None = None,
        endpoint: AdvertisedEndpoint | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else b""
        ep = endpoint or self.active_endpoint
        try:
            status, _headers, raw = self._raw_request(
                ep, method, path, body, signed=signed, timeout=timeout
            )
        except OSError as exc:
            raise ControlClientError(f"Control request {method} {path} to {ep.ip}:{ep.port} failed: {exc}") from exc

        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ControlClientError(
                f"Malformed JSON from {ep.ip}:{ep.port} ({status}): {exc}",
                status_code=status,
            ) from exc

        if status >= 400:
            raise ControlClientError(
                f"Control RPC {method} {path} rejected ({status}): {parsed.get('error') or parsed.get('message') or raw!r}",
                status_code=status,
            )
        return parsed

    def select_best_endpoint(self, *, probe_timeout_sec: float = 2.0) -> AdvertisedEndpoint:
        """Probe all candidate coordinator links in priority order and select the fastest reachable one."""
        errors: list[str] = []
        for candidate in self._candidates:
            try:
                status, _, _ = self._raw_request(
                    candidate,
                    "POST",
                    "/v1/probe/echo",
                    b"ping",
                    signed=True,
                    content_type="application/octet-stream",
                    timeout=probe_timeout_sec,
                )
                if status == 200:
                    with self._ep_lock:
                        if candidate != self._active and _LINK_PRIORITY[candidate.link_class] > _LINK_PRIORITY[self._active.link_class]:
                            self._upgrade_count += 1
                        self._active = candidate
                    return candidate
                errors.append(f"{candidate.ip}:{candidate.port} -> HTTP {status}")
            except OSError as exc:
                errors.append(f"{candidate.ip}:{candidate.port} -> {exc}")
        raise ControlClientError(
            "No reachable authenticated coordinator endpoint found: " + "; ".join(errors)
        )

    def try_upgrade_endpoint(self, *, probe_timeout_sec: float = 1.0) -> bool:
        """Automatically upgrade to a higher-priority link (e.g. wifi -> direct_ethernet) when reachable."""
        current = self.active_endpoint
        current_prio = _LINK_PRIORITY.get(current.link_class, 0)
        for candidate in self._candidates:
            cand_prio = _LINK_PRIORITY.get(candidate.link_class, 0)
            if cand_prio < current_prio:
                break
            if candidate == current:
                return False
            if cand_prio == current_prio and candidate.link_speed_mbps <= current.link_speed_mbps:
                continue
            try:
                status, _, _ = self._raw_request(
                    candidate,
                    "POST",
                    "/v1/probe/echo",
                    b"upgrade-ping",
                    signed=True,
                    content_type="application/octet-stream",
                    timeout=probe_timeout_sec,
                )
                if status == 200:
                    with self._ep_lock:
                        self._active = candidate
                        self._upgrade_count += 1
                    return True
            except OSError:
                continue
        return False

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/health", signed=False)

    def register(self, capability: NodeCapability) -> dict[str, Any]:
        return self._request_json("POST", "/v1/register", capability.model_dump(mode="json"))

    def send_heartbeat(self, telemetry: NodeTelemetry) -> dict[str, Any]:
        return self._request_json("POST", "/v1/heartbeat", telemetry.model_dump(mode="json"))

    def wait_barrier(
        self,
        barrier_id: str,
        *,
        expected_participants: int | None = None,
        timeout_sec: float = 60.0,
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/v1/barrier",
            {
                "barrier_id": barrier_id,
                "node_id": self._node_id,
                "expected_participants": expected_participants,
                "timeout_sec": timeout_sec,
            },
            timeout=timeout_sec + 5.0,
        )

    def allreduce_scalar_f64(
        self,
        reduce_id: str,
        value: float,
        *,
        op: str = "sum",
        expected_participants: int | None = None,
        timeout_sec: float = 60.0,
    ) -> float:
        resp = self._request_json(
            "POST",
            "/v1/allreduce_f64",
            {
                "reduce_id": reduce_id,
                "node_id": self._node_id,
                "value": float(value),
                "op": op,
                "expected_participants": expected_participants,
                "timeout_sec": timeout_sec,
            },
            timeout=timeout_sec + 5.0,
        )
        return float(resp["value"])

    def submit_parity(self, digest: ModelParityDigest) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/v1/parity",
            {"node_id": self._node_id, "digest": digest.model_dump(mode="json")},
        )

    def fetch_plan(self) -> ClusterPlan:
        resp = self._request_json("GET", "/v1/plan")
        return ClusterPlan.model_validate(resp["plan"])

    def fetch_nodes(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/nodes")

    def report_error(self, error: DiagnosticError) -> dict[str, Any]:
        return self._request_json("POST", "/v1/error", error.model_dump(mode="json"))

    def request_stop(self) -> dict[str, Any]:
        return self._request_json("POST", "/v1/stop", {})

    def probe_rtt_and_goodput(
        self,
        *,
        num_pings: int = 5,
        payload_bytes: int = 16 * 1024 * 1024,
    ) -> LinkProbeMetrics:
        """Measure pairwise median RTT (ms) and upload goodput (Mbps) against active endpoint."""
        ep = self.active_endpoint
        rtts_ms: list[float] = []
        for _ in range(max(1, num_pings)):
            t0 = time.perf_counter()
            status, _, _ = self._raw_request(
                ep,
                "POST",
                "/v1/probe/echo",
                b"rtt-probe",
                signed=True,
                content_type="application/octet-stream",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200:
                raise ControlClientError(f"RTT probe failed with HTTP {status}.", status_code=status)
            rtts_ms.append(dt_ms)

        rtts_ms.sort()
        median_rtt_ms = rtts_ms[len(rtts_ms) // 2]

        payload = b"\x5A" * max(1024, int(payload_bytes))
        t0 = time.perf_counter()
        status, _, raw = self._raw_request(
            ep,
            "POST",
            "/v1/probe/echo",
            payload,
            signed=True,
            content_type="application/octet-stream",
            timeout=max(30.0, self._timeout),
        )
        elapsed_sec = max(1e-6, time.perf_counter() - t0)
        if status != 200:
            raise ControlClientError(f"Goodput probe failed with HTTP {status}.", status_code=status)
        parsed = json.loads(raw.decode("utf-8"))
        if int(parsed.get("bytes_received", -1)) != len(payload):
            raise ControlClientError("Goodput probe byte count mismatch.")
        goodput_mbps = (len(payload) * 8.0) / (elapsed_sec * 1_000_000.0)

        return LinkProbeMetrics(
            endpoint_ip=ep.ip,
            control_port=ep.port,
            link_class=ep.link_class,
            rtt_ms=median_rtt_ms,
            goodput_mbps=goodput_mbps,
        )

    def download_artifact(self, relpath: str, dst_path: str | Path) -> tuple[Path, str]:
        """Download a read-only HF artifact from `/v1/artifacts/<relpath>` and verify SHA-256."""
        clean_rel = relpath.lstrip("/")
        path = f"/v1/artifacts/{clean_rel}"
        ep = self.active_endpoint
        status, headers, body = self._raw_request(ep, "GET", path, b"", signed=True)
        if status != 200:
            raise ControlClientError(
                f"Artifact download failed ({status}) for {relpath}: {body.decode('utf-8', errors='replace')}",
                status_code=status,
            )
        digest = hashlib.sha256(body).hexdigest()
        expected_sha = headers.get("x-oflo-sha256", "").strip().lower()
        if expected_sha and digest != expected_sha:
            raise ControlClientError(
                f"Artifact SHA-256 mismatch for {relpath}: got {digest}, expected {expected_sha}."
            )
        out = Path(dst_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(body)
        return out, digest

    def start_heartbeat_loop(
        self,
        telemetry_provider: Callable[[], NodeTelemetry],
        *,
        interval_sec: float = 1.0,
        on_abort: Callable[[], None] | None = None,
        auto_upgrade_every_n: int = 10,
    ) -> None:
        """Start 1 Hz background heartbeat thread piggybacking NodeTelemetry."""
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._hb_stop.clear()

        def _loop() -> None:
            tick = 0
            while not self._hb_stop.is_set():
                tick += 1
                try:
                    if auto_upgrade_every_n > 0 and tick % auto_upgrade_every_n == 0:
                        self.try_upgrade_endpoint()
                    tel = telemetry_provider()
                    resp = self.send_heartbeat(tel)
                    if resp.get("abort_requested") and on_abort is not None:
                        on_abort()
                except Exception:
                    try:
                        self.select_best_endpoint(probe_timeout_sec=1.5)
                    except Exception:
                        pass
                self._hb_stop.wait(max(0.05, float(interval_sec)))

        self._hb_thread = threading.Thread(
            target=_loop,
            name=f"oflo-ctrl-hb-{self._node_id}",
            daemon=True,
        )
        self._hb_thread.start()

    def stop_heartbeat_loop(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=3.0)
            self._hb_thread = None


__all__ = [
    "ControlClientError",
    "LinkProbeMetrics",
    "rank_endpoints",
    "ControlClient",
]
