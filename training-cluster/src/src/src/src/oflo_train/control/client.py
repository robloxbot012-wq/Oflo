"""Control-plane HTTP client with multi-homed link auto-upgrade and 1 Hz telemetry heartbeat."""

from __future__ import annotations

import hashlib
import http.client
import json
import random
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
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
from oflo_train.security import (
    SecurityError,
    sign_http_request,
    validate_private_lan_ip,
    validate_token_format,
)

_LINK_PRIORITY: dict[LinkClass, int] = {
    "direct_ethernet": 4,
    "lan_ethernet": 3,
    "mixed_lan": 2,
    "wifi": 1,
}

_FAIL_FAST_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 405, 422})
_TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})
_STALE_CONN_ERRORS: tuple[type[BaseException], ...] = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)
_POOL_MAX_IDLE_PER_ENDPOINT = 4
_POOL_IDLE_TTL_SEC = 30.0
_MAX_PROBE_WORKERS = 8


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    open_until: float = 0.0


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
        pool_max_idle_per_endpoint: int = _POOL_MAX_IDLE_PER_ENDPOINT,
        pool_idle_ttl_sec: float = _POOL_IDLE_TTL_SEC,
        max_retries: int = 2,
        backoff_base_sec: float = 0.05,
        backoff_max_sec: float = 1.0,
        circuit_failure_threshold: int = 5,
        circuit_cooldown_sec: float = 10.0,
    ) -> None:
        if not endpoints:
            raise ValueError("ControlClient requires at least one AdvertisedEndpoint.")
        self._token = validate_token_format(token)
        self._node_id = node_id
        self._candidates: list[AdvertisedEndpoint] = rank_endpoints(endpoints)
        for ep in self._candidates:
            validate_private_lan_ip(ep.ip, ep.nic_name, reject_bridge=True)
        self._timeout = float(timeout_sec)

        self._pool_max_idle = max(1, int(pool_max_idle_per_endpoint))
        self._pool_ttl_sec = max(1.0, float(pool_idle_ttl_sec))
        self._pool_lock = threading.Lock()
        self._conn_pool: dict[tuple[str, int], deque[tuple[http.client.HTTPConnection, float]]] = {}

        self._max_retries = max(0, int(max_retries))
        self._backoff_base_sec = max(0.005, float(backoff_base_sec))
        self._backoff_max_sec = max(self._backoff_base_sec, float(backoff_max_sec))
        self._circuit_failure_threshold = max(1, int(circuit_failure_threshold))
        self._circuit_cooldown_sec = max(0.1, float(circuit_cooldown_sec))
        self._cb_lock = threading.Lock()
        self._circuit_states: dict[tuple[str, int], _CircuitState] = {}

        self._ep_lock = threading.RLock()
        self._active: AdvertisedEndpoint = self._candidates[0]
        self._measured_rtt_ms: dict[tuple[str, int], float] = {}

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

    def close(self) -> None:
        """Stop background heartbeat loop and close all pooled HTTP/1.1 connections."""
        self.stop_heartbeat_loop()
        conns_to_close: list[http.client.HTTPConnection] = []
        with self._pool_lock:
            for bucket in self._conn_pool.values():
                while bucket:
                    conn, _ = bucket.popleft()
                    conns_to_close.append(conn)
            self._conn_pool.clear()
        for conn in conns_to_close:
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> ControlClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _acquire_conn(
        self,
        endpoint: AdvertisedEndpoint,
        timeout: float,
    ) -> tuple[http.client.HTTPConnection, bool]:
        key = (endpoint.ip, endpoint.port)
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        reused_conn: http.client.HTTPConnection | None = None
        with self._pool_lock:
            bucket = self._conn_pool.get(key)
            if bucket:
                while bucket:
                    conn, last_used = bucket.pop()
                    if (now - last_used) > self._pool_ttl_sec or conn.sock is None:
                        stale.append(conn)
                        continue
                    reused_conn = conn
                    break
        for sc in stale:
            try:
                sc.close()
            except Exception:
                pass
        if reused_conn is not None:
            reused_conn.timeout = timeout
            try:
                if reused_conn.sock is not None:
                    reused_conn.sock.settimeout(timeout)
                return reused_conn, True
            except OSError:
                try:
                    reused_conn.close()
                except Exception:
                    pass
        return http.client.HTTPConnection(endpoint.ip, endpoint.port, timeout=timeout), False

    def _release_conn(
        self,
        endpoint: AdvertisedEndpoint,
        conn: http.client.HTTPConnection,
        *,
        keep_alive: bool,
    ) -> None:
        if not keep_alive or conn.sock is None:
            try:
                conn.close()
            except Exception:
                pass
            return
        key = (endpoint.ip, endpoint.port)
        now = time.monotonic()
        evicted: list[http.client.HTTPConnection] = []
        with self._pool_lock:
            bucket = self._conn_pool.setdefault(key, deque())
            while bucket and (now - bucket[0][1]) > self._pool_ttl_sec:
                old_conn, _ = bucket.popleft()
                evicted.append(old_conn)
            while len(bucket) >= self._pool_max_idle:
                old_conn, _ = bucket.popleft()
                evicted.append(old_conn)
            bucket.append((conn, now))
        for ec in evicted:
            try:
                ec.close()
            except Exception:
                pass

    def _circuit_remaining_open_sec(self, endpoint: AdvertisedEndpoint) -> float:
        key = (endpoint.ip, endpoint.port)
        now = time.monotonic()
        with self._cb_lock:
            state = self._circuit_states.get(key)
            if state is None or state.open_until <= now:
                return 0.0
            return state.open_until - now

    def _record_circuit_success(self, endpoint: AdvertisedEndpoint) -> None:
        key = (endpoint.ip, endpoint.port)
        with self._cb_lock:
            state = self._circuit_states.get(key)
            if state is not None:
                state.consecutive_failures = 0
                state.open_until = 0.0

    def _record_circuit_failure(self, endpoint: AdvertisedEndpoint) -> bool:
        """Record a transient endpoint failure; returns True if circuit breaker is now OPEN."""
        key = (endpoint.ip, endpoint.port)
        now = time.monotonic()
        with self._cb_lock:
            state = self._circuit_states.setdefault(key, _CircuitState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self._circuit_failure_threshold:
                state.open_until = now + self._circuit_cooldown_sec
                return True
            return False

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
        req_timeout = self._timeout if timeout is None else float(timeout)
        for attempt in range(2):
            conn, reused = self._acquire_conn(endpoint, req_timeout)
            headers: dict[str, str] = {"Connection": "keep-alive"}
            if body:
                headers["Content-Type"] = content_type
                headers["Content-Length"] = str(len(body))
            if signed:
                headers.update(sign_http_request(self._token, method, path, body))
            keep = False
            try:
                conn.request(method, path, body=body if body else None, headers=headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                conn_hdr = resp_headers.get("connection", "").lower()
                keep = (
                    not resp.will_close
                    and "close" not in conn_hdr
                    and conn.sock is not None
                )
                return resp.status, resp_headers, resp_body
            except _STALE_CONN_ERRORS:
                if reused and attempt == 0:
                    continue
                raise
            finally:
                self._release_conn(endpoint, conn, keep_alive=keep)
        raise ControlClientError(f"Control request {method} {path} exhausted stale-connection retry.")

    def _request_with_retry(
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
        open_rem = self._circuit_remaining_open_sec(endpoint)
        if open_rem > 0.0:
            raise ControlClientError(
                f"Circuit breaker OPEN for {endpoint.ip}:{endpoint.port} "
                f"({open_rem:.2f}s cooldown remaining)."
            )

        req_timeout = self._timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + max(req_timeout, 0.1)
        last_exc: Exception | None = None
        last_resp: tuple[int, dict[str, str], bytes] | None = None

        for attempt in range(self._max_retries + 1):
            remaining = deadline - time.monotonic()
            if attempt > 0 and remaining <= 0.0:
                break
            attempt_timeout = req_timeout if attempt == 0 else max(0.1, min(req_timeout, remaining))
            try:
                status, headers, raw = self._raw_request(
                    endpoint,
                    method,
                    path,
                    body,
                    signed=signed,
                    content_type=content_type,
                    timeout=attempt_timeout,
                )
            except SecurityError:
                raise
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
                tripped = self._record_circuit_failure(endpoint)
                if tripped or attempt >= self._max_retries:
                    raise ControlClientError(
                        f"Control request {method} {path} to {endpoint.ip}:{endpoint.port} failed: {exc}"
                    ) from exc
                delay = min(self._backoff_max_sec, self._backoff_base_sec * (2**attempt))
                sleep_sec = min(delay * random.uniform(0.5, 1.0), max(0.0, deadline - time.monotonic()))
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
                continue

            if status in _FAIL_FAST_STATUS_CODES:
                self._record_circuit_success(endpoint)
                return status, headers, raw

            if status in _TRANSIENT_STATUS_CODES:
                last_resp = (status, headers, raw)
                tripped = self._record_circuit_failure(endpoint)
                if tripped or attempt >= self._max_retries:
                    return status, headers, raw
                delay = min(self._backoff_max_sec, self._backoff_base_sec * (2**attempt))
                sleep_sec = min(delay * random.uniform(0.5, 1.0), max(0.0, deadline - time.monotonic()))
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
                continue

            self._record_circuit_success(endpoint)
            return status, headers, raw

        if last_resp is not None:
            return last_resp
        raise ControlClientError(
            f"Control request {method} {path} to {endpoint.ip}:{endpoint.port} failed: {last_exc}"
        ) from last_exc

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
        status, _headers, raw = self._request_with_retry(
            ep, method, path, body, signed=signed, timeout=timeout
        )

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

    def _probe_single_endpoint(
        self,
        candidate: AdvertisedEndpoint,
        payload: bytes,
        timeout: float,
    ) -> tuple[AdvertisedEndpoint, float | None, int | None, str | None]:
        t0 = time.perf_counter()
        try:
            status, _, _ = self._raw_request(
                candidate,
                "POST",
                "/v1/probe/echo",
                payload,
                signed=True,
                content_type="application/octet-stream",
                timeout=timeout,
            )
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            if status == 200:
                self._record_circuit_success(candidate)
                return candidate, rtt_ms, status, None
            return candidate, None, status, f"{candidate.ip}:{candidate.port} -> HTTP {status}"
        except SecurityError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            return candidate, None, None, f"{candidate.ip}:{candidate.port} -> {exc}"

    def _probe_candidates_parallel(
        self,
        candidates: Sequence[AdvertisedEndpoint],
        payload: bytes,
        probe_timeout_sec: float,
    ) -> tuple[list[tuple[AdvertisedEndpoint, float]], list[str], int | None]:
        if not candidates:
            return [], [], None
        timeout = max(0.05, float(probe_timeout_sec))
        reachable: list[tuple[AdvertisedEndpoint, float]] = []
        errors: list[str] = []
        fail_fast_status: int | None = None

        if len(candidates) == 1:
            cand, rtt_ms, status, err = self._probe_single_endpoint(candidates[0], payload, timeout)
            if rtt_ms is not None:
                reachable.append((cand, rtt_ms))
            else:
                if err is not None:
                    errors.append(err)
                if status in _FAIL_FAST_STATUS_CODES:
                    fail_fast_status = status
            return reachable, errors, fail_fast_status

        pool = ThreadPoolExecutor(
            max_workers=min(_MAX_PROBE_WORKERS, len(candidates)),
            thread_name_prefix="oflo-ctrl-probe",
        )
        try:
            fut_to_ep: dict[Future[tuple[AdvertisedEndpoint, float | None, int | None, str | None]], AdvertisedEndpoint] = {
                pool.submit(self._probe_single_endpoint, ep, payload, timeout): ep
                for ep in candidates
            }
            pending: set[Future[tuple[AdvertisedEndpoint, float | None, int | None, str | None]]] = set(
                fut_to_ep.keys()
            )
            deadline = time.monotonic() + timeout + 0.15
            while pending:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                done, pending = wait(pending, timeout=rem, return_when=FIRST_COMPLETED)
                if not done:
                    break
                for fut in done:
                    ep = fut_to_ep[fut]
                    try:
                        cand, rtt_ms, status, err = fut.result()
                    except SecurityError:
                        raise
                    except Exception as exc:
                        errors.append(f"{ep.ip}:{ep.port} -> {exc}")
                        continue
                    if rtt_ms is not None:
                        reachable.append((cand, rtt_ms))
                    else:
                        if err is not None:
                            errors.append(err)
                        if status in _FAIL_FAST_STATUS_CODES and fail_fast_status is None:
                            fail_fast_status = status
            for fut in pending:
                ep = fut_to_ep[fut]
                fut.cancel()
                errors.append(f"{ep.ip}:{ep.port} -> probe timed out after {timeout:.2f}s")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        reachable.sort(
            key=lambda item: (
                _LINK_PRIORITY.get(item[0].link_class, 0),
                item[0].link_speed_mbps,
                -item[1],
            ),
            reverse=True,
        )
        return reachable, errors, fail_fast_status

    def select_best_endpoint(self, *, probe_timeout_sec: float = 2.0) -> AdvertisedEndpoint:
        """Probe all candidate coordinator links concurrently and select the fastest reachable one."""
        reachable, errors, fail_fast_status = self._probe_candidates_parallel(
            self._candidates, b"ping", probe_timeout_sec
        )
        if reachable:
            best_ep, best_rtt_ms = reachable[0]
            with self._ep_lock:
                if (
                    best_ep != self._active
                    and _LINK_PRIORITY[best_ep.link_class] > _LINK_PRIORITY[self._active.link_class]
                ):
                    self._upgrade_count += 1
                self._active = best_ep
                for ep, rtt_ms in reachable:
                    self._measured_rtt_ms[(ep.ip, ep.port)] = rtt_ms
            return best_ep
        raise ControlClientError(
            "No reachable authenticated coordinator endpoint found: " + "; ".join(errors),
            status_code=fail_fast_status,
        )

    def try_upgrade_endpoint(self, *, probe_timeout_sec: float = 1.0) -> bool:
        """Concurrently probe higher-priority links and auto-upgrade when reachable."""
        current = self.active_endpoint
        current_prio = _LINK_PRIORITY.get(current.link_class, 0)
        better_candidates: list[AdvertisedEndpoint] = []
        for candidate in self._candidates:
            cand_prio = _LINK_PRIORITY.get(candidate.link_class, 0)
            if cand_prio < current_prio:
                break
            if candidate == current:
                continue
            if cand_prio == current_prio and candidate.link_speed_mbps <= current.link_speed_mbps:
                continue
            better_candidates.append(candidate)

        if not better_candidates:
            return False

        reachable, _errors, _status = self._probe_candidates_parallel(
            better_candidates, b"upgrade-ping", probe_timeout_sec
        )
        if not reachable:
            return False

        best_ep, _best_rtt = reachable[0]
        with self._ep_lock:
            self._active = best_ep
            self._upgrade_count += 1
            for ep, rtt_ms in reachable:
                self._measured_rtt_ms[(ep.ip, ep.port)] = rtt_ms
        return True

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
            try:
                status, _, _ = self._raw_request(
                    ep,
                    "POST",
                    "/v1/probe/echo",
                    b"rtt-probe",
                    signed=True,
                    content_type="application/octet-stream",
                )
            except (OSError, http.client.HTTPException) as exc:
                raise ControlClientError(
                    f"RTT probe to {ep.ip}:{ep.port} failed: {exc}"
                ) from exc
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200:
                raise ControlClientError(f"RTT probe failed with HTTP {status}.", status_code=status)
            rtts_ms.append(dt_ms)

        rtts_ms.sort()
        median_rtt_ms = rtts_ms[len(rtts_ms) // 2]

        payload = b"\x5A" * max(1024, int(payload_bytes))
        t0 = time.perf_counter()
        try:
            status, _, raw = self._raw_request(
                ep,
                "POST",
                "/v1/probe/echo",
                payload,
                signed=True,
                content_type="application/octet-stream",
                timeout=max(30.0, self._timeout),
            )
        except (OSError, http.client.HTTPException) as exc:
            raise ControlClientError(
                f"Goodput probe to {ep.ip}:{ep.port} failed: {exc}"
            ) from exc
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
        status, headers, body = self._request_with_retry(ep, "GET", path, b"", signed=True)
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
                except SecurityError:
                    self._hb_stop.set()
                    if on_abort is not None:
                        try:
                            on_abort()
                        except Exception:
                            pass
                    return
                except ControlClientError as exc:
                    if exc.status_code in _FAIL_FAST_STATUS_CODES:
                        self._hb_stop.set()
                        if on_abort is not None:
                            try:
                                on_abort()
                            except Exception:
                                pass
                        return
                    try:
                        self.select_best_endpoint(probe_timeout_sec=1.5)
                    except SecurityError:
                        self._hb_stop.set()
                        if on_abort is not None:
                            try:
                                on_abort()
                            except Exception:
                                pass
                        return
                    except ControlClientError as probe_exc:
                        if probe_exc.status_code in _FAIL_FAST_STATUS_CODES:
                            self._hb_stop.set()
                            if on_abort is not None:
                                try:
                                    on_abort()
                                except Exception:
                                    pass
                            return
                    except Exception:
                        pass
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
