#!/usr/bin/env python3
"""
Authenticated stdlib HTTP client for Oflo's unified Rust :11438 Cluster Control Plane.

Locked canonical wire contract (1-to-1 with rust/oflo-core :11438):
  - Coordinator URL: OFLO_CLUSTER_COORDINATOR_URL (default http://127.0.0.1:11438)
  - Auth: Authorization: Bearer <OFLO_CLUSTER_TOKEN>
  - Endpoints:
      POST /oflo/cluster/train/prewarm
      GET  /oflo/cluster/train/status
      POST /oflo/cluster/train/rounds/begin
      GET  /oflo/cluster/train/rounds/{round}/shard/{node_id}
      POST /oflo/cluster/train/rounds/{round}/delta
      GET  /oflo/cluster/train/rounds/{round}/barrier?waitSec=5
      POST /oflo/cluster/train/rounds/{round}/checkpoint
      GET  /oflo/cluster/train/rounds/{round}/checkpoint
      POST /oflo/cluster/train/rounds/{round}/demote
      POST /oflo/cluster/train/workunits/enqueue
      GET  /oflo/cluster/train/rounds/{round}/workunits?waitSec=5
      POST /oflo/cluster/train/workunits/claim
      POST /oflo/cluster/train/workunits/{id}/complete
      POST /oflo/cluster/train/stop
      POST /oflo/cluster/train/session-end
      POST /oflo/cluster/train/session/end
      POST http://127.0.0.1:11438/oflo/cluster/worker/phase
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import socket
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import requests as _requests  # type: ignore
    from requests.adapters import HTTPAdapter as _HTTPAdapter  # type: ignore
except Exception:
    _requests = None  # type: ignore
    _HTTPAdapter = None  # type: ignore

try:
    import wire_codec as _wire_codec  # type: ignore
except Exception:
    _wire_codec = None  # type: ignore

try:
    from status_writer import _replace_with_retry as _sw_replace_with_retry
except Exception:
    _sw_replace_with_retry = None  # type: ignore

_WINDOWS_RETRYABLE_WINERRORS: Tuple[int, ...] = (5, 32, 33)

DEFAULT_COORDINATOR_URL = "http://127.0.0.1:11438"
DEFAULT_LOCAL_WORKER_URL = "http://127.0.0.1:11438"

TRAINING_TIER_FULL_GPU = "full_gpu"
TRAINING_TIER_CPU_OFFLOAD = "cpu_offload"
TRAINING_TIER_EVAL_OFFLOAD = "eval_offload"
TRAINING_TIER_SOLO_EXCLUDED = "solo_excluded"

TRAINING_TIERS: Tuple[str, ...] = (
    TRAINING_TIER_FULL_GPU,
    TRAINING_TIER_CPU_OFFLOAD,
    TRAINING_TIER_EVAL_OFFLOAD,
    TRAINING_TIER_SOLO_EXCLUDED,
)

WORKER_PHASES: Tuple[str, ...] = (
    "idle",
    "probing",
    "syncing_scripts",
    "provisioning_venv",
    "syncing_model",
    "ready",
    "pulling_shard",
    "training",
    "uploading_delta",
    "eval_offload",
    "draining",
    "offline_solo",
    "error",
)

_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504})
_TRANSIENT_400_MARKERS = ("not initialized", "round not found", "not ready", "initializing")


def _is_transient_http_error(status: int, message: str) -> bool:
    if status in _TRANSIENT_HTTP_CODES:
        return True
    if status == 400:
        low = str(message or "").lower()
        return any(tok in low for tok in _TRANSIENT_400_MARKERS)
    return False


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [cluster_client] {msg}", flush=True)


class ClusterClientError(RuntimeError):
    """Base error for cluster control-plane client failures."""


class ClusterHttpError(ClusterClientError):
    """Non-2xx HTTP response from the :11438 control plane."""

    def __init__(self, status: int, url: str, message: str, body: Optional[Any] = None) -> None:
        super().__init__(f"HTTP {status} for {url}: {message}")
        self.status = int(status)
        self.url = url
        self.body = body


class ClusterIntegrityError(ClusterClientError, ValueError):
    """Raised when SHA-256 verification fails on a downloaded shard, delta, or checkpoint."""


def normalize_training_tier(raw: Any, default: str = TRAINING_TIER_FULL_GPU) -> str:
    val = str(raw or "").strip().lower().replace("-", "_")
    mapping = {
        "fullgpu": TRAINING_TIER_FULL_GPU,
        "full_gpu": TRAINING_TIER_FULL_GPU,
        "tier1": TRAINING_TIER_FULL_GPU,
        "cpuoffload": TRAINING_TIER_CPU_OFFLOAD,
        "cpu_offload": TRAINING_TIER_CPU_OFFLOAD,
        "tier2": TRAINING_TIER_CPU_OFFLOAD,
        "evaloffload": TRAINING_TIER_EVAL_OFFLOAD,
        "eval_offload": TRAINING_TIER_EVAL_OFFLOAD,
        "tier3": TRAINING_TIER_EVAL_OFFLOAD,
        "soloexcluded": TRAINING_TIER_SOLO_EXCLUDED,
        "solo_excluded": TRAINING_TIER_SOLO_EXCLUDED,
    }
    if val in mapping:
        return mapping[val]
    if val in TRAINING_TIERS:
        return val
    return default


def normalize_worker_phase(raw: Any, default: str = "idle") -> str:
    val = str(raw or "").strip().lower().replace("-", "_")
    if val in WORKER_PHASES:
        return val
    return default


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sha256(data: bytes, expected_sha256: Optional[str], *, context: str = "payload") -> str:
    actual = sha256_bytes(data)
    if expected_sha256 is not None:
        clean = str(expected_sha256).strip().lower()
        if clean.startswith("sha256:"):
            clean = clean[len("sha256:") :]
        if clean and not hmac.compare_digest(actual, clean):
            raise ClusterIntegrityError(
                f"SHA-256 mismatch for {context}: expected {clean}, got {actual}"
            )
    return actual


def _replace_with_retry(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    attempts: int = 8,
    base_delay: float = 0.05,
) -> None:
    if _sw_replace_with_retry is not None:
        _sw_replace_with_retry(src, dst, attempts=attempts, base_delay=base_delay)
        return
    src_s, dst_s = str(src), str(dst)
    max_attempts = max(1, int(attempts))
    for attempt in range(max_attempts):
        try:
            os.replace(src_s, dst_s)
            return
        except OSError as exc:
            retryable = isinstance(exc, PermissionError) or (
                getattr(exc, "winerror", None) in _WINDOWS_RETRYABLE_WINERRORS
            )
            if not retryable or attempt + 1 >= max_attempts:
                raise
            time.sleep(base_delay * (attempt + 1))


def _atomic_write_bytes(path: Union[str, Path], payload: bytes) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp, dst)
        return dst
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class _CircuitBreaker:
    """Thread-safe stdlib CLOSED / OPEN / HALF_OPEN circuit breaker with full jitter."""

    STATE_CLOSED = "CLOSED"
    STATE_OPEN = "OPEN"
    STATE_HALF_OPEN = "HALF_OPEN"

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_sec: float = 15.0,
        max_backoff_sec: float = 60.0,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_sec = max(0.05, float(recovery_timeout_sec))
        self.max_backoff_sec = max(self.recovery_timeout_sec, float(max_backoff_sec))
        self._lock = threading.Lock()
        self._state: str = self.STATE_CLOSED
        self._consecutive_failures: int = 0
        self._open_trips: int = 0
        self._opened_until: float = 0.0
        self._half_open_in_flight: bool = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == self.STATE_OPEN and time.monotonic() >= self._opened_until:
                return self.STATE_HALF_OPEN
            return self._state

    def allow_request(self) -> Tuple[bool, float, bool]:
        """Return ``(allowed, retry_after_sec, is_half_open_probe)``."""
        now = time.monotonic()
        with self._lock:
            if self._state == self.STATE_CLOSED:
                return True, 0.0, False
            if self._state == self.STATE_OPEN:
                remaining = self._opened_until - now
                if remaining > 0.0:
                    return False, remaining, False
                self._state = self.STATE_HALF_OPEN
                self._half_open_in_flight = True
                return True, 0.0, True
            if not self._half_open_in_flight:
                self._half_open_in_flight = True
                return True, 0.0, True
            return False, max(0.05, min(1.0, self.recovery_timeout_sec * 0.25)), False

    def record_success(self) -> None:
        with self._lock:
            self._state = self.STATE_CLOSED
            self._consecutive_failures = 0
            self._open_trips = 0
            self._opened_until = 0.0
            self._half_open_in_flight = False

    def record_non_tripping_response(self) -> None:
        """Non-transient response (e.g. 401/403/404/409/integrity); never trips breaker."""
        with self._lock:
            if self._state == self.STATE_HALF_OPEN:
                self._state = self.STATE_CLOSED
                self._consecutive_failures = 0
                self._open_trips = 0
                self._opened_until = 0.0
                self._half_open_in_flight = False

    def record_transient_failure(self) -> str:
        """Record a transport or ``_TRANSIENT_HTTP_CODES`` failure; returns updated state."""
        now = time.monotonic()
        with self._lock:
            if self._state == self.STATE_HALF_OPEN:
                self._half_open_in_flight = False
                self._open_trips += 1
                self._open_locked(now)
                return self._state
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._open_trips += 1
                self._open_locked(now)
            return self._state

    def release_unsettled_probe(self) -> None:
        with self._lock:
            if self._state == self.STATE_HALF_OPEN:
                self._half_open_in_flight = False

    def _open_locked(self, now: float) -> None:
        self._state = self.STATE_OPEN
        exp_cap = min(
            self.max_backoff_sec,
            self.recovery_timeout_sec * (2 ** max(0, self._open_trips - 1)),
        )
        # Full jitter over [floor, exp_cap] so immediate back-to-back calls observe OPEN
        floor = min(0.05, exp_cap * 0.1)
        cooldown = random.uniform(floor, exp_cap)
        self._opened_until = now + cooldown

    def reset(self) -> None:
        self.record_success()

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            eff_state = self._state
            rem = 0.0
            if self._state == self.STATE_OPEN:
                rem = max(0.0, self._opened_until - now)
                if rem <= 0.0:
                    eff_state = self.STATE_HALF_OPEN
            return {
                "state": eff_state,
                "consecutiveFailures": self._consecutive_failures,
                "openTrips": self._open_trips,
                "retryAfterSec": round(rem, 3),
            }


def _header_ci(headers: Mapping[str, str], name: str) -> Optional[str]:
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(v)
    return None


def get_coordinator_url(explicit: Optional[str] = None) -> str:
    url = (
        (explicit or "").strip()
        or os.environ.get("OFLO_CLUSTER_COORDINATOR_URL", "").strip()
        or DEFAULT_COORDINATOR_URL
    )
    return url.rstrip("/")


def get_cluster_token(explicit: Optional[str] = None) -> str:
    if explicit is not None:
        return str(explicit).strip()
    return os.environ.get("OFLO_CLUSTER_TOKEN", "").strip()


class ClusterControlClient:
    """Stdlib urllib client for the Rust :11438 cluster training control plane."""

    def __init__(
        self,
        coordinator_url: Optional[str] = None,
        *,
        auth_token: Optional[str] = None,
        local_worker_url: Optional[str] = None,
        timeout_sec: float = 30.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 0.25,
        circuit_failure_threshold: int = 5,
        circuit_recovery_timeout_sec: float = 15.0,
        circuit_max_backoff_sec: float = 60.0,
    ) -> None:
        self.coordinator_url = get_coordinator_url(coordinator_url)
        self.auth_token = get_cluster_token(auth_token)
        self.local_worker_url = (
            (local_worker_url or "").strip()
            or os.environ.get("OFLO_LOCAL_WORKER_URL", "").strip()
            or DEFAULT_LOCAL_WORKER_URL
        ).rstrip("/")
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_sec = max(0.01, float(retry_backoff_sec))
        self._circuit_breaker = _CircuitBreaker(
            failure_threshold=circuit_failure_threshold,
            recovery_timeout_sec=circuit_recovery_timeout_sec,
            max_backoff_sec=circuit_max_backoff_sec,
        )
        self._session_lock = threading.Lock()
        self._session: Any = None
        if _requests is not None and _HTTPAdapter is not None:
            sess = _requests.Session()
            adapter = _HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._session = sess

    def close(self) -> None:
        with self._session_lock:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None

    def __enter__(self) -> "ClusterControlClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    @property
    def circuit_breaker_state(self) -> str:
        return self._circuit_breaker.state

    def circuit_breaker_snapshot(self) -> Dict[str, Any]:
        return self._circuit_breaker.snapshot()

    def _sleep_jitter(self, attempt: int) -> None:
        cap = min(5.0, self.retry_backoff_sec * (2 ** attempt))
        time.sleep(random.uniform(0.0, cap))

    def _base_headers(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {"Accept": "application/json, application/octet-stream"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if extra:
            for k, v in extra.items():
                if v is not None:
                    headers[str(k)] = str(v)
        return headers

    def _request_raw(
        self,
        method: str,
        path_or_url: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
        base_url: Optional[str] = None,
        retries: Optional[int] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            url = path_or_url
        else:
            root = (base_url or self.coordinator_url).rstrip("/")
            rel = path_or_url if path_or_url.startswith("/") else f"/{path_or_url}"
            url = f"{root}{rel}"

        allowed, retry_after, is_probe = self._circuit_breaker.allow_request()
        if not allowed:
            raise ClusterClientError(
                f"{method.upper()} {url} fast-failed: circuit breaker OPEN (retry in {retry_after:.2f}s)"
            )

        req_headers = self._base_headers(headers)
        req_timeout = float(timeout_sec) if timeout_sec is not None else self.timeout_sec
        attempts = 1 if is_probe else (max(1, int(retries)) if retries is not None else self.max_retries)
        last_exc: Optional[BaseException] = None
        settled = False

        try:
            for attempt in range(attempts):
                if self._session is not None:
                    try:
                        resp = self._session.request(
                            method=method.upper(),
                            url=url,
                            data=body,
                            headers=req_headers,
                            timeout=req_timeout,
                        )
                        status = int(resp.status_code)
                        resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                        raw = bytes(resp.content or b"")
                        if status >= 400:
                            parsed: Any = None
                            msg = resp.reason or f"HTTP {status}"
                            if raw:
                                try:
                                    parsed = json.loads(raw.decode("utf-8", errors="replace"))
                                    if isinstance(parsed, Mapping):
                                        msg = str(parsed.get("error") or parsed.get("message") or msg)
                                except Exception:
                                    msg = raw.decode("utf-8", errors="replace")[:300]
                            if _is_transient_http_error(status, msg) and attempt + 1 < attempts:
                                last_exc = ClusterHttpError(status, url, msg, body=parsed)
                                self._sleep_jitter(attempt)
                                continue
                            if status in _TRANSIENT_HTTP_CODES:
                                self._circuit_breaker.record_transient_failure()
                            else:
                                self._circuit_breaker.record_non_tripping_response()
                            settled = True
                            raise ClusterHttpError(status, url, msg, body=parsed)
                        self._circuit_breaker.record_success()
                        settled = True
                        return status, resp_headers, raw
                    except ClusterHttpError:
                        raise
                    except ClusterIntegrityError:
                        self._circuit_breaker.record_non_tripping_response()
                        settled = True
                        raise
                    except Exception as exc:
                        last_exc = exc
                        if attempt + 1 < attempts:
                            self._sleep_jitter(attempt)
                            continue
                        self._circuit_breaker.record_transient_failure()
                        settled = True
                        raise ClusterClientError(
                            f"{method.upper()} {url} failed after {attempts} attempts: {exc}"
                        ) from exc

                req = urllib.request.Request(url, data=body, headers=req_headers, method=method.upper())
                try:
                    with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                        status = int(getattr(resp, "status", 200))
                        resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                        raw = resp.read()
                        self._circuit_breaker.record_success()
                        settled = True
                        return status, resp_headers, raw
                except ClusterIntegrityError:
                    self._circuit_breaker.record_non_tripping_response()
                    settled = True
                    raise
                except urllib.error.HTTPError as exc:
                    status = int(exc.code)
                    err_body = b""
                    try:
                        err_body = exc.read()
                    except Exception:
                        pass
                    # urllib raises HTTPError for 304; checkpoint If-None-Match relies on it.
                    if status == 304:
                        resp_headers = {
                            str(k): str(v) for k, v in (exc.headers.items() if exc.headers else [])
                        }
                        self._circuit_breaker.record_success()
                        settled = True
                        return status, resp_headers, err_body
                    parsed_err: Any = None
                    msg = exc.reason or f"HTTP {status}"
                    if err_body:
                        try:
                            parsed_err = json.loads(err_body.decode("utf-8", errors="replace"))
                            if isinstance(parsed_err, Mapping):
                                msg = str(parsed_err.get("error") or parsed_err.get("message") or msg)
                        except Exception:
                            msg = err_body.decode("utf-8", errors="replace")[:300]
                    if _is_transient_http_error(status, msg) and attempt + 1 < attempts:
                        last_exc = ClusterHttpError(status, url, msg, body=parsed_err)
                        self._sleep_jitter(attempt)
                        continue
                    if status in _TRANSIENT_HTTP_CODES:
                        self._circuit_breaker.record_transient_failure()
                    else:
                        self._circuit_breaker.record_non_tripping_response()
                    settled = True
                    raise ClusterHttpError(status, url, msg, body=parsed_err) from exc
                except (urllib.error.URLError, OSError) as exc:
                    last_exc = exc
                    if attempt + 1 < attempts:
                        self._sleep_jitter(attempt)
                        continue
                    self._circuit_breaker.record_transient_failure()
                    settled = True
                    raise ClusterClientError(f"{method.upper()} {url} failed after {attempts} attempts: {exc}") from exc

            self._circuit_breaker.record_transient_failure()
            settled = True
            raise ClusterClientError(f"{method.upper()} {url} failed: {last_exc}")
        finally:
            if is_probe and not settled:
                self._circuit_breaker.release_unsettled_probe()

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        *,
        payload: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
        base_url: Optional[str] = None,
        retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        req_headers = dict(headers or {})
        body_bytes: Optional[bytes] = None
        if payload is not None:
            body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        status, _, raw = self._request_raw(
            method,
            path_or_url,
            body=body_bytes,
            headers=req_headers,
            timeout_sec=timeout_sec,
            base_url=base_url,
            retries=retries,
        )
        if status == 204 or not raw.strip():
            return {}
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ClusterClientError(
                f"Invalid JSON response from {path_or_url} (HTTP {status}): {exc}"
            ) from exc
        if isinstance(decoded, Mapping):
            return dict(decoded)
        return {"data": decoded}

    # ------------------------------------------------------------------
    # 1. Dynamic Round Membership: POST /oflo/cluster/train/rounds/begin
    # ------------------------------------------------------------------
    def begin_round(
        self,
        round_num: int,
        *,
        session_id: Optional[str] = None,
        base_model_tag: Optional[str] = None,
        base_model_digest: Optional[str] = None,
        dataset_path: Optional[Union[str, Path]] = None,
        sample_count: Optional[int] = None,
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
        train_method: Optional[str] = None,
        parallelism_mode: Optional[str] = None,
        pipeline_stage0_supported: Optional[bool] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        learning_rate: Optional[float] = None,
        learning_rate_end: Optional[float] = None,
        weight_decay: Optional[float] = None,
        max_grad_norm: Optional[float] = None,
        train_on_responses_only: Optional[bool] = None,
        packing: Optional[bool] = None,
        grpo_beta: Optional[float] = None,
        dpo_beta: Optional[float] = None,
        base_checkpoint_round: Optional[int] = None,
        base_checkpoint_sha256: Optional[str] = None,
        session_seed: Optional[int] = None,
        global_step_start: Optional[int] = None,
        warmup_steps_remaining: Optional[int] = None,
        require_cluster: Optional[bool] = None,
        server_node_id: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "sessionId": str(session_id or f"session-r{int(round_num)}"),
            "round": int(round_num),
            "totalSamples": int(sample_count) if sample_count is not None else 0,
        }
        if base_model_tag:
            body["baseModelTag"] = str(base_model_tag)
        if base_model_digest:
            body["baseModelDigest"] = str(base_model_digest)
        if dataset_path is not None:
            body["datasetPath"] = str(dataset_path)
        if sample_count is not None:
            body["totalSamples"] = int(sample_count)
        if lora_r is not None:
            body["loraR"] = int(lora_r)
        if lora_alpha is not None:
            body["loraAlpha"] = int(lora_alpha)
        if target_modules is not None:
            body["targetModules"] = [str(m) for m in target_modules]
        optional_fields: Dict[str, Any] = {
            "trainMethod": train_method,
            "parallelismMode": parallelism_mode,
            "pipelineStage0Supported": (
                bool(pipeline_stage0_supported) if pipeline_stage0_supported is not None else None
            ),
            "masterAddr": str(master_addr).strip() if (master_addr is not None and str(master_addr).strip()) else None,
            "masterPort": int(master_port) if master_port is not None else None,
            "learningRate": learning_rate,
            "learningRateEnd": learning_rate_end,
            "weightDecay": weight_decay,
            "maxGradNorm": max_grad_norm,
            "trainOnResponsesOnly": train_on_responses_only,
            "packing": packing,
            "grpoBeta": grpo_beta,
            "dpoBeta": dpo_beta,
            "baseCheckpointRound": base_checkpoint_round,
            "baseCheckpointSha256": base_checkpoint_sha256,
            "sessionSeed": session_seed,
            "globalStepStart": global_step_start,
            "warmupStepsRemaining": warmup_steps_remaining,
            "requireCluster": require_cluster,
        }
        for k, v in optional_fields.items():
            if v is not None:
                body[k] = v
        if extra:
            body.update(dict(extra))

        resp = self._request_json("POST", "/oflo/cluster/train/rounds/begin", payload=body)
        plan_obj = resp.get("plan") if isinstance(resp.get("plan"), Mapping) else {}
        participants = list(resp.get("participants") or plan_obj.get("participants") or [])
        expected_trainer_ids = [
            str(x).strip()
            for x in (resp.get("expectedTrainerNodeIds") or plan_obj.get("expectedTrainerNodeIds") or [])
            if str(x).strip()
        ]
        raw_async_ids = (
            resp.get("asyncTrainerNodeIds")
            or resp.get("async_trainer_node_ids")
            or resp.get("asyncNodeIds")
            or resp.get("async_node_ids")
            or resp.get("asyncNodes")
            or plan_obj.get("asyncTrainerNodeIds")
            or plan_obj.get("async_trainer_node_ids")
            or plan_obj.get("asyncNodeIds")
            or plan_obj.get("asyncNodes")
            or []
        )
        async_trainer_ids = [str(x).strip() for x in raw_async_ids if str(x).strip()]
        if not async_trainer_ids:
            for p in participants:
                if not isinstance(p, Mapping):
                    continue
                p_wu = p.get("workUnit") if isinstance(p.get("workUnit"), Mapping) else {}
                is_async_p = bool(
                    p.get("asyncReplica")
                    or p.get("async_replica")
                    or p_wu.get("asyncReplica")
                    or p_wu.get("async_replica")
                )
                coupling = str(
                    p.get("syncCoupling")
                    or p.get("sync_coupling")
                    or p_wu.get("syncCoupling")
                    or p_wu.get("sync_coupling")
                    or ""
                ).strip().lower().replace("_", "")
                if is_async_p or coupling == "boundedasyncwifi":
                    pid = str(p.get("nodeId") or p.get("node_id") or "").strip()
                    if pid and pid not in async_trainer_ids:
                        async_trainer_ids.append(pid)
        tier3_nodes = list(resp.get("tier3Nodes") or plan_obj.get("tier3Nodes") or [])
        if not tier3_nodes:
            for p in participants:
                if not isinstance(p, Mapping):
                    continue
                p_fit = p.get("fit") if isinstance(p.get("fit"), Mapping) else {}
                p_tier = str(p_fit.get("tier") or p.get("tier") or "").strip().lower()
                if p_tier == "eval_offload":
                    pid = str(p.get("nodeId") or p.get("node_id") or "").strip()
                    if pid and pid not in tier3_nodes:
                        tier3_nodes.append(pid)
        pipeline_stages = list(resp.get("pipelineStages") or plan_obj.get("pipelineStages") or [])
        recipe = dict(resp.get("recipe") or plan_obj.get("recipe") or {})
        eff_parallelism = str(
            resp.get("parallelismMode")
            or plan_obj.get("parallelismMode")
            or parallelism_mode
            or "data_parallel"
        )
        server_profile = dict(resp.get("serverProfile") or plan_obj.get("serverProfile") or {})
        if not server_profile:
            coord_candidates = set()
            raw_coord_id = str(
                resp.get("coordinatorNodeId")
                or plan_obj.get("coordinatorNodeId")
                or server_node_id
                or ""
            ).strip().lower()
            if raw_coord_id:
                coord_candidates.add(raw_coord_id)
                coord_candidates.add(raw_coord_id if raw_coord_id.startswith("node-") else f"node-{raw_coord_id}")
            host_low = socket.gethostname().strip().lower()
            if host_low:
                coord_candidates.add(host_low)
                coord_candidates.add(host_low if host_low.startswith("node-") else f"node-{host_low}")
            coord_entry: Optional[Mapping[str, Any]] = None
            for p in participants:
                if not isinstance(p, Mapping):
                    continue
                role = str(p.get("role") or p.get("nodeMode") or "").strip().lower()
                if role in ("server", "coordinator") or p.get("isServer") is True or p.get("isCoordinator") is True:
                    coord_entry = p
                    break
            if coord_entry is None and coord_candidates:
                for p in participants:
                    if not isinstance(p, Mapping):
                        continue
                    pid = str(p.get("nodeId") or p.get("node_id") or "").strip().lower()
                    if pid in coord_candidates:
                        coord_entry = p
                        break
            if coord_entry is not None:
                c_fit = coord_entry.get("fit") if isinstance(coord_entry.get("fit"), Mapping) else {}
                for k in ("assignedSteps", "shardRatio", "batchSize", "gradAccumSteps", "maxSeqLen", "tier"):
                    val = coord_entry.get(k)
                    if val is None:
                        val = c_fit.get(k)
                    if val is not None:
                        server_profile[k] = val
        if "isSolo" in resp:
            is_solo = bool(resp["isSolo"])
        elif "soloMode" in resp:
            is_solo = bool(resp["soloMode"])
        elif "soloMode" in plan_obj:
            is_solo = bool(plan_obj["soloMode"])
        elif expected_trainer_ids or async_trainer_ids:
            combined_trainers = {nid.lower() for nid in expected_trainer_ids} | {
                nid.lower() for nid in async_trainer_ids
            }
            is_solo = len(combined_trainers) <= 1 and len(pipeline_stages) <= 1
        else:
            trainer_count = sum(
                1
                for p in participants
                if isinstance(p, Mapping)
                and str(
                    ((p.get("fit") if isinstance(p.get("fit"), Mapping) else {}).get("tier"))
                    or p.get("tier")
                    or ""
                ).strip().lower()
                in ("full_gpu", "cpu_offload")
            )
            is_solo = trainer_count <= 1 and len(pipeline_stages) <= 1
        resp_lora_r = resp.get("loraR", plan_obj.get("loraR"))
        resp_lora_alpha = resp.get("loraAlpha", plan_obj.get("loraAlpha"))
        resp_targets = resp.get("targetModules", plan_obj.get("targetModules"))
        return {
            "round": int(resp.get("round", round_num)),
            "isSolo": is_solo,
            "parallelismMode": eff_parallelism,
            "pipelineStages": pipeline_stages,
            "recipe": recipe,
            "serverProfile": server_profile,
            "participants": participants,
            "expectedTrainerNodeIds": expected_trainer_ids,
            "asyncTrainerNodeIds": async_trainer_ids,
            "asyncNodeIds": list(async_trainer_ids),
            "asyncNodes": list(async_trainer_ids),
            "tier3Nodes": tier3_nodes,
            "loraR": int(resp_lora_r) if resp_lora_r is not None else lora_r,
            "loraAlpha": int(resp_lora_alpha) if resp_lora_alpha is not None else lora_alpha,
            "targetModules": (
                [str(m) for m in resp_targets]
                if isinstance(resp_targets, (list, tuple))
                else (list(target_modules) if target_modules is not None else [])
            ),
            "raw": resp,
        }

    # ------------------------------------------------------------------
    # 2. Shard Pull: GET /oflo/cluster/train/rounds/{round}/shard/{node_id}
    # ------------------------------------------------------------------
    def download_shard(
        self,
        round_num: int,
        node_id: str,
        *,
        dest_path: Union[str, Path],
        expected_sha256: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        safe_node = urllib.parse.quote(str(node_id), safe="")
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/shard/{safe_node}"
        _, resp_headers, raw = self._request_raw("GET", path, timeout_sec=timeout_sec)

        hdr_sha = _header_ci(resp_headers, "X-Oflo-Sha256")
        if hdr_sha:
            actual_sha = verify_sha256(raw, hdr_sha, context=f"round {round_num} shard {node_id} (header)")
        else:
            actual_sha = sha256_bytes(raw)
        if expected_sha256:
            verify_sha256(raw, expected_sha256, context=f"round {round_num} shard {node_id} (expected)")

        out_path = _atomic_write_bytes(dest_path, raw)
        sample_count = sum(1 for ln in raw.splitlines() if ln.strip())
        hdr_samples = _header_ci(resp_headers, "X-Oflo-Sample-Count")
        if hdr_samples and hdr_samples.isdigit():
            sample_count = int(hdr_samples)

        return {
            "round": int(round_num),
            "nodeId": str(node_id),
            "shardPath": str(out_path),
            "sha256": actual_sha,
            "bytes": len(raw),
            "sampleCount": sample_count,
        }

    def get_shard_spec(
        self,
        round_num: int,
        node_id: str,
        *,
        timeout_sec: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetch JSON shard assignment + round hyperparameters from `?format=json` if supported."""
        safe_node = urllib.parse.quote(str(node_id), safe="")
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/shard/{safe_node}?format=json"
        try:
            _, resp_headers, raw = self._request_raw("GET", path, timeout_sec=timeout_sec)
        except ClusterHttpError as exc:
            if exc.status in (404, 405, 409):
                return None
            raise
        except Exception:
            return None

        ct_hdr = (_header_ci(resp_headers, "Content-Type") or "").lower()
        stripped = raw.strip()
        if not stripped or not stripped.startswith(b"{"):
            return None
        # Distinguish JSON assignment object from raw NDJSON shard lines
        if b"\n" in stripped and "application/json" not in ct_hdr:
            return None
        try:
            parsed = json.loads(stripped.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(parsed, Mapping):
            return None

        # Merge nested `plan` / `profile` / `fit` / `workUnit` / `recipe` / `participant` with top-level keys
        merged: Dict[str, Any] = {}
        for nested_key in ("plan", "profile", "participant"):
            sub = parsed.get(nested_key)
            if isinstance(sub, Mapping):
                for inner_key in ("fit", "workUnit", "work_unit"):
                    inner = sub.get(inner_key)
                    if isinstance(inner, Mapping):
                        rec = inner.get("recipe")
                        if isinstance(rec, Mapping):
                            merged.update({k: v for k, v in rec.items() if v is not None})
                        merged.update({k: v for k, v in inner.items() if k != "recipe" and v is not None})
                merged.update({k: v for k, v in sub.items() if k not in ("fit", "workUnit", "work_unit") and v is not None})
        for k, v in parsed.items():
            if k not in ("plan", "profile", "participant") and v is not None:
                merged[k] = v
        # Ensure it looks like a shard spec (not a raw training sample {"messages": ...})
        spec_markers = {
            "loraR", "lora_r", "loraAlpha", "lora_alpha", "targetModules", "target_modules",
            "tier", "batchSize", "batch_size", "gradAccumSteps", "grad_accum_steps",
            "maxSeqLen", "max_seq_len", "offloadLayers", "offload_layers",
            "offloadEmbedding", "offload_embedding", "syncEverySteps", "sync_every_steps",
            "baseModelTag", "baseModelDigest", "useRslora", "use_rslora", "nodeId", "sessionId",
        }
        if not (set(merged.keys()) & spec_markers):
            return None
        return merged

    # ------------------------------------------------------------------
    # 3. Delta Upload: POST /oflo/cluster/train/rounds/{round}/delta
    # ------------------------------------------------------------------
    def upload_delta(
        self,
        round_num: int,
        *,
        node_id: str,
        payload_bytes: bytes,
        sample_count: int,
        steps_completed: int,
        actual_trained_samples: Optional[int] = None,
        samples_per_sec: Optional[float] = None,
        steps_per_sec: float = 0.0,
        tokens_per_sec: Optional[float] = None,
        base_checkpoint_sha256: Optional[str] = None,
        base_checkpoint_round: Optional[int] = None,
        fmt: str = "safetensors",
        payload_kind: str = "weights",
        wire_dtype: str = "bf16",
        raw_sha256: Optional[str] = None,
        raw_bytes: Optional[int] = None,
        sync_mode: str = "sync_barrier",
        shard_sha256: Optional[str] = None,
        sha256_hex: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        digest = sha256_hex or sha256_bytes(payload_bytes)
        norm_fmt = str(fmt or "safetensors").strip().lower()
        norm_kind = str(payload_kind or "weights").strip().lower()
        norm_dtype = str(wire_dtype or "bf16").strip().lower()
        norm_sync_mode = str(sync_mode or "sync_barrier").strip().lower()
        eff_raw_sha = str(raw_sha256).strip() if raw_sha256 else (digest if norm_fmt == "safetensors" else "")
        eff_raw_bytes = int(raw_bytes) if raw_bytes is not None else len(payload_bytes)
        eff_actual_samples = int(actual_trained_samples) if actual_trained_samples is not None else int(sample_count)
        # Explicit wire framing ONLY — NEVER set Content-Encoding: zstd (urllib3 auto-decompresses it).
        headers: Dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-Oflo-Sha256": digest,
            "X-Oflo-Node-Id": str(node_id),
            "X-Oflo-Sample-Count": str(int(sample_count)),
            "X-Oflo-Actual-Trained-Samples": str(eff_actual_samples),
            "X-Oflo-Steps-Completed": str(int(steps_completed)),
            "X-Oflo-Steps-Per-Sec": f"{float(steps_per_sec):.6f}",
            "X-Oflo-Delta-Format": norm_fmt,
            "X-Oflo-Format": norm_fmt,
            "X-Oflo-Payload-Kind": norm_kind,
            "X-Oflo-Wire-Dtype": norm_dtype,
            "X-Oflo-Raw-Bytes": str(max(0, eff_raw_bytes)),
            "X-Oflo-Sync-Mode": norm_sync_mode,
        }
        if eff_raw_sha:
            headers["X-Oflo-Raw-Sha256"] = eff_raw_sha
        if base_checkpoint_round is not None:
            headers["X-Oflo-Base-Checkpoint-Round"] = str(int(base_checkpoint_round))
        if samples_per_sec is not None and math.isfinite(float(samples_per_sec)):
            headers["X-Oflo-Samples-Per-Sec"] = f"{float(samples_per_sec):.6f}"
        if base_checkpoint_sha256:
            headers["X-Oflo-Base-Checkpoint-Sha256"] = str(base_checkpoint_sha256).strip()
        if shard_sha256:
            headers["X-Oflo-Shard-Sha256"] = str(shard_sha256).strip()
        if tokens_per_sec is not None and math.isfinite(float(tokens_per_sec)):
            headers["X-Oflo-Tokens-Per-Sec"] = f"{float(tokens_per_sec):.3f}"
        if extra_headers:
            for k, v in extra_headers.items():
                if str(k).strip().lower() == "content-encoding":
                    continue
                headers[str(k)] = str(v)
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/delta"
        size_mib = len(payload_bytes) / (1024.0 * 1024.0)
        _log(
            f"Uploading round {int(round_num)} delta ({size_mib:.2f} MiB) "
            f"for node={node_id} (fmt={norm_fmt}, kind={norm_kind}, mode={norm_sync_mode}, sha256={digest[:12]})"
        )
        t_up0 = time.monotonic()
        status, _, raw = self._request_raw(
            "POST",
            path,
            body=payload_bytes,
            headers=headers,
            timeout_sec=timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0),
        )
        up_sec = time.monotonic() - t_up0
        _log(
            f"Uploaded round {int(round_num)} delta ({size_mib:.2f} MiB) "
            f"for node={node_id} in {up_sec:.2f}s (HTTP {status})"
        )
        if status == 204 or not raw.strip():
            return {"ok": True, "sha256": digest, "bytes": len(payload_bytes)}
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {"ok": True}
        if isinstance(body, Mapping):
            out = dict(body)
            out.setdefault("ok", True)
            out.setdefault("sha256", digest)
            out.setdefault("bytes", len(payload_bytes))
            return out
        return {"ok": True, "sha256": digest, "bytes": len(payload_bytes), "data": body}

    # ------------------------------------------------------------------
    # 4. Dynamic Lease-Aware Barrier: GET /oflo/cluster/train/rounds/{round}/barrier?waitSec=5
    # ------------------------------------------------------------------
    def poll_barrier(self, round_num: int, *, wait_sec: int = 5) -> Dict[str, Any]:
        wait_clamped = max(0, int(wait_sec))
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/barrier?waitSec={wait_clamped}"
        resp = self._request_json(
            "GET",
            path,
            timeout_sec=max(self.timeout_sec, float(wait_clamped) + 15.0),
        )
        return {
            "round": int(resp.get("round", round_num)),
            "readyToMerge": bool(resp.get("readyToMerge", resp.get("ready", False))),
            "pendingNodes": list(resp.get("pendingNodes") or resp.get("pendingNodeIds") or []),
            "completedNodes": list(resp.get("completedNodes") or resp.get("receivedNodeIds") or []),
            "droppedNodes": list(resp.get("droppedNodes") or resp.get("droppedNodeIds") or resp.get("evictedNodeIds") or []),
            "deltas": list(resp.get("deltas") or []),
            "asyncDeltas": list(resp.get("asyncDeltas") or resp.get("async_deltas") or []),
            "asyncNodeIds": list(resp.get("asyncNodeIds") or resp.get("async_node_ids") or []),
            "raw": resp,
        }

    def wait_for_barrier(
        self,
        round_num: int,
        *,
        wait_sec: int = 5,
        max_wait_sec: float = 300.0,
        poll_interval_sec: float = 0.2,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.5, float(max_wait_sec))
        last: Dict[str, Any] = {
            "round": int(round_num),
            "readyToMerge": False,
            "pendingNodes": [],
            "completedNodes": [],
            "droppedNodes": [],
            "deltas": [],
            "asyncDeltas": [],
            "asyncNodeIds": [],
        }
        while True:
            last = self.poll_barrier(round_num, wait_sec=wait_sec)
            if last.get("readyToMerge"):
                return last
            if stop_check is not None and stop_check():
                return last
            if time.monotonic() >= deadline:
                return last
            time.sleep(max(0.05, float(poll_interval_sec)))

    def resolve_delta_payload_bytes(self, delta_entry: Mapping[str, Any]) -> Tuple[bytes, str, str]:
        """Return (wire_bytes, sha256_hex, fmt) from a barrier delta descriptor with SHA-256 verification."""
        fmt = str(delta_entry.get("format") or delta_entry.get("deltaFormat") or "safetensors").strip().lower()
        expected_sha = delta_entry.get("wireSha256") or delta_entry.get("sha256")
        raw: Optional[bytes] = None
        if delta_entry.get("payloadBase64"):
            raw = base64.b64decode(str(delta_entry["payloadBase64"]).encode("ascii"))
        elif delta_entry.get("filePath") or delta_entry.get("path"):
            p = Path(str(delta_entry.get("filePath") or delta_entry.get("path")))
            raw = p.read_bytes()
        elif delta_entry.get("deltaUrl") or delta_entry.get("url"):
            url = str(delta_entry.get("deltaUrl") or delta_entry.get("url"))
            _, resp_hdrs, raw = self._request_raw("GET", url, headers={"Accept-Encoding": "identity"})
            if not expected_sha:
                expected_sha = _header_ci(resp_hdrs, "X-Oflo-Sha256")
            hdr_fmt = _header_ci(resp_hdrs, "X-Oflo-Format") or _header_ci(resp_hdrs, "X-Oflo-Delta-Format")
            if hdr_fmt:
                fmt = hdr_fmt.strip().lower()
        if raw is None:
            raise ClusterClientError(
                f"Barrier delta entry for node {delta_entry.get('nodeId')} has no payloadBase64, filePath, or deltaUrl"
            )
        verified_sha = verify_sha256(
            raw,
            str(expected_sha) if expected_sha else None,
            context=f"delta node={delta_entry.get('nodeId')}",
        )
        return raw, verified_sha, fmt

    # ------------------------------------------------------------------
    # 5. Merged Checkpoint Publish & Pull:
    #    POST /oflo/cluster/train/rounds/{round}/checkpoint
    #    GET  /oflo/cluster/train/rounds/{round}/checkpoint
    # ------------------------------------------------------------------
    def upload_checkpoint(
        self,
        round_num: int,
        payload_bytes: bytes,
        *,
        sha256_hex: Optional[str] = None,
        raw_sha256: Optional[str] = None,
        fmt: str = "safetensors",
        adapter_version: str = "",
        consumed_async_keys: Optional[Sequence[str]] = None,
        async_telemetry: Optional[Mapping[str, Any]] = None,
        sidecar_zstd_bytes: Optional[bytes] = None,
        sidecar_zstd_sha256: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        digest = sha256_hex or sha256_bytes(payload_bytes)
        canonical_raw_sha = str(raw_sha256 or digest).strip()
        headers: Dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-Oflo-Sha256": digest,
            "X-Oflo-Raw-Sha256": canonical_raw_sha,
            "X-Oflo-Format": str(fmt or "safetensors"),
        }
        if adapter_version:
            headers["X-Oflo-Adapter-Version"] = str(adapter_version)
        if consumed_async_keys:
            clean_keys = [str(k).strip() for k in consumed_async_keys if str(k).strip()]
            if clean_keys:
                headers["X-Oflo-Consumed-Async-Keys"] = ",".join(clean_keys)
        if async_telemetry is not None:
            headers["X-Oflo-Async-Telemetry"] = json.dumps(
                dict(async_telemetry), separators=(",", ":"), sort_keys=True
            )
        if extra_headers:
            for k, v in extra_headers.items():
                if str(k).strip().lower() == "content-encoding":
                    continue
                headers[str(k)] = str(v)

        req_timeout = timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0)
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/checkpoint"
        status, _, raw = self._request_raw(
            "POST",
            path,
            body=payload_bytes,
            headers=headers,
            timeout_sec=req_timeout,
        )
        out: Dict[str, Any] = {
            "ok": True,
            "round": int(round_num),
            "sha256": digest,
            "rawSha256": canonical_raw_sha,
            "bytes": len(payload_bytes),
        }
        if status != 204 and raw.strip():
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, Mapping):
                    out = dict(parsed)
                    out.setdefault("ok", True)
                    out.setdefault("round", int(round_num))
                    out.setdefault("sha256", digest)
                    out.setdefault("rawSha256", canonical_raw_sha)
                    out.setdefault("bytes", len(payload_bytes))
            except Exception:
                pass

        # Optional lossless zstd sidecar commit (`POST /checkpoint?sidecar=zstd`)
        if sidecar_zstd_bytes:
            sc_sha = sidecar_zstd_sha256 or sha256_bytes(sidecar_zstd_bytes)
            sc_headers: Dict[str, str] = {
                "Content-Type": "application/octet-stream",
                "X-Oflo-Sha256": sc_sha,
                "X-Oflo-Raw-Sha256": canonical_raw_sha,
                "X-Oflo-Raw-Bytes": str(len(payload_bytes)),
                "X-Oflo-Format": "safetensors+zstd",
            }
            if adapter_version:
                sc_headers["X-Oflo-Adapter-Version"] = str(adapter_version)
            try:
                self._request_raw(
                    "POST",
                    f"{path}?sidecar=zstd",
                    body=sidecar_zstd_bytes,
                    headers=sc_headers,
                    timeout_sec=req_timeout,
                )
                out["sidecarUploaded"] = True
                out["sidecarSha256"] = sc_sha
                out["sidecarBytes"] = len(sidecar_zstd_bytes)
            except Exception as exc:
                _log(f"WARN: optional zstd checkpoint sidecar upload failed for round {round_num}: {exc}")
                out["sidecarUploaded"] = False
        return out

    def download_checkpoint(
        self,
        round_num: int,
        *,
        dest_path: Optional[Union[str, Path]] = None,
        expected_sha256: Optional[str] = None,
        if_none_match: Optional[str] = None,
        accept_formats: Optional[Union[str, Sequence[str]]] = None,
        decode_zstd: bool = True,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/checkpoint"
        if accept_formats is not None:
            if isinstance(accept_formats, str):
                accept_hdr = accept_formats.strip()
            else:
                accept_hdr = ",".join(str(x).strip() for x in accept_formats if str(x).strip())
        elif _wire_codec is not None and _wire_codec.supports_zstd():
            accept_hdr = "safetensors+zstd,safetensors"
        else:
            accept_hdr = "safetensors"

        # Use explicit X-Oflo-Accept-Formats and identity HTTP encoding so urllib3 never auto-decodes
        req_headers: Dict[str, str] = {
            "X-Oflo-Accept-Formats": accept_hdr,
            "Accept-Encoding": "identity",
        }
        if if_none_match:
            clean_etag = str(if_none_match).strip()
            req_headers["If-None-Match"] = clean_etag
        status, resp_headers, wire_raw = self._request_raw(
            "GET",
            path,
            headers=req_headers,
            timeout_sec=timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0),
        )
        if status == 304:
            hdr_sha = (
                _header_ci(resp_headers, "X-Oflo-Raw-Sha256")
                or _header_ci(resp_headers, "X-Oflo-Sha256")
                or str(if_none_match or "")
            ).strip().strip('"')
            return {
                "round": int(round_num),
                "notModified": True,
                "bytes": b"",
                "sizeBytes": 0,
                "wireSizeBytes": 0,
                "sha256": hdr_sha,
                "rawSha256": hdr_sha,
                "wireSha256": hdr_sha,
                "format": "safetensors",
                "wireFormat": "safetensors",
                "compressionRatio": 1.0,
                "adapterVersion": "",
                "path": None,
            }

        hdr_wire_sha = _header_ci(resp_headers, "X-Oflo-Sha256")
        hdr_raw_sha = _header_ci(resp_headers, "X-Oflo-Raw-Sha256")
        if hdr_wire_sha:
            wire_sha = verify_sha256(wire_raw, hdr_wire_sha, context=f"round {round_num} checkpoint (wire header)")
        else:
            wire_sha = sha256_bytes(wire_raw)

        wire_fmt = (
            _header_ci(resp_headers, "X-Oflo-Format")
            or _header_ci(resp_headers, "X-Oflo-Delta-Format")
            or "safetensors"
        ).strip().lower()
        is_zstd_wire = (
            wire_fmt in ("safetensors+zstd", "zstd")
            or (_wire_codec is not None and len(wire_raw) >= 4 and wire_raw[:4] == _wire_codec.ZSTD_MAGIC)
        )

        if is_zstd_wire and decode_zstd:
            if _wire_codec is None:
                raise ClusterClientError("Received safetensors+zstd checkpoint but wire_codec is unavailable")
            try:
                raw_bytes = _wire_codec.decompress_zstd(wire_raw)
            except Exception as exc:
                raise ClusterIntegrityError(f"Failed to decode zstd checkpoint for round {round_num}: {exc}") from exc
            if hdr_raw_sha:
                canonical_sha = verify_sha256(
                    raw_bytes, hdr_raw_sha, context=f"round {round_num} checkpoint (raw header)"
                )
            else:
                canonical_sha = sha256_bytes(raw_bytes)
            if expected_sha256:
                clean_exp = str(expected_sha256).strip().lower()
                if clean_exp.startswith("sha256:"):
                    clean_exp = clean_exp[len("sha256:") :]
                if clean_exp and not (
                    hmac.compare_digest(canonical_sha, clean_exp)
                    or hmac.compare_digest(wire_sha, clean_exp)
                ):
                    raise ClusterIntegrityError(
                        f"SHA-256 mismatch for round {round_num} checkpoint (expected): "
                        f"expected {clean_exp}, got raw={canonical_sha}, wire={wire_sha}"
                    )
            out_bytes = raw_bytes
            out_fmt = "safetensors"
            comp_ratio = round(float(len(raw_bytes)) / float(max(1, len(wire_raw))), 4)
        else:
            if hdr_raw_sha and not is_zstd_wire:
                verify_sha256(wire_raw, hdr_raw_sha, context=f"round {round_num} checkpoint (raw header)")
            if expected_sha256:
                verify_sha256(wire_raw, expected_sha256, context=f"round {round_num} checkpoint (expected)")
            canonical_sha = wire_sha
            out_bytes = wire_raw
            out_fmt = wire_fmt
            comp_ratio = 1.0

        adapter_version = (_header_ci(resp_headers, "X-Oflo-Adapter-Version") or "").strip()
        saved_path: Optional[str] = None
        if dest_path is not None:
            saved_path = str(_atomic_write_bytes(dest_path, out_bytes))
        return {
            "round": int(round_num),
            "notModified": False,
            "bytes": out_bytes,
            "sizeBytes": len(out_bytes),
            "wireSizeBytes": len(wire_raw),
            "sha256": canonical_sha,
            "rawSha256": canonical_sha,
            "wireSha256": wire_sha,
            "format": out_fmt,
            "wireFormat": wire_fmt,
            "compressionRatio": comp_ratio,
            "adapterVersion": adapter_version,
            "path": saved_path,
        }

    # ------------------------------------------------------------------
    # 5b. Worker Demotion Signal:
    #     POST /oflo/cluster/train/rounds/{round}/demote
    # ------------------------------------------------------------------
    def report_worker_demotion(
        self,
        round_num: int,
        *,
        node_id: str,
        model_digest: str = "",
        from_tier: str,
        to_tier: str,
        max_seq_len_cap: Optional[int] = None,
        reason: str = "",
        raise_on_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "nodeId": str(node_id),
            "modelDigest": str(model_digest or ""),
            "fromTier": str(from_tier),
            "toTier": str(to_tier),
            "reason": str(reason or "oom_stepdown"),
        }
        if max_seq_len_cap is not None:
            payload["maxSeqLenCap"] = int(max_seq_len_cap)
        try:
            resp = self._request_json(
                "POST",
                f"/oflo/cluster/train/rounds/{int(round_num)}/demote",
                payload=payload,
                timeout_sec=10.0,
                retries=2,
            )
            return dict(resp)
        except Exception:
            if raise_on_error:
                raise
            return None

    # ------------------------------------------------------------------
    # 6. Tier-3 EvalOffload Work Units:
    #    POST /oflo/cluster/train/workunits/enqueue
    #    GET  /oflo/cluster/train/rounds/{round}/workunits?waitSec=5
    #    POST /oflo/cluster/train/workunits/claim
    #    POST /oflo/cluster/train/workunits/{id}/complete
    # ------------------------------------------------------------------
    def enqueue_workunits(
        self,
        round_num: int,
        workunits: Sequence[Mapping[str, Any]],
        *,
        raise_on_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "round": int(round_num),
            "workunits": [dict(w) for w in workunits],
        }
        try:
            resp = self._request_json(
                "POST",
                "/oflo/cluster/train/workunits/enqueue",
                payload=payload,
                timeout_sec=15.0,
                retries=2,
            )
            return dict(resp)
        except ClusterHttpError as exc:
            if exc.status == 404 and not raise_on_error:
                return None
            if raise_on_error:
                raise
            return None
        except Exception:
            if raise_on_error:
                raise
            return None

    def poll_round_workunits(
        self,
        round_num: int,
        *,
        wait_sec: int = 5,
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        wait_clamped = max(0, int(wait_sec))
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/workunits?waitSec={wait_clamped}"
        try:
            resp = self._request_json(
                "GET",
                path,
                timeout_sec=max(self.timeout_sec, float(wait_clamped) + 15.0),
                retries=2,
            )
            return {
                "ok": bool(resp.get("ok", True)),
                "round": int(resp.get("round", round_num)),
                "workunits": list(resp.get("workunits") or resp.get("workUnits") or []),
                "raw": resp,
            }
        except ClusterHttpError as exc:
            if exc.status == 404 and not raise_on_error:
                return {"ok": False, "round": int(round_num), "workunits": [], "notFound": True}
            if raise_on_error:
                raise
            return {"ok": False, "round": int(round_num), "workunits": [], "error": str(exc)}
        except Exception as exc:
            if raise_on_error:
                raise
            return {"ok": False, "round": int(round_num), "workunits": [], "error": str(exc)}
    def claim_workunit(
        self,
        node_id: str,
        *,
        task_kinds: Optional[Sequence[str]] = None,
        capabilities: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {"nodeId": str(node_id)}
        if task_kinds is not None:
            payload["taskKinds"] = [str(k) for k in task_kinds]
        if capabilities is not None:
            payload["capabilities"] = dict(capabilities)
        try:
            resp = self._request_json("POST", "/oflo/cluster/train/workunits/claim", payload=payload)
        except ClusterHttpError as exc:
            if exc.status == 404:
                return None
            raise
        if not resp:
            return None
        if "workUnit" in resp:
            wu = resp.get("workUnit")
            return dict(wu) if isinstance(wu, Mapping) and wu else None
        if resp.get("id") or resp.get("workUnitId"):
            return resp
        return None

    def complete_workunit(
        self,
        workunit_id: str,
        *,
        node_id: str,
        ok: bool = True,
        result: Optional[Any] = None,
        error: Optional[str] = None,
        metrics: Optional[Mapping[str, Any]] = None,
        checkpoint_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        safe_id = urllib.parse.quote(str(workunit_id), safe="")
        payload: Dict[str, Any] = {
            "nodeId": str(node_id),
            "ok": bool(ok),
            "result": result,
            "error": str(error) if error else None,
            "metrics": dict(metrics or {}),
        }
        if checkpoint_sha256:
            payload["checkpointSha256"] = str(checkpoint_sha256).strip()
        try:
            return self._request_json(
                "POST",
                f"/oflo/cluster/train/workunits/{safe_id}/complete",
                payload=payload,
            )
        except ClusterHttpError as exc:
            if exc.status == 409:
                return {"ok": False, "stale": True, "status": 409, "error": str(exc)}
            raise

    # ------------------------------------------------------------------
    # 7. Session Lifecycle & Status:
    #    POST /oflo/cluster/train/prewarm
    #    GET  /oflo/cluster/train/status
    #    POST /oflo/cluster/train/session/end
    # ------------------------------------------------------------------
    def prewarm_session(
        self,
        session_id: Optional[str] = None,
        *,
        base_model_tag: str = "",
        base_model_digest: str = "",
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
        max_seq_len: Optional[int] = None,
        sync_every_steps: Optional[int] = None,
        start_round: int = 0,
        parallelism_mode: Optional[str] = None,
        pipeline_stage0_supported: Optional[bool] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        raise_on_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Notify coordinator :11438 to pre-warm worker GPUs in parallel at t=0s (best-effort, non-fatal on 404/network error)."""
        payload: Dict[str, Any] = {
            "sessionId": str(session_id or f"prewarm-r{max(0, int(start_round))}"),
            "startRound": max(0, int(start_round)),
        }
        if base_model_tag:
            payload["baseModelTag"] = str(base_model_tag)
        if base_model_digest:
            payload["baseModelDigest"] = str(base_model_digest)
        if lora_r is not None:
            payload["loraR"] = int(lora_r)
        if lora_alpha is not None:
            payload["loraAlpha"] = int(lora_alpha)
        if target_modules is not None:
            payload["targetModules"] = [str(m) for m in target_modules]
        if max_seq_len is not None:
            payload["maxSeqLen"] = int(max_seq_len)
        if sync_every_steps is not None:
            payload["syncEverySteps"] = int(sync_every_steps)
        if parallelism_mode is not None and str(parallelism_mode).strip():
            payload["parallelismMode"] = str(parallelism_mode).strip()
        if pipeline_stage0_supported is not None:
            payload["pipelineStage0Supported"] = bool(pipeline_stage0_supported)
        if master_addr is not None and str(master_addr).strip():
            payload["masterAddr"] = str(master_addr).strip()
        if master_port is not None:
            payload["masterPort"] = int(master_port)
        try:
            resp = self._request_json(
                "POST",
                "/oflo/cluster/train/prewarm",
                payload=payload,
                timeout_sec=10.0,
                retries=1,
            )
            out = dict(resp) if isinstance(resp, Mapping) else {}
            out.setdefault("ok", True)
            plan_obj = out.get("plan") if isinstance(out.get("plan"), Mapping) else {}
            if "parallelismMode" not in out and plan_obj.get("parallelismMode") is not None:
                out["parallelismMode"] = plan_obj.get("parallelismMode")
            if "pipelineStages" not in out and isinstance(plan_obj.get("pipelineStages"), list):
                out["pipelineStages"] = list(plan_obj.get("pipelineStages") or [])
            return out
        except ClusterHttpError as exc:
            if exc.status == 404 and not raise_on_error:
                return None
            if raise_on_error:
                raise
            return None
        except Exception:
            if raise_on_error:
                raise
            return None

    def get_train_status(
        self,
        *,
        timeout_sec: float = 5.0,
        raise_on_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Fetch live cluster training status from GET /oflo/cluster/train/status (returns dict or None cleanly)."""
        try:
            resp = self._request_json(
                "GET",
                "/oflo/cluster/train/status",
                timeout_sec=float(timeout_sec),
                retries=1,
            )
            return dict(resp) if isinstance(resp, Mapping) else None
        except Exception:
            if raise_on_error:
                raise
            return None

    def stop_training(
        self,
        session_id: Optional[str] = None,
        *,
        reason: Optional[str] = None,
        raise_on_error: bool = False,
    ) -> bool:
        """Notify coordinator :11438 POST /oflo/cluster/train/stop scoped to sessionId."""
        payload: Dict[str, Any] = {}
        if session_id:
            payload["sessionId"] = str(session_id)
        if reason:
            payload["reason"] = str(reason)
        try:
            self._request_json(
                "POST",
                "/oflo/cluster/train/stop",
                payload=payload,
                timeout_sec=5.0,
                retries=1,
            )
            return True
        except ClusterHttpError as exc:
            if exc.status == 404 and not raise_on_error:
                return False
            if raise_on_error:
                raise
            return False
        except Exception:
            if raise_on_error:
                raise
            return False

    def end_session(
        self,
        session_id: Optional[str] = None,
        *,
        reason: Optional[str] = None,
        raise_on_error: bool = False,
    ) -> bool:
        """Notify coordinator :11438 that the training session ended (tries session-end, falls back to session/end)."""
        payload: Dict[str, Any] = {}
        if session_id:
            payload["sessionId"] = str(session_id)
        if reason:
            payload["reason"] = str(reason)
        for endpoint in ("/oflo/cluster/train/session-end", "/oflo/cluster/train/session/end"):
            try:
                self._request_json(
                    "POST",
                    endpoint,
                    payload=payload,
                    timeout_sec=5.0,
                    retries=1,
                )
                return True
            except ClusterHttpError as exc:
                if exc.status == 404:
                    continue
                if raise_on_error:
                    raise
                return False
            except Exception:
                if raise_on_error:
                    raise
                return False
        return False

    # ------------------------------------------------------------------
    # 8. Local Worker Phase Reporting:
    #    POST http://127.0.0.1:11438/oflo/cluster/worker/phase
    # ------------------------------------------------------------------
    def report_worker_phase(
        self,
        phase: str,
        *,
        worker_error: Optional[str] = None,
        throughput_metric: Optional[float] = None,
        extra: Optional[Mapping[str, Any]] = None,
        raise_on_error: bool = False,
    ) -> bool:
        norm_phase = normalize_worker_phase(phase, default="error" if worker_error else "idle")
        payload: Dict[str, Any] = {
            "workerPhase": norm_phase,
            "workerError": str(worker_error) if worker_error else None,
            "throughputMetric": float(throughput_metric) if throughput_metric is not None else None,
        }
        if extra:
            payload.update(dict(extra))
        try:
            self._request_json(
                "POST",
                "/oflo/cluster/worker/phase",
                payload=payload,
                base_url=self.local_worker_url,
                timeout_sec=3.0,
                retries=1,
            )
            return True
        except Exception:
            if raise_on_error:
                raise
            return False


def report_worker_phase(
    phase: str,
    *,
    worker_error: Optional[str] = None,
    throughput_metric: Optional[float] = None,
    local_worker_url: Optional[str] = None,
    auth_token: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
    raise_on_error: bool = False,
) -> bool:
    """Convenience helper to post live workerPhase/workerError/throughputMetric to local :11438."""
    cli = ClusterControlClient(
        coordinator_url=local_worker_url or DEFAULT_LOCAL_WORKER_URL,
        auth_token=auth_token,
        local_worker_url=local_worker_url or DEFAULT_LOCAL_WORKER_URL,
        timeout_sec=3.0,
        max_retries=1,
    )
    return cli.report_worker_phase(
        phase,
        worker_error=worker_error,
        throughput_metric=throughput_metric,
        extra=extra,
        raise_on_error=raise_on_error,
    )
