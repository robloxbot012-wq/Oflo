#!/usr/bin/env python3
"""Overlapped Background Delta Uploader for Wi-Fi / Decoupled Async Workers.

Hides Wi-Fi serialization, lossless Zstd compression, and HTTP upload latency
behind the worker GPU's next training round:
- Pre-upload local ``isfinite`` gate rejects NaN/Inf deltas before burning Wi-Fi bandwidth.
- Detached CPU snapshot handoff (``< 10 ms``) guarantees zero aliasing to live GPU
  parameters while Round ``N+1`` runs concurrently.
- Bounded queue (``maxsize=2``) evicts the oldest stale unsent ticket when full
  (never OOMs, never deadlocks).
- Background daemon thread runs Zstd encoding + retry/backoff (``0.5s, 1.5s, 3.0s``).
- Atomic ``resync_event`` + ``resync_target`` signals clean round-boundary checkpoint
  resync on HTTP 409 / ``resyncRequired`` without mutating live GPU weights mid-step.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import inspect
import math
import random
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import wire_codec

try:
    from cluster_client import ClusterIntegrityError as _ClusterIntegrityError  # type: ignore
except Exception:
    _ClusterIntegrityError = None  # type: ignore

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404, 413, 422})


def _is_integrity_error(exc: BaseException) -> bool:
    if _ClusterIntegrityError is not None and isinstance(exc, _ClusterIntegrityError):
        return True
    return type(exc).__name__ == "ClusterIntegrityError"


@dataclasses.dataclass
class UploadTicket:
    """Self-contained delta/weight upload job handed off from the GPU thread."""

    worker_round: int
    node_id: str
    base_checkpoint_round: int
    base_checkpoint_sha256: str
    tensors: Dict[str, Any]
    payload_kind: str = "delta"
    wire_dtype: str = "bf16"
    fmt: str = wire_codec.FMT_SAFETENSORS_ZSTD
    adapter_config: Optional[Dict[str, Any]] = None
    sample_count: int = 1
    actual_trained_samples: Optional[int] = None
    steps_completed: int = 1
    samples_per_sec: Optional[float] = None
    steps_per_sec: float = 0.0
    tokens_per_sec: Optional[float] = None
    sync_mode: str = "async_bounded"
    shard_sha256: Optional[str] = None
    metadata: Optional[Dict[str, str]] = None
    enqueued_monotonic: float = dataclasses.field(default_factory=time.monotonic)


@dataclasses.dataclass(frozen=True)
class UploadResult:
    """Outcome of a single background delta upload attempt sequence."""

    worker_round: int
    node_id: str
    ok: bool
    accepted: bool
    resync_required: bool = False
    latest_checkpoint_round: Optional[int] = None
    latest_checkpoint_sha256: Optional[str] = None
    staleness_tau: Optional[int] = None
    wire_bytes: int = 0
    raw_bytes: int = 0
    compression_ratio: float = 1.0
    attempts: int = 1
    elapsed_sec: float = 0.0
    error: Optional[str] = None
    response: Optional[Dict[str, Any]] = None


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _iter_floats(val: Any) -> Iterator[float]:
    if isinstance(val, (list, tuple)):
        for x in val:
            yield from _iter_floats(x)
    else:
        yield float(val)


def check_tensors_finite(tensors: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
    """Return ``(True, None)`` if every tensor is finite, else ``(False, offending_key)``."""
    torch_mod = sys.modules.get("torch")
    for key, val in tensors.items():
        if torch_mod is not None and isinstance(val, torch_mod.Tensor):
            if not bool(torch_mod.isfinite(val.detach()).all().item()):
                return False, str(key)
        elif np is not None and isinstance(val, np.ndarray):
            if not bool(np.isfinite(val).all()):
                return False, str(key)
        else:
            if not all(math.isfinite(x) for x in _iter_floats(val)):
                return False, str(key)
    return True, None


def snapshot_tensors_to_cpu(tensors: Mapping[str, Any]) -> Dict[str, Any]:
    """Synchronize CUDA (if any tensor resides on GPU) and clone detached CPU tensors."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        has_cuda = any(
            isinstance(v, torch_mod.Tensor) and v.is_cuda for v in tensors.values()
        )
        if has_cuda:
            try:
                torch_mod.cuda.synchronize()
            except Exception:
                pass

    snapshot: Dict[str, Any] = {}
    for key, val in tensors.items():
        if torch_mod is not None and isinstance(val, torch_mod.Tensor):
            snapshot[str(key)] = val.detach().to(device="cpu").contiguous().clone()
        elif np is not None and isinstance(val, np.ndarray):
            snapshot[str(key)] = np.ascontiguousarray(val).copy()
        else:
            snapshot[str(key)] = copy.deepcopy(val)
    return snapshot


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count >= 2


def _extract_resync_fields(obj: Any) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    if not isinstance(obj, Mapping):
        return None, None, None
    raw_rd = obj.get("latestCheckpointRound")
    if raw_rd is None:
        raw_rd = obj.get("latest_checkpoint_round")
    latest_rd: Optional[int] = None
    if raw_rd is not None:
        try:
            latest_rd = int(raw_rd)
        except (TypeError, ValueError):
            latest_rd = None
    latest_sha = obj.get("latestCheckpointSha256") or obj.get("latest_checkpoint_sha256")
    reason = obj.get("rejectReason") or obj.get("reject_reason") or obj.get("error")
    return (
        latest_rd,
        str(latest_sha).strip() if latest_sha else None,
        str(reason).strip() if reason else None,
    )


class OverlappedDeltaUploader:
    """Bounded single-daemon-thread uploader overlapping Wi-Fi delta transfer with GPU compute."""

    def __init__(
        self,
        upload_fn: Callable[..., Mapping[str, Any]],
        *,
        maxsize: int = 2,
        max_retries: int = 3,
        retry_delays: Sequence[float] = (0.5, 1.5, 3.0),
        zstd_level: int = wire_codec.DEFAULT_ZSTD_LEVEL,
        circuit_failure_threshold: int = 5,
        circuit_recovery_timeout_sec: float = 15.0,
        on_result: Optional[Callable[[UploadResult], None]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._upload_fn = upload_fn
        self._upload_takes_two_args = _accepts_two_positional_args(upload_fn)
        self.maxsize = max(1, int(maxsize))
        self.max_retries = max(0, int(max_retries))
        self.retry_delays: Tuple[float, ...] = tuple(max(0.0, float(d)) for d in retry_delays) or (0.5,)
        self._zstd_level = int(zstd_level)
        self._cb_failure_threshold = max(1, int(circuit_failure_threshold))
        self._cb_recovery_timeout_sec = max(0.05, float(circuit_recovery_timeout_sec))
        self._cb_state: str = "CLOSED"
        self._cb_consecutive_failures: int = 0
        self._cb_opened_until: float = 0.0
        self._on_result = on_result
        self._log_fn = log_fn

        self._lock = threading.Lock()
        self._work_cond = threading.Condition(self._lock)
        self._drain_cond = threading.Condition(self._lock)
        self._queue: Deque[UploadTicket] = collections.deque()
        self._in_flight: bool = False
        self._closed: bool = False
        self._stop_event = threading.Event()

        # Atomic resync fencing state
        self.resync_event = threading.Event()
        self._resync_target: Optional[Dict[str, Any]] = None

        # Telemetry counters
        self._enqueued_count: int = 0
        self._succeeded_count: int = 0
        self._failed_count: int = 0
        self._evicted_stale_count: int = 0
        self._quarantined_non_finite_count: int = 0
        self._resync_requests_count: int = 0
        self._total_wire_bytes: int = 0
        self._total_raw_bytes: int = 0
        self._last_compression_ratio: float = 1.0
        self._last_result: Optional[UploadResult] = None
        self._results: Deque[UploadResult] = collections.deque(maxlen=32)

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="oflo-delta-uploader",
            daemon=True,
        )
        self._thread.start()

    def _emit(self, msg: str) -> None:
        if self._log_fn is not None:
            try:
                self._log_fn(msg)
            except Exception:
                pass

    @property
    def resync_target(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._resync_target) if self._resync_target is not None else None

    def enqueue(self, ticket: UploadTicket) -> bool:
        """Snapshot tensors onto detached CPU memory, enforce finite gate, and enqueue non-blockingly.

        Returns ``True`` if queued, ``False`` if quarantined (non-finite) or uploader is closed.
        When the queue is full (``len == maxsize``), evicts the oldest stale unsent ticket.
        """
        with self._lock:
            if self._closed:
                return False

        # Snapshot to detached CPU memory before returning control to the GPU thread
        cpu_snapshot = snapshot_tensors_to_cpu(ticket.tensors)
        is_finite, bad_key = check_tensors_finite(cpu_snapshot)
        if not is_finite:
            with self._lock:
                self._quarantined_non_finite_count += 1
            self._emit(
                f"WARN: pre-upload isfinite gate quarantined round={ticket.worker_round} "
                f"node={ticket.node_id} (non-finite tensor {bad_key!r}); skipping upload."
            )
            return False

        safe_ticket = dataclasses.replace(
            ticket,
            tensors=cpu_snapshot,
            adapter_config=copy.deepcopy(ticket.adapter_config) if ticket.adapter_config is not None else None,
            metadata=dict(ticket.metadata) if ticket.metadata is not None else None,
            enqueued_monotonic=time.monotonic(),
        )

        with self._lock:
            if self._closed:
                return False
            while len(self._queue) >= self.maxsize:
                evicted = self._queue.popleft()
                self._evicted_stale_count += 1
                self._emit(
                    f"overlapped_upload_stale_eviction: dropped stale unsent round={evicted.worker_round} "
                    f"node={evicted.node_id} to queue round={safe_ticket.worker_round}"
                )
            self._queue.append(safe_ticket)
            self._enqueued_count += 1
            self._work_cond.notify()
        return True

    def consume_resync_request(self) -> Optional[Dict[str, Any]]:
        """Atomically read and clear any pending 409 / ``resyncRequired`` target."""
        with self._lock:
            if not self.resync_event.is_set() and self._resync_target is None:
                return None
            target = dict(self._resync_target) if self._resync_target is not None else {}
            self._resync_target = None
            self.resync_event.clear()
            return target

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enqueued": self._enqueued_count,
                "succeeded": self._succeeded_count,
                "failed": self._failed_count,
                "evictedStale": self._evicted_stale_count,
                "quarantinedNonFinite": self._quarantined_non_finite_count,
                "resyncRequests": self._resync_requests_count,
                "pendingCount": len(self._queue),
                "inFlight": self._in_flight,
                "totalWireBytes": self._total_wire_bytes,
                "totalRawBytes": self._total_raw_bytes,
                "lastCompressionRatio": self._last_compression_ratio,
                "resyncPending": self.resync_event.is_set(),
                "circuitState": self._cb_state_locked(),
                "lastResult": dataclasses.asdict(self._last_result) if self._last_result is not None else None,
            }

    def _cb_state_locked(self) -> str:
        if self._cb_state == "OPEN" and time.monotonic() >= self._cb_opened_until:
            return "HALF_OPEN"
        return self._cb_state

    def _cb_allow_ticket(self) -> Tuple[bool, float, bool]:
        now = time.monotonic()
        with self._lock:
            if self._cb_state == "CLOSED":
                return True, 0.0, False
            if self._cb_state == "OPEN":
                rem = self._cb_opened_until - now
                if rem > 0.0:
                    return False, rem, False
                self._cb_state = "HALF_OPEN"
                return True, 0.0, True
            return True, 0.0, True

    def _cb_record_success(self) -> None:
        with self._lock:
            self._cb_state = "CLOSED"
            self._cb_consecutive_failures = 0
            self._cb_opened_until = 0.0

    def _cb_record_non_tripping(self) -> None:
        with self._lock:
            if self._cb_state == "HALF_OPEN":
                self._cb_state = "CLOSED"
                self._cb_consecutive_failures = 0
                self._cb_opened_until = 0.0

    def _cb_record_transient_failure(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self._cb_state == "HALF_OPEN":
                self._cb_state = "OPEN"
                self._cb_opened_until = now + self._cb_recovery_timeout_sec * random.uniform(0.75, 1.25)
                return
            self._cb_consecutive_failures += 1
            if self._cb_consecutive_failures >= self._cb_failure_threshold:
                self._cb_state = "OPEN"
                self._cb_opened_until = now + self._cb_recovery_timeout_sec * random.uniform(0.75, 1.25)

    def recent_results(self) -> List[UploadResult]:
        with self._lock:
            return list(self._results)

    def flush(self, timeout_sec: float = 15.0) -> bool:
        """Wait until all queued and in-flight uploads finish (returns False on timeout)."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._lock:
            while self._queue or self._in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._drain_cond.wait(timeout=remaining)
            return True

    def close(self, timeout_sec: float = 15.0) -> bool:
        """Drain pending uploads, shut down the daemon thread, and return drain success."""
        drained = self.flush(timeout_sec=timeout_sec)
        with self._lock:
            self._closed = True
            self._stop_event.set()
            self._work_cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.5, min(5.0, float(timeout_sec))))
        return drained

    def __enter__(self) -> "OverlappedDeltaUploader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def _record_resync(
        self,
        *,
        worker_round: int,
        latest_round: Optional[int],
        latest_sha: Optional[str],
        reason: str,
    ) -> None:
        with self._lock:
            self._resync_target = {
                "workerRound": int(worker_round),
                "latestCheckpointRound": latest_round,
                "latestCheckpointSha256": latest_sha,
                "reason": reason,
            }
            self._resync_requests_count += 1
            self.resync_event.set()

    def _execute_ticket(self, ticket: UploadTicket) -> UploadResult:
        t0 = time.monotonic()
        allowed, retry_after, is_probe = self._cb_allow_ticket()
        if not allowed:
            msg = f"circuit_breaker_open (retry in {retry_after:.2f}s)"
            self._emit(
                f"WARN: overlapped upload round={ticket.worker_round} fast-failed: {msg}"
            )
            return UploadResult(
                worker_round=ticket.worker_round,
                node_id=ticket.node_id,
                ok=False,
                accepted=False,
                resync_required=False,
                attempts=0,
                elapsed_sec=round(time.monotonic() - t0, 4),
                error=msg,
            )

        encoded = wire_codec.encode_lora_wire_payload(
            ticket.tensors,
            adapter_config=ticket.adapter_config,
            metadata=ticket.metadata,
            fmt=ticket.fmt,
            wire_dtype=ticket.wire_dtype,
            payload_kind=ticket.payload_kind,
            zstd_level=self._zstd_level,
        )

        max_attempts = 1 if is_probe else (1 + self.max_retries)
        last_err: Optional[str] = None
        attempts_used = 0
        transient_failure = False

        for attempt in range(max_attempts):
            attempts_used = attempt + 1
            try:
                if self._upload_takes_two_args:
                    resp = self._upload_fn(ticket, encoded)
                else:
                    resp = self._upload_fn(ticket)
                self._cb_record_success()
                resp_dict = dict(resp) if isinstance(resp, Mapping) else {"ok": True}
                resync_req = bool(
                    resp_dict.get("resyncRequired")
                    or resp_dict.get("resync_required")
                    or (resp_dict.get("accepted") is False)
                )
                latest_rd, latest_sha, reason = _extract_resync_fields(resp_dict)
                tau_raw = resp_dict.get("stalenessTau", resp_dict.get("staleness_tau"))
                tau_val = int(tau_raw) if tau_raw is not None else None
                if resync_req:
                    self._record_resync(
                        worker_round=ticket.worker_round,
                        latest_round=latest_rd,
                        latest_sha=latest_sha,
                        reason=reason or "resync_required",
                    )
                    return UploadResult(
                        worker_round=ticket.worker_round,
                        node_id=ticket.node_id,
                        ok=True,
                        accepted=False,
                        resync_required=True,
                        latest_checkpoint_round=latest_rd,
                        latest_checkpoint_sha256=latest_sha,
                        staleness_tau=tau_val,
                        wire_bytes=len(encoded.wire_bytes),
                        raw_bytes=len(encoded.raw_bytes),
                        compression_ratio=encoded.compression_ratio,
                        attempts=attempts_used,
                        elapsed_sec=round(time.monotonic() - t0, 4),
                        error=reason,
                        response=resp_dict,
                    )

                return UploadResult(
                    worker_round=ticket.worker_round,
                    node_id=ticket.node_id,
                    ok=bool(resp_dict.get("ok", True)),
                    accepted=bool(resp_dict.get("accepted", True)),
                    resync_required=False,
                    latest_checkpoint_round=latest_rd,
                    latest_checkpoint_sha256=latest_sha,
                    staleness_tau=tau_val,
                    wire_bytes=len(encoded.wire_bytes),
                    raw_bytes=len(encoded.raw_bytes),
                    compression_ratio=encoded.compression_ratio,
                    attempts=attempts_used,
                    elapsed_sec=round(time.monotonic() - t0, 4),
                    response=resp_dict,
                )
            except Exception as exc:
                status = getattr(exc, "status", None)
                if status is None:
                    status = getattr(exc, "code", None)
                body = getattr(exc, "body", None)
                if status == 409:
                    self._cb_record_non_tripping()
                    latest_rd, latest_sha, reason = _extract_resync_fields(body)
                    self._record_resync(
                        worker_round=ticket.worker_round,
                        latest_round=latest_rd,
                        latest_sha=latest_sha,
                        reason=reason or str(exc),
                    )
                    return UploadResult(
                        worker_round=ticket.worker_round,
                        node_id=ticket.node_id,
                        ok=False,
                        accepted=False,
                        resync_required=True,
                        latest_checkpoint_round=latest_rd,
                        latest_checkpoint_sha256=latest_sha,
                        wire_bytes=len(encoded.wire_bytes),
                        raw_bytes=len(encoded.raw_bytes),
                        compression_ratio=encoded.compression_ratio,
                        attempts=attempts_used,
                        elapsed_sec=round(time.monotonic() - t0, 4),
                        error=str(exc),
                        response=dict(body) if isinstance(body, Mapping) else None,
                    )

                last_err = f"{type(exc).__name__}: {exc}"
                is_permanent = (
                    isinstance(exc, (ValueError, TypeError))
                    or _is_integrity_error(exc)
                    or (isinstance(status, int) and status in _PERMANENT_HTTP_CODES)
                )
                if is_permanent:
                    self._cb_record_non_tripping()
                    self._emit(
                        f"WARN: overlapped upload round={ticket.worker_round} permanent error "
                        f"({last_err}); failing fast without retry."
                    )
                    return UploadResult(
                        worker_round=ticket.worker_round,
                        node_id=ticket.node_id,
                        ok=False,
                        accepted=False,
                        resync_required=False,
                        wire_bytes=len(encoded.wire_bytes),
                        raw_bytes=len(encoded.raw_bytes),
                        compression_ratio=encoded.compression_ratio,
                        attempts=attempts_used,
                        elapsed_sec=round(time.monotonic() - t0, 4),
                        error=last_err,
                        response=dict(body) if isinstance(body, Mapping) else None,
                    )

                transient_failure = True
                if attempt + 1 < max_attempts:
                    base_delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)]
                    delay = max(0.0, base_delay * random.uniform(0.75, 1.25))
                    self._emit(
                        f"WARN: overlapped upload round={ticket.worker_round} attempt {attempts_used}/{max_attempts} "
                        f"failed ({last_err}); retrying in {delay:.2f}s"
                    )
                    if self._stop_event.wait(timeout=delay):
                        break

        if transient_failure:
            self._cb_record_transient_failure()

        return UploadResult(
            worker_round=ticket.worker_round,
            node_id=ticket.node_id,
            ok=False,
            accepted=False,
            resync_required=False,
            wire_bytes=len(encoded.wire_bytes),
            raw_bytes=len(encoded.raw_bytes),
            compression_ratio=encoded.compression_ratio,
            attempts=attempts_used,
            elapsed_sec=round(time.monotonic() - t0, 4),
            error=last_err or "upload_failed",
        )

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._closed:
                    self._work_cond.wait()
                if not self._queue and self._closed:
                    self._drain_cond.notify_all()
                    return
                ticket = self._queue.popleft()
                self._in_flight = True

            try:
                result = self._execute_ticket(ticket)
            except Exception as exc:
                result = UploadResult(
                    worker_round=ticket.worker_round,
                    node_id=ticket.node_id,
                    ok=False,
                    accepted=False,
                    error=f"{type(exc).__name__}: {exc}",
                )

            with self._lock:
                if result.ok and result.accepted:
                    self._succeeded_count += 1
                elif not result.resync_required:
                    self._failed_count += 1
                self._total_wire_bytes += int(result.wire_bytes)
                self._total_raw_bytes += int(result.raw_bytes)
                if result.compression_ratio > 0:
                    self._last_compression_ratio = result.compression_ratio
                self._last_result = result
                self._results.append(result)
                self._in_flight = False
                if not self._queue:
                    self._drain_cond.notify_all()

            if self._on_result is not None:
                try:
                    self._on_result(result)
                except Exception:
                    pass
