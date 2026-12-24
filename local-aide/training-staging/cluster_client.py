#!/usr/bin/env python3
"""
Authenticated stdlib HTTP client for Oflo's unified Rust :11438 Cluster Control Plane.

Locked canonical wire contract (1-to-1 with rust/oflo-core :11438):
  - Coordinator URL: OFLO_CLUSTER_COORDINATOR_URL (default http://127.0.0.1:11438)
  - Auth: Authorization: Bearer <OFLO_CLUSTER_TOKEN>
  - Endpoints:
      POST /oflo/cluster/train/rounds/begin
      GET  /oflo/cluster/train/rounds/{round}/shard/{node_id}
      POST /oflo/cluster/train/rounds/{round}/delta
      GET  /oflo/cluster/train/rounds/{round}/barrier?waitSec=5
      POST /oflo/cluster/train/rounds/{round}/checkpoint
      GET  /oflo/cluster/train/rounds/{round}/checkpoint
      POST /oflo/cluster/train/workunits/claim
      POST /oflo/cluster/train/workunits/{id}/complete
      POST http://127.0.0.1:11438/oflo/cluster/worker/phase
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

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


def _atomic_write_bytes(path: Union[str, Path], payload: bytes) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_bytes(payload)
    os.replace(str(tmp), str(dst))
    return dst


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

        req_headers = self._base_headers(headers)
        req_timeout = float(timeout_sec) if timeout_sec is not None else self.timeout_sec
        attempts = max(1, int(retries)) if retries is not None else self.max_retries
        last_exc: Optional[BaseException] = None

        for attempt in range(attempts):
            req = urllib.request.Request(url, data=body, headers=req_headers, method=method.upper())
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                    raw = resp.read()
                    return status, resp_headers, raw
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                err_body = b""
                try:
                    err_body = exc.read()
                except Exception:
                    pass
                parsed: Any = None
                msg = exc.reason or f"HTTP {status}"
                if err_body:
                    try:
                        parsed = json.loads(err_body.decode("utf-8", errors="replace"))
                        if isinstance(parsed, Mapping):
                            msg = str(parsed.get("error") or parsed.get("message") or msg)
                    except Exception:
                        msg = err_body.decode("utf-8", errors="replace")[:300]
                if status in _TRANSIENT_HTTP_CODES and attempt + 1 < attempts:
                    last_exc = ClusterHttpError(status, url, msg, body=parsed)
                    time.sleep(self.retry_backoff_sec * (2 ** attempt))
                    continue
                raise ClusterHttpError(status, url, msg, body=parsed) from exc
            except (urllib.error.URLError, OSError) as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_sec * (2 ** attempt))
                    continue
                raise ClusterClientError(f"{method.upper()} {url} failed after {attempts} attempts: {exc}") from exc

        raise ClusterClientError(f"{method.upper()} {url} failed: {last_exc}")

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
        if extra:
            body.update(dict(extra))

        resp = self._request_json("POST", "/oflo/cluster/train/rounds/begin", payload=body)
        plan_obj = resp.get("plan") if isinstance(resp.get("plan"), Mapping) else {}
        participants = list(resp.get("participants") or plan_obj.get("participants") or [])
        tier3_nodes = list(resp.get("tier3Nodes") or plan_obj.get("tier3Nodes") or [])
        if "isSolo" in resp:
            is_solo = bool(resp["isSolo"])
        elif "soloMode" in resp:
            is_solo = bool(resp["soloMode"])
        else:
            is_solo = len(participants) <= 1
        resp_lora_r = resp.get("loraR", plan_obj.get("loraR"))
        resp_lora_alpha = resp.get("loraAlpha", plan_obj.get("loraAlpha"))
        resp_targets = resp.get("targetModules", plan_obj.get("targetModules"))
        return {
            "round": int(resp.get("round", round_num)),
            "isSolo": is_solo,
            "serverProfile": dict(resp.get("serverProfile") or plan_obj.get("serverProfile") or {}),
            "participants": participants,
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
        steps_per_sec: float = 0.0,
        fmt: str = "safetensors",
        sha256_hex: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        digest = sha256_hex or sha256_bytes(payload_bytes)
        headers: Dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-Oflo-Sha256": digest,
            "X-Oflo-Node-Id": str(node_id),
            "X-Oflo-Sample-Count": str(int(sample_count)),
            "X-Oflo-Steps-Completed": str(int(steps_completed)),
            "X-Oflo-Steps-Per-Sec": f"{float(steps_per_sec):.6f}",
            "X-Oflo-Format": str(fmt or "safetensors"),
        }
        if extra_headers:
            headers.update({str(k): str(v) for k, v in extra_headers.items()})
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/delta"
        status, _, raw = self._request_raw(
            "POST",
            path,
            body=payload_bytes,
            headers=headers,
            timeout_sec=timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0),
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
        """Return (raw_bytes, sha256_hex, fmt) from a barrier delta descriptor with SHA-256 verification."""
        fmt = str(delta_entry.get("format") or "safetensors").strip().lower()
        expected_sha = delta_entry.get("sha256")
        raw: Optional[bytes] = None
        if delta_entry.get("payloadBase64"):
            raw = base64.b64decode(str(delta_entry["payloadBase64"]).encode("ascii"))
        elif delta_entry.get("filePath") or delta_entry.get("path"):
            p = Path(str(delta_entry.get("filePath") or delta_entry.get("path")))
            raw = p.read_bytes()
        elif delta_entry.get("deltaUrl") or delta_entry.get("url"):
            url = str(delta_entry.get("deltaUrl") or delta_entry.get("url"))
            _, resp_hdrs, raw = self._request_raw("GET", url)
            if not expected_sha:
                expected_sha = _header_ci(resp_hdrs, "X-Oflo-Sha256")
            hdr_fmt = _header_ci(resp_hdrs, "X-Oflo-Format")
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
        fmt: str = "safetensors",
        adapter_version: str = "",
        extra_headers: Optional[Mapping[str, str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        digest = sha256_hex or sha256_bytes(payload_bytes)
        headers: Dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-Oflo-Sha256": digest,
            "X-Oflo-Format": str(fmt or "safetensors"),
        }
        if adapter_version:
            headers["X-Oflo-Adapter-Version"] = str(adapter_version)
        if extra_headers:
            headers.update({str(k): str(v) for k, v in extra_headers.items()})
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/checkpoint"
        status, _, raw = self._request_raw(
            "POST",
            path,
            body=payload_bytes,
            headers=headers,
            timeout_sec=timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0),
        )
        if status == 204 or not raw.strip():
            return {"ok": True, "round": int(round_num), "sha256": digest, "bytes": len(payload_bytes)}
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, Mapping):
                out = dict(parsed)
                out.setdefault("ok", True)
                out.setdefault("sha256", digest)
                out.setdefault("bytes", len(payload_bytes))
                return out
        except Exception:
            pass
        return {"ok": True, "round": int(round_num), "sha256": digest, "bytes": len(payload_bytes)}

    def download_checkpoint(
        self,
        round_num: int,
        *,
        dest_path: Optional[Union[str, Path]] = None,
        expected_sha256: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        path = f"/oflo/cluster/train/rounds/{int(round_num)}/checkpoint"
        _, resp_headers, raw = self._request_raw(
            "GET",
            path,
            timeout_sec=timeout_sec if timeout_sec is not None else max(self.timeout_sec, 120.0),
        )
        hdr_sha = _header_ci(resp_headers, "X-Oflo-Sha256")
        if hdr_sha:
            actual_sha = verify_sha256(raw, hdr_sha, context=f"round {round_num} checkpoint (header)")
        else:
            actual_sha = sha256_bytes(raw)
        if expected_sha256:
            verify_sha256(raw, expected_sha256, context=f"round {round_num} checkpoint (expected)")

        fmt = (_header_ci(resp_headers, "X-Oflo-Format") or "safetensors").strip().lower()
        adapter_version = (_header_ci(resp_headers, "X-Oflo-Adapter-Version") or "").strip()
        saved_path: Optional[str] = None
        if dest_path is not None:
            saved_path = str(_atomic_write_bytes(dest_path, raw))
        return {
            "round": int(round_num),
            "bytes": raw,
            "sizeBytes": len(raw),
            "sha256": actual_sha,
            "format": fmt,
            "adapterVersion": adapter_version,
            "path": saved_path,
        }

    # ------------------------------------------------------------------
    # 6. Tier-3 EvalOffload Work Units:
    #    POST /oflo/cluster/train/workunits/claim
    #    POST /oflo/cluster/train/workunits/{id}/complete
    # ------------------------------------------------------------------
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
    ) -> Dict[str, Any]:
        safe_id = urllib.parse.quote(str(workunit_id), safe="")
        payload: Dict[str, Any] = {
            "nodeId": str(node_id),
            "ok": bool(ok),
            "result": result,
            "error": str(error) if error else None,
            "metrics": dict(metrics or {}),
        }
        return self._request_json(
            "POST",
            f"/oflo/cluster/train/workunits/{safe_id}/complete",
            payload=payload,
        )

    # ------------------------------------------------------------------
    # 7. Local Worker Phase Reporting:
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
