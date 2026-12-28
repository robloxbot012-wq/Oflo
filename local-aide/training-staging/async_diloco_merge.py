#!/usr/bin/env python3
"""Bounded-Staleness Asynchronous DiLoCo Aggregation Engine (`tau <= 2`).

Pure numerical ML convergence module (zero HTTP coupling) implementing:
- ``AnchorCheckpointRing(max_entries=4)`` with automatic ``fp32`` disk fallback
  for base-anchored delta recovery and cryptographic anchor SHA-256 verification.
- Dual-mode ``recover_base_anchored_delta()`` supporting v2.8 ``payload_kind="delta"``
  (fp32-subtracted at worker) and legacy ``payload_kind="weights"`` (exact subtraction
  against ``theta^(b_j)`` to eliminate stale negative echoes).
- Streaming ``O(1)``-extra-RAM ``float64`` cosine similarity & L2 norm computation
  (``compute_streaming_cosine_and_norm``).
- 5-gate bounded-async merge (``aggregate_bounded_async_diloco``):
  1. ``0 <= tau <= max_staleness`` (default ``2``),
  2. Anchor SHA-256 verification against ``AnchorCheckpointRing``,
  3. Exact key/shape and ``isfinite`` quarantine (NaN/Inf never touch accumulators),
  4. Cosine divergence guard (``0.0`` SFT, ``-0.05`` GRPO/DPO) + ``2.0x`` soft norm clip
     + ``10.0x`` norm-explosion quarantine,
  5. ``1 / (1 + tau)`` decay + ``<= 50%`` async share cap + Kish ``M_eff`` +
     quiet-round exact wired step with gentle ``0.5 * v`` decay (or ``v = 0`` when
     ``not has_active_async_cohort``) + staleness-damped Nesterov
     ``beta_eff = beta / (1 + 0.25 * tau_bar)`` (bit-identical to v2.7 when ``tau_bar == 0``).
"""
from __future__ import annotations

import dataclasses
import hmac
import math
import os
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import wire_codec

try:
    from status_writer import _replace_with_retry as _sw_replace_with_retry
except Exception:
    _sw_replace_with_retry = None  # type: ignore

_WINDOWS_RETRYABLE_WINERRORS: Tuple[int, ...] = (5, 32, 33)

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

DEFAULT_MAX_STALENESS: int = 2
DEFAULT_OUTER_LR: float = 0.7
DEFAULT_OUTER_MOMENTUM: float = 0.9
DEFAULT_COS_MIN_SFT: float = 0.0
DEFAULT_COS_MIN_RL: float = -0.05
DEFAULT_NORM_CLIP_RATIO: float = 2.0
DEFAULT_NORM_EXPLOSION_RATIO: float = 10.0
DEFAULT_MAX_ASYNC_SHARE: float = 0.50
DEFAULT_STALENESS_BETA_LAMBDA: float = 0.25
DEFAULT_QUIET_MOMENTUM_DECAY: float = 0.5


@dataclasses.dataclass(frozen=True)
class AnchorCheckpointEntry:
    """Immutable anchor checkpoint snapshot keyed by round number and canonical raw SHA-256."""

    round_num: int
    raw_sha256: str
    weights_bf16_cpu: Dict[str, Any]
    disk_path: Optional[Path] = None

    @property
    def weights(self) -> Dict[str, Any]:
        return self.weights_bf16_cpu


@dataclasses.dataclass(frozen=True)
class AsyncDeltaCandidate:
    """Single decoded Wi-Fi / decoupled async worker submission queued for hybrid merge."""

    node_id: str
    worker_round: int
    base_checkpoint_round: int
    base_checkpoint_sha256: str
    payload_kind: str = "delta"  # "delta" | "weights"
    wire_dtype: str = "bf16"  # "bf16" | "fp16" | "fp32"
    sample_count: int = 1
    steps_completed: int = 1
    tensors: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    link_class: str = "lanWifi"
    wire_bytes: int = 0
    raw_bytes: int = 0
    submission_key: str = ""

    def resolved_key(self) -> str:
        return self.submission_key.strip() if self.submission_key else f"{self.node_id}:{int(self.worker_round)}"


@dataclasses.dataclass(frozen=True)
class AsyncCandidateVerdict:
    """Audit verdict for one async candidate evaluated during a hybrid merge round."""

    node_id: str
    worker_round: int
    accepted: bool
    reason: str
    staleness_tau: int
    cosine_similarity: Optional[float]
    delta_l2_norm: Optional[float]
    norm_clip_scale: float = 1.0
    effective_weight: float = 0.0


@dataclasses.dataclass(frozen=True)
class AsyncMergeResult:
    """Complete numerical and telemetry output of ``aggregate_bounded_async_diloco``."""

    merged_weights: Dict[str, Any]
    new_momentum: Dict[str, Any]
    delta_l2_norm: float
    effective_beta: float
    mean_staleness_tau: float
    effective_participants_m: float
    verdicts: List[AsyncCandidateVerdict]
    merged_async_count: int
    rejected_stale_count: int
    rejected_divergent_count: int
    quarantined_non_finite_count: int
    consumed_async_keys: List[str] = dataclasses.field(default_factory=list)

    def to_telemetry_dict(self) -> Dict[str, Any]:
        max_tau = max(
            (v.staleness_tau for v in self.verdicts if v.accepted),
            default=0,
        )
        return {
            "asyncAcceptedCount": int(self.merged_async_count),
            "asyncRejectedStaleCount": int(self.rejected_stale_count),
            "asyncRejectedCosineCount": int(self.rejected_divergent_count),
            "asyncQuarantinedNonFiniteCount": int(self.quarantined_non_finite_count),
            "effectiveBeta": round(float(self.effective_beta), 6),
            "meanStalenessTau": round(float(self.mean_staleness_tau), 4),
            "lastStalenessTau": int(max_tau),
            "effectiveParticipantsM": round(float(self.effective_participants_m), 4),
            "deltaL2Norm": float(self.delta_l2_norm),
        }


# ---------------------------------------------------------------------------
# Internal float64 tensor primitives (mirrors cluster_trainer.py for bit-identity)
# ---------------------------------------------------------------------------
def _try_import_torch() -> Any:
    mod = sys.modules.get("torch")
    if mod is not None:
        return mod
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _list_shape(val: Any) -> List[int]:
    shape: List[int] = []
    cur = val
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return shape


def _deep_to_float(val: Any) -> Any:
    if isinstance(val, (list, tuple)):
        return [_deep_to_float(x) for x in val]
    return float(val)


def _iter_floats(val: Any) -> Iterator[float]:
    if isinstance(val, (list, tuple)):
        for x in val:
            yield from _iter_floats(x)
    else:
        yield float(val)


def _to_float64_array(val: Any) -> Tuple[Any, Dict[str, Any]]:
    if _is_torch_tensor(val):
        torch_mod = sys.modules["torch"]
        meta = {"kind": "torch", "dtype": val.dtype, "shape": list(val.shape)}
        arr = val.detach().cpu().to(dtype=torch_mod.float64)
        if np is not None:
            return arr.numpy(), meta
        return arr.tolist(), meta

    if np is not None:
        if isinstance(val, np.ndarray):
            meta = {"kind": "numpy", "dtype": str(val.dtype), "shape": list(val.shape)}
            return val.astype(np.float64, copy=False), meta
        arr = np.asarray(val, dtype=np.float64)
        return arr, {"kind": "numpy", "dtype": "float32", "shape": list(arr.shape)}

    shape = _list_shape(val)
    return _deep_to_float(val), {"kind": "list", "dtype": "float32", "shape": shape}


def _from_float64_array(arr: Any, meta: Dict[str, Any]) -> Any:
    kind = meta.get("kind", "numpy")
    if kind == "torch":
        torch_mod = _try_import_torch()
        if torch_mod is not None:
            t = torch_mod.as_tensor(arr, dtype=torch_mod.float64)
            target_dtype = meta.get("dtype")
            return t.to(dtype=target_dtype) if target_dtype is not None else t.to(dtype=torch_mod.float32)
    if np is not None:
        a = np.asarray(arr, dtype=np.float64)
        dtype_name = str(meta.get("dtype") or "float32")
        try:
            return a.astype(np.dtype(dtype_name))
        except Exception:
            return a.astype(np.float32)
    return arr


def _tensor_shape(val: Any) -> Tuple[int, ...]:
    if _is_torch_tensor(val):
        return tuple(int(d) for d in val.shape)
    if np is not None and isinstance(val, np.ndarray):
        return tuple(int(d) for d in val.shape)
    return tuple(_list_shape(val))


def _tensor_is_finite(val: Any) -> bool:
    if _is_torch_tensor(val):
        torch_mod = sys.modules["torch"]
        return bool(torch_mod.isfinite(val.detach()).all().item())
    if np is not None:
        arr = np.asarray(val, dtype=np.float64)
        return bool(np.isfinite(arr).all())
    return all(math.isfinite(x) for x in _iter_floats(val))


def _tensor_add(a: Any, b: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)
    if isinstance(a, list) and isinstance(b, list):
        return [_tensor_add(x, y) for x, y in zip(a, b)]
    return float(a) + float(b)


def _tensor_sub(a: Any, b: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if isinstance(a, list) and isinstance(b, list):
        return [_tensor_sub(x, y) for x, y in zip(a, b)]
    return float(a) - float(b)


def _tensor_scale(a: Any, scalar: float) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) * float(scalar)
    if isinstance(a, list):
        return [_tensor_scale(x, scalar) for x in a]
    return float(a) * float(scalar)


def _tensor_zeros_like(a: Any) -> Any:
    if np is not None:
        return np.zeros_like(np.asarray(a, dtype=np.float64))
    if isinstance(a, list):
        return [_tensor_zeros_like(x) for x in a]
    return 0.0


def _tensor_axpy_inplace(acc: Any, x: Any, alpha: float) -> Any:
    """Fused in-place weighted accumulation: ``acc += alpha * x`` in ``float64``."""
    a_f = float(alpha)
    if np is not None:
        acc_arr = (
            acc
            if (isinstance(acc, np.ndarray) and acc.dtype == np.float64)
            else np.array(acc, dtype=np.float64, copy=True)
        )
        if a_f == 0.0:
            return acc_arr
        x_arr = np.asarray(x, dtype=np.float64)
        if a_f == 1.0:
            acc_arr += x_arr
        else:
            acc_arr += x_arr * a_f
        return acc_arr
    if isinstance(acc, list) and isinstance(x, list):
        if a_f == 0.0:
            return acc
        for i, (ai, xi) in enumerate(zip(acc, x)):
            if isinstance(ai, list):
                _tensor_axpy_inplace(ai, xi, a_f)
            else:
                acc[i] = float(ai) + float(xi) * a_f
        return acc
    return float(acc) + float(x) * a_f


def _tensor_l2_sq(a: Any) -> float:
    if np is not None:
        arr = np.asarray(a, dtype=np.float64).ravel()
        return float(np.dot(arr, arr))
    return sum(x * x for x in _iter_floats(a))


def _tensor_dot(a: Any, b: Any) -> float:
    if np is not None:
        aa = np.asarray(a, dtype=np.float64).ravel()
        bb = np.asarray(b, dtype=np.float64).ravel()
        return float(np.dot(aa, bb))
    return sum(x * y for x, y in zip(_iter_floats(a), _iter_floats(b)))


def _detach_cpu_clone(weights: Mapping[str, Any], *, ram_dtype: Optional[str] = None) -> Dict[str, Any]:
    if ram_dtype is not None:
        return wire_codec.cast_weights_for_wire(weights, wire_dtype=ram_dtype)
    torch_mod = _try_import_torch()
    out: Dict[str, Any] = {}
    for k, v in weights.items():
        if torch_mod is not None and isinstance(v, torch_mod.Tensor):
            out[str(k)] = v.detach().to(device="cpu").contiguous().clone()
        elif np is not None and isinstance(v, np.ndarray):
            out[str(k)] = np.ascontiguousarray(v).copy()
        else:
            out[str(k)] = _deep_to_float(v)
    return out


def _replace_with_retry(src: str | Path, dst: str | Path, *, attempts: int = 8, base_delay: float = 0.05) -> None:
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


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _clean_sha(val: str) -> str:
    s = str(val or "").strip().lower()
    if s.startswith("sha256:"):
        s = s[len("sha256:") :]
    return s


# ---------------------------------------------------------------------------
# AnchorCheckpointRing (in-memory LRU + fp32 disk fallback)
# ---------------------------------------------------------------------------
class AnchorCheckpointRing:
    """Bounded LRU ring of recent checkpoint anchors with ``fp32`` disk fallback."""

    def __init__(
        self,
        max_entries: int = 4,
        *,
        disk_dir: Optional[Union[str, Path]] = None,
        ram_dtype: Optional[str] = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self.ram_dtype = ram_dtype
        self._entries: "OrderedDict[int, AnchorCheckpointEntry]" = OrderedDict()
        self._sha_by_round: Dict[int, str] = {}
        self._disk_by_round: Dict[int, Path] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, round_num: object) -> bool:
        if not isinstance(round_num, int):
            return False
        return round_num in self._entries or round_num in self._disk_by_round

    def record(
        self,
        round_num: int,
        raw_sha256: str,
        weights: Mapping[str, Any],
        *,
        disk_path: Optional[Union[str, Path]] = None,
    ) -> AnchorCheckpointEntry:
        rd = int(round_num)
        clean_sha = _clean_sha(raw_sha256)
        detached = _detach_cpu_clone(weights, ram_dtype=self.ram_dtype)
        resolved_disk: Optional[Path] = Path(disk_path) if disk_path is not None else None
        if resolved_disk is not None and resolved_disk.is_file():
            self._disk_by_round[rd] = resolved_disk

        entry = AnchorCheckpointEntry(
            round_num=rd,
            raw_sha256=clean_sha,
            weights_bf16_cpu=detached,
            disk_path=resolved_disk,
        )
        self._entries[rd] = entry
        self._entries.move_to_end(rd)
        self._sha_by_round[rd] = clean_sha

        while len(self._entries) > self.max_entries:
            evicted_rd, evicted_entry = self._entries.popitem(last=False)
            self._persist_evicted_fp32(evicted_rd, evicted_entry)
        return entry

    def _persist_evicted_fp32(self, round_num: int, entry: AnchorCheckpointEntry) -> None:
        if entry.disk_path is not None and entry.disk_path.is_file():
            self._disk_by_round[round_num] = entry.disk_path
            return
        if self.disk_dir is None:
            return
        self.disk_dir.mkdir(parents=True, exist_ok=True)
        fp32_weights = wire_codec.cast_weights_for_wire(entry.weights_bf16_cpu, wire_dtype="fp32")
        raw_bytes = wire_codec.encode_safetensors_canonical(
            fp32_weights,
            metadata={"oflo_anchor_round": str(round_num), "oflo_anchor_sha256": entry.raw_sha256},
        )
        dst = self.disk_dir / f"anchor-round-{round_num}.fp32.safetensors"
        _atomic_write_bytes(dst, raw_bytes)
        self._disk_by_round[round_num] = dst

    def verify_sha(self, round_num: int, candidate_sha256: str) -> bool:
        rd = int(round_num)
        expected = self._sha_by_round.get(rd)
        if not expected:
            return False
        cand = _clean_sha(candidate_sha256)
        if not cand:
            return False
        return hmac.compare_digest(expected, cand)

    def get_sha(self, round_num: int) -> Optional[str]:
        return self._sha_by_round.get(int(round_num))

    def has_round(self, round_num: int) -> bool:
        rd = int(round_num)
        return rd in self._entries or rd in self._disk_by_round

    def get(
        self,
        round_num: int,
        *,
        expected_sha256: Optional[str] = None,
    ) -> Optional[AnchorCheckpointEntry]:
        rd = int(round_num)
        if expected_sha256 is not None and _clean_sha(expected_sha256):
            if not self.verify_sha(rd, expected_sha256):
                return None

        entry = self._entries.get(rd)
        if entry is not None:
            self._entries.move_to_end(rd)
            return entry

        disk_p = self._disk_by_round.get(rd)
        if disk_p is not None and disk_p.is_file():
            loaded_w, _ = wire_codec.decode_lora_wire_payload(disk_p.read_bytes())
            sha = self._sha_by_round.get(rd, "")
            return AnchorCheckpointEntry(
                round_num=rd,
                raw_sha256=sha,
                weights_bf16_cpu=loaded_w,
                disk_path=disk_p,
            )
        return None

    def latest(self) -> Optional[AnchorCheckpointEntry]:
        if not self._entries:
            return None
        latest_rd = max(self._entries.keys())
        return self._entries[latest_rd]

    def record_rollback(self, target_round: int) -> None:
        cutoff = int(target_round)
        for rd in [k for k in list(self._entries.keys()) if k > cutoff]:
            self._entries.pop(rd, None)
        for rd in [k for k in list(self._sha_by_round.keys()) if k > cutoff]:
            self._sha_by_round.pop(rd, None)
        for rd in [k for k in list(self._disk_by_round.keys()) if k > cutoff]:
            p = self._disk_by_round.pop(rd, None)
            if p is not None and self.disk_dir is not None and p.parent == self.disk_dir:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def clear(self) -> None:
        self._entries.clear()
        self._sha_by_round.clear()
        self._disk_by_round.clear()


# ---------------------------------------------------------------------------
# Base-Anchored Delta Recovery & Streaming Cosine / Norm
# ---------------------------------------------------------------------------
def recover_base_anchored_delta(
    candidate: AsyncDeltaCandidate,
    *,
    anchor_ring: Optional[AnchorCheckpointRing] = None,
    anchor_weights: Optional[Mapping[str, Any]] = None,
    expected_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Recover exact ``float64`` pseudo-gradient delta anchored to ``candidate.base_checkpoint_round``.

    - ``payload_kind == "delta"``: validates anchor SHA (when ``anchor_ring`` is supplied)
      and promotes pre-subtracted delta tensors to ``float64``.
    - ``payload_kind == "weights"``: subtracts exact anchor ``theta^(b_j)`` (from
      ``anchor_weights`` or ``anchor_ring``, with ``fp32`` disk fallback) in ``float64``
      so stale weights never inject negative echoes of recent wired progress.
    """
    kind = wire_codec.normalize_payload_kind(candidate.payload_kind)
    keys = list(expected_keys) if expected_keys is not None else sorted(candidate.tensors.keys())

    if anchor_ring is not None and candidate.base_checkpoint_sha256:
        if not anchor_ring.has_round(candidate.base_checkpoint_round):
            raise KeyError(
                f"anchor_not_found: round={candidate.base_checkpoint_round} not in AnchorCheckpointRing"
            )
        if not anchor_ring.verify_sha(candidate.base_checkpoint_round, candidate.base_checkpoint_sha256):
            raise ValueError(
                f"anchor_sha_mismatch: round={candidate.base_checkpoint_round} sha={candidate.base_checkpoint_sha256}"
            )

    missing_cand = [k for k in keys if k not in candidate.tensors]
    if missing_cand:
        raise KeyError(f"shape_mismatch: candidate missing LoRA keys {missing_cand[:4]}")

    if kind == "delta":
        out_delta: Dict[str, Any] = {}
        for k in keys:
            arr_f64, _ = _to_float64_array(candidate.tensors[k])
            out_delta[k] = arr_f64
        return out_delta

    # Legacy payload_kind == "weights"
    base_w: Optional[Mapping[str, Any]] = anchor_weights
    if base_w is None:
        if anchor_ring is None:
            raise KeyError(
                f"anchor_not_found: anchor_ring or anchor_weights required for payload_kind='weights' "
                f"(base_round={candidate.base_checkpoint_round})"
            )
        entry = anchor_ring.get(
            candidate.base_checkpoint_round,
            expected_sha256=candidate.base_checkpoint_sha256 or None,
        )
        if entry is None:
            raise KeyError(
                f"anchor_not_found: round={candidate.base_checkpoint_round} missing or SHA mismatch"
            )
        base_w = entry.weights_bf16_cpu

    out_recovered: Dict[str, Any] = {}
    for k in keys:
        if k not in base_w:
            raise KeyError(f"shape_mismatch: anchor missing LoRA key {k!r}")
        cand_shape = _tensor_shape(candidate.tensors[k])
        base_shape = _tensor_shape(base_w[k])
        if cand_shape != base_shape:
            raise ValueError(
                f"shape_mismatch on {k!r}: candidate={cand_shape} vs anchor={base_shape}"
            )
        c_f64, _ = _to_float64_array(candidate.tensors[k])
        b_f64, _ = _to_float64_array(base_w[k])
        out_recovered[k] = _tensor_sub(c_f64, b_f64)
    return out_recovered


def compute_streaming_cosine_and_norm(
    delta: Mapping[str, Any],
    ref_delta: Mapping[str, Any],
) -> Tuple[float, float, float]:
    """Compute ``(cosine_similarity, delta_l2_norm, ref_l2_norm)`` in ``float64`` with ``O(1)`` extra RAM.

    Streams tensor-by-tensor without allocating a concatenated global parameter vector.
    """
    dot = 0.0
    norm_d_sq = 0.0
    norm_r_sq = 0.0

    for key in sorted(ref_delta.keys()):
        if key not in delta:
            raise KeyError(f"Missing key {key!r} in candidate delta during cosine check")
        d_raw = delta[key]
        r_raw = ref_delta[key]
        if _tensor_shape(d_raw) != _tensor_shape(r_raw):
            raise ValueError(
                f"Shape mismatch on {key!r}: delta={_tensor_shape(d_raw)} vs ref={_tensor_shape(r_raw)}"
            )
        d_f64, _ = _to_float64_array(d_raw)
        r_f64, _ = _to_float64_array(r_raw)
        if np is not None:
            d_flat = np.asarray(d_f64, dtype=np.float64).ravel()
            r_flat = np.asarray(r_f64, dtype=np.float64).ravel()
            dot += float(np.dot(d_flat, r_flat))
            norm_d_sq += float(np.dot(d_flat, d_flat))
            norm_r_sq += float(np.dot(r_flat, r_flat))
        else:
            for dx, rx in zip(_iter_floats(d_f64), _iter_floats(r_f64)):
                dot += dx * rx
                norm_d_sq += dx * dx
                norm_r_sq += rx * rx

    norm_d = math.sqrt(max(0.0, norm_d_sq))
    norm_r = math.sqrt(max(0.0, norm_r_sq))
    if norm_d <= 0.0 or norm_r <= 0.0:
        cos_sim = 0.0
    else:
        cos_sim = dot / (norm_d * norm_r + 1e-12)
        cos_sim = max(-1.0, min(1.0, cos_sim))
    return float(cos_sim), float(norm_d), float(norm_r)


def _compute_delta_dict_norm(delta: Mapping[str, Any]) -> float:
    total_sq = 0.0
    for key in sorted(delta.keys()):
        arr_f64, _ = _to_float64_array(delta[key])
        total_sq += _tensor_l2_sq(arr_f64)
    return math.sqrt(max(0.0, total_sq))


# ---------------------------------------------------------------------------
# Bounded-Async DiLoCo Aggregation
# ---------------------------------------------------------------------------
def _default_cos_min_for_method(method: str) -> float:
    m = str(method or "sft").strip().lower()
    if m in ("grpo", "dpo"):
        return DEFAULT_COS_MIN_RL
    return DEFAULT_COS_MIN_SFT


def _extract_sample_count(upd: Mapping[str, Any]) -> int:
    for k in ("actualTrainedSamples", "actual_trained_samples", "sampleCount", "sample_count", "n"):
        if k in upd and upd[k] is not None:
            try:
                return int(upd[k])
            except (TypeError, ValueError):
                continue
    return 0


def aggregate_bounded_async_diloco(
    base_weights: Mapping[str, Any],
    wired_updates: Sequence[Mapping[str, Any]],
    async_candidates: Sequence[AsyncDeltaCandidate] = (),
    *,
    anchor_ring: Optional[AnchorCheckpointRing] = None,
    prev_momentum: Optional[Mapping[str, Any]] = None,
    round_num: int = 1,
    outer_lr: float = DEFAULT_OUTER_LR,
    outer_momentum: float = DEFAULT_OUTER_MOMENTUM,
    max_staleness: int = DEFAULT_MAX_STALENESS,
    method: str = "sft",
    cos_min: Optional[float] = None,
    norm_clip_ratio: float = DEFAULT_NORM_CLIP_RATIO,
    norm_explosion_ratio: float = DEFAULT_NORM_EXPLOSION_RATIO,
    max_async_weight_share: float = DEFAULT_MAX_ASYNC_SHARE,
    staleness_beta_lambda: float = DEFAULT_STALENESS_BETA_LAMBDA,
    has_active_async_cohort: bool = False,
    quiet_momentum_decay: float = DEFAULT_QUIET_MOMENTUM_DECAY,
) -> AsyncMergeResult:
    """Aggregate synchronous wired updates (``tau=0``) and bounded-async Wi-Fi deltas (``0 <= tau <= max_staleness``).

    Guarantees exact bit-identity with v2.7 ``cluster_trainer.aggregate_lora_deltas`` when
    ``tau_bar == 0`` (all wired updates, zero async staleness).
    """
    if not base_weights:
        raise ValueError("base_weights must contain at least one LoRA parameter tensor")

    keys = list(base_weights.keys())
    key_set = set(keys)
    base_f64: Dict[str, Any] = {}
    base_meta: Dict[str, Dict[str, Any]] = {}
    base_shapes: Dict[str, Tuple[int, ...]] = {}
    for k in keys:
        base_f64[k], base_meta[k] = _to_float64_array(base_weights[k])
        base_shapes[k] = _tensor_shape(base_weights[k])

    prev_v_f64: Dict[str, Any] = {}
    if prev_momentum:
        for k in keys:
            if k in prev_momentum:
                prev_v_f64[k], _ = _to_float64_array(prev_momentum[k])

    # 1. Validate & extract wired synchronous updates (tau = 0)
    valid_wired: List[Dict[str, Any]] = []
    for idx, upd in enumerate(wired_updates):
        if not isinstance(upd, Mapping):
            continue
        status_str = str(upd.get("status") or "completed").strip().lower()
        if bool(upd.get("dropped")) or status_str in ("dropped", "failed", "timeout", "excluded", "aborted"):
            continue
        n_samples = _extract_sample_count(upd)
        if n_samples <= 0:
            continue

        node_id = str(upd.get("nodeId") or upd.get("node_id") or f"wired-{idx}")
        p_kind = str(upd.get("payloadKind") or upd.get("payload_kind") or "weights").strip().lower()
        raw_tensors = upd.get("delta") if (p_kind == "delta" and "delta" in upd) else upd.get("weights")
        if not isinstance(raw_tensors, Mapping):
            continue
        if set(raw_tensors.keys()) != key_set:
            continue

        wired_delta: Dict[str, Any] = {}
        valid_node = True
        for k in keys:
            if _tensor_shape(raw_tensors[k]) != base_shapes[k]:
                valid_node = False
                break
            if not _tensor_is_finite(raw_tensors[k]):
                valid_node = False
                break
            t_f64, _ = _to_float64_array(raw_tensors[k])
            if p_kind == "delta":
                wired_delta[k] = t_f64
            else:
                wired_delta[k] = _tensor_sub(t_f64, base_f64[k])
        if not valid_node:
            continue

        valid_wired.append(
            {
                "nodeId": node_id,
                "sampleCount": n_samples,
                "delta": wired_delta,
                "tau": 0,
            }
        )

    if not valid_wired:
        raise ValueError(f"No valid synchronous wired updates available for round {round_num}")

    wired_total_w = float(sum(u["sampleCount"] for u in valid_wired))

    # Build fresh wired reference pseudo-gradient Delta_ref^(r)
    ref_delta_f64: Dict[str, Any] = {}
    for k in keys:
        acc = _tensor_zeros_like(base_f64[k])
        for u in valid_wired:
            w_i = float(u["sampleCount"]) / wired_total_w
            acc = _tensor_axpy_inplace(acc, u["delta"][k], w_i)
        ref_delta_f64[k] = acc

    ref_norm = _compute_delta_dict_norm(ref_delta_f64)
    has_valid_ref = ref_norm >= 1e-12
    ref_for_cosine: Dict[str, Any] = ref_delta_f64
    if not has_valid_ref and len(prev_v_f64) == len(keys):
        prev_v_norm = _compute_delta_dict_norm(prev_v_f64)
        if prev_v_norm >= 1e-12:
            ref_for_cosine = prev_v_f64
            ref_norm = prev_v_norm
            has_valid_ref = True

    # 2. Evaluate async candidates through the 5 ordered convergence-safety gates
    eff_cos_min = _default_cos_min_for_method(method) if cos_min is None else float(cos_min)
    cur_base_round = max(0, int(round_num) - 1)
    max_tau = max(0, int(max_staleness))

    verdicts: List[AsyncCandidateVerdict] = []
    consumed_keys: List[str] = []
    pending_accepted: List[Dict[str, Any]] = []
    rejected_stale_count = 0
    rejected_divergent_count = 0
    quarantined_non_finite_count = 0

    for cand in async_candidates:
        consumed_keys.append(cand.resolved_key())
        tau = cur_base_round - int(cand.base_checkpoint_round)

        if int(cand.sample_count) <= 0:
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="non_positive_sample_count",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        # Gate 1: Bounded staleness 0 <= tau <= max_staleness
        if tau < 0:
            rejected_stale_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="future_anchor",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue
        if tau > max_tau:
            rejected_stale_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="stale_tau_exceeded",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        # Gate 2: Anchor existence & SHA-256 verification
        cand_kind = wire_codec.normalize_payload_kind(cand.payload_kind)
        explicit_anchor_weights: Optional[Mapping[str, Any]] = None
        if anchor_ring is not None:
            if not anchor_ring.has_round(cand.base_checkpoint_round):
                if cand_kind == "weights" or cand.base_checkpoint_sha256:
                    rejected_stale_count += 1
                    verdicts.append(
                        AsyncCandidateVerdict(
                            node_id=cand.node_id,
                            worker_round=int(cand.worker_round),
                            accepted=False,
                            reason="anchor_not_found",
                            staleness_tau=tau,
                            cosine_similarity=None,
                            delta_l2_norm=None,
                        )
                    )
                    continue
            elif cand.base_checkpoint_sha256 and not anchor_ring.verify_sha(
                cand.base_checkpoint_round, cand.base_checkpoint_sha256
            ):
                rejected_stale_count += 1
                verdicts.append(
                    AsyncCandidateVerdict(
                        node_id=cand.node_id,
                        worker_round=int(cand.worker_round),
                        accepted=False,
                        reason="anchor_sha_mismatch",
                        staleness_tau=tau,
                        cosine_similarity=None,
                        delta_l2_norm=None,
                    )
                )
                continue
        elif cand_kind == "weights":
            if tau == 0:
                explicit_anchor_weights = base_weights
            else:
                rejected_stale_count += 1
                verdicts.append(
                    AsyncCandidateVerdict(
                        node_id=cand.node_id,
                        worker_round=int(cand.worker_round),
                        accepted=False,
                        reason="anchor_not_found",
                        staleness_tau=tau,
                        cosine_similarity=None,
                        delta_l2_norm=None,
                    )
                )
                continue

        # Gate 3: Key/shape parity & NaN/Inf quarantine
        if set(cand.tensors.keys()) != key_set:
            quarantined_non_finite_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="shape_mismatch",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        shape_ok = True
        finite_ok = True
        for k in keys:
            if _tensor_shape(cand.tensors[k]) != base_shapes[k]:
                shape_ok = False
                break
            if not _tensor_is_finite(cand.tensors[k]):
                finite_ok = False
                break

        if not shape_ok:
            quarantined_non_finite_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="shape_mismatch",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue
        if not finite_ok:
            quarantined_non_finite_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="non_finite_tensor",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        try:
            cand_delta = recover_base_anchored_delta(
                cand,
                anchor_ring=anchor_ring,
                anchor_weights=explicit_anchor_weights,
                expected_keys=keys,
            )
        except Exception as exc:
            err_msg = str(exc)
            if "anchor_sha_mismatch" in err_msg:
                reason = "anchor_sha_mismatch"
                rejected_stale_count += 1
            elif "anchor_not_found" in err_msg:
                reason = "anchor_not_found"
                rejected_stale_count += 1
            else:
                reason = "shape_mismatch"
                quarantined_non_finite_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason=reason,
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        if not all(_tensor_is_finite(cand_delta[k]) for k in keys):
            quarantined_non_finite_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="non_finite_tensor",
                    staleness_tau=tau,
                    cosine_similarity=None,
                    delta_l2_norm=None,
                )
            )
            continue

        # Gate 4: Streaming float64 cosine similarity + norm explosion + soft norm clipping
        if has_valid_ref:
            cos_sim, delta_norm, ref_norm_eff = compute_streaming_cosine_and_norm(
                cand_delta, ref_for_cosine
            )
        else:
            delta_norm = _compute_delta_dict_norm(cand_delta)
            cos_sim = None
            ref_norm_eff = 0.0

        if delta_norm < 1e-12:
            rejected_divergent_count += 1
            verdicts.append(
                AsyncCandidateVerdict(
                    node_id=cand.node_id,
                    worker_round=int(cand.worker_round),
                    accepted=False,
                    reason="zero_delta",
                    staleness_tau=tau,
                    cosine_similarity=cos_sim,
                    delta_l2_norm=round(delta_norm, 6),
                )
            )
            continue

        if has_valid_ref:
            if delta_norm > float(norm_explosion_ratio) * max(ref_norm_eff, 1e-6):
                rejected_divergent_count += 1
                verdicts.append(
                    AsyncCandidateVerdict(
                        node_id=cand.node_id,
                        worker_round=int(cand.worker_round),
                        accepted=False,
                        reason="norm_explosion",
                        staleness_tau=tau,
                        cosine_similarity=round(cos_sim, 6) if cos_sim is not None else None,
                        delta_l2_norm=round(delta_norm, 6),
                    )
                )
                continue

            assert cos_sim is not None
            if cos_sim < eff_cos_min:
                rejected_divergent_count += 1
                verdicts.append(
                    AsyncCandidateVerdict(
                        node_id=cand.node_id,
                        worker_round=int(cand.worker_round),
                        accepted=False,
                        reason="cosine_divergent",
                        staleness_tau=tau,
                        cosine_similarity=round(cos_sim, 6),
                        delta_l2_norm=round(delta_norm, 6),
                    )
                )
                continue

            if float(norm_clip_ratio) > 0.0 and delta_norm > float(norm_clip_ratio) * max(ref_norm_eff, 1e-12):
                clip_scale = (float(norm_clip_ratio) * ref_norm_eff) / (delta_norm + 1e-12)
            else:
                clip_scale = 1.0
        else:
            clip_scale = 1.0

        # Gate 5: 1 / (1 + tau) staleness decay
        raw_weight = float(cand.sample_count) / float(1 + tau)
        pending_accepted.append(
            {
                "candidate": cand,
                "delta": cand_delta,
                "tau": tau,
                "cos_sim": round(cos_sim, 6) if cos_sim is not None else None,
                "delta_norm": round(delta_norm, 6),
                "clip_scale": clip_scale,
                "raw_weight": raw_weight,
            }
        )

    # 3. Enforce <= 50% async weight-share cap (uniform rescale across accepted async deltas)
    alpha_cap = max(0.0, min(0.999, float(max_async_weight_share)))
    async_raw_total = sum(item["raw_weight"] for item in pending_accepted)
    if alpha_cap <= 0.0:
        async_cap_scale = 0.0
    else:
        max_allowed_async_w = wired_total_w * (alpha_cap / (1.0 - alpha_cap))
        if async_raw_total > max_allowed_async_w:
            async_cap_scale = max_allowed_async_w / async_raw_total
        else:
            async_cap_scale = 1.0

    accepted_contributors: List[Dict[str, Any]] = []
    for u in valid_wired:
        accepted_contributors.append(
            {
                "weight": float(u["sampleCount"]),
                "tau": 0,
                "delta": u["delta"],
                "clip_scale": 1.0,
            }
        )

    for item in pending_accepted:
        eff_w = item["raw_weight"] * async_cap_scale
        cand = item["candidate"]
        verdicts.append(
            AsyncCandidateVerdict(
                node_id=cand.node_id,
                worker_round=int(cand.worker_round),
                accepted=True,
                reason="merged",
                staleness_tau=item["tau"],
                cosine_similarity=item["cos_sim"],
                delta_l2_norm=item["delta_norm"],
                norm_clip_scale=item["clip_scale"],
                effective_weight=eff_w,
            )
        )
        accepted_contributors.append(
            {
                "weight": eff_w,
                "tau": item["tau"],
                "delta": item["delta"],
                "clip_scale": item["clip_scale"],
            }
        )

    # 4. Combine normalized pseudo-gradient, Kish M_eff, and weighted mean staleness tau_bar
    total_w = sum(c["weight"] for c in accepted_contributors)
    norm_weights = [c["weight"] / total_w for c in accepted_contributors]
    sum_w_sq = sum(w * w for w in norm_weights)
    m_eff = 1.0 / max(1e-12, sum_w_sq)
    tau_bar = sum(w * float(c["tau"]) for w, c in zip(norm_weights, accepted_contributors))

    is_quiet_single_contributor = (len(accepted_contributors) == 1) or (m_eff <= 1.0 + 1e-6)
    beta = float(outer_momentum)
    eta = float(outer_lr)

    if is_quiet_single_contributor:
        beta_eff = 0.0
    elif tau_bar == 0.0:
        # Exact IEEE-754 identity with v2.7 DiLoCo when tau_bar == 0
        beta_eff = beta
    else:
        beta_eff = beta / (1.0 + float(staleness_beta_lambda) * tau_bar)

    merged_weights: Dict[str, Any] = {}
    new_momentum_out: Dict[str, Any] = {}
    delta_l2_sq = 0.0

    for k in keys:
        base_arr = base_f64[k]
        acc_delta = _tensor_zeros_like(base_arr)
        for contrib, tilde_w in zip(accepted_contributors, norm_weights):
            eff_alpha = float(contrib["clip_scale"]) * float(tilde_w)
            acc_delta = _tensor_axpy_inplace(acc_delta, contrib["delta"][k], eff_alpha)

        delta_l2_sq += _tensor_l2_sq(acc_delta)

        if is_quiet_single_contributor:
            # Exact 1.0x wired step (zero overshoot) + gentle 0.5*v decay if async cohort active, else v=0
            if has_active_async_cohort and k in prev_v_f64:
                v_next = _tensor_scale(prev_v_f64[k], float(quiet_momentum_decay))
            else:
                v_next = _tensor_zeros_like(base_arr)
            theta_next = _tensor_add(base_arr, acc_delta)
        else:
            prev_v_arr = prev_v_f64[k] if k in prev_v_f64 else _tensor_zeros_like(base_arr)
            v_next = _tensor_add(_tensor_scale(prev_v_arr, beta_eff), acc_delta)
            nesterov_step = _tensor_add(_tensor_scale(v_next, beta_eff), acc_delta)
            theta_next = _tensor_add(base_arr, _tensor_scale(nesterov_step, eta))

        merged_weights[k] = _from_float64_array(theta_next, base_meta[k])
        new_momentum_out[k] = _from_float64_array(v_next, base_meta[k])

    delta_l2_norm = round(math.sqrt(max(0.0, delta_l2_sq)), 6)

    return AsyncMergeResult(
        merged_weights=merged_weights,
        new_momentum=new_momentum_out,
        delta_l2_norm=delta_l2_norm,
        effective_beta=beta_eff,
        mean_staleness_tau=tau_bar,
        effective_participants_m=m_eff,
        verdicts=verdicts,
        merged_async_count=len(pending_accepted),
        rejected_stale_count=rejected_stale_count,
        rejected_divergent_count=rejected_divergent_count,
        quarantined_non_finite_count=quarantined_non_finite_count,
        consumed_async_keys=consumed_keys,
    )
