"""Crash-safe continuous looped training architecture for ``oflo-train``.

Provides four composable primitives:
  1. ``AtomicCheckpointStore``: SHA-256-manifested atomic checkpoints
     (``checkpoints/round_<N>/``, ``checkpoints/best/``, ``checkpoints/latest.json``)
     written via temp dir/file + ``fsync`` + ``os.replace``. Rejects torn/corrupt
     partial checkpoints and cleanly falls back to the last valid atomic checkpoint
     without ever corrupting ``best/``.
  2. ``NanGuard``: inspects loss, grad norm, and trainable grads BEFORE
     ``optimizer.step()`` (with cross-stage non-finite reduction via
     ``transport.allreduce_scalar_f64`` in ``pipeline_1f1b`` so all ranks rollback
     in lockstep). On NaN/Inf: zeros grads, restores pre-step or best adapter
     snapshot, backs off LR (``* 0.5``, clamped to ``min_lr``), increments
     ``rollback_count``, quarantines the bad step, and keeps the loop running.
  3. ``PromotionGate``: runs holdout evaluation after each round inside
     ``torch.inference_mode()``. Promotes adapter to ``checkpoints/best/`` and
     ``<output_dir>/peft`` ONLY when finite AND
     ``eval_loss <= best_eval_loss * (1 + rollback_eval_tolerance)`` (or first
     round). On regression or non-finite eval, rolls back model + optimizer state
     to ``checkpoints/best/``, increments ``consecutive_rejections`` and
     ``rollback_count``, and protects the promoted adapter from ever regressing.
  4. ``ContinuousLoopSupervisor``: continuous outer round loop with non-destructive
     live ``training-inbox.jsonl`` refresh, OOM step-down/step-up recovery,
     ``NanGuard``, per-round atomic checkpointing, ``pause-for-query.json`` &
     schedule-window GPU release/resume with exact ``DataCursor`` continuity,
     bounded exponential backoff fault recovery, and loud circuit-breaker trip.
"""
from __future__ import annotations

import copy
import errno
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from oflo_train.backends.base import DeviceBackend
from oflo_train.engine.data import DataCursor
from oflo_train.engine.workloads import chunked_causal_cross_entropy
from oflo_train.export import gather_peft_state_dict
from oflo_train.model.calibrator import OomRecoveryController
from oflo_train.oflo_bridge import InboxCursorReader
from oflo_train.schemas import DiagnosticError, LoopHealth, utc_now_iso
from oflo_train.transport.base import TensorTransport

CHECKPOINT_SCHEMA_VERSION = 1
REQUIRED_CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "loop_state.json",
)
_ROUND_DIR_RE = re.compile(r"^round_(\d+)$")
logger = logging.getLogger(__name__)
_NON_FSYNCABLE_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "EINVAL", None),
        getattr(errno, "EROFS", None),
        getattr(errno, "EOPNOTSUPP", None),
    )
    if e is not None
)
_TRANSIENT_FSYNC_WINERRORS = frozenset((5, 32))
_TRANSIENT_REPLACE_WINERRORS = frozenset((5, 32, 145, 183))


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint fails SHA-256 manifest or finiteness verification."""


class CircuitBreakerOpenError(RuntimeError):
    """Raised when consecutive round failures trip the continuous loop circuit breaker."""


# ---------------------------------------------------------------------------
# Low-level Fsync & Atomic File / Directory Helpers (Windows + POSIX safe)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
            size += len(blk)
    return h.hexdigest(), size


def _sha256_files(named_paths: Sequence[Tuple[str, Path]]) -> Dict[str, Tuple[str, int]]:
    """Compute ``(sha256, size)`` across multiple files concurrently when more than one file is given."""
    if not named_paths:
        return {}
    if len(named_paths) == 1:
        name, path = named_paths[0]
        return {name: _sha256_file(path)}
    results: Dict[str, Tuple[str, int]] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(named_paths))) as pool:
        futs = {name: pool.submit(_sha256_file, path) for name, path in named_paths}
        for name, fut in futs.items():
            results[name] = fut.result()
    return results


def _fsync_file(path: Path, *, attempts: int = 8, base_delay: float = 0.03) -> None:
    for attempt in range(max(1, int(attempts))):
        try:
            with path.open("r+b") as fh:
                fh.flush()
                os.fsync(fh.fileno())
            return
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if isinstance(exc, PermissionError) or winerr in _TRANSIENT_FSYNC_WINERRORS:
                if attempt + 1 < attempts:
                    delay = min(1.0, base_delay * (attempt + 1)) * (0.75 + 0.5 * random.random())
                    time.sleep(delay)
                    continue
                logger.error("fsync exhausted %d retries on %s: %s", attempts, path, exc)
                raise
            if exc.errno in _NON_FSYNCABLE_ERRNOS:
                logger.warning("Ignoring non-fsyncable descriptor error on %s: %s", path, exc)
                return
            raise


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _replace_with_retries(
    src: Path | str,
    dst: Path | str,
    *,
    attempts: int = 16,
    base_delay: float = 0.05,
) -> None:
    src_str = str(src)
    dst_str = str(dst)
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(src_str, dst_str)
            return
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            is_transient = isinstance(exc, PermissionError) or winerr in _TRANSIENT_REPLACE_WINERRORS
            if is_transient and attempt + 1 < attempts:
                delay = min(1.0, base_delay * (attempt + 1)) * (0.75 + 0.5 * random.random())
                time.sleep(delay)
                continue
            raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retries(tmp_name, path)
        _fsync_dir(path.parent)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_json_fsync(path: Path, obj: Mapping[str, Any]) -> None:
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _atomic_replace_dir(staging_dir: Path, target_dir: Path) -> None:
    """Crash-safe directory promotion preserving existing ``target_dir`` until replacement succeeds."""
    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        _replace_with_retries(staging_dir, target_dir)
        _fsync_dir(parent)
        return

    backup_dir = parent / f".bak_{target_dir.name}_{uuid.uuid4().hex[:8]}"
    # Step 1: Move existing target aside atomically (never delete before swap succeeds)
    _replace_with_retries(target_dir, backup_dir)

    # Step 2: Move fully-verified staging dir into target_dir; restore backup on any failure
    try:
        _replace_with_retries(staging_dir, target_dir)
        _fsync_dir(parent)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            try:
                _replace_with_retries(backup_dir, target_dir)
                _fsync_dir(parent)
            except OSError as rb_exc:
                logger.critical(
                    "CRITICAL: Exhausted rollback restoring %s -> %s after swap failure: %s",
                    backup_dir,
                    target_dir,
                    rb_exc,
                )
        raise

    # Step 3: Remove superseded backup only AFTER target_dir is live
    shutil.rmtree(backup_dir, ignore_errors=True)


def _extract_model_adapter_state(
    model: nn.Module,
    *,
    canonical_peft_keys: bool = True,
) -> Dict[str, torch.Tensor]:
    """Extract trainable/adapter weights from PipelineStageModule, PeftModel, or plain nn.Module."""
    if hasattr(model, "adapter_state_dict") and callable(getattr(model, "adapter_state_dict")):
        return {
            k: v.detach().to(device="cpu").contiguous().clone()
            for k, v in model.adapter_state_dict(
                canonical_peft_keys=canonical_peft_keys,
                detach_cpu=True,
            ).items()
        }
    lora_params = {
        name: param.detach().to(device="cpu").contiguous().clone()
        for name, param in sorted(model.named_parameters())
        if "lora_" in name
    }
    if lora_params:
        return gather_peft_state_dict([lora_params]) if canonical_peft_keys else lora_params
    return {
        name: param.detach().to(device="cpu").contiguous().clone()
        for name, param in sorted(model.named_parameters())
        if param.requires_grad
    }


def _load_model_adapter_state(
    model: nn.Module,
    state: Mapping[str, torch.Tensor],
) -> int:
    """Restore adapter/trainable weights cleanly onto ``model``."""
    if not state:
        return 0
    if hasattr(model, "load_adapter_state_dict") and callable(getattr(model, "load_adapter_state_dict")):
        model.load_adapter_state_dict(dict(state), strict=False)
        return len(state)

    named = dict(model.named_parameters())
    # Also build canonicalized map for PeftModel keys containing ".default."
    from oflo_train.export import canonicalize_peft_key

    canon_to_param: Dict[str, nn.Parameter] = {}
    for pname, param in named.items():
        ck = canonicalize_peft_key(pname)
        if ck is not None:
            canon_to_param[ck] = param

    loaded = 0
    with torch.no_grad():
        for key, tensor in state.items():
            param = named.get(key)
            if param is None:
                ck = canonicalize_peft_key(key)
                if ck is not None:
                    param = canon_to_param.get(ck)
            if param is not None and tuple(param.shape) == tuple(tensor.shape):
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded += 1
    return loaded


def _restore_optimizer_state(
    optimizer: Any,
    opt_state: Mapping[str, Any],
) -> None:
    """Safely restore an optimizer state_dict preserving current parameter devices."""
    optimizer.load_state_dict(copy.deepcopy(dict(opt_state)))
    dense_opt = getattr(optimizer, "dense_opt", optimizer)
    for param, pstate in getattr(dense_opt, "state", {}).items():
        if not isinstance(param, torch.Tensor) or not isinstance(pstate, dict):
            continue
        target_dev = param.device
        for k, v in list(pstate.items()):
            if isinstance(v, torch.Tensor) and v.device != target_dev:
                pstate[k] = v.to(device=target_dev)


def _all_tensors_finite(tensors: Mapping[str, torch.Tensor]) -> Tuple[bool, str]:
    for key, t in tensors.items():
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            if not bool(torch.isfinite(t).all()):
                return False, f"non-finite tensor '{key}'"
    return True, "ok"


def _load_safetensors_detached(path: Path) -> Dict[str, torch.Tensor]:
    """Load safetensors tensors cloned out of OS mmap immediately (prevents Windows file locks)."""
    out: Dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for key in fh.keys():
            out[key] = fh.get_tensor(key).clone()
    return out


# ---------------------------------------------------------------------------
# 1. AtomicCheckpointStore
# ---------------------------------------------------------------------------


@dataclass
class LoadedCheckpoint:
    """Verified atomic checkpoint loaded from disk."""

    checkpoint_dir: Path
    version: str
    round: int
    adapter_state_dict: Dict[str, torch.Tensor]
    adapter_config: Dict[str, Any]
    loop_state: Dict[str, Any]
    optimizer_state: Optional[Dict[str, Any]]
    manifest: Dict[str, Any]

    @property
    def data_cursor(self) -> Optional[DataCursor]:
        raw = self.loop_state.get("data_cursor")
        if isinstance(raw, Mapping):
            return DataCursor.from_dict(raw)
        return None


class AtomicCheckpointStore:
    """SHA-256-manifested crash-safe checkpoint store under ``<root_dir>/checkpoints/``.

    Layout:
      - ``checkpoints/round_<N>/``  (adapter_model.safetensors, adapter_config.json,
                                     loop_state.json, optional optimizer.pt, manifest.json)
      - ``checkpoints/best/``       (promoted best adapter checkpoint, never corrupted)
      - ``checkpoints/latest.json`` (atomic pointer to latest committed round & best)
    """

    def __init__(self, root_dir: Path | str, *, keep_last_rounds: int = 5) -> None:
        base = Path(root_dir)
        if base.name == "checkpoints":
            self.checkpoints_dir = base
            self.root_dir = base.parent
        else:
            self.root_dir = base
            self.checkpoints_dir = base / "checkpoints"
        self.keep_last_rounds = max(1, int(keep_last_rounds))
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self._recover_interrupted_best_backup()

    @property
    def latest_pointer_path(self) -> Path:
        return self.checkpoints_dir / "latest.json"

    @property
    def best_dir(self) -> Path:
        return self.checkpoints_dir / "best"

    def round_dir(self, round_num: int) -> Path:
        return self.checkpoints_dir / f"round_{int(round_num)}"

    def _recover_interrupted_best_backup(self) -> None:
        """If a kill occurred mid-swap of ``best/``, restore ``.bak_best_*`` cleanly."""
        if self.best_dir.is_dir():
            return
        backups = sorted(
            (p for p in self.checkpoints_dir.glob(".bak_best_*") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for bak in backups:
            if self.verify_checkpoint(bak):
                try:
                    _replace_with_retries(bak, self.best_dir)
                    _fsync_dir(self.checkpoints_dir)
                    return
                except OSError:
                    continue

    def _prepare_staging_dir(
        self,
        *,
        version: str,
        round_num: int,
        adapter_state_dict: Mapping[str, torch.Tensor],
        adapter_config: Mapping[str, Any],
        loop_state: Mapping[str, Any],
        optimizer_state: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        if not adapter_state_dict:
            raise ValueError("Cannot save an atomic checkpoint with empty adapter_state_dict.")
        ok_fin, fin_reason = _all_tensors_finite(adapter_state_dict)
        if not ok_fin:
            raise ValueError(f"Refusing to checkpoint corrupted weights: {fin_reason}")

        # Canonicalize PEFT keys whenever LoRA tensors are present
        has_lora = any("lora_" in k for k in adapter_state_dict.keys())
        if has_lora:
            tensors_to_save = gather_peft_state_dict([adapter_state_dict])
        else:
            tensors_to_save = {
                str(k): v.detach().cpu().contiguous()
                for k, v in sorted(adapter_state_dict.items())
            }

        staging = self.checkpoints_dir / f".tmp_{version}_{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            # 1. adapter_model.safetensors
            st_path = staging / "adapter_model.safetensors"
            save_file(tensors_to_save, str(st_path))
            _fsync_file(st_path)

            # 2. adapter_config.json
            cfg = dict(adapter_config)
            cfg.setdefault("peft_type", "LORA")
            cfg.setdefault("task_type", "CAUSAL_LM")
            cfg.setdefault("inference_mode", True)
            _atomic_write_json_fsync(staging / "adapter_config.json", cfg)

            # 3. loop_state.json
            state_payload = dict(loop_state)
            state_payload["round"] = int(round_num)
            state_payload["version"] = version
            state_payload.setdefault("timestamp_utc", utc_now_iso())
            _atomic_write_json_fsync(staging / "loop_state.json", state_payload)

            # 4. optional optimizer.pt
            tracked_files = list(REQUIRED_CHECKPOINT_FILES)
            if optimizer_state is not None:
                opt_path = staging / "optimizer.pt"
                torch.save(optimizer_state, str(opt_path))
                _fsync_file(opt_path)
                tracked_files.append("optimizer.pt")

            # 5. SHA-256 manifest written atomically LAST
            digests = _sha256_files([(fname, staging / fname) for fname in sorted(tracked_files)])
            files_meta: Dict[str, Dict[str, Any]] = {
                fname: {"sha256": digests[fname][0], "size": digests[fname][1]}
                for fname in sorted(tracked_files)
            }

            manifest = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "version": version,
                "round": int(round_num),
                "global_step": int(state_payload.get("global_step", 0)),
                "committed": True,
                "created_utc": utc_now_iso(),
                "files": files_meta,
            }
            _atomic_write_json_fsync(staging / "manifest.json", manifest)

            ok_ver, reason = self.verify_checkpoint_detailed(staging)
            if not ok_ver:
                raise CheckpointIntegrityError(f"Staging checkpoint failed self-verification: {reason}")
            return staging
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _verify_and_read_checkpoint(
        self, ckpt_dir: Path | str
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Verify SHA-256 manifest, file sizes, JSON integrity, and tensor finiteness in one pass."""
        d = Path(ckpt_dir)
        if not d.is_dir():
            return False, f"checkpoint directory missing: {d}", None
        manifest_path = d / "manifest.json"
        if not manifest_path.is_file():
            return False, "manifest.json missing", None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            return False, f"manifest.json corrupt: {exc}", None

        if not isinstance(manifest, dict) or manifest.get("committed") is not True:
            return False, "manifest not committed", None

        files_meta = manifest.get("files")
        if not isinstance(files_meta, dict) or not files_meta:
            return False, "manifest files table missing or empty", None

        for req in REQUIRED_CHECKPOINT_FILES:
            if req not in files_meta:
                return False, f"manifest missing required file '{req}'", None

        to_hash: List[Tuple[str, Path]] = []
        expected_meta: Dict[str, Tuple[str, int]] = {}
        for fname, entry in files_meta.items():
            if not isinstance(entry, dict):
                return False, f"malformed manifest entry for '{fname}'", None
            fpath = d / fname
            if not fpath.is_file():
                return False, f"tracked file missing: '{fname}'", None
            expected_sha = str(entry.get("sha256") or "").lower()
            expected_size = int(entry.get("size", -1))
            if not expected_sha or expected_size < 0:
                return False, f"incomplete digest metadata for '{fname}'", None
            to_hash.append((fname, fpath))
            expected_meta[fname] = (expected_sha, expected_size)

        actual_digests = _sha256_files(to_hash)
        for fname, (expected_sha, expected_size) in expected_meta.items():
            actual_sha, actual_size = actual_digests[fname]
            if actual_size != expected_size:
                return (
                    False,
                    f"size mismatch for '{fname}': expected {expected_size}, got {actual_size}",
                    None,
                )
            if actual_sha.lower() != expected_sha:
                return (
                    False,
                    f"sha256 mismatch for '{fname}': expected {expected_sha}, got {actual_sha}",
                    None,
                )

        # Validate JSON files parse cleanly
        parsed_json: Dict[str, Dict[str, Any]] = {}
        for jname in ("adapter_config.json", "loop_state.json"):
            try:
                parsed = json.loads((d / jname).read_text(encoding="utf-8-sig"))
                if not isinstance(parsed, dict):
                    return False, f"{jname} is not a JSON object", None
                parsed_json[jname] = parsed
            except Exception as exc:
                return False, f"{jname} JSON parse error: {exc}", None

        # Validate safetensors loads cleanly and contains strictly finite weights
        try:
            loaded_sd = _load_safetensors_detached(d / "adapter_model.safetensors")
        except Exception as exc:
            return False, f"adapter_model.safetensors unreadable: {exc}", None
        if not loaded_sd:
            return False, "adapter_model.safetensors contains zero tensors", None
        ok_fin, fin_reason = _all_tensors_finite(loaded_sd)
        if not ok_fin:
            return False, fin_reason, None

        return (
            True,
            "ok",
            {
                "manifest": manifest,
                "adapter_config": parsed_json["adapter_config.json"],
                "loop_state": parsed_json["loop_state.json"],
                "adapter_state_dict": loaded_sd,
            },
        )

    def verify_checkpoint_detailed(self, ckpt_dir: Path | str) -> Tuple[bool, str]:
        """Verify SHA-256 manifest, file sizes, JSON integrity, and tensor finiteness."""
        ok, reason, _payload = self._verify_and_read_checkpoint(ckpt_dir)
        return ok, reason

    def verify_checkpoint(self, ckpt_dir: Path | str) -> bool:
        """Return ``True`` iff ``ckpt_dir`` passes full SHA-256 & tensor finiteness checks."""
        ok, _reason = self.verify_checkpoint_detailed(ckpt_dir)
        return ok

    def _read_latest_pointer(self) -> Dict[str, Any]:
        if not self.latest_pointer_path.is_file():
            return {}
        try:
            raw = json.loads(self.latest_pointer_path.read_text(encoding="utf-8-sig"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _write_latest_pointer(self, updates: Mapping[str, Any]) -> Dict[str, Any]:
        cur = self._read_latest_pointer()
        cur.setdefault("schema_version", CHECKPOINT_SCHEMA_VERSION)
        cur.update(updates)
        cur["updated_utc"] = utc_now_iso()
        _atomic_write_json_fsync(self.latest_pointer_path, cur)
        return cur

    def save_round(
        self,
        round_num: int,
        adapter_state_dict: Mapping[str, torch.Tensor],
        adapter_config: Mapping[str, Any],
        loop_state: Mapping[str, Any],
        *,
        optimizer_state: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Atomically write ``checkpoints/round_<N>/`` and advance ``checkpoints/latest.json``."""
        version = f"round_{int(round_num)}"
        staging = self._prepare_staging_dir(
            version=version,
            round_num=int(round_num),
            adapter_state_dict=adapter_state_dict,
            adapter_config=adapter_config,
            loop_state=loop_state,
            optimizer_state=optimizer_state,
        )
        target = self.round_dir(int(round_num))
        _atomic_replace_dir(staging, target)

        manifest_sha, _ = _sha256_file(target / "manifest.json")
        cur_ptr = self._read_latest_pointer()
        history: List[str] = [str(x) for x in (cur_ptr.get("history") or [])]
        if version not in history:
            history.append(version)

        self._write_latest_pointer(
            {
                "latest_round": int(round_num),
                "latest_dir": version,
                "latest_manifest_sha256": manifest_sha,
                "global_step": int(loop_state.get("global_step", 0)),
                "history": history[-32:],
            }
        )
        self._prune_old_rounds(protected_names={version, str(cur_ptr.get("best_source_dir") or "")})
        return target

    def _prune_old_rounds(self, *, protected_names: set[str]) -> None:
        round_dirs = self.list_round_dirs()
        if len(round_dirs) <= self.keep_last_rounds:
            return
        to_remove = round_dirs[self.keep_last_rounds :]
        for _rnum, rdir in to_remove:
            if rdir.name in protected_names:
                continue
            shutil.rmtree(rdir, ignore_errors=True)

    def promote_to_best(
        self,
        *,
        round_num: int,
        adapter_state_dict: Mapping[str, torch.Tensor],
        adapter_config: Mapping[str, Any],
        loop_state: Mapping[str, Any],
        optimizer_state: Optional[Mapping[str, Any]] = None,
        eval_loss: Optional[float] = None,
        version: Optional[str] = None,
        source_dir_name: Optional[str] = None,
        export_peft_dir: Optional[Path | str] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """Atomically promote a verified adapter to ``checkpoints/best/`` and ``<output_dir>/peft``."""
        resolved_version = version or f"round_{int(round_num)}"
        staging = self._prepare_staging_dir(
            version=resolved_version,
            round_num=int(round_num),
            adapter_state_dict=adapter_state_dict,
            adapter_config=adapter_config,
            loop_state={
                **dict(loop_state),
                "best_adapter_version": resolved_version,
                "best_eval_loss": eval_loss,
            },
            optimizer_state=optimizer_state,
        )
        _atomic_replace_dir(staging, self.best_dir)

        best_manifest_sha, _ = _sha256_file(self.best_dir / "manifest.json")
        self._write_latest_pointer(
            {
                "best_dir": "best",
                "best_version": resolved_version,
                "best_source_dir": source_dir_name or resolved_version,
                "best_eval_loss": eval_loss,
                "best_manifest_sha256": best_manifest_sha,
            }
        )

        promoted_peft: Optional[Path] = None
        if export_peft_dir is not None:
            promoted_peft = self._atomic_export_peft_from_dir(self.best_dir, Path(export_peft_dir))
        return self.best_dir, promoted_peft

    def _atomic_export_peft_from_dir(self, verified_ckpt_dir: Path, peft_dir: Path) -> Path:
        """Atomically mirror canonical PEFT files from a verified checkpoint into ``peft_dir``."""
        peft_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = peft_dir.parent / f".tmp_peft_{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            for fname in ("adapter_model.safetensors", "adapter_config.json"):
                src = verified_ckpt_dir / fname
                dst = staging / fname
                shutil.copyfile(src, dst)
                _fsync_file(dst)
            _atomic_replace_dir(staging, peft_dir)
            return peft_dir
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def list_round_dirs(self) -> List[Tuple[int, Path]]:
        """List ``round_<N>`` directories sorted newest-first (descending ``N``)."""
        if not self.checkpoints_dir.is_dir():
            return []
        found: List[Tuple[int, Path]] = []
        for entry in self.checkpoints_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _ROUND_DIR_RE.match(entry.name)
            if m:
                found.append((int(m.group(1)), entry))
        found.sort(key=lambda item: item[0], reverse=True)
        return found

    def load_checkpoint(self, ckpt_dir: Path | str) -> LoadedCheckpoint:
        """Verify and load a specific atomic checkpoint directory without double-hashing or double-loading."""
        d = Path(ckpt_dir)
        ok, reason, payload = self._verify_and_read_checkpoint(d)
        if not ok or payload is None:
            raise CheckpointIntegrityError(f"Checkpoint {d} failed verification: {reason}")

        manifest = payload["manifest"]
        adapter_cfg = payload["adapter_config"]
        loop_state = payload["loop_state"]
        adapter_sd = payload["adapter_state_dict"]

        opt_state: Optional[Dict[str, Any]] = None
        opt_path = d / "optimizer.pt"
        if opt_path.is_file():
            opt_state = torch.load(str(opt_path), map_location="cpu", weights_only=False)

        return LoadedCheckpoint(
            checkpoint_dir=d,
            version=str(manifest.get("version") or d.name),
            round=int(manifest.get("round", loop_state.get("round", 0))),
            adapter_state_dict=adapter_sd,
            adapter_config=adapter_cfg,
            loop_state=loop_state,
            optimizer_state=opt_state,
            manifest=manifest,
        )

    def _try_load_verified(self, ckpt_dir: Path | str) -> Optional[LoadedCheckpoint]:
        try:
            return self.load_checkpoint(ckpt_dir)
        except CheckpointIntegrityError:
            return None

    def load_best_valid(self) -> Optional[LoadedCheckpoint]:
        """Load the verified ``checkpoints/best/`` checkpoint (or fall back to ``best_source_dir``)."""
        self._recover_interrupted_best_backup()
        if self.best_dir.is_dir():
            loaded = self._try_load_verified(self.best_dir)
            if loaded is not None:
                return loaded
        ptr = self._read_latest_pointer()
        best_src = ptr.get("best_source_dir")
        if best_src:
            cand = self.checkpoints_dir / str(best_src)
            if cand.is_dir():
                loaded = self._try_load_verified(cand)
                if loaded is not None:
                    return loaded
        return None

    def load_latest_valid(self) -> Optional[LoadedCheckpoint]:
        """Return the newest SHA-256-verified checkpoint, skipping torn/corrupt directories."""
        self._recover_interrupted_best_backup()
        candidates: List[Tuple[Path, Optional[str]]] = []
        ptr = self._read_latest_pointer()
        latest_rel = ptr.get("latest_dir")
        latest_msha = ptr.get("latest_manifest_sha256")
        if latest_rel:
            candidates.append((self.checkpoints_dir / str(latest_rel), str(latest_msha) if latest_msha else None))

        seen_paths: set[Path] = set()
        for _rnum, rdir in self.list_round_dirs():
            candidates.append((rdir, None))
        candidates.append((self.best_dir, None))

        for cand_dir, expected_manifest_sha in candidates:
            if not cand_dir.is_dir():
                continue
            resolved = cand_dir.resolve()
            if resolved in seen_paths:
                continue
            if expected_manifest_sha:
                mpath = cand_dir / "manifest.json"
                if not mpath.is_file():
                    continue
                actual_msha, _ = _sha256_file(mpath)
                if actual_msha.lower() != expected_manifest_sha.lower():
                    continue
            seen_paths.add(resolved)
            loaded = self._try_load_verified(cand_dir)
            if loaded is not None:
                return loaded
        return None

    @classmethod
    def resolve_resume(
        cls,
        resume_path: Path | str | None,
        *,
        default_root_dir: Path | str | None = None,
    ) -> Optional[LoadedCheckpoint]:
        """Resolve ``--resume`` pointing to ``checkpoints/latest``, ``latest.json``,
        ``round_<N>``, ``best``, ``checkpoints/``, or a legacy PEFT directory.

        Returns ``None`` cleanly when pointing to a not-yet-created ``checkpoints/latest``
        on a fresh launch.
        """
        if not resume_path:
            if default_root_dir is not None:
                return cls(default_root_dir).load_latest_valid()
            return None

        p = Path(resume_path)
        # 1. Pointer aliases: ".../checkpoints/latest" or ".../checkpoints/latest.json"
        if p.name in ("latest", "latest.json"):
            store_dir = p.parent
            if not store_dir.exists():
                return None
            return cls(store_dir).load_latest_valid()

        # 2. Root checkpoints dir (".../checkpoints")
        if p.name == "checkpoints":
            if not p.is_dir():
                return None
            return cls(p).load_latest_valid()

        # 3. Specific atomic checkpoint dir (".../round_N" or ".../best")
        if p.is_dir() and (p / "manifest.json").is_file():
            parent_store = cls(p.parent)
            loaded = parent_store._try_load_verified(p)
            if loaded is not None:
                return loaded
            # Corrupt target -> cleanly fall back to last valid atomic checkpoint
            return parent_store.load_latest_valid()

        # 4. Run output dir containing "checkpoints/"
        if p.is_dir() and (p / "checkpoints").is_dir():
            loaded = cls(p).load_latest_valid()
            if loaded is not None:
                return loaded

        # 5. Legacy PEFT adapter dir ("adapter_model.safetensors" or "peft/adapter_model.safetensors")
        legacy_dir: Optional[Path] = None
        if (p / "adapter_model.safetensors").is_file():
            legacy_dir = p
        elif (p / "peft" / "adapter_model.safetensors").is_file():
            legacy_dir = p / "peft"
        if legacy_dir is not None:
            sd = _load_safetensors_detached(legacy_dir / "adapter_model.safetensors")
            ok_fin, _ = _all_tensors_finite(sd)
            if not ok_fin:
                return None
            cfg_path = legacy_dir / "adapter_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path.is_file() else {}
            return LoadedCheckpoint(
                checkpoint_dir=legacy_dir,
                version="legacy_peft",
                round=0,
                adapter_state_dict=sd,
                adapter_config=cfg if isinstance(cfg, dict) else {},
                loop_state={"round": 0, "completed_rounds": 0, "global_step": 0},
                optimizer_state=None,
                manifest={"version": "legacy_peft", "round": 0, "committed": True},
            )

        return None


# ---------------------------------------------------------------------------
# 2. NanGuard (Pre-Step NaN/Inf Inspection, Lockstep Rollback & LR Backoff)
# ---------------------------------------------------------------------------


@dataclass
class NanGuardEvent:
    """Quarantined non-finite step record emitted by ``NanGuard``."""

    step_id: int
    reason: str
    loss_value: Optional[float]
    grad_norm: Optional[float]
    old_lr: float
    new_lr: float
    restored_from: str
    rollback_count: int
    timestamp_utc: str = field(default_factory=utc_now_iso)


@dataclass
class NanGuardCheckResult:
    """Outcome of pre-step ``NanGuard.inspect_before_step``."""

    ok: bool
    reason: str = ""
    rolled_back: bool = False
    old_lr: Optional[float] = None
    new_lr: Optional[float] = None
    event: Optional[NanGuardEvent] = None


class NanGuard:
    """Inspects loss, grad norm, and gradients BEFORE ``optimizer.step()``.

    Supports lockstep cross-stage non-finite reduction via
    ``transport.allreduce_scalar_f64`` in ``pipeline_1f1b`` so all ranks decide
    and rollback identically.
    """

    def __init__(
        self,
        *,
        lr_backoff_factor: float = 0.5,
        min_lr: float = 1e-7,
        max_grad_norm_ceiling: Optional[float] = None,
        initial_rollback_count: int = 0,
    ) -> None:
        if not (0.0 < float(lr_backoff_factor) < 1.0):
            raise ValueError(f"lr_backoff_factor must be in (0, 1), got {lr_backoff_factor}.")
        self.lr_backoff_factor = float(lr_backoff_factor)
        self.min_lr = float(min_lr)
        self.max_grad_norm_ceiling = float(max_grad_norm_ceiling) if max_grad_norm_ceiling is not None else None

        self.rollback_count = max(0, int(initial_rollback_count))
        self.consecutive_nonfinite = 0
        self.quarantined_steps: List[NanGuardEvent] = []
        self._pre_step_snapshot: Optional[Dict[str, torch.Tensor]] = None
        self._pre_step_sparse_snapshot: Optional[Dict[str, Any]] = None
        self._best_snapshot: Optional[Dict[str, torch.Tensor]] = None

    def capture_pre_step_snapshot(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Snapshot finite trainable/adapter weights (GPU + CPU routed LoRA) prior to a step."""
        snap = _extract_model_adapter_state(model, canonical_peft_keys=False)
        ok_fin, _ = _all_tensors_finite(snap)
        if ok_fin and snap:
            self._pre_step_snapshot = snap
        store = getattr(model, "strata_store", None)
        if store is not None and getattr(store, "sparse_optimizer", None) is not None:
            self._pre_step_sparse_snapshot = store.sparse_optimizer.snapshot_dirty()
        return snap

    def set_best_snapshot(self, state: Mapping[str, torch.Tensor]) -> None:
        """Record a known-good best adapter snapshot as secondary rollback target."""
        cloned = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
        ok_fin, _ = _all_tensors_finite(cloned)
        if ok_fin and cloned:
            self._best_snapshot = cloned

    def _detect_local_nonfinite(
        self,
        model: nn.Module,
        loss: Optional[float | torch.Tensor],
        grad_norm: Optional[float | torch.Tensor],
    ) -> Tuple[bool, str, Optional[float], Optional[float]]:
        loss_f: Optional[float] = None
        if loss is not None:
            loss_f = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
            if not math.isfinite(loss_f):
                return True, f"non-finite loss ({loss_f})", loss_f, None

        gn_f: Optional[float] = None
        if grad_norm is not None:
            gn_f = float(grad_norm.detach().item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            if not math.isfinite(gn_f):
                return True, f"non-finite grad_norm ({gn_f})", loss_f, gn_f
            if self.max_grad_norm_ceiling is not None and gn_f > self.max_grad_norm_ceiling:
                return (
                    True,
                    f"exploding grad_norm ({gn_f:.3e} > {self.max_grad_norm_ceiling:.3e})",
                    loss_f,
                    gn_f,
                )

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is not None and param.grad.is_floating_point():
                if not bool(torch.isfinite(param.grad).all()):
                    return True, f"non-finite gradient in '{name}'", loss_f, gn_f
            if param.is_floating_point() and not bool(torch.isfinite(param.data).all()):
                return True, f"non-finite parameter weight in '{name}'", loss_f, gn_f

        store = getattr(model, "strata_store", None)
        bank = getattr(store, "lora_bank", None) if store is not None else None
        if bank is not None:
            for (l_idx, e_idx) in list(bank.dirty_step):
                ent = bank.entries.get((l_idx, e_idx))
                if ent is None:
                    continue
                for g in ent.all_grads():
                    if g is not None and not bool(torch.isfinite(g).all()):
                        return True, f"non-finite routed-LoRA grad at L{l_idx}.E{e_idx}", loss_f, gn_f
                for w in ent.all_weights():
                    if not bool(torch.isfinite(w).all()):
                        return True, f"non-finite routed-LoRA weight at L{l_idx}.E{e_idx}", loss_f, gn_f

        return False, "ok", loss_f, gn_f

    def inspect_before_step(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss: Optional[float | torch.Tensor],
        grad_norm: Optional[float | torch.Tensor] = None,
        step_id: int = 0,
        transport: Optional[TensorTransport] = None,
        wire_step: Optional[int] = None,
        fallback_best_state: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> NanGuardCheckResult:
        """Inspect loss, grad norm, and gradients BEFORE ``optimizer.step()``.

        When ``transport`` has ``world_size > 1``, reduces a finite ``0.0 / 1.0``
        indicator via ``transport.allreduce_scalar_f64(..., op="max")`` so every
        stage rolls back and scales LR in exact lockstep.
        """
        local_bad, local_reason, loss_f, gn_f = self._detect_local_nonfinite(model, loss, grad_norm)

        global_bad = local_bad
        reason = local_reason
        if transport is not None and getattr(transport, "world_size", 1) > 1:
            reduce_step = int(wire_step) if wire_step is not None else int(step_id)
            any_bad = transport.allreduce_scalar_f64(
                1.0 if local_bad else 0.0,
                op="max",
                step_id=reduce_step,
                tag="nanguard_nonfinite",
            )
            if any_bad > 0.5:
                global_bad = True
                if not local_bad:
                    reason = "peer stage detected non-finite loss/gradient (lockstep rollback)"

        if not global_bad:
            self.consecutive_nonfinite = 0
            return NanGuardCheckResult(ok=True)

        # ---- Pre-step rollback: NEVER call optimizer.step() ----
        optimizer.zero_grad(set_to_none=True)
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad = None
        store = getattr(model, "strata_store", None)
        if store is not None and getattr(store, "lora_bank", None) is not None:
            store.lora_bank.zero_grad()

        restored_from = "none"
        if self._pre_step_snapshot is not None:
            _load_model_adapter_state(model, self._pre_step_snapshot)
            if (
                self._pre_step_sparse_snapshot is not None
                and store is not None
                and getattr(store, "sparse_optimizer", None) is not None
            ):
                store.sparse_optimizer.restore_snapshot(self._pre_step_sparse_snapshot)
            restored_from = "pre_step"
        elif fallback_best_state:
            _load_model_adapter_state(model, fallback_best_state)
            restored_from = "best"
        elif self._best_snapshot is not None:
            _load_model_adapter_state(model, self._best_snapshot)
            restored_from = "best"

        old_lr = float(optimizer.param_groups[0].get("lr", 0.0)) if optimizer.param_groups else 0.0
        for pg in optimizer.param_groups:
            cur_lr = float(pg.get("lr", old_lr))
            pg["lr"] = max(self.min_lr, cur_lr * self.lr_backoff_factor)
        new_lr = float(optimizer.param_groups[0].get("lr", 0.0)) if optimizer.param_groups else 0.0

        self.rollback_count += 1
        self.consecutive_nonfinite += 1
        event = NanGuardEvent(
            step_id=int(step_id),
            reason=reason,
            loss_value=loss_f,
            grad_norm=gn_f,
            old_lr=old_lr,
            new_lr=new_lr,
            restored_from=restored_from,
            rollback_count=self.rollback_count,
        )
        self.quarantined_steps.append(event)
        return NanGuardCheckResult(
            ok=False,
            reason=reason,
            rolled_back=True,
            old_lr=old_lr,
            new_lr=new_lr,
            event=event,
        )

    def guarded_optimizer_step(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss: Optional[float | torch.Tensor],
        grad_norm: Optional[float | torch.Tensor] = None,
        step_id: int = 0,
        transport: Optional[TensorTransport] = None,
        wire_step: Optional[int] = None,
        scheduler: Any = None,
        fallback_best_state: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> NanGuardCheckResult:
        """Inspect before step; execute ``optimizer.step()`` ONLY if healthy."""
        res = self.inspect_before_step(
            model=model,
            optimizer=optimizer,
            loss=loss,
            grad_norm=grad_norm,
            step_id=step_id,
            transport=transport,
            wire_step=wire_step,
            fallback_best_state=fallback_best_state,
        )
        if res.ok:
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        return res


# ---------------------------------------------------------------------------
# 3. PromotionGate (Holdout Eval + Atomic Best Promotion / Regression Rollback)
# ---------------------------------------------------------------------------


@dataclass
class PromotionDecision:
    """Outcome of post-round holdout evaluation and promotion gating."""

    round_num: int
    eval_loss: Optional[float]
    promoted: bool
    rolled_back: bool
    reason: str
    best_eval_loss: Optional[float]
    best_adapter_version: Optional[str]
    consecutive_rejections: int
    rollback_count: int
    promoted_count: int
    promoted_peft_dir: Optional[Path] = None


@torch.inference_mode()
def evaluate_holdout_solo(
    model: nn.Module,
    holdout_batches: Sequence[Mapping[str, torch.Tensor]],
    *,
    device: Optional[torch.device | str] = None,
    chunk_size: int = 512,
) -> float:
    """Run token-exact holdout evaluation inside ``torch.inference_mode()``."""
    if not holdout_batches:
        return float("nan")
    was_training = model.training
    model.eval()
    target_dev = torch.device(device) if device is not None else next(model.parameters()).device
    is_stage = hasattr(model, "is_last_stage")

    total_loss_sum = 0.0
    total_tokens = 0
    try:
        for batch in holdout_batches:
            input_ids = batch["input_ids"].to(target_dev)
            labels = batch["labels"].to(target_dev)
            attn_mask = batch.get("attention_mask")
            if isinstance(attn_mask, torch.Tensor):
                attn_mask = attn_mask.to(target_dev)
            if is_stage:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    labels=labels,
                    use_cache=False,
                    chunk_size=chunk_size,
                    loss_reduction="sum",
                )
                if out.loss is None:
                    continue
                val = float(out.loss.detach().item())
                if not math.isfinite(val):
                    return float("nan")
                total_loss_sum += val
                total_tokens += int(out.valid_tokens)
            else:
                fwd_kw: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attn_mask is not None:
                    fwd_kw["attention_mask"] = attn_mask
                out = model(**fwd_kw)
                logits = out.logits if hasattr(out, "logits") else out
                mean_l, valid_toks = chunked_causal_cross_entropy(logits, labels, chunk_size=chunk_size)
                val = float(mean_l.detach().item())
                if not math.isfinite(val):
                    return float("nan")
                total_loss_sum += val * max(1, valid_toks)
                total_tokens += int(valid_toks)
        if total_tokens <= 0:
            return float("nan")
        return total_loss_sum / float(total_tokens)
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def evaluate_holdout_pipeline_1f1b(
    pipe_engine: Any,
    holdout_batches: Sequence[Mapping[str, torch.Tensor]],
    *,
    chunk_size: int = 512,
) -> float:
    """Run lockstep 1F1B holdout evaluation inside ``torch.inference_mode()`` and broadcast mean loss."""
    if not holdout_batches:
        return float("nan")
    stage = pipe_engine.stage
    transport = pipe_engine.transport
    total_loss_sum = 0.0
    total_tokens = 0
    local_nonfinite = False

    for batch in holdout_batches:
        logits = pipe_engine.forward_only_no_grad(batch, disable_adapters=False, return_logits=True)
        if stage.is_last_stage and logits is not None:
            labels = batch["labels"].to(logits.device)
            mean_l, valid_toks = chunked_causal_cross_entropy(logits, labels, chunk_size=chunk_size)
            val = float(mean_l.detach().item())
            if not math.isfinite(val):
                local_nonfinite = True
            else:
                total_loss_sum += val * max(1, valid_toks)
                total_tokens += int(valid_toks)

    wire_step = pipe_engine._next_wire_step()
    any_bad = transport.allreduce_scalar_f64(
        1.0 if local_nonfinite else 0.0,
        op="max",
        step_id=wire_step,
        tag="holdout_eval_nonfinite",
    )
    if any_bad > 0.5:
        return float("nan")

    local_mean = (
        (total_loss_sum / float(total_tokens))
        if (stage.is_last_stage and total_tokens > 0)
        else 0.0
    )
    return float(
        transport.allreduce_scalar_f64(
            local_mean,
            op="sum",
            step_id=wire_step,
            tag="holdout_eval_loss",
        )
    )


class PromotionGate:
    """Holdout evaluation gate protecting ``checkpoints/best/`` and ``<output_dir>/peft``."""

    def __init__(
        self,
        checkpoint_store: Optional[AtomicCheckpointStore],
        *,
        output_dir: Optional[Path | str] = None,
        rollback_eval_tolerance: float = 0.05,
        best_eval_loss: Optional[float] = None,
        best_adapter_version: Optional[str] = None,
        consecutive_rejections: int = 0,
        rollback_count: int = 0,
        promoted_count: int = 0,
    ) -> None:
        self.checkpoint_store = checkpoint_store
        self.output_dir = Path(output_dir) if output_dir is not None else (
            checkpoint_store.root_dir if checkpoint_store is not None else None
        )
        self.rollback_eval_tolerance = max(0.0, float(rollback_eval_tolerance))
        self.best_eval_loss = float(best_eval_loss) if (best_eval_loss is not None and math.isfinite(best_eval_loss)) else None
        self.best_adapter_version = best_adapter_version
        self.consecutive_rejections = max(0, int(consecutive_rejections))
        self.rollback_count = max(0, int(rollback_count))
        self.promoted_count = max(0, int(promoted_count))

        # In-memory local snapshot so workers (which may not share rank 0's disk) can rollback cleanly
        self._best_local_weights: Optional[Dict[str, torch.Tensor]] = None
        self._best_local_optimizer_state: Optional[Dict[str, Any]] = None

    def seed_best_from_checkpoint(self, loaded: LoadedCheckpoint) -> None:
        """Initialize PromotionGate state from an existing verified best checkpoint."""
        self._best_local_weights = {
            k: v.detach().cpu().contiguous().clone()
            for k, v in loaded.adapter_state_dict.items()
        }
        self._best_local_optimizer_state = (
            copy.deepcopy(loaded.optimizer_state) if loaded.optimizer_state is not None else None
        )
        ls = loaded.loop_state
        bel = ls.get("best_eval_loss")
        if bel is not None and math.isfinite(float(bel)):
            self.best_eval_loss = float(bel)
        bver = ls.get("best_adapter_version") or loaded.version
        if bver:
            self.best_adapter_version = str(bver)

    def evaluate_and_decide(
        self,
        *,
        round_num: int,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        adapter_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
        adapter_config: Optional[Mapping[str, Any]] = None,
        loop_state: Optional[Mapping[str, Any]] = None,
        eval_loss: Optional[float] = None,
        eval_fn: Optional[Callable[[], float]] = None,
        holdout_batches: Optional[Sequence[Mapping[str, torch.Tensor]]] = None,
        is_coordinator: bool = True,
        source_dir_name: Optional[str] = None,
    ) -> PromotionDecision:
        """Evaluate holdout loss inside ``torch.inference_mode()`` and promote or rollback."""
        measured_loss = eval_loss
        if measured_loss is None:
            if eval_fn is not None:
                with torch.inference_mode():
                    measured_loss = float(eval_fn())
            elif model is not None and holdout_batches:
                measured_loss = evaluate_holdout_solo(model, holdout_batches)
            else:
                measured_loss = float("nan")

        if adapter_state_dict is not None:
            candidate_weights = {
                k: v.detach().cpu().contiguous().clone()
                for k, v in adapter_state_dict.items()
            }
        elif model is not None:
            candidate_weights = _extract_model_adapter_state(model, canonical_peft_keys=True)
        else:
            candidate_weights = {}

        weights_ok, weights_reason = _all_tensors_finite(candidate_weights) if candidate_weights else (True, "ok")
        loss_is_finite = measured_loss is not None and math.isfinite(measured_loss)

        accepted = False
        reason = ""
        if not loss_is_finite:
            reason = f"non-finite eval_loss ({measured_loss})"
        elif not weights_ok:
            reason = f"non-finite candidate weights ({weights_reason})"
        elif self.best_eval_loss is None:
            accepted = True
            reason = f"initial round promoted (eval_loss={measured_loss:.6f})"
        else:
            threshold = self.best_eval_loss * (1.0 + self.rollback_eval_tolerance)
            if measured_loss <= threshold:
                accepted = True
                reason = (
                    f"promoted (eval_loss={measured_loss:.6f} <= "
                    f"threshold={threshold:.6f}, best={self.best_eval_loss:.6f})"
                )
            else:
                reason = (
                    f"regression rejected (eval_loss={measured_loss:.6f} > "
                    f"threshold={threshold:.6f}, best={self.best_eval_loss:.6f})"
                )

        if accepted:
            assert measured_loss is not None
            version = f"round_{int(round_num)}"
            self.best_eval_loss = (
                measured_loss if self.best_eval_loss is None else min(self.best_eval_loss, measured_loss)
            )
            self.best_adapter_version = version
            self.consecutive_rejections = 0
            self.promoted_count += 1

            # Snapshot local weights & optimizer state for fast rollback on future rejections
            if model is not None:
                self._best_local_weights = _extract_model_adapter_state(model, canonical_peft_keys=False)
            elif candidate_weights:
                self._best_local_weights = candidate_weights
            if optimizer is not None:
                self._best_local_optimizer_state = copy.deepcopy(optimizer.state_dict())

            promoted_peft_dir: Optional[Path] = None
            if is_coordinator and self.checkpoint_store is not None and candidate_weights:
                opt_sd = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
                updated_loop_state = {
                    **dict(loop_state or {}),
                    "round": int(round_num),
                    "best_eval_loss": self.best_eval_loss,
                    "best_adapter_version": self.best_adapter_version,
                    "consecutive_rejections": self.consecutive_rejections,
                    "rollback_count": self.rollback_count,
                    "promoted_count": self.promoted_count,
                }
                export_peft = (self.output_dir / "peft") if self.output_dir is not None else None
                _best_dir, promoted_peft_dir = self.checkpoint_store.promote_to_best(
                    round_num=int(round_num),
                    adapter_state_dict=candidate_weights,
                    adapter_config=dict(adapter_config or {}),
                    loop_state=updated_loop_state,
                    optimizer_state=opt_sd,
                    eval_loss=self.best_eval_loss,
                    version=version,
                    source_dir_name=source_dir_name or version,
                    export_peft_dir=export_peft,
                )

            return PromotionDecision(
                round_num=int(round_num),
                eval_loss=measured_loss,
                promoted=True,
                rolled_back=False,
                reason=reason,
                best_eval_loss=self.best_eval_loss,
                best_adapter_version=self.best_adapter_version,
                consecutive_rejections=self.consecutive_rejections,
                rollback_count=self.rollback_count,
                promoted_count=self.promoted_count,
                promoted_peft_dir=promoted_peft_dir,
            )

        # ---- Rejection: rollback model + optimizer to best without touching checkpoints/best/ ----
        self.consecutive_rejections += 1
        self.rollback_count += 1

        restored_weights: Optional[Mapping[str, torch.Tensor]] = None
        restored_opt: Optional[Mapping[str, Any]] = None
        if is_coordinator and self.checkpoint_store is not None:
            best_ckpt = self.checkpoint_store.load_best_valid()
            if best_ckpt is not None:
                restored_weights = best_ckpt.adapter_state_dict
                restored_opt = best_ckpt.optimizer_state
        if restored_weights is None:
            restored_weights = self._best_local_weights
        if restored_opt is None:
            restored_opt = self._best_local_optimizer_state

        if model is not None and restored_weights:
            _load_model_adapter_state(model, restored_weights)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if restored_opt is not None:
                _restore_optimizer_state(optimizer, restored_opt)

        return PromotionDecision(
            round_num=int(round_num),
            eval_loss=measured_loss if loss_is_finite else None,
            promoted=False,
            rolled_back=True,
            reason=reason,
            best_eval_loss=self.best_eval_loss,
            best_adapter_version=self.best_adapter_version,
            consecutive_rejections=self.consecutive_rejections,
            rollback_count=self.rollback_count,
            promoted_count=self.promoted_count,
            promoted_peft_dir=(self.output_dir / "peft") if (self.output_dir and (self.output_dir / "peft").is_dir()) else None,
        )


# ---------------------------------------------------------------------------
# 4. Schedule Window & Pause-For-Query Helpers
# ---------------------------------------------------------------------------


def parse_hhmm(value: str) -> int:
    """Parse ``HH:MM`` (24-hour clock) into minutes since midnight ``[0, 1439]``."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time string, got {value!r}.")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid HH:MM time string: {value!r}.")
    return hour * 60 + minute


def is_within_schedule_window(
    schedule_start: Optional[str],
    schedule_end: Optional[str],
    *,
    now: Optional[datetime] = None,
) -> bool:
    """Return ``True`` when ``now`` falls inside ``[schedule_start, schedule_end)``.

    Supports overnight wrap-around windows such as ``22:00`` to ``06:00``.
    If either bound is omitted, the training window is always open.
    """
    if not schedule_start or not schedule_end:
        return True
    start_m = parse_hhmm(schedule_start)
    end_m = parse_hhmm(schedule_end)
    if start_m == end_m:
        return True
    dt = now if now is not None else datetime.now()
    cur_m = dt.hour * 60 + dt.minute
    if start_m < end_m:
        return start_m <= cur_m < end_m
    # Wrap-around past midnight (e.g. 22:00..06:00)
    return cur_m >= start_m or cur_m < end_m


def read_pause_file_reason(pause_file: Optional[Path | str]) -> Optional[str]:
    """Return pause reason string if ``pause_file`` requests a pause, else ``None``."""
    if pause_file is None:
        return None
    p = Path(pause_file)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            if raw.get("paused") is False:
                return None
            reason = str(raw.get("reason") or "query").strip()
            return reason or "query"
    except Exception:
        # File exists (e.g. being flushed or touch marker): fail-safe pause for query!
        return "query"
    return "query"


# ---------------------------------------------------------------------------
# 5. ContinuousLoopSupervisor
# ---------------------------------------------------------------------------


@dataclass
class LoopConfig:
    """Configuration for ``ContinuousLoopSupervisor``."""

    output_dir: Path
    steps_per_round: int = 20
    max_rounds: int = 0  # 0 = infinite
    eval_every_rounds: int = 1
    max_consecutive_failures: int = 5
    rollback_eval_tolerance: float = 0.05
    retry_base_sec: float = 2.0
    retry_max_sec: float = 30.0
    pause_file: Optional[Path] = None
    stop_file: Optional[Path] = None
    schedule_start: Optional[str] = None
    schedule_end: Optional[str] = None
    inbox_path: Optional[Path] = None
    inbox_cursor_path: Optional[Path] = None
    resume_path: Optional[Path] = None
    poll_interval_sec: float = 0.25
    min_lr: float = 1e-7
    lr_backoff_factor: float = 0.5
    keep_last_rounds: int = 5
    node_id: str = "coordinator"
    is_coordinator: bool = True


@dataclass
class RoundContext:
    """Live context passed to the round runner & holdout evaluator on every round."""

    round_num: int
    completed_rounds: int
    global_step: int
    steps_per_round: int
    data_cursor: DataCursor
    nan_guard: NanGuard
    oom_controller: Optional[OomRecoveryController]
    new_inbox_rows: List[Dict[str, Any]]
    all_inbox_rows: List[Dict[str, Any]]
    check_pause_reason: Callable[[], Optional[str]]
    should_stop: Callable[[], bool]


@dataclass
class RoundExecutionResult:
    """Output returned by a round runner back to ``ContinuousLoopSupervisor``."""

    steps_executed: int
    loss: Optional[float]
    grad_norm: Optional[float] = None
    learning_rate: Optional[float] = None
    tokens_per_sec: float = 0.0
    workload_metrics: Dict[str, float] = field(default_factory=dict)
    data_cursor: Optional[DataCursor] = None
    adapter_state_dict: Optional[Dict[str, torch.Tensor]] = None
    adapter_config: Optional[Dict[str, Any]] = None
    optimizer_state: Optional[Dict[str, Any]] = None
    paused_mid_round: bool = False
    pause_reason: Optional[str] = None
    stopped_mid_round: bool = False
    eval_loss: Optional[float] = None


@dataclass
class LoopRunResult:
    """Final summary returned by ``ContinuousLoopSupervisor.run()``."""

    ok: bool
    exit_code: int
    rounds_completed: int
    global_step: int
    loop_health: LoopHealth
    best_eval_loss: Optional[float]
    best_adapter_version: Optional[str]
    rollback_count: int
    consecutive_failures: int
    consecutive_rejections: int
    promoted_count: int
    pause_count: int
    inbox_rows_ingested: int
    circuit_open: bool = False
    cluster_error: Optional[str] = None
    peft_dir: Optional[Path] = None
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    data_cursor: Optional[DataCursor] = None


class ContinuousLoopSupervisor:
    """Crash-safe continuous background looped training supervisor.

    Guarantees:
      - Non-destructive per-round ``training-inbox.jsonl`` refresh via ``InboxCursorReader``.
      - Pre-step ``NanGuard`` rollback + LR backoff + step quarantine.
      - Per-round SHA-256-manifested atomic checkpoints via ``AtomicCheckpointStore``.
      - Post-round holdout eval + ``PromotionGate`` preventing promoted adapter regression.
      - Seamless ``pause-for-query.json`` and schedule-window pausing: atomic checkpoint,
        ``backend.empty_cache()``, ``state="paused"`` + ``pause_reason`` telemetry,
        exact ``DataCursor`` resume.
      - Bounded exponential backoff fault retry from last valid atomic checkpoint, resetting
        ``consecutive_failures = 0`` on any healthy round and tripping a loud circuit breaker
        (``loop_health="circuit_open"``, non-zero exit) at ``max_consecutive_failures``.
    """

    def __init__(
        self,
        config: LoopConfig,
        *,
        backend: Optional[DeviceBackend] = None,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        adapter_config: Optional[Mapping[str, Any]] = None,
        checkpoint_store: Optional[AtomicCheckpointStore] = None,
        nan_guard: Optional[NanGuard] = None,
        promotion_gate: Optional[PromotionGate] = None,
        oom_controller: Optional[OomRecoveryController] = None,
        data_cursor: Optional[DataCursor] = None,
        telemetry_hub: Any = None,
        stop_event: Optional[threading.Event] = None,
        clock_fn: Optional[Callable[[], datetime]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        on_pause_enter: Optional[Callable[[str], None]] = None,
        on_pause_exit: Optional[Callable[[], None]] = None,
        on_recover: Optional[Callable[[Optional[LoadedCheckpoint], int], None]] = None,
        on_inbox_rows: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.model = model
        self.optimizer = optimizer
        self.adapter_config: Dict[str, Any] = dict(adapter_config or {})
        self.oom_controller = oom_controller
        self.telemetry_hub = telemetry_hub
        self.stop_event = stop_event or threading.Event()
        self._clock_fn = clock_fn or datetime.now
        self._sleep_fn = sleep_fn
        self._on_pause_enter = on_pause_enter
        self._on_pause_exit = on_pause_exit
        self._on_recover = on_recover
        self._on_inbox_rows = on_inbox_rows

        self.checkpoint_store = checkpoint_store or AtomicCheckpointStore(
            config.output_dir,
            keep_last_rounds=config.keep_last_rounds,
        )
        self.nan_guard = nan_guard or NanGuard(
            lr_backoff_factor=config.lr_backoff_factor,
            min_lr=config.min_lr,
        )
        self.promotion_gate = promotion_gate or PromotionGate(
            self.checkpoint_store,
            output_dir=config.output_dir,
            rollback_eval_tolerance=config.rollback_eval_tolerance,
        )
        self.inbox_reader: Optional[InboxCursorReader] = (
            InboxCursorReader(config.inbox_path, config.inbox_cursor_path)
            if config.inbox_path is not None
            else None
        )

        # Runtime state
        self.round_num = 0
        self.completed_rounds = 0
        self.global_step = 0
        self.data_cursor: DataCursor = data_cursor or DataCursor()
        self.loop_health: LoopHealth = "healthy"
        self.pause_reason: Optional[str] = None
        self.consecutive_failures = 0
        self.total_failures = 0
        self.pause_count = 0
        self.inbox_rows_ingested = 0
        self.all_inbox_rows: List[Dict[str, Any]] = []
        self.first_loss: Optional[float] = None
        self.last_loss: Optional[float] = None
        self.last_lr: Optional[float] = None
        self.backoff_history: List[float] = []
        self.resumed_adapter_state_dict: Optional[Dict[str, torch.Tensor]] = None

    @property
    def total_rollback_count(self) -> int:
        return self.nan_guard.rollback_count + self.promotion_gate.rollback_count

    def should_stop(self) -> bool:
        if self.stop_event.is_set():
            return True
        if self.config.stop_file is not None and Path(self.config.stop_file).exists():
            return True
        if self.telemetry_hub is not None and bool(getattr(self.telemetry_hub, "stop_requested", False)):
            return True
        return False

    def active_pause_reason(self) -> Optional[str]:
        file_reason = read_pause_file_reason(self.config.pause_file)
        if file_reason is not None:
            return file_reason
        if not is_within_schedule_window(
            self.config.schedule_start,
            self.config.schedule_end,
            now=self._clock_fn(),
        ):
            return f"schedule_window ({self.config.schedule_start}-{self.config.schedule_end})"
        return None

    def _empty_vram_cache(self) -> None:
        if self.model is not None and hasattr(self.model, "release_strata_gpu"):
            try:
                self.model.release_strata_gpu()
            except Exception:
                pass
        if self.backend is not None:
            try:
                self.backend.empty_cache(0)
            except Exception:
                pass
        elif torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()

    def _wait_interruptible(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
            return
        deadline = time.monotonic() + float(seconds)
        while time.monotonic() < deadline:
            if self.should_stop():
                return
            rem = deadline - time.monotonic()
            self.stop_event.wait(timeout=min(self.config.poll_interval_sec, max(0.01, rem)))

    def _emit_status(
        self,
        *,
        state: str,
        loss: Optional[float] = None,
        eval_loss: Optional[float] = None,
        grad_norm: Optional[float] = None,
        learning_rate: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        workload_metrics: Optional[Mapping[str, Any]] = None,
        cluster_error: Optional[str] = None,
    ) -> None:
        if self.telemetry_hub is None:
            return
        payload: Dict[str, Any] = {
            "state": state,
            "continuous_enabled": True,
            "round": self.round_num,
            "completed_rounds": self.completed_rounds,
            "step": self.global_step,
            "total_steps": (
                self.config.max_rounds * self.config.steps_per_round
                if self.config.max_rounds > 0
                else 0
            ),
            "loop_health": self.loop_health,
            "pause_reason": self.pause_reason,
            "best_eval_loss": self.promotion_gate.best_eval_loss,
            "best_adapter_version": self.promotion_gate.best_adapter_version,
            "rollback_count": self.total_rollback_count,
            "consecutive_failures": self.consecutive_failures,
            "consecutive_rejections": self.promotion_gate.consecutive_rejections,
            "promoted_count": self.promotion_gate.promoted_count,
            "cluster_error": cluster_error,
        }
        if loss is not None and math.isfinite(loss):
            payload["loss"] = float(loss)
        if eval_loss is not None and math.isfinite(eval_loss):
            payload["eval_loss"] = float(eval_loss)
        if grad_norm is not None and math.isfinite(grad_norm):
            payload["grad_norm"] = float(grad_norm)
        if learning_rate is not None and math.isfinite(learning_rate):
            payload["learning_rate"] = float(learning_rate)
        if tokens_per_sec is not None and math.isfinite(tokens_per_sec):
            payload["tokens_per_sec"] = float(tokens_per_sec)
        if workload_metrics:
            payload["workload_metrics"] = dict(workload_metrics)
        self.telemetry_hub.update_status(payload)

    def _build_loop_state_dict(self) -> Dict[str, Any]:
        lr_val = self.last_lr
        if lr_val is None and self.optimizer is not None and self.optimizer.param_groups:
            lr_val = float(self.optimizer.param_groups[0].get("lr", 0.0))
        return {
            "round": self.round_num,
            "completed_rounds": self.completed_rounds,
            "global_step": self.global_step,
            "learning_rate": lr_val,
            "data_cursor": self.data_cursor.to_dict(),
            "best_eval_loss": self.promotion_gate.best_eval_loss,
            "best_adapter_version": self.promotion_gate.best_adapter_version,
            "nan_rollback_count": self.nan_guard.rollback_count,
            "promotion_rollback_count": self.promotion_gate.rollback_count,
            "rollback_count": self.total_rollback_count,
            "consecutive_failures": self.consecutive_failures,
            "consecutive_rejections": self.promotion_gate.consecutive_rejections,
            "promoted_count": self.promotion_gate.promoted_count,
            "inbox_rows_ingested": self.inbox_rows_ingested,
            "timestamp_utc": utc_now_iso(),
        }

    def _apply_loaded_checkpoint(self, loaded: LoadedCheckpoint) -> None:
        if loaded.adapter_state_dict:
            self.resumed_adapter_state_dict = {
                k: v.detach().cpu().contiguous().clone()
                for k, v in loaded.adapter_state_dict.items()
            }
        if self.model is not None and loaded.adapter_state_dict:
            _load_model_adapter_state(self.model, loaded.adapter_state_dict)
        if self.optimizer is not None and loaded.optimizer_state is not None:
            _restore_optimizer_state(self.optimizer, loaded.optimizer_state)

        ls = loaded.loop_state
        self.completed_rounds = int(ls.get("completed_rounds", loaded.round))
        self.round_num = self.completed_rounds
        self.global_step = int(ls.get("global_step", 0))
        if loaded.data_cursor is not None:
            self.data_cursor = loaded.data_cursor
        if ls.get("learning_rate") is not None:
            self.last_lr = float(ls["learning_rate"])
            if self.optimizer is not None:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.last_lr

        bel = ls.get("best_eval_loss")
        if bel is not None and math.isfinite(float(bel)):
            self.promotion_gate.best_eval_loss = float(bel)
        if ls.get("best_adapter_version"):
            self.promotion_gate.best_adapter_version = str(ls["best_adapter_version"])
        self.promotion_gate.consecutive_rejections = int(ls.get("consecutive_rejections", self.promotion_gate.consecutive_rejections))
        self.promotion_gate.promoted_count = int(ls.get("promoted_count", self.promotion_gate.promoted_count))
        if "nan_rollback_count" in ls:
            self.nan_guard.rollback_count = int(ls["nan_rollback_count"])
        if "promotion_rollback_count" in ls:
            self.promotion_gate.rollback_count = int(ls["promotion_rollback_count"])

        # Seed best snapshot from disk best if present
        best_ckpt = self.checkpoint_store.load_best_valid()
        if best_ckpt is not None:
            self.promotion_gate.seed_best_from_checkpoint(best_ckpt)
            self.nan_guard.set_best_snapshot(best_ckpt.adapter_state_dict)
        elif loaded.adapter_state_dict:
            self.nan_guard.set_best_snapshot(loaded.adapter_state_dict)

    def _save_atomic_pause_checkpoint(
        self,
        *,
        adapter_state: Optional[Mapping[str, torch.Tensor]] = None,
        optimizer_state: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not self.config.is_coordinator:
            return
        sd = (
            dict(adapter_state)
            if adapter_state
            else (_extract_model_adapter_state(self.model, canonical_peft_keys=True) if self.model is not None else {})
        )
        if not sd:
            return
        ok_fin, _ = _all_tensors_finite(sd)
        if not ok_fin:
            return
        opt_sd = (
            dict(optimizer_state)
            if optimizer_state is not None
            else (copy.deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None)
        )
        self.checkpoint_store.save_round(
            max(0, self.completed_rounds),
            sd,
            self.adapter_config,
            self._build_loop_state_dict(),
            optimizer_state=opt_sd,
        )

    def _handle_pause_cycle(
        self,
        initial_reason: str,
        *,
        adapter_state: Optional[Mapping[str, torch.Tensor]] = None,
        optimizer_state: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Save atomic checkpoint, release VRAM, emit paused state, wait until pause lifts or stop."""
        self.pause_count += 1
        self.pause_reason = initial_reason
        self.loop_health = "paused"
        self._save_atomic_pause_checkpoint(adapter_state=adapter_state, optimizer_state=optimizer_state)
        self._empty_vram_cache()
        self._emit_status(state="paused")
        if self._on_pause_enter is not None:
            self._on_pause_enter(initial_reason)

        while not self.should_stop():
            cur_reason = self.active_pause_reason()
            if cur_reason is None:
                break
            if cur_reason != self.pause_reason:
                self.pause_reason = cur_reason
                self._emit_status(state="paused")
            self._wait_interruptible(self.config.poll_interval_sec)

        if not self.should_stop():
            self.pause_reason = None
            self.loop_health = "healthy"
            if self._on_pause_exit is not None:
                self._on_pause_exit()
            self._emit_status(state="running")

    def _refresh_inbox(self) -> List[Dict[str, Any]]:
        if self.inbox_reader is None:
            return []
        new_rows, _hits = self.inbox_reader.consume_new_records()
        if new_rows:
            self.inbox_rows_ingested += len(new_rows)
            self.all_inbox_rows.extend(new_rows)
            if self._on_inbox_rows is not None:
                self._on_inbox_rows(new_rows)
        return new_rows

    def run(
        self,
        round_runner: Callable[[RoundContext], RoundExecutionResult],
        *,
        eval_fn: Optional[Callable[[RoundContext], Optional[float]]] = None,
    ) -> LoopRunResult:
        """Execute the crash-safe continuous outer round loop until stop, max_rounds, or circuit open."""
        # 1. Resume from explicit --resume or existing valid atomic checkpoint
        loaded = AtomicCheckpointStore.resolve_resume(
            self.config.resume_path,
            default_root_dir=self.config.output_dir if self.config.resume_path is None else None,
        )
        if loaded is not None:
            self._apply_loaded_checkpoint(loaded)

        self._emit_status(state="running")

        while not self.should_stop():
            if self.config.max_rounds > 0 and self.completed_rounds >= self.config.max_rounds:
                break

            # 2. Pre-round pause-for-query / schedule-window gate
            p_reason = self.active_pause_reason()
            if p_reason is not None:
                self._handle_pause_cycle(p_reason)
                if self.should_stop():
                    break
                continue

            # 3. Live non-destructive inbox refresh before each round
            new_inbox_rows = self._refresh_inbox()

            next_round = self.completed_rounds + 1
            self.round_num = next_round
            cursor_before_round = DataCursor.from_dict(self.data_cursor.to_dict())

            ctx = RoundContext(
                round_num=next_round,
                completed_rounds=self.completed_rounds,
                global_step=self.global_step,
                steps_per_round=max(1, int(self.config.steps_per_round)),
                data_cursor=DataCursor.from_dict(self.data_cursor.to_dict()),
                nan_guard=self.nan_guard,
                oom_controller=self.oom_controller,
                new_inbox_rows=new_inbox_rows,
                all_inbox_rows=list(self.all_inbox_rows),
                check_pause_reason=self.active_pause_reason,
                should_stop=self.should_stop,
            )

            try:
                self._emit_status(state="running")
                res = round_runner(ctx)

                # Update progress & cursor from executed steps
                self.global_step += max(0, int(res.steps_executed))
                if res.data_cursor is not None:
                    self.data_cursor = DataCursor.from_dict(res.data_cursor.to_dict())
                else:
                    self.data_cursor = ctx.data_cursor
                if res.loss is not None and math.isfinite(res.loss):
                    self.first_loss = res.loss if self.first_loss is None else self.first_loss
                    self.last_loss = res.loss
                if res.learning_rate is not None and math.isfinite(res.learning_rate):
                    self.last_lr = res.learning_rate

                # Mid-round pause interrupted cleanly: checkpoint, release VRAM, wait, continue
                if res.paused_mid_round:
                    self._handle_pause_cycle(
                        res.pause_reason or self.active_pause_reason() or "query",
                        adapter_state=res.adapter_state_dict,
                        optimizer_state=res.optimizer_state,
                    )
                    if self.should_stop():
                        break
                    continue

                if res.stopped_mid_round:
                    self._save_atomic_pause_checkpoint(
                        adapter_state=res.adapter_state_dict,
                        optimizer_state=res.optimizer_state,
                    )
                    break

                # Round completed cleanly -> reset failure streak!
                self.completed_rounds = next_round
                self.consecutive_failures = 0
                self.loop_health = "healthy"
                self.pause_reason = None

                # Extract adapter weights & optimizer state for atomic round checkpoint
                round_adapter_sd = (
                    res.adapter_state_dict
                    if res.adapter_state_dict is not None
                    else (_extract_model_adapter_state(self.model, canonical_peft_keys=True) if self.model is not None else {})
                )
                round_adapter_cfg = dict(res.adapter_config or self.adapter_config)
                round_opt_sd = (
                    res.optimizer_state
                    if res.optimizer_state is not None
                    else (copy.deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None)
                )

                saved_round_dir: Optional[Path] = None
                if self.config.is_coordinator and round_adapter_sd:
                    saved_round_dir = self.checkpoint_store.save_round(
                        next_round,
                        round_adapter_sd,
                        round_adapter_cfg,
                        self._build_loop_state_dict(),
                        optimizer_state=round_opt_sd,
                    )

                # Post-round holdout evaluation & PromotionGate
                eval_loss_val: Optional[float] = res.eval_loss
                should_eval = (
                    self.config.eval_every_rounds > 0
                    and (next_round % self.config.eval_every_rounds == 0)
                    and (eval_fn is not None or eval_loss_val is not None)
                )
                if should_eval:
                    self._emit_status(
                        state="evaluating",
                        loss=res.loss,
                        grad_norm=res.grad_norm,
                        learning_rate=self.last_lr,
                        tokens_per_sec=res.tokens_per_sec,
                        workload_metrics=res.workload_metrics,
                    )
                    if eval_loss_val is None and eval_fn is not None:
                        with torch.inference_mode():
                            eval_loss_val = eval_fn(ctx)

                    decision = self.promotion_gate.evaluate_and_decide(
                        round_num=next_round,
                        model=self.model,
                        optimizer=self.optimizer,
                        adapter_state_dict=round_adapter_sd,
                        adapter_config=round_adapter_cfg,
                        loop_state=self._build_loop_state_dict(),
                        eval_loss=eval_loss_val,
                        is_coordinator=self.config.is_coordinator,
                        source_dir_name=saved_round_dir.name if saved_round_dir else f"round_{next_round}",
                    )
                    if decision.promoted and round_adapter_sd:
                        self.nan_guard.set_best_snapshot(round_adapter_sd)
                    eval_loss_val = decision.eval_loss
                elif self.config.is_coordinator and round_adapter_sd and self.promotion_gate.best_adapter_version is None:
                    # No evaluator configured: still keep output_dir/peft current via atomic promote
                    self.promotion_gate.best_adapter_version = f"round_{next_round}"
                    self.promotion_gate.promoted_count += 1
                    self.checkpoint_store.promote_to_best(
                        round_num=next_round,
                        adapter_state_dict=round_adapter_sd,
                        adapter_config=round_adapter_cfg,
                        loop_state=self._build_loop_state_dict(),
                        optimizer_state=round_opt_sd,
                        eval_loss=None,
                        version=f"round_{next_round}",
                        source_dir_name=saved_round_dir.name if saved_round_dir else f"round_{next_round}",
                        export_peft_dir=self.config.output_dir / "peft",
                    )

                self._emit_status(
                    state="running",
                    loss=res.loss,
                    eval_loss=eval_loss_val,
                    grad_norm=res.grad_norm,
                    learning_rate=self.last_lr,
                    tokens_per_sec=res.tokens_per_sec,
                    workload_metrics=res.workload_metrics,
                    cluster_error=None,
                )

            except KeyboardInterrupt:
                self.stop_event.set()
                break
            except Exception as exc:
                # ---- Transient fault handling + bounded exponential backoff + circuit breaker ----
                self.consecutive_failures += 1
                self.total_failures += 1
                self._empty_vram_cache()
                err_text = f"{type(exc).__name__}: {exc}"

                if self.consecutive_failures >= max(1, int(self.config.max_consecutive_failures)):
                    self.loop_health = "circuit_open"
                    diag = DiagnosticError(
                        code="CIRCUIT_BREAKER_OPEN",
                        stage="continuous_loop",
                        node_id=self.config.node_id,
                        message=(
                            f"Circuit breaker opened after {self.consecutive_failures}/"
                            f"{self.config.max_consecutive_failures} consecutive round failures: {err_text}"
                        ),
                        remediation=(
                            "Inspect cluster_error and worker logs, restore failed peers or VRAM headroom, "
                            "and relaunch with --resume checkpoints/latest."
                        ),
                    )
                    err_summary = diag.to_cluster_error_string()
                    if self.telemetry_hub is not None:
                        self.telemetry_hub.emit_error(
                            err_summary,
                            code="CIRCUIT_BREAKER_OPEN",
                            loop_health="circuit_open",
                            consecutive_failures=self.consecutive_failures,
                        )
                    return LoopRunResult(
                        ok=False,
                        exit_code=6,
                        rounds_completed=self.completed_rounds,
                        global_step=self.global_step,
                        loop_health="circuit_open",
                        best_eval_loss=self.promotion_gate.best_eval_loss,
                        best_adapter_version=self.promotion_gate.best_adapter_version,
                        rollback_count=self.total_rollback_count,
                        consecutive_failures=self.consecutive_failures,
                        consecutive_rejections=self.promotion_gate.consecutive_rejections,
                        promoted_count=self.promotion_gate.promoted_count,
                        pause_count=self.pause_count,
                        inbox_rows_ingested=self.inbox_rows_ingested,
                        circuit_open=True,
                        cluster_error=err_summary,
                        peft_dir=(self.config.output_dir / "peft")
                        if (self.config.output_dir / "peft").is_dir()
                        else None,
                        first_loss=self.first_loss,
                        last_loss=self.last_loss,
                        data_cursor=self.data_cursor,
                    )

                # Recoverable transient failure: rollback to last valid atomic checkpoint & backoff
                self.loop_health = "recovering"
                backoff_sec = min(
                    float(self.config.retry_max_sec),
                    float(self.config.retry_base_sec) * (2.0 ** max(0, self.consecutive_failures - 1)),
                )
                self.backoff_history.append(backoff_sec)
                self._emit_status(state="recovering", cluster_error=err_text)

                recovered = self.checkpoint_store.load_latest_valid()
                if recovered is not None:
                    self._apply_loaded_checkpoint(recovered)
                else:
                    self.data_cursor = cursor_before_round

                self._wait_interruptible(backoff_sec)
                if self.should_stop():
                    break

                if self._on_recover is not None:
                    try:
                        self._on_recover(recovered, self.consecutive_failures)
                    except Exception as rec_exc:
                        # Count recovery failure into next iteration's circuit-breaker budget
                        self._emit_status(state="recovering", cluster_error=f"Recovery hook failed: {rec_exc}")
                        continue

        # Clean exit (stop-file, SIGTERM/SIGINT, /api/v1/stop, or max_rounds reached)
        self.pause_reason = None
        if self.loop_health == "paused":
            self.loop_health = "healthy"
        peft_dir = self.config.output_dir / "peft"
        return LoopRunResult(
            ok=True,
            exit_code=0,
            rounds_completed=self.completed_rounds,
            global_step=self.global_step,
            loop_health=self.loop_health,
            best_eval_loss=self.promotion_gate.best_eval_loss,
            best_adapter_version=self.promotion_gate.best_adapter_version,
            rollback_count=self.total_rollback_count,
            consecutive_failures=self.consecutive_failures,
            consecutive_rejections=self.promotion_gate.consecutive_rejections,
            promoted_count=self.promotion_gate.promoted_count,
            pause_count=self.pause_count,
            inbox_rows_ingested=self.inbox_rows_ingested,
            circuit_open=False,
            cluster_error=None,
            peft_dir=peft_dir if peft_dir.is_dir() else None,
            first_loss=self.first_loss,
            last_loss=self.last_loss,
            data_cursor=self.data_cursor,
        )


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointIntegrityError",
    "CircuitBreakerOpenError",
    "LoadedCheckpoint",
    "AtomicCheckpointStore",
    "NanGuardEvent",
    "NanGuardCheckResult",
    "NanGuard",
    "PromotionDecision",
    "PromotionGate",
    "evaluate_holdout_solo",
    "evaluate_holdout_pipeline_1f1b",
    "parse_hhmm",
    "is_within_schedule_window",
    "read_pause_file_reason",
    "LoopConfig",
    "RoundContext",
    "RoundExecutionResult",
    "LoopRunResult",
    "ContinuousLoopSupervisor",
]
