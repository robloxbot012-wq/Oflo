#!/usr/bin/env python3
"""
Cross-process locked atomic JSON writer for training pipeline.
Provides read_status, update_status, append_loss, append_log_line,
atomic_write_json, read_json, and a CLI patch shim for PowerShell callers.
All writes are atomic via temp file + fsync + os.replace with UTF-8 no BOM.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

_WINDOWS_RETRYABLE_WINERRORS: Tuple[int, ...] = (5, 32, 33)

DEFAULT_STATUS_KEYS = [
    "state", "stage", "stageDetail", "stageIndex", "stageTotal",
    "startedUtc", "updatedUtc", "elapsedSec", "etaSec",
    "step", "totalSteps", "epoch", "totalEpochs", "progressPct",
    "loss", "startLoss", "bestLoss", "evalLoss", "learningRate", "gradNorm",
    "trainTokensPerSec", "samplesPerSec",
    "lossHistory", "lossStepIndices", "lossHistoryStartStep",
    "evalLossHistory", "testingLossHistory", "testingLossStepIndices",
    "datasetRows", "holdoutRows",
    "adapterVersion", "candidateVersion", "baseModelLabel", "loraConfigSummary",
    "method", "datasets", "baseModelTag", "baseModelDigest",
    "grpoMeanReward", "grpoPassRate", "grpoKlDivergence",
    "dpoRewardMargin", "dpoWinAccuracy",
    "downloadGb", "downloadTotalGb",
    "baselineScore", "lastScore", "lastResult", "activeVersion",
    "consecutiveRejections", "maxConsecutiveRejections", "pauseReason", "loopHealth",
    "aaSuiteHash", "aaProbeDelta", "diskWarnings",
    "lastError", "lastErrorStage", "recoveryAction",
    "trainingSessionId", "runOrigin", "freshSession",
    "parallelismMode", "clusterError", "degradedSoloReason",
    "pid", "childPid", "logTail",
]


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


@contextlib.contextmanager
def file_lock(path: Path, timeout_sec: float = 5.0) -> Iterator[None]:
    """Acquire an advisory cross-process lock alongside path."""
    _ensure_parent(path)
    lock_path = path.with_suffix(path.suffix + ".lock")
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    fh = open(lock_path, "a+b")
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path} after {timeout_sec:.1f}s")
                time.sleep(0.02 + random.random() * 0.04)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _is_retryable_replace_error(exc: OSError) -> bool:
    if isinstance(exc, PermissionError):
        return True
    return getattr(exc, "winerror", None) in _WINDOWS_RETRYABLE_WINERRORS


def _replace_with_retry(
    src: Path | str,
    dst: Path | str,
    *,
    attempts: int = 8,
    base_delay: float = 0.05,
) -> None:
    """Windows-safe os.replace retry on PermissionError and WinError 5/32/33."""
    src_s = str(src)
    dst_s = str(dst)
    max_attempts = max(1, int(attempts))
    for attempt in range(max_attempts):
        try:
            os.replace(src_s, dst_s)
            return
        except OSError as exc:
            if not _is_retryable_replace_error(exc) or attempt + 1 >= max_attempts:
                raise
            time.sleep(base_delay * (attempt + 1))


def _backup_path_for(path: Path | str) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".bak")


def rotate_validated_json_backup(path: Path | str) -> bool:
    """Copy existing valid JSON at ``path`` atomically to ``<path>.bak`` before swap.

    Skips rotation if ``path`` does not exist or currently holds corrupt JSON so a
    known-good ``.bak`` is never overwritten with broken bytes.
    """
    p = Path(path)
    if not p.is_file():
        return False
    try:
        raw = p.read_text(encoding="utf-8-sig")
        if not raw.strip():
            return False
        json.loads(raw)
    except (OSError, json.JSONDecodeError, ValueError):
        return False

    bak_path = _backup_path_for(p)
    fd: Optional[int] = None
    bak_tmp: Optional[str] = None
    try:
        fd, bak_tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".bak.tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = None
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(bak_tmp, bak_path, attempts=6, base_delay=0.03)
        return True
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if bak_tmp is not None:
            try:
                os.unlink(bak_tmp)
            except OSError:
                pass
        return False


def read_json_backup(path: Path | str, *, expected_dict: bool = False) -> Tuple[bool, Any]:
    """Attempt to load validated JSON from ``<path>.bak``."""
    bak_path = _backup_path_for(path)
    if not bak_path.is_file():
        return False, None
    try:
        raw = bak_path.read_text(encoding="utf-8-sig")
        if not raw.strip():
            return False, None
        obj = json.loads(raw)
        if expected_dict and not isinstance(obj, dict):
            return False, None
        return True, obj
    except (OSError, json.JSONDecodeError, ValueError):
        return False, None


def _atomic_write(path: Path, data: str, *, rotate_json_backup: bool = False) -> None:
    """Write UTF-8 (no BOM, LF) atomically via temp file + fsync + Windows-safe os.replace."""
    _ensure_parent(path)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if rotate_json_backup:
            rotate_validated_json_backup(path)
        _replace_with_retry(tmp_path, path, attempts=8, base_delay=0.05)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    _atomic_write(
        Path(path),
        json.dumps(data, ensure_ascii=False, indent=indent) + "\n",
        rotate_json_backup=True,
    )


def read_json(path: Path | str, default: Any = None, retries: int = 5) -> Any:
    """Read JSON with retry on transient PermissionError/JSONDecodeError and ``.bak`` recovery.

    Returns `default` ONLY when the file does not exist. On persistent corrupt JSON,
    automatically recovers from `<path>.bak` (logging a warning) if a valid backup exists;
    otherwise raises so read-modify-write callers never silently wipe state to {}.
    """
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            with p.open("r", encoding="utf-8-sig") as f:
                return json.load(f)
        except FileNotFoundError:
            return {} if default is None else default
        except (PermissionError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.03 + random.random() * 0.05)
    assert last_exc is not None
    if isinstance(last_exc, json.JSONDecodeError):
        recovered, bak_obj = read_json_backup(p)
        if recovered:
            bak_path = _backup_path_for(p)
            print(
                f"[status_writer] WARN: corrupt JSON at {p} ({last_exc}); recovered from {bak_path}",
                file=sys.stderr,
                flush=True,
            )
            return bak_obj
    raise last_exc


def read_status(path: str) -> Dict[str, Any]:
    val = read_json(path, default={})
    return val if isinstance(val, dict) else {}


def normalize_dataset_ids(datasets: Any) -> List[str]:
    """Normalize dataset pack entries (strings or dicts with packId/id) to pack-ID strings for status.json."""
    if not isinstance(datasets, (list, tuple)):
        return []
    out: List[str] = []
    seen = set()
    for item in datasets:
        pid = ""
        if isinstance(item, str):
            pid = item.strip()
        elif isinstance(item, dict):
            pid = str(item.get("packId") or item.get("pack_id") or item.get("id") or "").strip()
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _sanitize_float_list(raw: Any) -> List[float]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[float] = []
    for item in raw:
        if _is_finite_number(item):
            out.append(float(item))
    return out


def _sanitize_int_list(raw: Any) -> List[int]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[int] = []
    for item in raw:
        if item is None or isinstance(item, bool):
            continue
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def _is_fresh_session_patch(
    current: Dict[str, Any],
    patch: Dict[str, Any],
    explicit_fresh: bool,
) -> bool:
    if explicit_fresh:
        return True
    for flag_key in ("freshSession", "resetSession", "resetEvalHistory"):
        if patch.get(flag_key) is True:
            return True
    # Detect explicit PowerShell / coordinator fresh-session initialization:
    # new startedUtc timestamp + step == 0 + explicitly emptied lossHistory.
    new_started = str(patch.get("startedUtc") or "").strip()
    old_started = str(current.get("startedUtc") or "").strip()
    if (
        new_started
        and new_started != old_started
        and patch.get("step") == 0
        and isinstance(patch.get("lossHistory"), list)
        and len(patch["lossHistory"]) == 0
    ):
        return True
    return False


def _apply_status_patch(
    current: Dict[str, Any],
    fields: Dict[str, Any],
    *,
    fresh_session: bool = False,
) -> Dict[str, Any]:
    clean_fields = dict(fields)
    popped_fresh = False
    for ctrl_key in ("_freshSession", "fresh_session", "reset_eval_history"):
        if ctrl_key in clean_fields:
            popped_fresh = popped_fresh or bool(clean_fields.pop(ctrl_key))
    is_fresh = _is_fresh_session_patch(current, clean_fields, bool(fresh_session or popped_fresh))

    prev_eval_loss: Optional[float] = None
    if _is_finite_number(current.get("evalLoss")):
        prev_eval_loss = float(current["evalLoss"])
    elif _is_finite_number(current.get("testingLoss")):
        prev_eval_loss = float(current["testingLoss"])

    prev_test_hist = _sanitize_float_list(current.get("testingLossHistory"))
    prev_eval_hist = _sanitize_float_list(current.get("evalLossHistory"))
    prev_canon_hist = prev_test_hist if prev_test_hist else prev_eval_hist
    prev_test_steps = _sanitize_int_list(current.get("testingLossStepIndices"))
    prev_adapter_ver = str(current.get("adapterVersion") or "").strip()
    prev_cand_ver = str(current.get("candidateVersion") or "").strip()

    for k, v in clean_fields.items():
        if k == "datasets" and v is not None:
            current[k] = normalize_dataset_ids(v)
            continue
        if not is_fresh:
            if k in ("evalLoss", "testingLoss") and not _is_finite_number(v):
                if prev_eval_loss is not None or prev_canon_hist:
                    continue
            if k in ("evalLossHistory", "testingLossHistory"):
                sanitized = _sanitize_float_list(v)
                if not sanitized and prev_canon_hist:
                    continue
                current[k] = sanitized
                continue
            if k == "testingLossStepIndices":
                sanitized_steps = _sanitize_int_list(v)
                if not sanitized_steps and prev_test_steps:
                    continue
                current[k] = sanitized_steps
                continue
            if k == "adapterVersion" and (v is None or str(v).strip() == "") and prev_adapter_ver:
                continue
            if k == "candidateVersion" and (v is None or str(v).strip() == "") and prev_cand_ver:
                continue
        current[k] = v

    # Lockstep reconciliation: evalLossHistory == testingLossHistory and evalLoss == latest measured value
    new_test_hist = _sanitize_float_list(clean_fields.get("testingLossHistory")) if "testingLossHistory" in clean_fields else []
    new_eval_hist = _sanitize_float_list(clean_fields.get("evalLossHistory")) if "evalLossHistory" in clean_fields else []
    if new_test_hist:
        canon_hist = new_test_hist
    elif new_eval_hist:
        canon_hist = new_eval_hist
    elif not is_fresh:
        cur_test_hist = _sanitize_float_list(current.get("testingLossHistory"))
        cur_eval_hist = _sanitize_float_list(current.get("evalLossHistory"))
        canon_hist = cur_test_hist if cur_test_hist else (cur_eval_hist if cur_eval_hist else prev_canon_hist)
    else:
        canon_hist = []

    if canon_hist:
        current["testingLossHistory"] = list(canon_hist)
        current["evalLossHistory"] = list(canon_hist)
        cur_steps = _sanitize_int_list(current.get("testingLossStepIndices"))
        if len(cur_steps) != len(canon_hist):
            if len(prev_test_steps) == len(canon_hist) and not is_fresh:
                current["testingLossStepIndices"] = list(prev_test_steps)
            elif not cur_steps:
                current["testingLossStepIndices"] = list(range(len(canon_hist)))

    latest_eval: Optional[float] = None
    if "evalLoss" in clean_fields and _is_finite_number(clean_fields["evalLoss"]):
        latest_eval = float(clean_fields["evalLoss"])
    elif "testingLoss" in clean_fields and _is_finite_number(clean_fields["testingLoss"]):
        latest_eval = float(clean_fields["testingLoss"])
    elif not is_fresh:
        if _is_finite_number(current.get("evalLoss")):
            latest_eval = float(current["evalLoss"])
        elif _is_finite_number(current.get("testingLoss")):
            latest_eval = float(current["testingLoss"])
        elif canon_hist:
            latest_eval = float(canon_hist[-1])
        elif prev_eval_loss is not None:
            latest_eval = prev_eval_loss
    elif canon_hist:
        latest_eval = float(canon_hist[-1])

    if latest_eval is not None:
        current["evalLoss"] = latest_eval
        current["testingLoss"] = latest_eval

    return current


def update_status(path: str, *, fresh_session: bool = False, **fields: Any) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        _apply_status_patch(current, fields, fresh_session=fresh_session)
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def patch_json_file(
    path: str | Path,
    patch: Dict[str, Any],
    touch_updated_utc: bool = True,
    *,
    fresh_session: bool = False,
) -> Dict[str, Any]:
    p = Path(path)
    is_status_file = p.name.lower() == "training-status.json"
    with file_lock(p):
        current = read_json(p, default={})
        if not isinstance(current, dict):
            current = {}
        if is_status_file:
            _apply_status_patch(current, patch, fresh_session=fresh_session)
        else:
            for k, v in patch.items():
                current[k] = v
        if touch_updated_utc:
            current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def append_loss(path: str, loss: float, eval_loss: Optional[float] = None) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        val = float(loss)
        history: List[float] = list(current.get("lossHistory") or [])
        history.append(val)
        if len(history) > 120:
            history = history[-120:]
        current["lossHistory"] = history
        current["loss"] = val
        if current.get("startLoss") is None:
            current["startLoss"] = val
        prev_best = current.get("bestLoss")
        if prev_best is None or val < float(prev_best):
            current["bestLoss"] = val
        if _is_finite_number(eval_loss):
            ev = float(eval_loss)  # type: ignore[arg-type]
            eval_history: List[float] = _sanitize_float_list(
                current.get("testingLossHistory") or current.get("evalLossHistory")
            )
            step_indices: List[int] = _sanitize_int_list(current.get("testingLossStepIndices"))
            if len(step_indices) != len(eval_history):
                step_indices = list(range(len(eval_history)))
            eval_history.append(ev)
            step_indices.append(max(0, len(history) - 1))
            if len(eval_history) > 120:
                eval_history = eval_history[-120:]
                step_indices = step_indices[-120:]
            current["evalLossHistory"] = list(eval_history)
            current["testingLossHistory"] = list(eval_history)
            current["testingLossStepIndices"] = list(step_indices)
            current["evalLoss"] = ev
            current["testingLoss"] = ev
        else:
            # Preserve existing evalLoss / histories and keep lockstep if evalLoss was missing
            canon_hist = _sanitize_float_list(
                current.get("testingLossHistory") or current.get("evalLossHistory")
            )
            if canon_hist:
                current["evalLossHistory"] = list(canon_hist)
                current["testingLossHistory"] = list(canon_hist)
                if not _is_finite_number(current.get("evalLoss")):
                    current["evalLoss"] = float(canon_hist[-1])
                if not _is_finite_number(current.get("testingLoss")):
                    current["testingLoss"] = float(current["evalLoss"])
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def append_log_line(path: str, line: str, max_lines: int = 16) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        log_tail: List[str] = list(current.get("logTail") or [])
        log_tail.append(line)
        if len(log_tail) > max_lines:
            log_tail = log_tail[-max_lines:]
        current["logTail"] = log_tail
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def update_method_metrics(
    path: str | Path,
    *,
    method: Optional[str] = None,
    datasets: Optional[List[Any]] = None,
    base_model_tag: Optional[str] = None,
    base_model_digest: Optional[str] = None,
    grpo_mean_reward: Optional[float] = None,
    grpo_pass_rate: Optional[float] = None,
    grpo_kl_divergence: Optional[float] = None,
    dpo_reward_margin: Optional[float] = None,
    dpo_win_accuracy: Optional[float] = None,
) -> Dict[str, Any]:
    """Atomically emit Wave 5 method, dataset pack IDs, model digest, and GRPO/DPO metrics."""
    patch: Dict[str, Any] = {}
    if method is not None:
        patch["method"] = str(method).strip().lower()
    if datasets is not None:
        patch["datasets"] = normalize_dataset_ids(datasets)
    if base_model_tag is not None:
        patch["baseModelTag"] = str(base_model_tag)
    if base_model_digest is not None:
        patch["baseModelDigest"] = str(base_model_digest)
    if grpo_mean_reward is not None:
        patch["grpoMeanReward"] = float(grpo_mean_reward)
    if grpo_pass_rate is not None:
        patch["grpoPassRate"] = float(grpo_pass_rate)
    if grpo_kl_divergence is not None:
        patch["grpoKlDivergence"] = float(grpo_kl_divergence)
    if dpo_reward_margin is not None:
        patch["dpoRewardMargin"] = float(dpo_reward_margin)
    if dpo_win_accuracy is not None:
        patch["dpoWinAccuracy"] = float(dpo_win_accuracy)
    return update_status(str(path), **patch)


def _cli_main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Locked atomic JSON patcher CLI shim")
    ap.add_argument("--file", required=True, help="Target JSON file path")
    ap.add_argument("--patch-json", required=True, help="JSON object string or @path to patch into target")
    ap.add_argument("--no-timestamp", action="store_true", help="Do not set updatedUtc")
    ap.add_argument("--fresh-session", action="store_true", help="Allow clearing evalLoss/evalLossHistory on fresh session start")
    args = ap.parse_args(argv)
    raw = args.patch_json
    patch_obj = json.loads(Path(raw[1:]).read_text(encoding="utf-8-sig")) if raw.startswith("@") else json.loads(raw)
    if not isinstance(patch_obj, dict):
        raise SystemExit("--patch-json must decode to a JSON object")
    patch_json_file(
        args.file,
        patch_obj,
        touch_updated_utc=not args.no_timestamp,
        fresh_session=bool(args.fresh_session),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
