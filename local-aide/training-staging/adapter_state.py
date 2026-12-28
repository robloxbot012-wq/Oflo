#!/usr/bin/env python3
"""Shared promoted-adapter state, monotonic versioning, quarantine, and disk checks.

Single source of truth for Qwen4 LoRA lifecycle invariants across:
- continuous_trainer.py
- eval_and_promote.py
- export_adapter.py
- aa_intelligence_eval.py
- train_lora.py

Stdlib-only (zero torch/unsloth/transformers imports).
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import status_writer
except ImportError:
    status_writer = None  # type: ignore

_WINDOWS_RETRYABLE_WINERRORS: Tuple[int, ...] = (5, 32, 33)


_VERSION_RE = re.compile(r"^v(\d+)$", re.IGNORECASE)
_REJECTED_VERSION_RE = re.compile(r"^v(\d+)(?:$|[-_])", re.IGNORECASE)
DEFAULT_TRAINING_DIR = Path(r"A:\qwen4-lora")
DEFAULT_C_WARN_FREE_GB = 40.0
DEFAULT_KEEP_REJECTED = 2
VERSION_COUNTER_FILENAME = "version-counter.json"
LOSS_HISTORY_FILENAME = "loss-history.json"


def training_dir() -> Path:
    """Resolve training root from LOCAL_AIDE_TRAINING_DIR or default A:\\qwen4-lora."""
    env = (os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    return Path(env) if env else DEFAULT_TRAINING_DIR


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _replace_with_retry(
    src: Path | str,
    dst: Path | str,
    *,
    attempts: int = 8,
    base_delay: float = 0.05,
) -> None:
    if status_writer is not None and hasattr(status_writer, "_replace_with_retry"):
        status_writer._replace_with_retry(src, dst, attempts=attempts, base_delay=base_delay)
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


def _backup_path_for(path: Path) -> Path:
    if status_writer is not None and hasattr(status_writer, "_backup_path_for"):
        return status_writer._backup_path_for(path)
    return path.with_name(path.name + ".bak")


def _rotate_validated_json_backup(path: Path) -> bool:
    if status_writer is not None and hasattr(status_writer, "rotate_validated_json_backup"):
        return bool(status_writer.rotate_validated_json_backup(path))
    if not path.is_file():
        return False
    try:
        raw = path.read_text(encoding="utf-8-sig")
        if not raw.strip():
            return False
        json.loads(raw)
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    bak_path = _backup_path_for(path)
    fd: Optional[int] = None
    bak_tmp: Optional[str] = None
    try:
        fd, bak_tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".bak.tmp")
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


def _read_json_backup_dict(path: Path) -> Tuple[bool, Optional[Dict[str, Any]]]:
    if status_writer is not None and hasattr(status_writer, "read_json_backup"):
        ok, obj = status_writer.read_json_backup(path, expected_dict=True)
        return (True, obj) if ok and isinstance(obj, dict) else (False, None)
    bak_path = _backup_path_for(path)
    if not bak_path.is_file():
        return False, None
    try:
        raw = bak_path.read_text(encoding="utf-8-sig")
        if not raw.strip():
            return False, None
        obj = json.loads(raw)
        return (True, obj) if isinstance(obj, dict) else (False, None)
    except (OSError, json.JSONDecodeError, ValueError):
        return False, None


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write UTF-8 (no BOM, LF) JSON atomically via temp file + fsync + validated `.bak` + os.replace."""
    if status_writer is not None and hasattr(status_writer, "atomic_write_json"):
        status_writer.atomic_write_json(path, data, indent=indent)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        _rotate_validated_json_backup(path)
        _replace_with_retry(tmp_path, path, attempts=8, base_delay=0.05)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_json_strict(path: Path) -> Optional[Dict[str, Any]]:
    """Read JSON dict using utf-8-sig; recovers from `<path>.bak` on corrupt JSON."""
    if not path.is_file():
        return None
    corrupt_reason: Optional[str] = None
    try:
        raw = path.read_text(encoding="utf-8-sig")
        if not raw.strip():
            corrupt_reason = "empty_file"
        else:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
            corrupt_reason = f"expected_dict_got_{type(obj).__name__}"
    except (OSError, json.JSONDecodeError) as exc:
        corrupt_reason = str(exc)

    recovered, bak_obj = _read_json_backup_dict(path)
    if recovered and isinstance(bak_obj, dict):
        bak_path = _backup_path_for(path)
        print(
            f"[adapter_state] WARN: corrupt JSON at {path} ({corrupt_reason}); recovered from {bak_path}",
            file=sys.stderr,
            flush=True,
        )
        return bak_obj
    return None


def parse_version_num(version: str) -> int:
    m = _VERSION_RE.match((version or "").strip())
    return int(m.group(1)) if m else 0


def _parse_rejected_version_num(name: str) -> int:
    m = _REJECTED_VERSION_RE.match((name or "").strip())
    return int(m.group(1)) if m else 0


def _coerce_version_num(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, int):
        return val if val > 0 else 0
    if isinstance(val, float):
        iv = int(val)
        return iv if iv > 0 else 0
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            iv = int(s)
            return iv if iv > 0 else 0
        return parse_version_num(s)
    return 0


def version_sort_key(version: str) -> Tuple[int, str]:
    """Numeric sort key for version labels so v2 < v10 < v20."""
    text = (version or "").strip()
    return (parse_version_num(text), text)


def sort_versions(versions: Iterable[str], reverse: bool = False) -> List[str]:
    """Return version labels sorted numerically by parse_version_num."""
    return sorted(versions, key=version_sort_key, reverse=reverse)


def _peft_dir_for(vdir: Path) -> Optional[Path]:
    peft = vdir / "peft"
    if (peft / "adapter_model.safetensors").is_file() and (peft / "adapter_config.json").is_file():
        return peft
    if (vdir / "adapter_model.safetensors").is_file() and (vdir / "adapter_config.json").is_file():
        return vdir
    return None


def _is_promoted_marker_present(vdir: Path) -> bool:
    return (vdir / "promoted.ok").is_file()


def read_active_model(active_model_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    """Return (version, digest, raw_dict) from active-model.json; ('base', '', {}) if absent."""
    data = read_json_strict(active_model_path)
    if not data:
        return "base", "", {}
    version = str(data.get("version") or "base").strip() or "base"
    digest = str(data.get("digest") or "").replace("sha256:", "").strip()
    return version, digest, data


def resolve_promoted_adapter(
    adapters_dir: Path,
    active_model_path: Path,
    lora_r: int,
    lora_alpha: float,
    use_rslora: bool,
    log_fn: Optional[Any] = None,
) -> Tuple[Optional[Path], str]:
    """Resolve verified promoted PEFT directory enforcing active-model.json + promoted.ok parity."""
    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    active_ver, active_digest, _ = read_active_model(active_model_path)
    latest_txt = adapters_dir / "latest.txt"
    if latest_txt.is_file():
        try:
            latest_ver = latest_txt.read_text(encoding="utf-8-sig").strip()
        except OSError:
            latest_ver = ""
        if latest_ver and latest_ver != active_ver:
            _log(
                f"WARN: adapters/latest.txt points to {latest_ver!r}, but active-model.json is "
                f"{active_ver!r}; ignoring latest.txt and enforcing active-model.json + promoted.ok."
            )

    if active_ver == "base":
        return None, "base"
    if not active_digest:
        _log(f"WARN: active-model.json version={active_ver} has empty digest; refusing unverified resume.")
        return None, "base"

    vdir = adapters_dir / active_ver
    if not vdir.is_dir():
        _log(f"WARN: active-model.json version={active_ver} directory missing ({vdir}); starting from base.")
        return None, "base"
    if not _is_promoted_marker_present(vdir):
        _log(f"WARN: {vdir} lacks promoted.ok; refusing to resume unpromoted adapter.")
        return None, "base"

    peft_dir = _peft_dir_for(vdir)
    if peft_dir is None:
        _log(f"WARN: {vdir} lacks adapter_model.safetensors or adapter_config.json; starting from base.")
        return None, "base"

    acfg = read_json_strict(peft_dir / "adapter_config.json")
    if acfg is None:
        _log(f"WARN: {peft_dir / 'adapter_config.json'} unreadable; starting from base.")
        return None, "base"
    cr = int(acfg.get("r", 0))
    ca = float(acfg.get("lora_alpha", 0))
    crs = bool(acfg.get("use_rslora", False))
    if cr == int(lora_r) and int(round(ca)) == int(round(float(lora_alpha))) and crs == bool(use_rslora):
        return peft_dir, active_ver

    _log(
        f"Prior promoted adapter {active_ver} config (r={cr}, alpha={ca}, rslora={crs}) differs from "
        f"configured (r={lora_r}, alpha={lora_alpha}, rslora={use_rslora}); starting fresh adapter."
    )
    return None, active_ver


def _resolve_state_dir(adapters_dir: Path, state_dir: Optional[Path] = None) -> Path:
    if state_dir is not None:
        return Path(state_dir)
    ad = Path(adapters_dir)
    if ad.parent.name == "by-digest" and ad.parent.parent.name == "adapters":
        return ad.parent.parent.parent / "state" / "by-digest" / ad.name
    return ad.parent / "state"


def _root_state_dir_if_scoped(adapters_dir: Path, state_dir: Optional[Path]) -> Optional[Path]:
    if state_dir is not None:
        return None
    ad = Path(adapters_dir)
    if ad.parent.name == "by-digest" and ad.parent.parent.name == "adapters":
        return ad.parent.parent.parent / "state"
    return None


def _counter_lock(counter_path: Path):
    if status_writer is not None and hasattr(status_writer, "file_lock"):
        return status_writer.file_lock(counter_path)
    return contextlib.nullcontext()


def _write_version_counter_unlocked(sdir: Path, version_num: int) -> int:
    counter_path = sdir / VERSION_COUNTER_FILENAME
    current = read_version_counter(sdir)
    target = max(current, _coerce_version_num(version_num))
    if target <= 0:
        return current
    if not counter_path.is_file() or target > current:
        atomic_write_json(
            counter_path,
            {
                "lastAllocatedVersion": target,
                "updatedUtc": utc_now_iso(),
            },
        )
    return target


def read_version_counter(state_dir: Path) -> int:
    """Read lastAllocatedVersion from <state_dir>/version-counter.json; 0 if absent/invalid."""
    data = read_json_strict(Path(state_dir) / VERSION_COUNTER_FILENAME)
    if not data:
        return 0
    return _coerce_version_num(data.get("lastAllocatedVersion"))


def write_version_counter(state_dir: Path, version_num: int) -> int:
    """Monotonically persist lastAllocatedVersion to <state_dir>/version-counter.json (never decrements)."""
    sdir = Path(state_dir)
    counter_path = sdir / VERSION_COUNTER_FILENAME
    with _counter_lock(counter_path):
        return _write_version_counter_unlocked(sdir, version_num)


def max_version_in_loss_history(state_dir: Path) -> int:
    """Scan <state_dir>/loss-history.json and return the highest v<N> session version."""
    path = Path(state_dir) / LOSS_HISTORY_FILENAME
    if not path.is_file():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return 0
    sessions: List[Any] = []
    if isinstance(raw, dict):
        s_list = raw.get("sessions")
        if isinstance(s_list, list):
            sessions = s_list
    elif isinstance(raw, list):
        sessions = raw
    highest = 0
    for sess in sessions:
        if not isinstance(sess, dict):
            continue
        for key in ("version", "adapterVersion", "candidateVersion", "activeVersion"):
            val = sess.get(key)
            if isinstance(val, str):
                highest = max(highest, parse_version_num(val))
    return highest


def max_version_in_dir(adapters_dir: Path) -> int:
    """Scan <adapters_dir>/v*, <adapters_dir>/rejected/v*, and <adapters_dir>/_rejected/v*."""
    ad = Path(adapters_dir)
    highest = 0
    if ad.is_dir():
        for entry in ad.iterdir():
            if not entry.is_dir():
                continue
            highest = max(highest, parse_version_num(entry.name))
    for rej_name in ("_rejected", "rejected"):
        rej_dir = ad / rej_name
        if not rej_dir.is_dir():
            continue
        for entry in rej_dir.iterdir():
            if not entry.is_dir():
                continue
            highest = max(highest, _parse_rejected_version_num(entry.name))
    return highest


def record_version_high_water(
    adapters_dir: Path,
    *extra_versions: Any,
    state_dir: Optional[Path] = None,
) -> int:
    """Persist the monotonic high-water mark before pruning/quarantining adapters."""
    ad = Path(adapters_dir)
    sdir = _resolve_state_dir(ad, state_dir)
    root_sdir = _root_state_dir_if_scoped(ad, state_dir)
    high = max(
        max_version_in_dir(ad),
        read_version_counter(sdir),
        max_version_in_loss_history(sdir),
    )
    if root_sdir is not None:
        high = max(high, read_version_counter(root_sdir), max_version_in_loss_history(root_sdir))
    for extra in extra_versions:
        high = max(high, _coerce_version_num(extra))
    if high > 0:
        write_version_counter(sdir, high)
        if root_sdir is not None and root_sdir.is_dir():
            write_version_counter(root_sdir, high)
    return high


def next_candidate_version(
    adapters_dir: Path,
    active_version: Optional[str] = None,
    state_dir: Optional[Path] = None,
    persist: bool = True,
    *,
    metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Allocate a strictly monotonic version string (e.g. 'v16') that never regresses or collides."""
    ad = Path(adapters_dir)
    sdir = _resolve_state_dir(ad, state_dir)
    root_sdir = _root_state_dir_if_scoped(ad, state_dir)
    counter_path = sdir / VERSION_COUNTER_FILENAME

    with _counter_lock(counter_path):
        disk_and_rej_max = max_version_in_dir(ad)
        history_max = max_version_in_loss_history(sdir)
        counter_max = read_version_counter(sdir)
        active_file_ver, _, _ = read_active_model(sdir / "active-model.json")
        active_num = max(parse_version_num(active_version or ""), parse_version_num(active_file_ver))
        metrics_max = _coerce_version_num((metrics or {}).get("highestVersionNum", 0))

        if root_sdir is not None:
            history_max = max(history_max, max_version_in_loss_history(root_sdir))
            counter_max = max(counter_max, read_version_counter(root_sdir))

        high = max(disk_and_rej_max, history_max, active_num, counter_max, metrics_max)
        nxt = high + 1
        if persist:
            _write_version_counter_unlocked(sdir, nxt)
            if root_sdir is not None and root_sdir.is_dir():
                if root_sdir.resolve() != sdir.resolve():
                    write_version_counter(root_sdir, nxt)
            if metrics is not None:
                metrics["highestVersionNum"] = max(metrics_max, nxt)
        return f"v{nxt}"


def _sync_latest_dir_atomic(adapters_dir: Path, version: str) -> None:
    src_peft = _peft_dir_for(adapters_dir / version)
    if src_peft is None:
        return
    latest_dir = adapters_dir / "latest"
    tmp_dir = adapters_dir / f"latest.tmp-{os.getpid()}"
    prev_dir = adapters_dir / f"latest.prev-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if prev_dir.exists():
        shutil.rmtree(prev_dir, ignore_errors=True)
    shutil.copytree(src_peft, tmp_dir)
    if latest_dir.exists():
        _replace_with_retry(latest_dir, prev_dir)
    try:
        _replace_with_retry(tmp_dir, latest_dir)
    except Exception:
        if prev_dir.exists() and not latest_dir.exists():
            _replace_with_retry(prev_dir, latest_dir)
        raise
    finally:
        if latest_dir.exists() and prev_dir.exists():
            shutil.rmtree(prev_dir, ignore_errors=True)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def write_latest_pointer(adapters_dir: Path, version: str) -> None:
    """Atomically update adapters/latest.txt and adapters/latest/. Called ONLY on promote."""
    adapters_dir.mkdir(parents=True, exist_ok=True)
    latest_txt = adapters_dir / "latest.txt"
    fd, tmp_path = tempfile.mkstemp(dir=str(adapters_dir), suffix=".latest.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{version}\n")
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(tmp_path, latest_txt)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    _sync_latest_dir_atomic(adapters_dir, version)


def prune_promoted_adapters(
    adapters_dir: Path,
    keep_version: str,
    keep_count: int = 2,
    state_dir: Optional[Path] = None,
) -> float:
    if not adapters_dir.is_dir():
        return 0.0
    record_version_high_water(adapters_dir, keep_version, state_dir=state_dir)
    keep_count = max(1, int(keep_count))
    promoted_dirs: List[Tuple[int, Path]] = []
    for entry in adapters_dir.iterdir():
        if not entry.is_dir():
            continue
        num = parse_version_num(entry.name)
        if num <= 0:
            continue
        if _is_promoted_marker_present(entry) or entry.name == keep_version:
            promoted_dirs.append((num, entry))
    promoted_dirs.sort(key=lambda pair: (pair[0], pair[1].name), reverse=True)
    kept = {keep_version}
    for _, path in promoted_dirs:
        if len(kept) >= keep_count:
            break
        kept.add(path.name)
    freed_bytes = 0
    for _, path in promoted_dirs:
        if path.name in kept:
            continue
        freed_bytes += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        shutil.rmtree(path, ignore_errors=True)
    return round(freed_bytes / (1024**3), 3)


def promote_adapter_atomic(
    adapters_dir: Path,
    version: str,
    active_meta: Dict[str, Any],
    active_model_targets: List[Path],
    keep_promoted_count: int = 2,
    suite_hash: Optional[str] = None,
    eval_report: Optional[str] = None,
    state_dir: Optional[Path] = None,
) -> float:
    digest = str(active_meta.get("digest") or "").replace("sha256:", "").strip()
    if not version or version == "base":
        raise ValueError(f"Cannot promote invalid version: {version!r}")
    if not digest:
        raise ValueError(f"Cannot promote {version}: missing verified model digest.")
    record_version_high_water(adapters_dir, version, state_dir=state_dir)
    vdir = adapters_dir / version
    vdir.mkdir(parents=True, exist_ok=True)
    marker = {
        "version": version,
        "digest": digest,
        "promotedUtc": active_meta.get("promotedUtc") or utc_now_iso(),
        "suiteHash": suite_hash,
        "evalReport": eval_report,
    }
    atomic_write_json(vdir / "promoted.ok", marker)
    for target in active_model_targets:
        atomic_write_json(target, active_meta)
    write_latest_pointer(adapters_dir, version)
    return prune_promoted_adapters(
        adapters_dir,
        keep_version=version,
        keep_count=keep_promoted_count,
        state_dir=state_dir,
    )


def _strip_large_ggufs(folder: Path, min_mb: float = 100.0) -> int:
    freed = 0
    threshold = int(min_mb * 1024 * 1024)
    for f in list(folder.rglob("*.gguf")):
        try:
            if f.is_file() and f.stat().st_size >= threshold:
                sz = f.stat().st_size
                f.unlink(missing_ok=True)
                freed += sz
        except OSError:
            pass
    return freed


def prune_rejected_adapters(
    adapters_dir: Path,
    keep_rejected_count: int = DEFAULT_KEEP_REJECTED,
    state_dir: Optional[Path] = None,
) -> float:
    record_version_high_water(adapters_dir, state_dir=state_dir)
    rej_root = adapters_dir / "_rejected"
    if not rej_root.is_dir():
        return 0.0
    entries = [p for p in rej_root.iterdir() if p.is_dir()]
    entries.sort(
        key=lambda p: (
            _parse_rejected_version_num(p.name),
            p.name.split("-", 1)[1] if "-" in p.name else "",
            p.stat().st_mtime,
        ),
        reverse=True,
    )
    keep_n = max(0, int(keep_rejected_count))
    freed_bytes = 0
    for old in entries[keep_n:]:
        freed_bytes += sum(f.stat().st_size for f in old.rglob("*") if f.is_file())
        shutil.rmtree(old, ignore_errors=True)
    return round(freed_bytes / (1024**3), 3)


def quarantine_rejected_adapter(
    adapters_dir: Path,
    version: str,
    reject_meta: Dict[str, Any],
    aa_diff: Optional[Dict[str, Any]] = None,
    keep_rejected_count: int = DEFAULT_KEEP_REJECTED,
    stamp: Optional[str] = None,
    state_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], float]:
    record_version_high_water(adapters_dir, version, state_dir=state_dir)
    src = adapters_dir / version
    if not src.is_dir():
        return None, 0.0
    if _is_promoted_marker_present(src):
        raise RuntimeError(f"Refusing to quarantine promoted adapter {version} ({src / 'promoted.ok'} exists).")

    stamp_s = stamp or utc_stamp()
    rej_root = adapters_dir / "_rejected"
    rej_root.mkdir(parents=True, exist_ok=True)
    dst = rej_root / f"{version}-{stamp_s}"
    suffix = 1
    while dst.exists():
        dst = rej_root / f"{version}-{stamp_s}-{suffix}"
        suffix += 1

    freed_bytes = _strip_large_ggufs(src)
    try:
        os.replace(str(src), str(dst))
    except OSError:
        shutil.copytree(src, dst)
        shutil.rmtree(src, ignore_errors=True)

    meta_out = dict(reject_meta)
    meta_out.setdefault("version", version)
    meta_out.setdefault("quarantinedUtc", utc_now_iso())
    meta_out["quarantinePath"] = str(dst)
    atomic_write_json(dst / "reject_meta.json", meta_out)
    if aa_diff is not None:
        atomic_write_json(dst / "aa_diff.json", aa_diff)

    freed_gb = round(freed_bytes / (1024**3), 3)
    freed_gb = round(
        freed_gb + prune_rejected_adapters(adapters_dir, keep_rejected_count=keep_rejected_count, state_dir=state_dir),
        3,
    )
    return dst, freed_gb


def check_disk_warning(path: str = r"C:\\", warn_free_gb: float = DEFAULT_C_WARN_FREE_GB) -> Tuple[float, Optional[str]]:
    """Read-only free-space check returning (free_gb, warning_or_none). Never deletes files."""
    try:
        usage = shutil.disk_usage(path)
        free_gb = round(usage.free / (1024**3), 1)
    except OSError as exc:
        return -1.0, f"DISK_CHECK_FAILED ({path}): {exc}"
    if free_gb < float(warn_free_gb):
        return (
            free_gb,
            f"LOW_DISK ({path}): {free_gb:.1f} GB free < {float(warn_free_gb):.1f} GB threshold "
            f"(existing Ollama blobs left untouched).",
        )
    return free_gb, None
