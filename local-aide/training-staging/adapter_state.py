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

import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import status_writer
except ImportError:
    status_writer = None  # type: ignore


_VERSION_RE = re.compile(r"^v(\d+)$", re.IGNORECASE)
_REJECTED_VERSION_RE = re.compile(r"^v(\d+)-", re.IGNORECASE)
DEFAULT_TRAINING_DIR = Path(r"A:\qwen4-lora")
DEFAULT_C_WARN_FREE_GB = 40.0
DEFAULT_KEEP_REJECTED = 2


def training_dir() -> Path:
    """Resolve training root from LOCAL_AIDE_TRAINING_DIR or default A:\\qwen4-lora."""
    env = (os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    return Path(env) if env else DEFAULT_TRAINING_DIR


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write UTF-8 (no BOM, LF) JSON atomically via temp file + fsync + os.replace."""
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
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(path))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_json_strict(path: Path) -> Optional[Dict[str, Any]]:
    """Read JSON dict using utf-8-sig; returns None if missing or invalid."""
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        return obj if isinstance(obj, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def parse_version_num(version: str) -> int:
    m = _VERSION_RE.match((version or "").strip())
    return int(m.group(1)) if m else 0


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


def max_version_in_dir(adapters_dir: Path) -> int:
    highest = 0
    if adapters_dir.is_dir():
        for entry in adapters_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _VERSION_RE.match(entry.name)
            if m:
                highest = max(highest, int(m.group(1)))
    rej_dir = adapters_dir / "_rejected"
    if rej_dir.is_dir():
        for entry in rej_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _REJECTED_VERSION_RE.match(entry.name)
            if m:
                highest = max(highest, int(m.group(1)))
    return highest


def next_candidate_version(
    adapters_dir: Path,
    metrics: Optional[Dict[str, Any]] = None,
    active_version: str = "base",
) -> str:
    """Allocate a strictly monotonic version string (e.g. 'v16') that never repeats."""
    highest = max(
        int((metrics or {}).get("highestVersionNum", 0) or 0),
        parse_version_num(active_version),
        max_version_in_dir(adapters_dir),
    )
    nxt = highest + 1
    if metrics is not None:
        metrics["highestVersionNum"] = nxt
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
        os.replace(str(latest_dir), str(prev_dir))
    try:
        os.replace(str(tmp_dir), str(latest_dir))
    except Exception:
        if prev_dir.exists() and not latest_dir.exists():
            os.replace(str(prev_dir), str(latest_dir))
        raise
    finally:
        if prev_dir.exists():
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
        os.replace(tmp_path, str(latest_txt))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    _sync_latest_dir_atomic(adapters_dir, version)


def prune_promoted_adapters(adapters_dir: Path, keep_version: str, keep_count: int = 2) -> float:
    if not adapters_dir.is_dir():
        return 0.0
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
    promoted_dirs.sort(key=lambda pair: pair[0], reverse=True)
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
) -> float:
    digest = str(active_meta.get("digest") or "").replace("sha256:", "").strip()
    if not version or version == "base":
        raise ValueError(f"Cannot promote invalid version: {version!r}")
    if not digest:
        raise ValueError(f"Cannot promote {version}: missing verified model digest.")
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
    return prune_promoted_adapters(adapters_dir, keep_version=version, keep_count=keep_promoted_count)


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


def prune_rejected_adapters(adapters_dir: Path, keep_rejected_count: int = DEFAULT_KEEP_REJECTED) -> float:
    rej_root = adapters_dir / "_rejected"
    if not rej_root.is_dir():
        return 0.0
    entries = [p for p in rej_root.iterdir() if p.is_dir()]
    entries.sort(key=lambda p: (p.name.split("-", 1)[1] if "-" in p.name else "", p.stat().st_mtime), reverse=True)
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
) -> Tuple[Optional[Path], float]:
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
    freed_gb = round(freed_gb + prune_rejected_adapters(adapters_dir, keep_rejected_count=keep_rejected_count), 3)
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
