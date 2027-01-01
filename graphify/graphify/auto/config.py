from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import secrets
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterator

from graphify.auto.models import (
    AutoConfig,
    DEFAULT_FREE_UNTARGETED_READS,
    DEFAULT_MAX_AUTO_CODE_FILES,
)

_WIN_RETRY_ERRNOS = {5, 32, 33}
_MAX_LOG_BYTES = 512 * 1024


def auto_home_dir() -> Path:
    override = os.environ.get("GRAPHIFY_AUTO_HOME") or os.environ.get("GRAPHIFY_AUTO_STATE_DIR")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return Path.home() / ".graphify"


def auto_config_path() -> Path:
    return auto_home_dir() / "auto_config.json"


def auto_log_path() -> Path:
    return auto_home_dir() / "logs" / "auto.log"


def normalize_path(path: str | Path) -> str:
    raw = os.path.expanduser(str(path))
    try:
        resolved = os.path.realpath(raw)
    except OSError:
        resolved = os.path.abspath(raw)
    return unicodedata.normalize("NFC", resolved).replace("\\", "/")


def normalize_for_compare(path: str | Path) -> str:
    norm = normalize_path(path).rstrip("/")
    if os.name == "nt":
        return norm.lower()
    return norm


def to_posix_rel(path: str | Path, repo_root: str | Path) -> str | None:
    try:
        abs_p = Path(normalize_path(path))
        root_p = Path(normalize_path(repo_root))
        if os.name == "nt":
            if abs_p.drive.lower() != root_p.drive.lower():
                return None
            rel = os.path.relpath(str(abs_p), str(root_p))
        else:
            rel = os.path.relpath(str(abs_p), str(root_p))
    except (ValueError, OSError):
        return None
    rel_posix = unicodedata.normalize("NFC", rel).replace("\\", "/")
    if rel_posix == "." or rel_posix.startswith("../") or rel_posix == "..":
        return None
    return rel_posix


def project_id_for(repo_root: str | Path) -> str:
    key = normalize_for_compare(repo_root)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def graphify_out_dir(repo_root: str | Path) -> Path:
    out_name = os.environ.get("GRAPHIFY_OUT", "").strip() or "graphify-out"
    out_p = Path(out_name)
    if out_p.is_absolute():
        return out_p
    return Path(repo_root) / out_p


def is_windows_store_python(exe_path: str | Path) -> bool:
    norm = str(exe_path).replace("\\", "/").lower()
    return "/microsoft/windowsapps/" in norm


def resolve_real_python(preferred: str | None = None) -> str:
    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    if sys.executable:
        candidates.append(sys.executable)
    for cand in candidates:
        try:
            real = os.path.realpath(cand)
        except OSError:
            real = cand
        if real and os.path.isfile(real) and not is_windows_store_python(real):
            return real
    if sys.executable:
        return os.path.realpath(sys.executable)
    return "python"


def format_hook_command(exe: str, script: str, args: str) -> str:
    """Build a cmd /c and Cursor-safe command line without triggering cmd.exe quote stripping."""
    def _q(val: str) -> str:
        return f'"{val}"' if " " in val else val

    cmd = f"{_q(exe)} -S {_q(script)} {args}".strip()
    if os.name == "nt" and " " in exe and " " in script:
        # Windows cmd /c strips outer quotes when first and last chars are quotes; wrap safely.
        return f'"{cmd}"'
    return cmd


def read_json_resilient(
    path: Path,
    retries: int = 3,
    sleep_s: float = 0.015,
    retry_missing: bool = False,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            raw = path.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            if retry_missing and attempt + 1 < retries:
                time.sleep(sleep_s)
                continue
            return None
        except PermissionError:
            if attempt + 1 < retries:
                time.sleep(sleep_s)
                continue
            return None
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if os.name == "nt" and winerr in _WIN_RETRY_ERRNOS and attempt + 1 < retries:
                time.sleep(sleep_s)
                continue
            return None
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def validate_auto_state(raw: Any) -> dict[str, Any] | None:
    """Return raw if it is a structurally valid auto_state.json payload, else None."""
    if not isinstance(raw, dict):
        return None
    sv = raw.get("schema_version")
    if sv is not None and (isinstance(sv, bool) or not isinstance(sv, int) or sv < 1):
        return None
    rev = raw.get("revision")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
        return None
    epoch_id = raw.get("epoch_id")
    if not isinstance(epoch_id, str) or not epoch_id.strip():
        return None
    dir_mtimes = raw.get("dir_mtimes")
    if not isinstance(dir_mtimes, dict) or not dir_mtimes:
        return None
    for k, v in dir_mtimes.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int):
            return None
    revisions = raw.get("revisions")
    if not isinstance(revisions, list):
        return None
    git_fp = raw.get("git_fingerprint")
    if git_fp is not None and not isinstance(git_fp, dict):
        return None
    ignore_mtimes = raw.get("ignore_mtimes")
    if ignore_mtimes is not None and not isinstance(ignore_mtimes, dict):
        return None
    ignored_candidates = raw.get("ignored_candidates")
    if ignored_candidates is not None and not isinstance(ignored_candidates, list):
        return None
    stats = raw.get("stats")
    if stats is not None and not isinstance(stats, dict):
        return None
    base_seed = raw.get("base_seed_cache")
    if base_seed is not None and not isinstance(base_seed, dict):
        return None
    for ts_key in ("updated_at", "checked_at"):
        ts_val = raw.get(ts_key)
        if ts_val is not None and (isinstance(ts_val, bool) or not isinstance(ts_val, (int, float))):
            return None
    return raw


def load_valid_auto_state(out_dir: str | Path) -> dict[str, Any] | None:
    """Load and schema-validate graphify-out/auto_state.json; return None if missing or corrupt."""
    return validate_auto_state(read_json_resilient(Path(out_dir) / "auto_state.json"))


@contextlib.contextmanager
def exclusive_path_lock(lock_path: Path, *, timeout_s: float = 5.0) -> Iterator[bool]:
    """Cross-process exclusive lock for a sidecar lock file.

    Yields True when the lock was acquired. On timeout the caller still runs
    (fail-open) so interactive hooks never hang, matching oflo-core lock policy.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    locked = False
    deadline = time.monotonic() + max(0.0, timeout_s)
    try:
        if fh.seek(0, os.SEEK_END) == 0:
            fh.write(b"\0")
            fh.flush()
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
        yield locked
    finally:
        if locked:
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
        try:
            fh.close()
        except OSError:
            pass


def write_text_atomic_stdlib(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
        delay = 0.015
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                winerr = getattr(exc, "winerror", None)
                if os.name == "nt" and winerr in _WIN_RETRY_ERRNOS and attempt < 7:
                    time.sleep(delay + random.uniform(0, 0.008))
                    delay = min(delay * 1.5, 0.12)
                    continue
                raise
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_json_atomic_stdlib(path: Path, payload: dict[str, Any], *, compact: bool = False) -> None:
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    write_text_atomic_stdlib(path, text + "\n")


def load_auto_config() -> AutoConfig:
    env_toggle = os.environ.get("GRAPHIFY_AUTO", "").strip().lower()
    raw = read_json_resilient(auto_config_path()) or {}
    enabled = bool(raw.get("enabled", True))
    if env_toggle in ("0", "false", "off", "no"):
        enabled = False
    disabled_roots_raw = raw.get("disabled_roots") or raw.get("exclude_roots") or []
    disabled_roots = tuple(
        normalize_for_compare(p) for p in disabled_roots_raw if isinstance(p, str) and p.strip()
    )
    allow_roots_raw = list(raw.get("allow_roots") or [])
    env_allow = os.environ.get("GRAPHIFY_AUTO_ALLOW_ROOTS", "")
    if env_allow.strip():
        allow_roots_raw.extend(p for p in env_allow.split(os.pathsep) if p.strip())
    allow_roots = tuple(
        normalize_for_compare(p) for p in allow_roots_raw if isinstance(p, str) and p.strip()
    )
    seed_budget = int(raw.get("seed_token_budget", 1400))
    seed_hard_cap = int(raw.get("seed_token_hard_cap", 1500))
    if seed_budget > seed_hard_cap:
        seed_budget = seed_hard_cap
    return AutoConfig(
        enabled=enabled,
        max_auto_code_files=max(100, int(raw.get("max_auto_code_files", raw.get("max_code_files", DEFAULT_MAX_AUTO_CODE_FILES)))),
        session_wait_ms=max(0, int(raw.get("session_wait_ms", 2500))),
        turn_wait_ms=max(0, int(raw.get("turn_wait_ms", 600))),
        seed_token_budget=max(300, seed_budget),
        seed_token_hard_cap=max(400, seed_hard_cap),
        delta_token_budget=max(100, min(300, int(raw.get("delta_token_budget", 300)))),
        ring_capacity=max(8, min(64, int(raw.get("ring_capacity", 32)))),
        disabled_roots=disabled_roots,
        allow_roots=allow_roots,
        cursor_prompt_context_injection=bool(raw.get("cursor_prompt_context_injection", False)),
        enforce_graph_first_guard=bool(raw.get("enforce_graph_first_guard", True)),
        free_untargeted_reads_per_turn=max(0, int(raw.get("free_untargeted_reads_per_turn", DEFAULT_FREE_UNTARGETED_READS))),
    )


def log_auto_error(context: str, err: BaseException | str) -> None:
    try:
        lp = auto_log_path()
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.exists() and lp.stat().st_size > _MAX_LOG_BYTES:
            rotated = lp.with_suffix(".log.1")
            try:
                os.replace(lp, rotated)
            except OSError:
                pass
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
        msg = f"{err.__class__.__name__}: {err}" if isinstance(err, BaseException) else str(err)
        line = f"[{ts}] [{context}] {msg}\n"
        with open(lp, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(line)
    except Exception:
        pass
