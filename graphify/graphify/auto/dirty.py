from __future__ import annotations

import errno
import os
import random
import time
from pathlib import Path
from typing import Any

from graphify.auto.config import (
    graphify_out_dir,
    read_json_resilient,
    validate_auto_state,
    write_json_atomic_stdlib,
)
from graphify.auto.git_exclude import resolve_git_dirs
from graphify.auto.guardrails import is_code_extension, is_skipped_dir_name
from graphify.auto.models import DirtyResult

_LOCK_OFFSET = 4096
_MTIME_EPSILON = 1e-3
_MAX_IGNORED_CANDIDATES = 500
_WIN_LOCK_CONTENDED_ERRNOS = frozenset({errno.EACCES, errno.EDEADLK})


def pending_dir(out_dir: Path) -> Path:
    return out_dir / ".auto_pending"


def enqueue_pending_drop(
    repo_root: str | Path,
    paths: tuple[str, ...] = (),
    *,
    reason: str = "edit",
    origin_conv: str = "",
) -> Path:
    out_dir = graphify_out_dir(repo_root)
    pdir = pending_dir(out_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}_{os.getpid()}_{random.randint(1000, 9999)}.json"
    drop_path = pdir / name
    write_json_atomic_stdlib(
        drop_path,
        {
            "paths": list(paths),
            "reason": reason,
            "origin_conv": origin_conv,
            "ts": time.time(),
        },
        compact=True,
    )
    return drop_path


def has_pending_drops(out_dir: Path) -> bool:
    pdir = pending_dir(out_dir)
    if not pdir.is_dir():
        return False
    try:
        with os.scandir(pdir) as it:
            for entry in it:
                if entry.name.endswith(".json") and not entry.name.startswith("."):
                    return True
    except OSError:
        return False
    return False


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears alive."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return ctypes.get_last_error() == 5
            try:
                exit_code = wintypes.DWORD(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _lock_payload_is_stale(fh: Any) -> bool:
    """Inspect byte 0 of an already-locked .rebuild.lock and report True if empty or dead PID."""
    try:
        fh.seek(0)
        raw = fh.read(64).strip()
    except OSError:
        return False
    if not raw:
        return True
    try:
        first_line = raw.decode("ascii", errors="ignore").splitlines()[0].strip()
        pid = int(first_line)
    except (ValueError, IndexError):
        return True
    return not _is_pid_alive(pid)


def is_rebuild_locked(out_dir: Path) -> bool:
    """Non-blocking probe matching upstream graphify.watch._rebuild_lock (offset 4096 on Win32)."""
    lock_file = out_dir / ".rebuild.lock"
    try:
        fh = open(lock_file, "r+b")
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    stale = False
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(_LOCK_OFFSET)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                return exc.errno in _WIN_LOCK_CONTENDED_ERRNOS
            stale = _lock_payload_is_stale(fh)
            if stale:
                # Unlink while the byte-range lock is still held so a waiter
                # cannot acquire this path and then lose the file under it.
                try:
                    lock_file.unlink()
                except OSError:
                    pass
            try:
                fh.seek(_LOCK_OFFSET)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            fh.close()
            return False
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            except OSError as exc:
                return exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)
            stale = _lock_payload_is_stale(fh)
            if stale:
                try:
                    lock_file.unlink()
                except OSError:
                    pass
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            return False
    finally:
        if not fh.closed:
            try:
                fh.close()
            except OSError:
                pass


def collect_git_fingerprint(repo_root: str | Path) -> dict[str, Any]:
    dirs = resolve_git_dirs(repo_root)
    if dirs is None:
        return {}
    git_dir, common_dir = dirs
    head_ref = ""
    head_sha = ""
    head_path = git_dir / "HEAD"
    try:
        head_ref = head_path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return {}
    if head_ref.startswith("ref:"):
        ref_rel = head_ref.split(":", 1)[1].strip()
        for base in (git_dir, common_dir):
            ref_file = base / ref_rel
            if ref_file.is_file():
                try:
                    head_sha = ref_file.read_text(encoding="utf-8-sig").strip()
                    break
                except OSError:
                    pass
        if not head_sha:
            packed = common_dir / "packed-refs"
            if packed.is_file():
                try:
                    for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not line or line.startswith("#") or line.startswith("^"):
                            continue
                        parts = line.split()
                        if len(parts) >= 2 and parts[1] == ref_rel:
                            head_sha = parts[0]
                            break
                except OSError:
                    pass
    else:
        head_sha = head_ref

    return {
        "head_ref": head_ref,
        "head_sha": head_sha,
    }


def collect_ignore_mtimes(repo_root: str | Path) -> dict[str, int]:
    root = Path(repo_root)
    out: dict[str, int] = {}
    for name in (".gitignore", ".graphifyignore"):
        p = root / name
        try:
            out[name] = p.stat().st_mtime_ns
        except OSError:
            out[name] = 0
    return out


def collect_dir_mtimes_and_ignored(
    repo_root: str | Path,
    manifest_keys: set[str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Single-pass walk collecting directory mtime_ns and optional ignored code candidates."""
    root_str = str(repo_root)
    result: dict[str, int] = {}
    ignored: list[str] = []
    collect_ignored = manifest_keys is not None
    is_nt = os.name == "nt"
    if collect_ignored:
        manifest_norm = {k.replace("\\", "/").lstrip("./") for k in manifest_keys}
        manifest_cmp = {k.lower() for k in manifest_norm} if is_nt else manifest_norm
    else:
        manifest_cmp = set()

    try:
        result["."] = os.stat(root_str).st_mtime_ns
    except OSError:
        return result, ignored

    stack: list[tuple[str, str]] = [(root_str, ".")]
    while stack:
        cur_path, rel = stack.pop()
        try:
            with os.scandir(cur_path) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if is_skipped_dir_name(name):
                                continue
                            child_rel = name if rel == "." else f"{rel}/{name}"
                            result[child_rel] = entry.stat(follow_symlinks=False).st_mtime_ns
                            stack.append((entry.path, child_rel))
                        elif (
                            collect_ignored
                            and len(ignored) < _MAX_IGNORED_CANDIDATES
                            and is_code_extension(name)
                            and entry.is_file(follow_symlinks=False)
                        ):
                            rel_file = name if rel == "." else f"{rel}/{name}"
                            cmp_key = rel_file.lower() if is_nt else rel_file
                            if cmp_key not in manifest_cmp:
                                ignored.append(rel_file)
                    except OSError:
                        continue
        except OSError:
            continue
    return result, ignored


def collect_dir_mtimes(repo_root: str | Path) -> dict[str, int]:
    dir_mtimes, _ = collect_dir_mtimes_and_ignored(repo_root, None)
    return dir_mtimes


def scan_ignored_candidates(
    repo_root: str | Path,
    manifest_keys: set[str],
    dir_mtimes: dict[str, int],
) -> list[str]:
    """Find code-extension files present on disk that upstream detect/manifest skipped (e.g. gitignored)."""
    root = Path(repo_root)
    ignored: list[str] = []
    manifest_norm = {k.replace("\\", "/").lstrip("./") for k in manifest_keys}
    manifest_lower = {k.lower() for k in manifest_norm} if os.name == "nt" else manifest_norm

    for rel_dir in sorted(dir_mtimes.keys()):
        dpath = root if rel_dir == "." else root / rel_dir
        try:
            with os.scandir(dpath) as it:
                for entry in it:
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    if not is_code_extension(entry.name):
                        continue
                    rel_file = entry.name if rel_dir == "." else f"{rel_dir}/{entry.name}"
                    cmp_key = rel_file.lower() if os.name == "nt" else rel_file
                    if cmp_key not in manifest_lower:
                        ignored.append(rel_file)
                        if len(ignored) >= _MAX_IGNORED_CANDIDATES:
                            return ignored
        except OSError:
            continue
    return ignored


def check_dirty(repo_root: str | Path, auto_state: dict[str, Any] | None) -> DirtyResult:
    """Sub-20ms stdlib dirty check with zero git subprocess spawns."""
    root = Path(repo_root)
    out_dir = graphify_out_dir(root)
    graph_path = out_dir / "graph.json"
    manifest_path = out_dir / "manifest.json"

    if not graph_path.is_file() or not manifest_path.is_file() or auto_state is None:
        return DirtyResult(dirty=True, reason="cold")

    valid_state = validate_auto_state(auto_state)
    if valid_state is None:
        return DirtyResult(dirty=True, reason="corrupt_state")

    if has_pending_drops(out_dir):
        return DirtyResult(dirty=True, reason="queue")

    prev_git = valid_state.get("git_fingerprint") or {}
    cur_git = collect_git_fingerprint(root)
    if cur_git != prev_git:
        return DirtyResult(dirty=True, reason="git")

    manifest = read_json_resilient(manifest_path)
    if not isinstance(manifest, dict):
        return DirtyResult(dirty=True, reason="corrupt_manifest")

    changed: list[str] = []
    manifest_keys: set[str] = set()
    for rel_key, entry in manifest.items():
        rel_posix = str(rel_key).replace("\\", "/").lstrip("./")
        manifest_keys.add(rel_posix.lower() if os.name == "nt" else rel_posix)
        if not isinstance(entry, dict):
            continue
        if not is_code_extension(rel_posix):
            continue
        expected_mtime = float(entry.get("mtime") or 0.0)
        fpath = root / rel_posix
        try:
            st = fpath.stat()
        except FileNotFoundError:
            changed.append(rel_posix)
            continue
        except OSError:
            continue
        if abs(st.st_mtime - expected_mtime) > _MTIME_EPSILON:
            changed.append(rel_posix)

    if changed:
        return DirtyResult(dirty=True, reason="modified_or_deleted", changed_paths=tuple(changed[:50]))

    prev_ignore = valid_state.get("ignore_mtimes") or {}
    cur_ignore = collect_ignore_mtimes(root)
    ignore_changed = cur_ignore != prev_ignore
    ignored_set = (
        set()
        if ignore_changed
        else {
            (p.lower() if os.name == "nt" else p)
            for p in (valid_state.get("ignored_candidates") or ())
            if isinstance(p, str)
        }
    )

    dir_mtimes: dict[str, int] = valid_state.get("dir_mtimes") or {}
    known_dirs = {
        (k.lower() if os.name == "nt" else k)
        for k in dir_mtimes.keys()
    }

    for rel_dir, expected_ns in dir_mtimes.items():
        dpath = root if rel_dir == "." else root / rel_dir
        try:
            st = dpath.stat()
        except FileNotFoundError:
            return DirtyResult(dirty=True, reason="dir_deleted")
        except OSError:
            continue
        if not ignore_changed and st.st_mtime_ns == int(expected_ns):
            continue
        try:
            with os.scandir(dpath) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if is_skipped_dir_name(name):
                                continue
                            child_rel = name if rel_dir == "." else f"{rel_dir}/{name}"
                            cmp_dir = child_rel.lower() if os.name == "nt" else child_rel
                            if cmp_dir not in known_dirs:
                                return DirtyResult(dirty=True, reason="new_dir", changed_paths=(child_rel,))
                        elif entry.is_file(follow_symlinks=False):
                            if not is_code_extension(name):
                                continue
                            rel_file = name if rel_dir == "." else f"{rel_dir}/{name}"
                            cmp_file = rel_file.lower() if os.name == "nt" else rel_file
                            if cmp_file not in manifest_keys and cmp_file not in ignored_set:
                                return DirtyResult(dirty=True, reason="new_file", changed_paths=(rel_file,))
                    except OSError:
                        continue
        except OSError:
            continue

    return DirtyResult(dirty=False, reason="clean")
