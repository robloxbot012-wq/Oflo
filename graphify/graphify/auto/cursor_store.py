from __future__ import annotations

import contextlib
import hashlib
import os
import time
from pathlib import Path
from typing import Iterator

from graphify.auto import SCHEMA_VERSION
from graphify.auto.config import (
    auto_home_dir,
    exclusive_path_lock,
    log_auto_error,
    read_json_resilient,
    write_json_atomic_stdlib,
    write_text_atomic_stdlib,
)
from graphify.auto.models import HostKind, SessionCursor

_CURSOR_TTL_S = 30.0 * 86400.0
_GC_INTERVAL_S = 86400.0
_GC_MAX_UNLINKS = 50


def sessions_root() -> Path:
    return auto_home_dir() / "sessions"


def cursor_path(host: HostKind, project_id: str, conversation_id: str) -> Path:
    conv = (conversation_id or "default").strip() or "default"
    conv_hash = hashlib.sha256(conv.encode("utf-8")).hexdigest()[:16]
    return sessions_root() / host / project_id / f"{conv_hash}.json"


def cursor_lock_path(host: HostKind, project_id: str, conversation_id: str) -> Path:
    path = cursor_path(host, project_id, conversation_id)
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def locked_cursor(
    host: HostKind,
    project_id: str,
    conversation_id: str,
) -> Iterator[None]:
    """Serialize load-modify-save of one session cursor across hook processes."""
    with exclusive_path_lock(cursor_lock_path(host, project_id, conversation_id)):
        yield


def load_cursor(
    host: HostKind,
    project_id: str,
    conversation_id: str,
    repo_root: str,
) -> SessionCursor:
    path = cursor_path(host, project_id, conversation_id)
    raw = read_json_resilient(path)
    if raw:
        try:
            return SessionCursor.from_dict(raw)
        except (ValueError, TypeError, KeyError) as exc:
            log_auto_error("load_cursor", exc)
    return SessionCursor(
        schema_version=SCHEMA_VERSION,
        host=host,
        conversation_id=conversation_id or "default",
        project_id=project_id,
        repo_root=repo_root,
        updated_at=time.time(),
    )


def save_cursor(cursor: SessionCursor, *, best_effort: bool = True) -> Path | None:
    path = cursor_path(cursor.host, cursor.project_id, cursor.conversation_id)
    payload = cursor.to_dict()
    payload["updated_at"] = time.time()
    try:
        write_json_atomic_stdlib(path, payload, compact=True)
        return path
    except OSError as exc:
        if not best_effort:
            raise
        log_auto_error("save_cursor", exc)
        return None


def prune_stale_cursors(now: float | None = None, *, max_unlinks: int = _GC_MAX_UNLINKS) -> int:
    root = sessions_root()
    if not root.is_dir():
        return 0
    ts = time.time() if now is None else now
    marker = root / ".last_gc"
    try:
        if marker.is_file() and (ts - marker.stat().st_mtime) < _GC_INTERVAL_S:
            return 0
    except OSError:
        pass

    removed = 0
    cutoff = ts - _CURSOR_TTL_S
    stack: list[str] = [str(root)]
    while stack and removed < max_unlinks:
        cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                            if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                                lock_path = Path(entry.path + ".lock")
                                try:
                                    with exclusive_path_lock(lock_path, timeout_s=0.05) as locked:
                                        if not locked:
                                            continue
                                        os.unlink(entry.path)
                                    removed += 1
                                    if removed >= max_unlinks:
                                        break
                                except FileNotFoundError:
                                    pass
                    except OSError:
                        continue
        except OSError:
            continue

    try:
        write_text_atomic_stdlib(marker, f"{ts:.0f}\n")
    except OSError:
        pass
    return removed
