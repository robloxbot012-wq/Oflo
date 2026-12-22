from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

from graphify.auto import SCHEMA_VERSION
from graphify.auto.config import (
    auto_home_dir,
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


def load_cursor(
    host: HostKind,
    project_id: str,
    conversation_id: str,
    repo_root: str,
) -> SessionCursor:
    path = cursor_path(host, project_id, conversation_id)
    raw = read_json_resilient(path)
    if raw:
        return SessionCursor.from_dict(raw)
    return SessionCursor(
        schema_version=SCHEMA_VERSION,
        host=host,
        conversation_id=conversation_id or "default",
        project_id=project_id,
        repo_root=repo_root,
        updated_at=time.time(),
    )


def save_cursor(cursor: SessionCursor) -> Path:
    path = cursor_path(cursor.host, cursor.project_id, cursor.conversation_id)
    payload = cursor.to_dict()
    payload["updated_at"] = time.time()
    write_json_atomic_stdlib(path, payload, compact=True)
    return path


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
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if not fname.endswith(".json"):
                continue
            fpath = Path(dirpath) / fname
            try:
                if fpath.stat().st_mtime < cutoff:
                    fpath.unlink(missing_ok=True)
                    removed += 1
                    if removed >= max_unlinks:
                        break
            except OSError:
                continue
        if removed >= max_unlinks:
            break

    try:
        write_text_atomic_stdlib(marker, f"{ts:.0f}\n")
    except OSError:
        pass
    return removed
