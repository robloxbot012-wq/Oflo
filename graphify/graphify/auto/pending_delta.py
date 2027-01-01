"""Per-workspace stash for Auto-Graphify deltas a host could not inject on its own turn hook.

When a host turn hook cannot inject model context directly, it records the revision range it
advanced past. An on-demand caller can claim that range exactly once via
`graphify auto delta --workspace DIR --host <host>`, which folds it into delta text.
"""
from __future__ import annotations

import contextlib
import os
import random
import secrets
import time
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

from graphify.auto.config import (
    _WIN_RETRY_ERRNOS,
    graphify_out_dir,
    load_auto_config,
    read_json_resilient,
    write_json_atomic_stdlib,
)
from graphify.auto.delta import fold_revisions
from graphify.auto.guardrails import evaluate_repo
from graphify.auto.models import HostKind, parse_host


def pending_delta_path(repo_root: str | Path, host: HostKind) -> Path:
    return graphify_out_dir(repo_root) / f".auto_pending_delta.{host}.json"


@contextlib.contextmanager
def _pending_delta_lock(repo_root: str | Path, host: HostKind):
    path = pending_delta_path(repo_root, host)
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    locked = False
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        elif msvcrt is not None:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            locked = True
        yield
    finally:
        if locked:
            with contextlib.suppress(OSError):
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                elif msvcrt is not None:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()


def record_pending_delta(
    repo_root: str,
    host: HostKind,
    *,
    from_rev: int,
    to_rev: int,
    epoch_id: str,
    epoch_mismatch: bool,
) -> None:
    path = pending_delta_path(repo_root, host)
    with _pending_delta_lock(repo_root, host):
        prev = read_json_resilient(path)
        if prev:
            try:
                prev_from = int(prev.get("from_rev") or 0)
                prev_to = int(prev.get("to_rev") or 0)
            except (ValueError, TypeError):
                prev_from = from_rev
                prev_to = to_rev
            from_rev = min(from_rev, prev_from)
            to_rev = max(to_rev, prev_to)
            epoch_mismatch = (
                epoch_mismatch
                or bool(prev.get("epoch_mismatch"))
                or str(prev.get("epoch_id") or "") != epoch_id
            )
        write_json_atomic_stdlib(
            path,
            {
                "from_rev": from_rev,
                "to_rev": to_rev,
                "epoch_id": epoch_id,
                "epoch_mismatch": epoch_mismatch,
                "updated_at": time.time(),
            },
            compact=True,
        )


def consume_pending_delta(repo_root: str, host: HostKind, *, budget: int) -> str:
    """Atomically claim the stashed range and fold it; a second caller gets ""."""
    path = pending_delta_path(repo_root, host)
    claim = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.claim")
    delay = 0.015
    claimed = False
    with _pending_delta_lock(repo_root, host):
        for attempt in range(6):
            try:
                os.replace(path, claim)
                claimed = True
                break
            except FileNotFoundError:
                return ""
            except PermissionError as exc:
                winerr = getattr(exc, "winerror", None)
                if os.name == "nt" and winerr in _WIN_RETRY_ERRNOS and attempt < 5:
                    time.sleep(delay + random.uniform(0, 0.008))
                    delay = min(delay * 1.5, 0.08)
                    continue
                return ""
            except OSError:
                return ""
        if not claimed:
            return ""
    try:
        pending = read_json_resilient(claim) or {}
    finally:
        try:
            claim.unlink()
        except OSError:
            pass
    try:
        from_rev = int(pending.get("from_rev") or 0)
        to_rev = int(pending.get("to_rev") or 0)
    except (ValueError, TypeError):
        return ""
    state = read_json_resilient(graphify_out_dir(repo_root) / "auto_state.json") or {}
    epoch_changed = str(pending.get("epoch_id") or "") != str(state.get("epoch_id") or "")
    revs_raw = state.get("revisions")
    revs_list = list(revs_raw) if isinstance(revs_raw, (list, tuple)) else []
    return fold_revisions(
        revs_list,
        from_rev,
        to_rev,
        epoch_mismatch=bool(pending.get("epoch_mismatch")) or epoch_changed,
        stats=state.get("stats") if isinstance(state.get("stats"), dict) else None,
        budget=budget,
    )


def claim_pending_delta(workspace: str, host: str) -> str:
    cfg = load_auto_config()
    verdict = evaluate_repo(workspace, workspace, cfg)
    if not verdict.eligible or not verdict.repo_root:
        return ""
    return consume_pending_delta(verdict.repo_root, parse_host(host), budget=cfg.delta_token_budget)
