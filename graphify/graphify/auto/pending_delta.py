"""Per-workspace stash for Auto-Graphify deltas a host could not inject on its own turn hook.

When a host turn hook cannot inject model context directly, it records the revision range it
advanced past. An on-demand caller can claim that range exactly once via
`graphify auto delta --workspace DIR --host <host>`, which folds it into delta text.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from graphify.auto.config import graphify_out_dir, load_auto_config, read_json_resilient, write_json_atomic_stdlib
from graphify.auto.delta import fold_revisions
from graphify.auto.guardrails import evaluate_repo
from graphify.auto.models import HostKind, parse_host


def pending_delta_path(repo_root: str | Path, host: HostKind) -> Path:
    return graphify_out_dir(repo_root) / f".auto_pending_delta.{host}.json"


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
    prev = read_json_resilient(path)
    if prev:
        from_rev = min(from_rev, int(prev.get("from_rev") or 0))
        to_rev = max(to_rev, int(prev.get("to_rev") or 0))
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
    claim = path.with_name(f"{path.name}.{os.getpid()}.claim")
    try:
        os.replace(path, claim)
    except OSError:
        return ""
    try:
        pending = read_json_resilient(claim) or {}
    finally:
        try:
            claim.unlink()
        except OSError:
            pass
    state = read_json_resilient(graphify_out_dir(repo_root) / "auto_state.json") or {}
    epoch_changed = str(pending.get("epoch_id") or "") != str(state.get("epoch_id") or "")
    return fold_revisions(
        list(state.get("revisions") or ()),
        int(pending.get("from_rev") or 0),
        int(pending.get("to_rev") or 0),
        epoch_mismatch=bool(pending.get("epoch_mismatch")) or epoch_changed,
        stats=state.get("stats"),
        budget=budget,
    )


def claim_pending_delta(workspace: str, host: str) -> str:
    cfg = load_auto_config()
    verdict = evaluate_repo(workspace, workspace, cfg)
    if not verdict.eligible or not verdict.repo_root:
        return ""
    return consume_pending_delta(verdict.repo_root, parse_host(host), budget=cfg.delta_token_budget)
