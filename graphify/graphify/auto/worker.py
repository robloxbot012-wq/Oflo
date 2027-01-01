from __future__ import annotations

import argparse
import os
import secrets
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from graphify.auto import SCHEMA_VERSION
from graphify.auto.config import (
    graphify_out_dir,
    load_auto_config,
    load_valid_auto_state,
    log_auto_error,
    normalize_path,
    project_id_for,
    read_json_resilient,
    resolve_real_python,
)
from graphify.auto.cursor_store import prune_stale_cursors
from graphify.auto.delta import build_symbol_index, compute_structural_delta, fold_revisions
from graphify.auto.dirty import (
    collect_dir_mtimes_and_ignored,
    collect_git_fingerprint,
    collect_ignore_mtimes,
    pending_dir,
)
from graphify.auto.git_exclude import ensure_git_exclude
from graphify.auto.seed import render_seed
from graphify.auto.models import AutoConfig
from graphify.cues import (
    FILE_DIR_SIZE,
    GCUE_MAGIC,
    GCUE_VERSION,
    HEADER_FMT,
    HEADER_SIZE,
    TOKEN_DIR_SIZE,
    build_and_write_cue_index,
)

_MAX_DRAIN_PASSES = 4
_COALESCE_WINDOW_MS = 120
_EDIT_TRIGGERS = {"post_tool_use", "after_file_edit", "file_edit"}


def _snapshot_drop_files(out_dir: Path) -> list[Path]:
    pdir = pending_dir(out_dir)
    if not pdir.is_dir():
        return []
    files: list[Path] = []
    try:
        for entry in sorted(os.scandir(pdir), key=lambda e: e.name):
            if entry.name.endswith(".json") and not entry.name.startswith("."):
                files.append(Path(entry.path))
    except OSError:
        return []
    return files


def _unlink_drop_files(paths: list[Path]) -> None:
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _count_code_files(manifest: dict[str, Any], graph_data: dict[str, Any]) -> int:
    if manifest:
        return len(manifest)
    files = {
        str(n.get("source_file") or "")
        for n in (graph_data.get("nodes") or ())
        if n.get("source_file")
    }
    return len(files)


def _read_drop_paths(drops: list[Path]) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for p in drops:
        data = read_json_resilient(p)
        if not isinstance(data, dict):
            continue
        for raw in data.get("paths") or ():
            if isinstance(raw, str) and raw.strip():
                norm = raw.strip().replace("\\", "/")
                if norm not in seen:
                    seen.add(norm)
                    paths.append(norm)
    return paths


def _diff_manifests(prev_manifest: dict[str, Any] | None, next_manifest: dict[str, Any]) -> list[str]:
    if not prev_manifest:
        return []
    changed: list[str] = []
    all_keys = sorted(set(prev_manifest.keys()) | set(next_manifest.keys()))
    for k in all_keys:
        if prev_manifest.get(k) != next_manifest.get(k):
            changed.append(str(k).replace("\\", "/"))
    return changed


def _is_gidx_fresh(
    gidx_path: Path,
    sidecar_path: Path,
    graph_size: int,
    graph_mtime_ns: int,
) -> bool:
    """Validate GCUE v1 header bounds, graph fingerprint, and sidecar freshness."""
    try:
        st_gidx = gidx_path.stat()
        st_size = st_gidx.st_size
        if st_size < HEADER_SIZE:
            return False
        try:
            st_sidecar = sidecar_path.stat()
        except FileNotFoundError:
            st_sidecar = None
        if st_sidecar is not None and st_sidecar.st_mtime_ns > st_gidx.st_mtime_ns:
            return False
        with open(gidx_path, "rb") as fh:
            raw_header = fh.read(HEADER_SIZE)
        if len(raw_header) < HEADER_SIZE:
            return False
        (
            magic,
            version,
            _flags,
            _revision,
            hdr_graph_mtime_ns,
            hdr_graph_size,
            file_count,
            token_count,
            file_dir_offset,
            token_dir_offset,
            payload_offset,
        ) = struct.unpack(HEADER_FMT, raw_header)
        if magic != GCUE_MAGIC or version != GCUE_VERSION:
            return False
        if file_dir_offset < HEADER_SIZE or file_dir_offset + file_count * FILE_DIR_SIZE > st_size:
            return False
        if token_dir_offset < file_dir_offset or token_dir_offset + token_count * TOKEN_DIR_SIZE > st_size:
            return False
        if payload_offset < token_dir_offset or payload_offset > st_size:
            return False
        if graph_size > 0 and (
            hdr_graph_size != graph_size or hdr_graph_mtime_ns != graph_mtime_ns
        ):
            return False
        return True
    except (OSError, struct.error, ValueError):
        return False


def publish_after_rebuild(
    repo_root: str | Path,
    *,
    trigger: str = "auto",
    config: AutoConfig | None = None,
    modified_files: list[str] | None = None,
    graph_data: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Publish symbol index, compact seed, revision delta, and auto_state.json atomically.

    Swaps auto_state.json LAST as the commit barrier.
    """
    from graphify.paths import write_json_atomic, write_text_atomic

    cfg = config or load_auto_config()
    root = Path(normalize_path(repo_root))
    out_dir = graphify_out_dir(root)
    graph_path = out_dir / "graph.json"
    if not graph_path.is_file():
        return None

    manifest = read_json_resilient(out_dir / "manifest.json") or {}
    prev_state = load_valid_auto_state(out_dir)
    prev_index = read_json_resilient(out_dir / ".auto_symbol_index.json")

    dir_mtimes, ignored_candidates = collect_dir_mtimes_and_ignored(root, set(manifest.keys()))
    git_fp = collect_git_fingerprint(root)
    ignore_mtimes = collect_ignore_mtimes(root)

    now = time.time()
    prev_rev = int(prev_state.get("revision") or 0) if prev_state else 0
    is_cold = prev_state is None or prev_rev <= 0 or prev_index is None

    try:
        st_graph = graph_path.stat()
        graph_size = st_graph.st_size
        graph_mtime_ns = st_graph.st_mtime_ns
    except OSError:
        graph_size = 0
        graph_mtime_ns = 0

    gidx_path = out_dir / "cues.gidx"
    sidecar_path = out_dir / "cues-sidecar.json"
    gidx_stale = not _is_gidx_fresh(gidx_path, sidecar_path, graph_size, graph_mtime_ns)

    # Zero-parse fast path when graph.json did not change on disk and auto_state + cues.gidx are warm
    if (
        not is_cold
        and not gidx_stale
        and graph_data is None
        and graph_size > 0
        and prev_state.get("graph_size") == graph_size
        and prev_state.get("graph_mtime_ns") == graph_mtime_ns
    ):
        updated_state = dict(prev_state)
        updated_state["checked_at"] = now
        updated_state["git_fingerprint"] = git_fp
        updated_state["dir_mtimes"] = dir_mtimes
        updated_state["ignore_mtimes"] = ignore_mtimes
        updated_state["ignored_candidates"] = ignored_candidates
        write_json_atomic(out_dir / "auto_state.json", updated_state)
        return updated_state

    if graph_data is None:
        graph_data = read_json_resilient(graph_path)
    if not graph_data:
        return None

    epoch_id = str(prev_state.get("epoch_id") or "") if prev_state else ""
    if not epoch_id:
        epoch_id = secrets.token_hex(6)

    next_index = build_symbol_index(graph_data, revision=prev_rev + 1)
    structural_hash = str(next_index["structural_hash"])
    code_files = _count_code_files(manifest, graph_data)
    nodes_count = len(graph_data.get("nodes") or ())
    edges_count = len(graph_data.get("links") or graph_data.get("edges") or ())
    communities_count = len(
        {
            n.get("community")
            for n in (graph_data.get("nodes") or ())
            if isinstance(n.get("community"), int)
        }
    )

    delta_entry = None if is_cold else compute_structural_delta(
        prev_index,
        next_index,
        rev=prev_rev + 1,
        reason=trigger,
    )

    if not is_cold and delta_entry is None:
        # No structural symbol/edge changes (e.g. body-only/comment edit):
        # refresh cues.gidx if missing/stale or files were modified (docstrings/lines may have changed),
        # without bumping revision or injecting empty deltas.
        if gidx_stale or modified_files:
            try:
                build_and_write_cue_index(
                    root,
                    graph_data,
                    out_dir=out_dir,
                    revision=prev_rev,
                    graph_mtime_ns=graph_mtime_ns,
                    graph_size=graph_size,
                )
            except Exception as exc:
                log_auto_error("publish:cues_gidx", exc)
        updated_state = dict(prev_state)
        updated_state["checked_at"] = now
        updated_state["git_fingerprint"] = git_fp
        updated_state["dir_mtimes"] = dir_mtimes
        updated_state["ignore_mtimes"] = ignore_mtimes
        updated_state["ignored_candidates"] = ignored_candidates
        updated_state["graph_size"] = graph_size
        updated_state["graph_mtime_ns"] = graph_mtime_ns
        updated_state["stats"] = {
            "code_files": code_files,
            "nodes": nodes_count,
            "edges": edges_count,
            "communities": communities_count,
        }
        write_json_atomic(out_dir / "auto_state.json", updated_state)
        return updated_state

    new_rev = 1 if is_cold else prev_rev + 1
    next_index["revision"] = new_rev
    write_json_atomic(out_dir / ".auto_symbol_index.json", next_index)

    commit_sha = str(git_fp.get("head_sha") or graph_data.get("built_at_commit") or "")
    seed_text, seed_tokens = render_seed(
        graph_data,
        repo_name=root.name,
        revision=new_rev,
        code_files=code_files,
        commit_sha=commit_sha,
        token_budget=cfg.seed_token_budget,
        hard_cap=cfg.seed_token_hard_cap,
    )

    revisions = list((prev_state or {}).get("revisions") or ())
    if delta_entry is not None:
        delta_entry["rev"] = new_rev
        revisions.append(delta_entry)
        if len(revisions) > cfg.ring_capacity:
            revisions = revisions[-cfg.ring_capacity :]
        latest_delta_text = fold_revisions(
            revisions,
            prev_rev,
            new_rev,
            budget=cfg.delta_token_budget,
        )
        if latest_delta_text:
            write_text_atomic(out_dir / ".auto_latest_delta.md", latest_delta_text + "\n")

    new_state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "project_id": project_id_for(root),
        "repo_root": normalize_path(root),
        "repo_name": root.name,
        "epoch_id": epoch_id,
        "revision": new_rev,
        "structural_hash": structural_hash,
        "updated_at": now,
        "checked_at": now,
        "graph_size": graph_size,
        "graph_mtime_ns": graph_mtime_ns,
        "git_fingerprint": git_fp,
        "ignore_mtimes": ignore_mtimes,
        "ignored_candidates": ignored_candidates,
        "stats": {
            "code_files": code_files,
            "nodes": nodes_count,
            "edges": edges_count,
            "communities": communities_count,
        },
        "dir_mtimes": dir_mtimes,
        "base_seed_cache": {
            "text": seed_text,
            "token_estimate": seed_tokens,
            "generated_at_revision": new_rev,
        },
        "revisions": revisions,
    }
    # Emit cues.gidx atomically BEFORE swapping auto_state.json (non-fatal fallback on corrupt input)
    try:
        build_and_write_cue_index(
            root,
            graph_data,
            out_dir=out_dir,
            revision=new_rev,
            graph_mtime_ns=graph_mtime_ns,
            graph_size=graph_size,
        )
    except Exception as exc:
        log_auto_error("publish:cues_gidx", exc)

    # Commit barrier: auto_state.json swaps LAST
    write_json_atomic(out_dir / "auto_state.json", new_state)
    return new_state


def run_worker(
    repo_root: str | Path,
    *,
    reason: str = "auto",
    blocking: bool = False,
    coalesce_ms: int | None = None,
    force: bool = False,
) -> bool:
    """Single-flight AST rebuild and auto_state publisher under upstream .rebuild.lock."""
    from graphify.watch import (
        _drain_pending,
        _drain_pending_full,
        _drain_pending_incremental,
        _rebuild_code,
        _rebuild_lock,
    )

    cfg = load_auto_config()
    root = Path(normalize_path(repo_root))
    out_dir = graphify_out_dir(root)
    ensure_git_exclude(root)
    out_dir.mkdir(parents=True, exist_ok=True)

    wait_coalesce = _COALESCE_WINDOW_MS if coalesce_ms is None and reason in _EDIT_TRIGGERS else (coalesce_ms or 0)

    with _rebuild_lock(out_dir, blocking=blocking) as got:
        if not got:
            return False

        if wait_coalesce > 0:
            time.sleep(wait_coalesce / 1000.0)

        succeeded = True
        for _ in range(_MAX_DRAIN_PASSES):
            drops = _snapshot_drop_files(out_dir)
            drop_paths = _read_drop_paths(drops)
            prev_manifest = read_json_resilient(out_dir / "manifest.json") or {}
            _drain_pending_full(out_dir)
            _drain_pending_incremental(out_dir)
            _drain_pending(out_dir)

            graph_holder: dict[str, Any] = {}
            ok = _rebuild_code(
                root,
                changed_paths=None,
                incremental=not force,
                force=force,
                acquire_lock=False,
                skip_html=True,
                skip_report=True,
                graph_data_out=graph_holder,
            )
            if not ok:
                # If shrink guard refused after legitimate deletions, retry once with force=True
                if (out_dir / "graph.json").is_file() and not force:
                    graph_holder.clear()
                    ok = _rebuild_code(
                        root,
                        changed_paths=None,
                        incremental=False,
                        force=True,
                        acquire_lock=False,
                        skip_html=True,
                        skip_report=True,
                        graph_data_out=graph_holder,
                    )
            succeeded = bool(ok) and succeeded
            if ok:
                next_manifest = read_json_resilient(out_dir / "manifest.json") or {}
                manifest_diffs = _diff_manifests(prev_manifest, next_manifest)
                merged_mods = sorted(set(drop_paths) | set(manifest_diffs))
                publish_after_rebuild(
                    root,
                    trigger=reason,
                    config=cfg,
                    modified_files=merged_mods,
                    graph_data=graph_holder.get("graph_data"),
                )

            _unlink_drop_files(drops)
            if not _snapshot_drop_files(out_dir):
                break

        try:
            prune_stale_cursors()
        except Exception:
            pass
        return succeeded


def spawn_detached_worker(
    repo_root: str | Path,
    *,
    reason: str = "auto",
    python_exe: str | None = None,
) -> bool:
    """Spawn a detached single-flight worker process without opening a Windows console."""
    exe = resolve_real_python(python_exe)
    cmd = [exe, "-m", "graphify.auto.worker", "--root", str(repo_root), "--reason", reason]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        # Upstream hooks.py:350-357 recommends CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP without DETACHED_PROCESS.
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        kwargs["creationflags"] = create_no_window | create_new_group
    else:
        kwargs["start_new_session"] = True

    try:
        subprocess.Popen(cmd, **kwargs)
        return True
    except Exception as exc:
        log_auto_error("spawn_detached_worker", exc)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphify.auto.worker")
    parser.add_argument("--root", required=True)
    parser.add_argument("--reason", default="auto")
    parser.add_argument("--blocking", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        ok = run_worker(args.root, reason=args.reason, blocking=args.blocking, force=args.force)
    except Exception as exc:
        log_auto_error(f"worker:{args.reason}", exc)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
