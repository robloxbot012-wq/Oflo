from __future__ import annotations

import json
import os
import sys

# Bootstrap repo root and strip script dir from sys.path under `python -S`
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _ultra_fast_mid_turn_exit(argv: list[str]) -> bool:
    """Exit in ~33ms on Antigravity PreInvocation(invocationNum > 0) before importing helper modules."""
    if "--self-check-imports" in argv:
        return False
    is_ag = True
    is_pre_inv = False
    for i, tok in enumerate(argv):
        if tok == "--host" and i + 1 < len(argv):
            is_ag = argv[i + 1].strip().lower() not in ("cursor", "claude", "codex")
        elif tok == "--event" and i + 1 < len(argv):
            is_pre_inv = argv[i + 1].strip().lower() in ("preinvocation", "turn_start")
    if not (is_ag and is_pre_inv):
        return False
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        sys.stdout.write("{}\n")
        return True
    if isinstance(data, dict) and int(data.get("invocationNum") or 0) > 0:
        sys.stdout.write("{}\n")
        return True
    # Stash stdin so full main() does not re-read exhausted stdin
    global _PREREAD_STDIN
    _PREREAD_STDIN = raw
    return False


_PREREAD_STDIN: str | None = None

if __name__ == "__main__" and _ultra_fast_mid_turn_exit(sys.argv[1:]):
    raise SystemExit(0)

import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from graphify.auto.adapters import encode_output, fail_open_payload, parse_input
from graphify.auto.config import (
    graphify_out_dir,
    load_auto_config,
    load_valid_auto_state,
    log_auto_error,
    resolve_real_python,
    to_posix_rel,
)
from graphify.auto.cursor_store import cursor_lock, load_cursor, save_cursor
from graphify.auto.delta import fold_revisions
from graphify.auto.dirty import check_dirty, enqueue_pending_drop, is_rebuild_locked
from graphify.auto.git_exclude import ensure_git_exclude
from graphify.auto.guard import evaluate_tool_guard, observe_tool_usage
from graphify.auto.guardrails import evaluate_repo, is_code_extension
from graphify.auto.models import AutoConfig, HookDecision, HostKind, NormalizedHookEvent, parse_host
from graphify.auto.pending_delta import claim_pending_delta, record_pending_delta


def _spawn_worker_stdlib(repo_root: str, reason: str) -> bool:
    """Spawn detached Tier 2 full-Python worker without importing graphify.auto.worker."""
    exe = resolve_real_python()
    cmd = [exe, "-m", "graphify.auto.worker", "--root", repo_root, "--reason", reason]
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if not pp_parts or os.path.abspath(pp_parts[0]) != os.path.abspath(_REPO_ROOT):
        env["PYTHONPATH"] = os.pathsep.join([_REPO_ROOT, *pp_parts])
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        kwargs["creationflags"] = create_no_window | create_new_group
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **kwargs)
        return True
    except Exception as exc:
        log_auto_error("fastpath:spawn", exc)
        return False


def _load_auto_state(repo_root: str) -> dict[str, Any] | None:
    return load_valid_auto_state(graphify_out_dir(repo_root))


def _wait_for_fresh_state(
    repo_root: str,
    prev_updated_at: float,
    wait_ms: int,
) -> dict[str, Any] | None:
    if wait_ms <= 0:
        return _load_auto_state(repo_root)
    out_dir = graphify_out_dir(repo_root)
    state_path = out_dir / "auto_state.json"
    deadline = time.monotonic() + (wait_ms / 1000.0)
    saw_lock = False
    last_sig: tuple[int, int] | None = None
    cached_state: dict[str, Any] | None = None
    sleep_s = 0.025
    while time.monotonic() < deadline:
        try:
            st_stat = os.stat(state_path)
            cur_sig: tuple[int, int] | None = (st_stat.st_mtime_ns, st_stat.st_size)
        except OSError:
            cur_sig = None
            cached_state = None
            last_sig = None
        if cur_sig is not None and cur_sig != last_sig:
            if cur_sig[1] == 0:
                cached_state = None
                last_sig = cur_sig
            else:
                cached_state = load_valid_auto_state(out_dir)
                if cached_state is not None:
                    last_sig = cur_sig
        locked = is_rebuild_locked(out_dir)
        if locked:
            saw_lock = True
        if cached_state is not None:
            updated = float(cached_state.get("updated_at") or 0.0)
            checked = float(cached_state.get("checked_at") or 0.0)
            if max(updated, checked) > prev_updated_at and not locked:
                return cached_state
            if saw_lock and not locked:
                return cached_state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(sleep_s, remaining))
        sleep_s = min(sleep_s * 1.5, 0.075)
    return _load_auto_state(repo_root)


def _handle_file_edit(event: NormalizedHookEvent, repo_root: str) -> HookDecision:
    if event.tool_error:
        return HookDecision(kind="noop", reason="tool_error")
    rel_code_paths: list[str] = []
    for raw_p in event.edited_paths:
        if not is_code_extension(raw_p):
            continue
        rel = to_posix_rel(raw_p, repo_root)
        if rel and not rel.startswith(("graphify-out/", ".git/")):
            rel_code_paths.append(rel)
    if not rel_code_paths:
        return HookDecision(kind="noop", reason="no_code_edits")

    ensure_git_exclude(repo_root)
    out_dir = graphify_out_dir(repo_root)
    enqueue_pending_drop(
        repo_root,
        tuple(rel_code_paths),
        reason="post_tool_use",
        origin_conv=event.conversation_id,
    )
    if not is_rebuild_locked(out_dir):
        _spawn_worker_stdlib(repo_root, reason="post_tool_use")
    return HookDecision(kind="noop", reason="queued_refresh")


def _ensure_fresh_state(
    repo_root: str,
    *,
    reason: str,
    wait_ms: int,
) -> dict[str, Any] | None:
    out_dir = graphify_out_dir(repo_root)
    state = _load_auto_state(repo_root)
    dirty = check_dirty(repo_root, state)
    if not dirty.dirty and not is_rebuild_locked(out_dir):
        return state

    ensure_git_exclude(repo_root)
    prev_ts = max(float((state or {}).get("updated_at") or 0.0), float((state or {}).get("checked_at") or 0.0))
    if not is_rebuild_locked(out_dir):
        _spawn_worker_stdlib(repo_root, reason=reason)
    return _wait_for_fresh_state(repo_root, prev_ts, wait_ms)


def _handle_session_start(
    event: NormalizedHookEvent,
    repo_root: str,
    project_id: str,
    config: AutoConfig,
) -> HookDecision:
    state = _ensure_fresh_state(repo_root, reason="session_start", wait_ms=config.session_wait_ms)
    if not state:
        return HookDecision(kind="noop", reason="cold_building")

    seed_cache = state.get("base_seed_cache") or {}
    seed_text = str(seed_cache.get("text") or "").strip()
    if not seed_text:
        return HookDecision(kind="noop", reason="empty_seed")

    rev = int(state.get("revision") or 0)
    epoch_id = str(state.get("epoch_id") or "")
    struct_hash = str(state.get("structural_hash") or "")
    with cursor_lock(event.host, project_id, event.conversation_id):
        cursor = load_cursor(event.host, project_id, event.conversation_id, repo_root)
        save_cursor(
            replace(
                cursor,
                epoch_id=epoch_id,
                seed_injected=True,
                last_seen_revision=rev,
                last_structural_hash=struct_hash,
                turn_full_code_reads=0,
                turn_graph_queried=False,
                last_denied_key="",
            )
        )
    return HookDecision(kind="inject_seed", text=seed_text, revision=rev, reason="session_seed")


def _handle_turn_start(
    event: NormalizedHookEvent,
    repo_root: str,
    project_id: str,
    config: AutoConfig,
) -> HookDecision:
    state = _ensure_fresh_state(repo_root, reason="turn_start", wait_ms=config.turn_wait_ms)
    with cursor_lock(event.host, project_id, event.conversation_id):
        cursor = load_cursor(event.host, project_id, event.conversation_id, repo_root)

        # Reset per-turn exploration counters at the start of every user turn
        base_cursor = replace(
            cursor,
            turn_full_code_reads=0,
            turn_graph_queried=False,
            last_denied_key="",
        )

        if not state:
            if (
                cursor.turn_full_code_reads != 0
                or cursor.turn_graph_queried
                or cursor.last_denied_key
            ):
                save_cursor(base_cursor)
            return HookDecision(kind="noop", reason="cold_building")

        rev = int(state.get("revision") or 0)
        epoch_id = str(state.get("epoch_id") or "")
        struct_hash = str(state.get("structural_hash") or "")

        # Current/already-open chats where SessionStart fired before Auto-Graphify was installed
        # (or missed during cold build) receive the compact seed automatically on their next turn!
        if not cursor.seed_injected:
            seed_text = str((state.get("base_seed_cache") or {}).get("text") or "").strip()
            if not seed_text:
                return HookDecision(kind="noop", reason="empty_seed")
            # Only mark seed_injected=True if the host actually delivers TurnStart injection
            can_inject_turn = event.host != "cursor" or config.cursor_prompt_context_injection
            save_cursor(
                replace(
                    base_cursor,
                    epoch_id=epoch_id,
                    seed_injected=can_inject_turn,
                    last_seen_revision=rev,
                    last_structural_hash=struct_hash,
                )
            )
            return HookDecision(kind="inject_seed", text=seed_text, revision=rev, reason="late_seed")

        epoch_mismatch = bool(cursor.epoch_id and epoch_id and cursor.epoch_id != epoch_id)
        if not epoch_mismatch and cursor.last_seen_revision == rev:
            if (
                cursor.turn_full_code_reads != 0
                or cursor.turn_graph_queried
                or cursor.last_denied_key
            ):
                save_cursor(base_cursor)
            return HookDecision(kind="noop", revision=rev, reason="clean_synced")

        delta_text = fold_revisions(
            list(state.get("revisions") or ()),
            cursor.last_seen_revision,
            rev,
            epoch_mismatch=epoch_mismatch,
            stats=state.get("stats"),
            budget=config.delta_token_budget,
        )
        save_cursor(
            replace(
                base_cursor,
                epoch_id=epoch_id,
                seed_injected=True,
                last_seen_revision=rev,
                last_structural_hash=struct_hash,
            )
        )
        if not delta_text:
            return HookDecision(kind="noop", revision=rev, reason="empty_delta")
        if event.host == "cursor" and not config.cursor_prompt_context_injection:
            # beforeSubmitPrompt cannot carry context: stash the range for turn_context to claim once.
            record_pending_delta(
                repo_root,
                event.host,
                from_rev=cursor.last_seen_revision,
                to_rev=rev,
                epoch_id=epoch_id,
                epoch_mismatch=epoch_mismatch,
            )
        return HookDecision(kind="inject_delta", text=delta_text, revision=rev, reason="turn_delta")


def _extract_event_candidate_paths(event: NormalizedHookEvent) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        if isinstance(raw, str) and raw.strip():
            val = raw.strip()
            if val not in seen:
                seen.add(val)
                out.append(val)

    for p in event.edited_paths:
        _add(p)
    args = event.tool_args or {}
    for key in ("Path", "TargetFile", "AbsolutePath", "path", "file_path", "target_file", "SearchPath", "dir", "repoDir", "workspace", "cwd"):
        _add(args.get(key))
    files = args.get("files")
    if isinstance(files, list):
        for f in files[:3]:
            _add(f)
    edits = args.get("edits")
    if isinstance(edits, list):
        for ed in edits[:3]:
            if isinstance(ed, dict):
                _add(ed.get("path") or ed.get("file"))
    tasks = args.get("tasks")
    if isinstance(tasks, list):
        for t in tasks[:3]:
            if isinstance(t, dict):
                _add(t.get("workspace"))
    return out


def _resolve_event_repo(event: NormalizedHookEvent, config: AutoConfig):
    # For file/tool events, prefer the repo containing the actual target path so no-workspace
    # sessions (cwd in brain/scratch) and cross-repo edits still map and update the real repo.
    if event.kind in ("file_edit", "tool_guard", "tool_observe"):
        for cand in _extract_event_candidate_paths(event):
            v = evaluate_repo(cand, None, config)
            if v.eligible and v.repo_root:
                return v
    verdict = evaluate_repo(event.workspace_root, event.cwd, config)
    if verdict.eligible and verdict.repo_root:
        return verdict
    for cand in _extract_event_candidate_paths(event):
        v = evaluate_repo(cand, None, config)
        if v.eligible and v.repo_root:
            return v
    return verdict


def dispatch_hook_event(event: NormalizedHookEvent, config: AutoConfig) -> HookDecision:
    # O(1) short-circuit for Antigravity mid-turn tool loops (invocationNum > 0)
    if event.kind == "turn_start" and event.invocation_num > 0:
        return HookDecision(kind="noop", reason="mid_turn_skip")

    if event.kind == "noop":
        return HookDecision(kind="noop", reason="noop_event")

    verdict = _resolve_event_repo(event, config)
    if not verdict.eligible or not verdict.repo_root:
        return HookDecision(kind="noop", reason=verdict.reason)

    if event.kind == "file_edit":
        return _handle_file_edit(event, verdict.repo_root)
    if event.kind == "tool_observe":
        observe_tool_usage(event, verdict.repo_root, verdict.project_id)
        return HookDecision(kind="noop", reason="observed")
    if event.kind == "tool_guard":
        out_dir = graphify_out_dir(verdict.repo_root)
        if not (out_dir / "graph.json").is_file() or load_valid_auto_state(out_dir) is None:
            ensure_git_exclude(verdict.repo_root)
            if not is_rebuild_locked(out_dir):
                _spawn_worker_stdlib(verdict.repo_root, reason="cold_guard")
        return evaluate_tool_guard(event, verdict.repo_root, verdict.project_id, config)
    if event.kind == "session_start":
        return _handle_session_start(event, verdict.repo_root, verdict.project_id, config)
    if event.kind == "turn_start":
        return _handle_turn_start(event, verdict.repo_root, verdict.project_id, config)
    return HookDecision(kind="noop", reason="unhandled")


def _parse_cli_args(argv: list[str]) -> tuple[HostKind, str, bool]:
    host: HostKind = "antigravity"
    raw_event = ""
    self_check = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--host" and i + 1 < len(argv):
            host = parse_host(argv[i + 1])
            i += 2
        elif tok == "--event" and i + 1 < len(argv):
            raw_event = argv[i + 1].strip()
            i += 2
        elif tok == "--self-check-imports":
            self_check = True
            i += 1
        else:
            i += 1
    return host, raw_event, self_check


def _flag_value(argv: list[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0].strip().lower() == "delta":
        rest = args[1:]
        workspace = _flag_value(rest, "--workspace") or os.getcwd()
        host_raw = _flag_value(rest, "--host") or "cursor"
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        text = claim_pending_delta(workspace, host_raw)
        if text:
            sys.stdout.write(text + "\n")
        return 0

    host, raw_event, self_check = _parse_cli_args(args)

    if self_check:
        sys.stdout.write(json.dumps({"modules": sorted(sys.modules.keys())}) + "\n")
        return 0

    try:
        global _PREREAD_STDIN
        if _PREREAD_STDIN is not None:
            raw_stdin = _PREREAD_STDIN
            _PREREAD_STDIN = None
        else:
            raw_stdin = sys.stdin.read()
        config = load_auto_config()
        event = parse_input(host, raw_stdin, raw_event)
        decision = dispatch_hook_event(event, config)
        out = encode_output(host, event, decision, config)
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    except Exception as exc:
        log_auto_error(f"hook:{host}:{raw_event}", exc)
        sys.stdout.write(json.dumps(fail_open_payload(host, raw_event)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
