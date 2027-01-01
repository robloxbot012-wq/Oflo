from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from graphify.auto.config import (
    graphify_out_dir,
    load_valid_auto_state,
    read_json_resilient,
    resolve_real_python,
    to_posix_rel,
    write_text_atomic_stdlib,
)
from graphify.auto.cursor_store import cursor_lock, load_cursor, save_cursor
from graphify.auto.delta import lookup_symbol_locations, render_file_outline
from graphify.auto.guardrails import is_code_extension
from graphify.auto.seed import MIN_NET_TOKEN_REPO_FILES, graphify_cli_prefix
from graphify.auto.models import AutoConfig, HookDecision, NormalizedHookEvent, estimate_tokens
from graphify.cues import lookup_file_gidx

_FORCE_GUARD_RX = re.compile(
    r"(^|/)(?:\.gemini/antigravity/scratch|local-aide/(?:engine|monitor|scripts|training-staging))/",
    re.IGNORECASE,
)

_ALWAYS_EXEMPT_PATH_RX = re.compile(
    r"(^|/)(?:local-aide/state|state/tool-cache|graphify-out)/"
    r"|(^|/)(skills|rules|agents|brain|artifacts|docs|references|notes|\.github)/"
    r"|(^|/)(skill|agents|claude|readme|changelog|contributing|plan|walkthrough|task)\.md$"
    r"|\.(mdc|md|txt|json|toml|yaml|yml|ini|cfg|env|lock)$",
    re.IGNORECASE,
)

_ALLOW_PATH_RX = re.compile(
    r"(^|/)(?:users|home|root)/[^/]+/(\.?local-aide|\.gemini|\.cursor|\.agents|\.claude|\.codex)/",
    re.IGNORECASE,
)

_GRAPHIFY_CLI_SUBCMD_RX = re.compile(
    r"\b(?:def|callers|callees|outline|importers|chain|tests|query|path|explain|section|auto|cues|enrich-cues)\b",
    re.IGNORECASE,
)


def is_allowed_path(path: str) -> bool:
    """Return True if path is exempt from graph-first read guarding.

    Evaluates _FORCE_GUARD_RX (.gemini/antigravity/scratch/ and
    local-aide/{engine,monitor,scripts,training-staging}/) BEFORE _ALLOW_PATH_RX
    so active scratch repos and local-aide source code are guarded while
    .gemini/antigravity/brain/*, .gemini/config/*, local-aide/state/*,
    graphify-out/*, docs, and configs remain exempt.
    """
    norm = str(path or "").replace("\\", "/")
    if _ALWAYS_EXEMPT_PATH_RX.search(norm):
        return True
    if _FORCE_GUARD_RX.search(norm):
        return False
    return bool(_ALLOW_PATH_RX.search(norm))


def _local_aide_session_key(conversation_id: str) -> str | None:
    """Unified 20-hex SHA-256 session key matching rust/jstack-fast and local-aide hooks."""
    cid = (conversation_id or "").strip()
    if not cid or cid == "default":
        return None
    return hashlib.sha256(cid.encode("utf-8")).hexdigest()[:20]


def _resolve_local_aide_state_dir() -> Path:
    override = os.environ.get("LOCAL_AIDE_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "local-aide" / "state"


def _touch_local_aide_session_call(conversation_id: str) -> bool:
    """Touch local-aide/state/sessions/<20-hex>.call so read-guard honors graphify CLI lookups."""
    explicit_state_dir = os.environ.get("LOCAL_AIDE_STATE_DIR", "").strip()
    if not explicit_state_dir and os.environ.get("LOCAL_AIDE_TEST") == "1":
        return False
    sess_key = _local_aide_session_key(conversation_id)
    if not sess_key:
        return False
    try:
        sessions_dir = _resolve_local_aide_state_dir() / "sessions"
        call_path = sessions_dir / f"{sess_key}.call"
        write_text_atomic_stdlib(
            call_path,
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        return True
    except OSError:
        return False

_IDENT_RX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,64}$")
_READ_TOOLS = {"read_file", "view_file", "read"}
_GREP_TOOLS = {"grep_search", "grep"}
_MAX_NARROW_RANGE = 120
_MIN_GUARD_LINES = 100
T_FRAME_TOKENS = 140
NET_MARGIN_TOKENS = 20
NARROW_SLICE_LINES = 80
ESTIMATED_SAVED_FRACTION = 0.65


def projected_saved_tokens(line_count: int, raw_tokens: int) -> int:
    """Estimate tokens saved by replacing a full-file read with a narrow ~80L targeted slice."""
    if line_count <= NARROW_SLICE_LINES or raw_tokens <= 0:
        return 0
    saved_frac = min(0.85, max(0.0, (line_count - NARROW_SLICE_LINES) / float(line_count)))
    return int(raw_tokens * saved_frac)


def evaluate_net_token_gate(
    *,
    code_files: int,
    line_count: int,
    raw_tokens: int,
    injected_tokens: int,
    t_frame: int = T_FRAME_TOKENS,
    margin: int = NET_MARGIN_TOKENS,
) -> tuple[bool, int, str]:
    """Enforce guaranteed positive net token ROI (Python fallback parity with Rust NetTokenGate).

    Returns (allow_emit, net_saved_tokens, reason).
    """
    if code_files < MIN_NET_TOKEN_REPO_FILES:
        return False, 0, "tiny_repo"
    if line_count <= _MIN_GUARD_LINES:
        return False, 0, "small_file"
    projected_saved = projected_saved_tokens(line_count, raw_tokens)
    net_saved = projected_saved - (max(0, injected_tokens) + max(0, t_frame))
    if net_saved < margin:
        return False, net_saved, "net_negative"
    return True, net_saved, "net_positive"


def _count_repo_code_files_capped(repo_root: str, cap: int = MIN_NET_TOKEN_REPO_FILES) -> int:
    from graphify.auto.guardrails import is_skipped_dir_name

    found = 0
    stack = [repo_root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not is_skipped_dir_name(entry.name):
                                stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False) and is_code_extension(entry.name):
                            found += 1
                            if found >= cap:
                                return found
                    except OSError:
                        continue
        except OSError:
            continue
    return found


def _repo_code_file_count(
    repo_root: str,
    out_dir: Path,
    auto_state: dict[str, Any] | None = None,
) -> int:
    st = auto_state if auto_state is not None else load_valid_auto_state(out_dir)
    if isinstance(st, dict):
        stats = st.get("stats")
        if isinstance(stats, dict) and isinstance(stats.get("code_files"), int):
            return int(stats["code_files"])
    return _count_repo_code_files_capped(repo_root, cap=MIN_NET_TOKEN_REPO_FILES)


def _format_cue_outline_snippet(cue_rec: dict[str, Any]) -> tuple[str, str, str]:
    """Return compact (summary_part, symbols_part, cues_part) from a FileCueRecord."""
    summary = str(cue_rec.get("summary") or "").strip()
    if len(summary) > 110:
        summary = summary[:107].rstrip() + "..."
    syms = cue_rec.get("symbols") or []
    sym_items = [
        f"{s.get('label')}:{s.get('line')}" if s.get("line") else str(s.get("label"))
        for s in syms[:8]
        if s.get("label")
    ]
    cues = cue_rec.get("cues") or []
    cue_items = [
        f"{c.get('label')} ({c.get('file')}:{c.get('line')}, {c.get('rel')})"
        for c in cues[:2]
        if c.get("file")
    ]
    return summary, ", ".join(sym_items), "; ".join(cue_items)


def _extract_read_path(args: dict[str, Any], base_dir: str) -> str | None:
    for key in ("Path", "AbsolutePath", "path", "file_path", "target_file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            p = val.strip()
            if not os.path.isabs(p):
                p = os.path.join(base_dir, p)
            return p
    return None


def _is_narrow_read(args: dict[str, Any]) -> bool:
    start = int(args.get("StartLine") or args.get("offset") or args.get("start_line_one_indexed") or 0)
    end = int(args.get("EndLine") or args.get("end_line_one_indexed") or 0)
    limit = int(args.get("limit") or 0)
    if start > 0 and end >= start and (end - start + 1) <= _MAX_NARROW_RANGE:
        return True
    if limit > 0 and limit <= _MAX_NARROW_RANGE:
        return True
    return False


def _count_lines_fast(path: Path, cap: int = 500) -> int:
    count = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for _ in fh:
                count += 1
                if count > cap:
                    return count
    except OSError:
        return 0
    return count


def _extract_grep_query(args: dict[str, Any]) -> str:
    for key in ("Query", "pattern", "query", "regex"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _read_retry_hint(event: NormalizedHookEvent, rel: str) -> str:
    if event.host == "claude":
        return f"Re-call {event.tool_name} with a narrow offset/limit range for the exact symbol you need"
    if event.host == "codex":
        return f"Print only the lines you need (e.g. `sed -n 'START,ENDp' {rel}`)"
    return f"Re-call {event.tool_name} with a narrow StartLine/EndLine range for the exact symbol you need"


def _repo_has_any_code_file(repo_root: str) -> bool:
    from graphify.auto.guardrails import is_skipped_dir_name

    stack = [repo_root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not is_skipped_dir_name(entry.name):
                                stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False) and is_code_extension(entry.name):
                            return True
                    except OSError:
                        continue
        except OSError:
            continue
    return False


def evaluate_tool_guard(
    event: NormalizedHookEvent,
    repo_root: str,
    project_id: str,
    config: AutoConfig,
) -> HookDecision:
    """Zero-LLM graph-first exploration guard with cold-build gate.

    1. If graph.json / auto_state.json does not exist yet for an eligible code repo,
       blocks raw code reads/greps and directs the agent to run the blocking worker first
       so the codebase is fully mapped before coding continues.
    2. Once indexed, blocks blind full-file code reads (>50L) and blind symbol greps,
       returning exact symbol:line locations directly from .auto_symbol_index.json.
    Never blocks narrow line-range reads (<=120L), docs/configs, tiny files (<=50L),
    or the exact same (tool, target) twice in a row (anti-loop).
    """
    if not config.enforce_graph_first_guard:
        return HookDecision(kind="noop", reason="guard_disabled")

    tool_low = event.tool_name.strip().lower()
    if tool_low not in _READ_TOOLS and tool_low not in _GREP_TOOLS:
        return HookDecision(kind="noop", reason="unmonitored_tool")

    out_dir = graphify_out_dir(repo_root)
    prefix = graphify_cli_prefix()
    auto_state = load_valid_auto_state(out_dir) if (out_dir / "graph.json").is_file() else None
    graph_ready = auto_state is not None

    if not graph_ready:
        # Allow docs, configs, internal files, and empty repos without blocking
        if tool_low in _READ_TOOLS:
            base_dir = event.cwd or event.workspace_root or repo_root
            abs_path = _extract_read_path(event.tool_args, base_dir)
            if not abs_path:
                return HookDecision(kind="noop", reason="no_path")
            norm = abs_path.replace("\\", "/")
            if is_allowed_path(norm) or not is_code_extension(abs_path):
                return HookDecision(kind="noop", reason="allowed_path")
            if not to_posix_rel(abs_path, repo_root):
                return HookDecision(kind="noop", reason="outside_repo")
        if _count_repo_code_files_capped(repo_root, cap=MIN_NET_TOKEN_REPO_FILES) < MIN_NET_TOKEN_REPO_FILES:
            return HookDecision(kind="noop", reason="tiny_repo")
        py_exe = resolve_real_python()
        quoted_py = f'"{py_exe}"' if " " in py_exe else py_exe
        worker_cmd = f"{quoted_py} -m graphify.auto.worker"
        return HookDecision(
            kind="deny",
            reason=(
                f"Auto-Graphify cold-build gate: '{repo_root}' is not mapped yet (graphify-out/graph.json missing). "
                f"Run `{worker_cmd} --root \"{repo_root}\" --blocking` first and wait for it to finish "
                "before reading or grepping source files."
            ),
        )

    code_files = _repo_code_file_count(repo_root, out_dir, auto_state=auto_state)
    if code_files < MIN_NET_TOKEN_REPO_FILES:
        return HookDecision(kind="noop", reason="tiny_repo")

    with cursor_lock(event.host, project_id, event.conversation_id):
        return _evaluate_tool_guard_locked(
            event, repo_root, project_id, config, tool_low, out_dir, prefix, code_files
        )


def _evaluate_tool_guard_locked(
    event: NormalizedHookEvent,
    repo_root: str,
    project_id: str,
    config: AutoConfig,
    tool_low: str,
    out_dir: Path,
    prefix: str,
    code_files: int,
) -> HookDecision:
    cursor = load_cursor(event.host, project_id, event.conversation_id, repo_root)

    if tool_low in _READ_TOOLS:
        if _is_narrow_read(event.tool_args):
            return HookDecision(kind="noop", reason="narrow_read")
        base_dir = event.cwd or event.workspace_root or repo_root
        abs_path = _extract_read_path(event.tool_args, base_dir)
        if not abs_path:
            return HookDecision(kind="noop", reason="no_path")
        norm = abs_path.replace("\\", "/")
        if is_allowed_path(norm):
            return HookDecision(kind="noop", reason="allowed_path")
        if not is_code_extension(abs_path):
            return HookDecision(kind="noop", reason="non_code")
        rel = to_posix_rel(abs_path, repo_root)
        if not rel:
            return HookDecision(kind="noop", reason="outside_repo")

        fpath = Path(abs_path)
        if not fpath.is_file():
            return HookDecision(kind="noop", reason="missing_file")
        line_count = _count_lines_fast(fpath, cap=400)
        if line_count <= _MIN_GUARD_LINES:
            return HookDecision(kind="noop", reason="small_file")

        deny_key = f"read:{rel}"
        if cursor.last_denied_key == deny_key:
            # Anti-loop guarantee: never block the exact same untargeted read twice consecutively
            save_cursor(replace(cursor, last_denied_key=""))
            return HookDecision(kind="noop", reason="antiloop_allow")

        new_count = cursor.turn_full_code_reads + 1
        if cursor.turn_graph_queried or new_count <= config.free_untargeted_reads_per_turn:
            save_cursor(replace(cursor, turn_full_code_reads=new_count, last_denied_key=""))
            return HookDecision(kind="noop", reason="within_free_budget")

        cue_rec = lookup_file_gidx(out_dir / "cues.gidx", rel)
        summary_part = ""
        outline = ""
        cues_part = ""
        if cue_rec is not None:
            summary_part, outline, cues_part = _format_cue_outline_snippet(cue_rec)
            raw_tokens = int(cue_rec.get("rawTokens") or 0)
        else:
            raw_tokens = 0

        if not outline:
            sym_index = read_json_resilient(out_dir / ".auto_symbol_index.json")
            outline = render_file_outline(sym_index, rel, max_symbols=18)

        if not outline and not summary_part:
            save_cursor(replace(cursor, turn_full_code_reads=new_count))
            return HookDecision(kind="noop", reason="file_not_indexed")

        if raw_tokens <= 0:
            try:
                raw_tokens = max(1, (fpath.stat().st_size + 3) // 4)
            except OSError:
                raw_tokens = line_count * 8

        line_note = f"{line_count}+" if line_count > 400 else str(line_count)
        parts = [f"Graph-first token guard: '{rel}' ({line_note} lines) is already indexed in graphify-out/."]
        if summary_part:
            parts.append(f"Summary: {summary_part}.")
        if outline:
            parts.append(f"Symbols: {outline}.")
        if cues_part:
            parts.append(f"See also: {cues_part}.")
        parts.append(
            f"{_read_retry_hint(event, rel)}, "
            f"or run `{prefix} outline {rel}` / `{prefix} callers <NAME>`."
        )
        reason = " ".join(parts)

        injected_tokens = estimate_tokens(reason)
        allow_emit, _net_saved, gate_reason = evaluate_net_token_gate(
            code_files=code_files,
            line_count=line_count,
            raw_tokens=raw_tokens,
            injected_tokens=injected_tokens,
        )
        if not allow_emit:
            return HookDecision(kind="noop", reason=gate_reason)

        save_cursor(replace(cursor, turn_full_code_reads=new_count, last_denied_key=deny_key))
        return HookDecision(kind="deny", reason=reason)

    # Blind symbol grep guard
    if cursor.turn_graph_queried:
        return HookDecision(kind="noop", reason="graph_already_queried")

    query = _extract_grep_query(event.tool_args)
    if not query or not _IDENT_RX.match(query):
        return HookDecision(kind="noop", reason="non_symbol_grep")

    deny_key = f"grep:{query}"
    if cursor.last_denied_key == deny_key:
        save_cursor(replace(cursor, last_denied_key=""))
        return HookDecision(kind="noop", reason="antiloop_allow")

    sym_index = read_json_resilient(out_dir / ".auto_symbol_index.json")
    hits = lookup_symbol_locations(sym_index, query, max_hits=8)
    if not hits:
        return HookDecision(kind="noop", reason="symbol_not_in_index")

    save_cursor(replace(cursor, last_denied_key=deny_key))
    hits_str = ", ".join(hits)
    reason = (
        f"Graph-first token guard: symbol '{query}' is already indexed in graphify-out/. "
        f"Matches: {hits_str}. "
        f"Run `{prefix} def {query}` or `{prefix} callers {query}`, or read_file the exact line range directly."
    )
    return HookDecision(kind="deny", reason=reason)


def observe_tool_usage(
    event: NormalizedHookEvent,
    repo_root: str,
    project_id: str,
) -> None:
    """Record when the agent runs a graphify CLI lookup or local_analyze so the guard stays frictionless."""
    tool_low = event.tool_name.strip().lower()
    queried = False
    ran_graphify_cli = False
    if "local_analyze" in tool_low:
        if str(event.tool_args.get("mode") or "").strip().lower() == "investigate":
            queried = True
    elif tool_low in ("run_command", "shell", "bash"):
        cmd = str(
            event.tool_args.get("CommandLine")
            or event.tool_args.get("command")
            or event.tool_args.get("cmd")
            or ""
        ).lower()
        if "graphify" in cmd and _GRAPHIFY_CLI_SUBCMD_RX.search(cmd):
            queried = True
            ran_graphify_cli = True
    if not queried:
        return
    if ran_graphify_cli:
        _touch_local_aide_session_call(event.conversation_id)
    with cursor_lock(event.host, project_id, event.conversation_id):
        cursor = load_cursor(event.host, project_id, event.conversation_id, repo_root)
        if not cursor.turn_graph_queried:
            save_cursor(replace(cursor, turn_graph_queried=True, last_denied_key=""))
