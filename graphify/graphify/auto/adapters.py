from __future__ import annotations

import json
import os
import re
import shlex
from typing import Any

from graphify.auto.models import AutoConfig, EventKind, HookDecision, HostKind, NormalizedHookEvent

_EDIT_TOOL_NAMES = {
    "write_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
    "write_to_file",
    "write",
    "strreplace",
    "edit",
    "multiedit",
    "editnotebook",
    "notebookedit",
}

_LOCAL_EXECUTE_EDIT_MODES = {"write_file", "edit_file", "apply_patch", "test_fix_loop"}


def _safe_json_loads(raw_stdin: str) -> dict[str, Any]:
    if not raw_stdin or not raw_stdin.strip():
        return {}
    try:
        parsed = json.loads(raw_stdin)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, json.JSONDecodeError):
        return {}


def _extract_paths_from_tool_args(tool_name: str, args: dict[str, Any], base_dir: str | None) -> tuple[str, ...]:
    paths: list[str] = []
    tool_low = tool_name.strip().lower()

    if "local_execute" in tool_low:
        mode = str(args.get("mode") or "").strip().lower()
        if mode not in _LOCAL_EXECUTE_EDIT_MODES:
            return ()
        if isinstance(args.get("path"), str) and args["path"].strip():
            paths.append(args["path"].strip())
        if isinstance(args.get("files"), list):
            paths.extend(str(x).strip() for x in args["files"] if isinstance(x, str) and x.strip())
        if isinstance(args.get("edits"), list):
            for ed in args["edits"]:
                if isinstance(ed, dict):
                    p = ed.get("path") or ed.get("file")
                    if isinstance(p, str) and p.strip():
                        paths.append(p.strip())
    elif "local_agent" in tool_low:
        tasks = args.get("tasks")
        if isinstance(tasks, list):
            for t in tasks:
                if not isinstance(t, dict):
                    continue
                ws = str(t.get("workspace") or base_dir or "").strip()
                owns = t.get("owns")
                if isinstance(owns, list):
                    for o in owns:
                        if isinstance(o, str) and o.strip() and "*" not in o:
                            paths.append(o.strip() if os.path.isabs(o.strip()) or not ws else os.path.join(ws, o.strip()))
        top_ws = str(args.get("workspace") or base_dir or "").strip()
        top_owns = args.get("owns")
        if isinstance(top_owns, list):
            for o in top_owns:
                if isinstance(o, str) and o.strip() and "*" not in o:
                    paths.append(o.strip() if os.path.isabs(o.strip()) or not top_ws else os.path.join(top_ws, o.strip()))
        out_path = args.get("outputPath")
        if isinstance(out_path, str) and out_path.strip():
            paths.append(out_path.strip() if os.path.isabs(out_path.strip()) or not top_ws else os.path.join(top_ws, out_path.strip()))
    else:
        for key in ("Path", "TargetFile", "AbsolutePath", "path", "file_path", "target_file"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                paths.append(val.strip())
        if isinstance(args.get("paths"), list):
            paths.extend(str(x).strip() for x in args["paths"] if isinstance(x, str) and x.strip())

    out: list[str] = []
    seen: set[str] = set()
    for p in paths:
        full = p if os.path.isabs(p) or not base_dir else os.path.join(base_dir, p)
        if full not in seen:
            seen.add(full)
            out.append(full)
    return tuple(out)


def _first_nonempty(values: list[Any]) -> str | None:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def parse_antigravity_input(raw_stdin: str, raw_event: str) -> NormalizedHookEvent:
    payload = _safe_json_loads(raw_stdin)
    ws_list = payload.get("workspacePaths")
    first_ws = _first_nonempty(ws_list) if isinstance(ws_list, list) else None
    cwd = _first_nonempty([payload.get("cwd")])
    conv_id = _first_nonempty([payload.get("conversationId")]) or "default"
    try:
        inv_num = int(payload.get("invocationNum") or 0)
    except (TypeError, ValueError):
        inv_num = 0
    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tool_name = str(tool_call.get("name") or "")
    tool_args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    tool_error = str(payload.get("error") or "")
    raw_prompt = str(payload.get("lastUserInput") or "")

    ev_norm = raw_event.strip().lower()
    kind: EventKind = "noop"
    edited: tuple[str, ...] = ()
    if ev_norm in ("sessionstart", "session_start"):
        kind = "session_start"
    elif ev_norm in ("preinvocation", "turn_start"):
        kind = "turn_start"
    elif ev_norm in ("pretooluse", "tool_guard"):
        kind = "tool_guard"
    elif ev_norm in ("posttooluse", "file_edit"):
        tlow = tool_name.strip().lower()
        if tlow in _EDIT_TOOL_NAMES or "local_execute" in tlow or "local_agent" in tlow:
            kind = "file_edit"
            edited = _extract_paths_from_tool_args(tool_name, tool_args, cwd or first_ws)
        else:
            kind = "tool_observe"

    return NormalizedHookEvent(
        host="antigravity",
        kind=kind,
        raw_event=raw_event,
        conversation_id=conv_id,
        workspace_root=first_ws or cwd,
        cwd=cwd or first_ws,
        invocation_num=inv_num,
        tool_name=tool_name,
        tool_args=tool_args,
        edited_paths=edited,
        tool_error=tool_error,
        raw_prompt=raw_prompt,
    )


def encode_antigravity_output(
    event: NormalizedHookEvent,
    decision: HookDecision,
) -> dict[str, Any]:
    if event.kind == "tool_guard":
        if decision.kind == "deny" and decision.reason:
            return {"decision": "deny", "reason": decision.reason}
        return {"decision": "allow"}

    if event.kind in ("session_start", "turn_start"):
        if decision.kind in ("inject_seed", "inject_delta") and decision.text:
            return {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": decision.text,
                        }
                    }
                ]
            }
        return {}

    return {}


def parse_cursor_input(raw_stdin: str, raw_event: str) -> NormalizedHookEvent:
    payload = _safe_json_loads(raw_stdin)
    ws_list = payload.get("workspace_roots")
    first_ws = _first_nonempty(ws_list) if isinstance(ws_list, list) else None
    cwd = _first_nonempty([payload.get("cwd")])
    conv_id = _first_nonempty([
        payload.get("conversation_id"),
        payload.get("session_id"),
        payload.get("conversationId"),
    ]) or "default"
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "")
    tool_args_raw = payload.get("tool_input") or payload.get("input") or {}
    tool_args = tool_args_raw if isinstance(tool_args_raw, dict) else {}
    tool_error = str(payload.get("error") or "")
    raw_prompt = str(payload.get("prompt") or "")

    ev_norm = raw_event.strip().lower()
    kind: EventKind = "noop"
    edited: tuple[str, ...] = ()
    if ev_norm in ("sessionstart", "session_start"):
        kind = "session_start"
    elif ev_norm in ("beforesubmitprompt", "turn_start"):
        kind = "turn_start"
    elif ev_norm in ("pretooluse", "tool_guard"):
        kind = "tool_guard"
    elif ev_norm in ("afterfileedit", "file_edit"):
        kind = "file_edit"
        merged_args = dict(tool_args)
        for k in ("file_path", "path", "target_file"):
            if k in payload and k not in merged_args:
                merged_args[k] = payload[k]
        edited = _extract_paths_from_tool_args(tool_name or "edit", merged_args, cwd or first_ws)
    elif ev_norm == "posttooluse":
        tlow = tool_name.strip().lower()
        if tlow in _EDIT_TOOL_NAMES or "local_execute" in tlow or "local_agent" in tlow:
            kind = "file_edit"
            edited = _extract_paths_from_tool_args(tool_name, tool_args, cwd or first_ws)
        else:
            kind = "tool_observe"

    return NormalizedHookEvent(
        host="cursor",
        kind=kind,
        raw_event=raw_event,
        conversation_id=conv_id,
        workspace_root=first_ws or cwd,
        cwd=cwd or first_ws,
        invocation_num=0,
        tool_name=tool_name,
        tool_args=tool_args,
        edited_paths=edited,
        tool_error=tool_error,
        raw_prompt=raw_prompt,
    )


def encode_cursor_output(
    event: NormalizedHookEvent,
    decision: HookDecision,
    config: AutoConfig,
) -> dict[str, Any]:
    if event.kind == "tool_guard":
        if decision.kind == "deny" and decision.reason:
            return {
                "permission": "deny",
                "agent_message": decision.reason,
                "user_message": decision.reason,
            }
        return {"permission": "allow"}

    if event.kind == "session_start":
        if decision.kind == "inject_seed" and decision.text:
            return {"additional_context": decision.text}
        return {}

    if event.kind == "turn_start":
        if (
            config.cursor_prompt_context_injection
            and decision.kind in ("inject_seed", "inject_delta")
            and decision.text
        ):
            return {"continue": True, "additional_context": decision.text}
        return {"continue": True}

    return {}


# Claude Code and Codex share one hook dialect: snake_case payloads in, hookSpecificOutput out.
_HOOK_SPECIFIC_HOSTS = ("claude", "codex")
_HOOK_SPECIFIC_EDIT_TOOLS = {"write", "edit", "multiedit", "notebookedit", "apply_patch"}
_HOOK_SPECIFIC_EVENT_NAMES = {"session_start": "SessionStart", "turn_start": "UserPromptSubmit"}
_PATCH_PATH_RX = re.compile(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+?)\s*$", re.MULTILINE)

_SHELL_WRAPPERS = {"bash", "sh", "zsh", "powershell", "pwsh", "cmd"}
_SHELL_SEPARATORS = {"|", "||", "&&", ";", "&"}
_SHELL_READ_CMDS = {"cat", "type", "get-content", "gc", "less", "more", "bat", "head", "tail", "nl"}
_SHELL_GREP_CMDS = {"rg", "grep", "egrep", "fgrep", "ag", "ack", "select-string", "sls", "findstr"}
_SHELL_POSIX_LIMIT_FLAGS = {"-n", "--lines", "-c", "--bytes"}
_SHELL_PS_LIMIT_FLAGS = {"-totalcount", "-head", "-tail", "-first", "-last"}
_SHELL_DEFAULT_HEAD_LINES = 10
_SHELL_READ_PATH_FLAGS = {"-path", "-literalpath"}
_SHELL_READ_VALUE_FLAGS = {"-encoding", "-readcount", "-delimiter", "--style", "--language", "-l"}
_SHELL_GREP_PATTERN_FLAGS = {"-e", "--regexp", "-pattern"}
_SHELL_GREP_VALUE_FLAGS = {
    "-g", "--glob", "--iglob", "-t", "--type", "-T", "--type-not", "--type-add", "-A", "-B", "-C",
    "--after-context", "--before-context", "--context", "-m", "--max-count", "-j", "--threads",
    "-M", "--max-columns", "-f", "--file", "--max-depth", "--sort", "--include", "--exclude",
    "--exclude-dir", "-path", "-literalpath", "-include", "-exclude", "-encoding", "-context",
}


def _shell_tokens(command: Any) -> list[str]:
    """Tokenize a Bash tool command (string, or argv list with an optional shell wrapper)."""
    if isinstance(command, list):
        parts = [str(p) for p in command]
        if len(parts) >= 3 and os.path.basename(parts[0]).lower().removesuffix(".exe") in _SHELL_WRAPPERS:
            command = parts[-1]
        else:
            command = " ".join(parts)
    if not isinstance(command, str) or not command.strip():
        return []
    lexer = shlex.shlex(command, posix=False, punctuation_chars="|;&")
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return []


def _unquote(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
        return tok[1:-1]
    return tok


def _int_or_zero(raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        return 0


def _shell_read_args(cmd: str, args: list[str], piped: bool) -> dict[str, Any] | None:
    head_like = cmd in ("head", "tail")
    path = ""
    limit = _SHELL_DEFAULT_HEAD_LINES if head_like else 0
    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        nxt = _unquote(args[i + 1]) if i + 1 < len(args) else ""
        if low in _SHELL_PS_LIMIT_FLAGS or (head_like and low in _SHELL_POSIX_LIMIT_FLAGS):
            limit = _int_or_zero(nxt)
            i += 2
            continue
        if head_like and low.startswith("--lines="):
            limit = _int_or_zero(tok.split("=", 1)[1])
        elif head_like and low.startswith("-") and low[1:].isdigit():
            limit = _int_or_zero(low[1:])
        elif low in _SHELL_READ_PATH_FLAGS:
            path = path or nxt
            i += 2
            continue
        elif low in _SHELL_READ_VALUE_FLAGS:
            i += 2
            continue
        elif not tok.startswith("-") and not path:
            path = _unquote(tok)
        i += 1
    if not path:
        return None
    # A piped read is already filtered downstream (head, Select-Object, grep): treat as narrow.
    return {"path": path, "limit": 1 if piped and not limit else limit}


def _shell_grep_args(cmd: str, args: list[str]) -> dict[str, Any] | None:
    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        if cmd == "findstr" and low.startswith("/c:"):
            return {"pattern": _unquote(tok[3:])}
        if low in _SHELL_GREP_PATTERN_FLAGS:
            return {"pattern": _unquote(args[i + 1])} if i + 1 < len(args) else None
        if tok in _SHELL_GREP_VALUE_FLAGS or low in _SHELL_GREP_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-") or (cmd == "findstr" and tok.startswith("/")):
            i += 1
            continue
        return {"pattern": _unquote(tok)}
    return None


def shell_command_as_read_or_grep(command: Any) -> tuple[str, dict[str, Any]] | None:
    """Classify a shell command's first stage as a file read or a content search.

    Returns ("read", {"path", "limit"}) or ("grep", {"pattern"}) so the graph-first guard can
    treat `cat`/`Get-Content`/`rg`/`Select-String` like the Read and Grep tools; else None.
    """
    tokens = _shell_tokens(command)
    stage: list[str] = []
    piped = False
    for tok in tokens:
        if tok in _SHELL_SEPARATORS:
            piped = tok == "|"
            break
        stage.append(tok)
    if not stage:
        return None
    cmd = os.path.basename(_unquote(stage[0])).lower().removesuffix(".exe")
    args = stage[1:]
    if cmd == "git" and args and args[0].lower() == "grep":
        cmd, args = "grep", args[1:]
    if cmd in _SHELL_READ_CMDS:
        read_args = _shell_read_args(cmd, args, piped)
        return ("read", read_args) if read_args else None
    if cmd in _SHELL_GREP_CMDS:
        grep_args = _shell_grep_args(cmd, args)
        return ("grep", grep_args) if grep_args else None
    return None


def _hook_specific_edited_paths(tool_name: str, args: dict[str, Any], base_dir: str | None) -> tuple[str, ...]:
    if tool_name.strip().lower() == "apply_patch":
        patch = args.get("command") or args.get("input") or args.get("patch") or ""
        if isinstance(patch, list):
            patch = "\n".join(str(p) for p in patch)
        found = _PATCH_PATH_RX.findall(patch) if isinstance(patch, str) else []
        return _extract_paths_from_tool_args(tool_name, {"paths": found}, base_dir)
    merged = dict(args)
    if isinstance(args.get("notebook_path"), str) and "path" not in merged:
        merged["path"] = args["notebook_path"]
    return _extract_paths_from_tool_args(tool_name, merged, base_dir)


def parse_hook_specific_input(host: HostKind, raw_stdin: str, raw_event: str) -> NormalizedHookEvent:
    """Parse Claude Code / Codex hook stdin (session_id, cwd, tool_name, tool_input, prompt)."""
    payload = _safe_json_loads(raw_stdin)
    cwd = _first_nonempty([payload.get("cwd")])
    conv_id = _first_nonempty([payload.get("session_id")]) or "default"
    tool_name = str(payload.get("tool_name") or "")
    tool_args_raw = payload.get("tool_input")
    tool_args = tool_args_raw if isinstance(tool_args_raw, dict) else {}
    raw_prompt = str(payload.get("prompt") or "")
    event_name = raw_event.strip() or str(payload.get("hook_event_name") or "")

    ev_norm = event_name.lower()
    kind: EventKind = "noop"
    edited: tuple[str, ...] = ()
    if ev_norm in ("sessionstart", "session_start"):
        kind = "session_start"
    elif ev_norm in ("userpromptsubmit", "turn_start"):
        kind = "turn_start"
    elif ev_norm in ("pretooluse", "tool_guard"):
        kind = "tool_guard"
        if tool_name.strip().lower() == "bash":
            classified = shell_command_as_read_or_grep(tool_args.get("command"))
            if classified:
                tool_name, tool_args = classified
    elif ev_norm in ("posttooluse", "file_edit"):
        tlow = tool_name.strip().lower()
        if tlow in _HOOK_SPECIFIC_EDIT_TOOLS or "local_execute" in tlow or "local_agent" in tlow:
            kind = "file_edit"
            edited = _hook_specific_edited_paths(tool_name, tool_args, cwd)
        else:
            kind = "tool_observe"

    return NormalizedHookEvent(
        host=host,
        kind=kind,
        raw_event=event_name,
        conversation_id=conv_id,
        workspace_root=cwd,
        cwd=cwd,
        invocation_num=0,
        tool_name=tool_name,
        tool_args=tool_args,
        edited_paths=edited,
        tool_error="",
        raw_prompt=raw_prompt,
    )


def encode_hook_specific_output(event: NormalizedHookEvent, decision: HookDecision) -> dict[str, Any]:
    """Claude Code / Codex output. Allow is `{}` so the host's own permission flow still runs."""
    if event.kind == "tool_guard":
        if decision.kind == "deny" and decision.reason:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": decision.reason,
                }
            }
        return {}
    if event.kind in _HOOK_SPECIFIC_EVENT_NAMES and decision.kind in ("inject_seed", "inject_delta") and decision.text:
        return {
            "hookSpecificOutput": {
                "hookEventName": _HOOK_SPECIFIC_EVENT_NAMES[event.kind],
                "additionalContext": decision.text,
            }
        }
    return {}


def parse_input(host: HostKind, raw_stdin: str, raw_event: str) -> NormalizedHookEvent:
    if host == "cursor":
        return parse_cursor_input(raw_stdin, raw_event)
    if host in _HOOK_SPECIFIC_HOSTS:
        return parse_hook_specific_input(host, raw_stdin, raw_event)
    return parse_antigravity_input(raw_stdin, raw_event)


def encode_output(
    host: HostKind,
    event: NormalizedHookEvent,
    decision: HookDecision,
    config: AutoConfig,
) -> dict[str, Any]:
    if host == "cursor":
        return encode_cursor_output(event, decision, config)
    if host in _HOOK_SPECIFIC_HOSTS:
        return encode_hook_specific_output(event, decision)
    return encode_antigravity_output(event, decision)


def fail_open_payload(host: HostKind, raw_event: str) -> dict[str, Any]:
    if host in _HOOK_SPECIFIC_HOSTS:
        return {}
    ev_norm = raw_event.strip().lower()
    if ev_norm in ("pretooluse", "tool_guard"):
        return {"permission": "allow"} if host == "cursor" else {"decision": "allow"}
    if host == "cursor" and ev_norm in ("beforesubmitprompt", "turn_start"):
        return {"continue": True}
    return {}
