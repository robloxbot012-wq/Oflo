from __future__ import annotations

import json
import os

import pytest

from graphify.auto.adapters import (
    encode_output,
    fail_open_payload,
    parse_input,
    shell_command_as_read_or_grep,
)
from graphify.auto.config import write_json_atomic_stdlib
from graphify.auto.models import AutoConfig, HookDecision, SessionCursor, parse_host
from graphify.auto.pending_delta import consume_pending_delta, pending_delta_path, record_pending_delta

REPO = "C:/repo" if os.name == "nt" else "/repo"
HOSTS = ("claude", "codex")


def _payload(event: str, **extra) -> str:
    base = {"session_id": "s-1", "cwd": REPO, "hook_event_name": event, "permission_mode": "default"}
    base.update(extra)
    return json.dumps(base)


@pytest.mark.parametrize("host", HOSTS)
def test_session_start_and_prompt_submit_emit_additional_context(host):
    cfg = AutoConfig()
    ss = parse_input(host, _payload("SessionStart", source="startup"), "SessionStart")
    assert (ss.host, ss.kind, ss.conversation_id, ss.workspace_root) == (host, "session_start", "s-1", REPO)
    assert encode_output(host, ss, HookDecision(kind="inject_seed", text="SEED"), cfg) == {
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "SEED"}
    }

    ups = parse_input(host, _payload("UserPromptSubmit", prompt="fix auth"), "UserPromptSubmit")
    assert (ups.kind, ups.raw_prompt) == ("turn_start", "fix auth")
    assert encode_output(host, ups, HookDecision(kind="inject_delta", text="DELTA"), cfg) == {
        "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "DELTA"}
    }
    assert encode_output(host, ups, HookDecision(kind="noop"), cfg) == {}


@pytest.mark.parametrize("host", HOSTS)
def test_guard_deny_uses_permission_decision_and_allow_stays_silent(host):
    cfg = AutoConfig()
    ev = parse_input(host, _payload("PreToolUse", tool_name="Read", tool_input={"file_path": f"{REPO}/a.py"}), "PreToolUse")
    assert (ev.kind, ev.tool_name, ev.tool_args) == ("tool_guard", "Read", {"file_path": f"{REPO}/a.py"})
    assert encode_output(host, ev, HookDecision(kind="deny", reason="use the graph"), cfg) == {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "use the graph",
        }
    }
    # Never emit permissionDecision "allow": that would skip the host's own permission prompt.
    assert encode_output(host, ev, HookDecision(kind="noop"), cfg) == {}
    assert fail_open_payload(host, "PreToolUse") == {}
    assert fail_open_payload(host, "UserPromptSubmit") == {}


def test_codex_bash_cat_becomes_read_guard_event():
    ev = parse_input(
        "codex",
        _payload("PreToolUse", tool_name="Bash", tool_input={"command": "cat local-aide/scripts/hook-common.mjs"}),
        "PreToolUse",
    )
    assert (ev.kind, ev.tool_name, ev.tool_args) == (
        "tool_guard",
        "read",
        {"path": "local-aide/scripts/hook-common.mjs", "limit": 0},
    )


def test_codex_bash_rg_becomes_grep_guard_event_and_other_commands_pass_through():
    ev = parse_input("codex", _payload("PreToolUse", tool_name="Bash", tool_input={"command": "rg -n verify_token src"}), "PreToolUse")
    assert (ev.tool_name, ev.tool_args) == ("grep", {"pattern": "verify_token"})
    other = parse_input("codex", _payload("PreToolUse", tool_name="Bash", tool_input={"command": "git status --short"}), "PreToolUse")
    assert (other.kind, other.tool_name) == ("tool_guard", "Bash")


@pytest.mark.parametrize(
    "command,expected",
    [
        ("Get-Content -Path 'C:\\x y\\a.py' -TotalCount 40", ("read", {"path": "C:\\x y\\a.py", "limit": 40})),
        ("gc a.py | Select-Object -First 30", ("read", {"path": "a.py", "limit": 1})),
        ("head a.py", ("read", {"path": "a.py", "limit": 10})),
        ("cat -n a.py", ("read", {"path": "a.py", "limit": 0})),
        ("git grep -e charge_card", ("grep", {"pattern": "charge_card"})),
        ("Select-String -Path *.py -Pattern refresh_session", ("grep", {"pattern": "refresh_session"})),
        ("findstr /s /c:charge_card *.py", ("grep", {"pattern": "charge_card"})),
        ("rg \"foo|bar\" src", ("grep", {"pattern": "foo|bar"})),
        (["powershell.exe", "-Command", "Get-Content a.py"], ("read", {"path": "a.py", "limit": 0})),
        ("npm test", None),
        ("echo 'unbalanced", None),
    ],
)
def test_shell_command_classification(command, expected):
    assert shell_command_as_read_or_grep(command) == expected


def test_post_tool_edits_mark_paths_dirty_and_other_tools_are_observed():
    claude_edit = parse_input(
        "claude",
        _payload("PostToolUse", tool_name="Edit", tool_input={"file_path": f"{REPO}/src/a.py"}, tool_response={}),
        "PostToolUse",
    )
    assert (claude_edit.kind, claude_edit.edited_paths) == ("file_edit", (f"{REPO}/src/a.py",))

    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-x\n+y\n*** Add File: src/b.py\n+z\n*** End Patch\n"
    codex_patch = parse_input("codex", _payload("PostToolUse", tool_name="apply_patch", tool_input={"command": patch}), "PostToolUse")
    assert codex_patch.kind == "file_edit"
    assert codex_patch.edited_paths == (os.path.join(REPO, "src/a.py"), os.path.join(REPO, "src/b.py"))

    mcp_edit = parse_input(
        "codex",
        _payload("PostToolUse", tool_name="mcp__local-aide__local_execute", tool_input={"mode": "write_file", "path": "src/c.py"}),
        "PostToolUse",
    )
    assert mcp_edit.edited_paths == (os.path.join(REPO, "src/c.py"),)

    bash = parse_input("codex", _payload("PostToolUse", tool_name="Bash", tool_input={"command": "node --test"}, tool_response="ok"), "PostToolUse")
    assert (bash.kind, bash.tool_name, bash.tool_args) == ("tool_observe", "Bash", {"command": "node --test"})


def test_event_name_falls_back_to_payload_and_garbage_is_noop():
    ev = parse_input("claude", _payload("SessionStart"), "")
    assert ev.kind == "session_start"
    assert parse_input("codex", "{not json", "PreToolUse").conversation_id == "default"


def test_parse_host_and_cursor_round_trip_keep_new_hosts():
    assert [parse_host(h) for h in ("claude", "Codex", "cursor", "antigravity", "weird", None)] == [
        "claude", "codex", "cursor", "antigravity", "antigravity", "antigravity",
    ]
    cur = SessionCursor(schema_version=1, host="codex", conversation_id="c", project_id="p", repo_root=REPO)
    assert SessionCursor.from_dict(cur.to_dict()).host == "codex"


def test_pending_delta_is_claimed_exactly_once(tmp_path):
    repo = str(tmp_path)
    record_pending_delta(repo, "cursor", from_rev=2, to_rev=3, epoch_id="e1", epoch_mismatch=False)
    record_pending_delta(repo, "cursor", from_rev=3, to_rev=5, epoch_id="e1", epoch_mismatch=False)
    stored = json.loads(pending_delta_path(repo, "cursor").read_text(encoding="utf-8"))
    assert (stored["from_rev"], stored["to_rev"], stored["epoch_mismatch"]) == (2, 5, False)

    # The graph was rebuilt into a new epoch since the hook recorded the range -> resync note.
    write_json_atomic_stdlib(
        tmp_path / "graphify-out" / "auto_state.json",
        {"epoch_id": "e2", "revision": 5, "revisions": [], "stats": {"code_files": 4, "nodes": 9, "edges": 7}},
    )
    first = consume_pending_delta(repo, "cursor", budget=300)
    assert first.startswith("[Auto-Graphify Resync r2->r5]")
    assert "4 files, 9 nodes, 7 edges" in first
    assert consume_pending_delta(repo, "cursor", budget=300) == ""
    assert not pending_delta_path(repo, "cursor").exists()


def test_pending_delta_concurrent_records_merge_full_range(tmp_path):
    import threading

    repo = str(tmp_path)
    barrier = threading.Barrier(8)

    def _writer(start: int) -> None:
        barrier.wait()
        record_pending_delta(
            repo, "cursor", from_rev=start, to_rev=start + 1, epoch_id="e1", epoch_mismatch=False
        )

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stored = json.loads(pending_delta_path(repo, "cursor").read_text(encoding="utf-8"))
    assert stored["from_rev"] == 0
    assert stored["to_rev"] == 8
