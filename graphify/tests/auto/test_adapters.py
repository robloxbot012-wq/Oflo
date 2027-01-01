from __future__ import annotations

import json

from graphify.auto.adapters import encode_output, fail_open_payload, parse_input
from graphify.auto.models import AutoConfig, HookDecision


def test_antigravity_strict_protojson_contracts():
    cfg = AutoConfig()

    ev_ss = parse_input(
        "antigravity",
        json.dumps({"conversationId": "c1", "workspacePaths": ["C:/repo"], "cwd": "C:/repo"}),
        "SessionStart",
    )
    out_ss = encode_output("antigravity", ev_ss, HookDecision(kind="inject_seed", text="SEED"), cfg)
    assert set(out_ss.keys()) == {"injectSteps"}
    assert out_ss["injectSteps"] == [{"systemMessage": {"systemMessage": "SEED"}}]

    ev_pi = parse_input(
        "antigravity",
        json.dumps({"conversationId": "c1", "invocationNum": 3, "cwd": "C:/repo"}),
        "PreInvocation",
    )
    assert ev_pi.invocation_num == 3
    ev_pi_bad = parse_input(
        "antigravity",
        json.dumps({"conversationId": "c1", "invocationNum": "nope", "cwd": "C:/repo"}),
        "PreInvocation",
    )
    assert ev_pi_bad.invocation_num == 0
    assert encode_output("antigravity", ev_pi, HookDecision(kind="noop"), cfg) == {}

    ev_post = parse_input(
        "antigravity",
        json.dumps(
            {
                "conversationId": "c1",
                "cwd": "C:/repo",
                "toolCall": {
                    "name": "mcp_migrated-settings_local-aide_local_execute",
                    "args": {"mode": "edit_file", "path": "src/a.py"},
                },
            }
        ),
        "PostToolUse",
    )
    assert ev_post.kind == "file_edit"
    assert any(p.replace("\\", "/").endswith("src/a.py") for p in ev_post.edited_paths)
    assert encode_output("antigravity", ev_post, HookDecision(kind="noop"), cfg) == {}

    ev_pre = parse_input(
        "antigravity",
        json.dumps(
            {
                "conversationId": "c1",
                "cwd": "C:/repo",
                "toolCall": {"name": "read_file", "args": {"Path": "C:/repo/src/a.py"}},
            }
        ),
        "PreToolUse",
    )
    assert encode_output("antigravity", ev_pre, HookDecision(kind="noop"), cfg) == {"decision": "allow"}
    deny_out = encode_output("antigravity", ev_pre, HookDecision(kind="deny", reason="use outline"), cfg)
    assert deny_out == {"decision": "deny", "reason": "use outline"}


def test_cursor_strict_contracts():
    cfg = AutoConfig()

    ev_ss = parse_input(
        "cursor",
        json.dumps({"conversation_id": "cur1", "workspace_roots": ["C:/repo"]}),
        "sessionStart",
    )
    assert encode_output("cursor", ev_ss, HookDecision(kind="inject_seed", text="SEED"), cfg) == {
        "additional_context": "SEED"
    }

    ev_bsp = parse_input(
        "cursor",
        json.dumps({"conversation_id": "cur1", "workspace_roots": ["C:/repo"], "prompt": "hi"}),
        "beforeSubmitPrompt",
    )
    # Must strictly emit ONLY {"continue": true} by default (never unsupported additional_context)
    out_bsp = encode_output("cursor", ev_bsp, HookDecision(kind="inject_delta", text="DELTA"), cfg)
    assert out_bsp == {"continue": True}

    ev_pre = parse_input(
        "cursor",
        json.dumps({"conversation_id": "cur1", "workspace_roots": ["C:/repo"], "tool_name": "Read", "tool_input": {"path": "a.py"}}),
        "preToolUse",
    )
    assert encode_output("cursor", ev_pre, HookDecision(kind="noop"), cfg) == {"permission": "allow"}
    assert encode_output("cursor", ev_pre, HookDecision(kind="deny", reason="outline"), cfg) == {
        "permission": "deny",
        "agent_message": "outline",
        "user_message": "outline",
    }

    assert fail_open_payload("cursor", "beforeSubmitPrompt") == {"continue": True}
    assert fail_open_payload("antigravity", "PreInvocation") == {}
    assert fail_open_payload("antigravity", "PreToolUse") == {"decision": "allow"}
