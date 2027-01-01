from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from graphify.auto.config import format_hook_command, read_json_resilient
from graphify.auto.models import estimate_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
FASTPATH = REPO_ROOT / "graphify" / "auto" / "hook_fastpath.py"


def _run_hook(host: str, event: str, payload: dict, env: dict[str, str]) -> dict:
    args = f"--host {host} --event {event} --auto-graphify-hook"
    cmdline = format_hook_command(sys.executable, str(FASTPATH), args)
    if os.name == "nt":
        res = subprocess.run(
            f"cmd /c {cmdline}",
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
    else:
        res = subprocess.run(
            ["sh", "-c", cmdline],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
    return json.loads(res.stdout.strip())


def _wait_for_revision(out_dir: Path, min_rev: int, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = read_json_resilient(out_dir / "auto_state.json")
        if st and int(st.get("revision") or 0) >= min_rev:
            return st
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for revision >= {min_rev}")


def test_e2e_multiconversation_and_existing_chat_and_enforcement_guard(tmp_path):
    repo = tmp_path / "app_repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='app'\n", encoding="utf-8")

    # Make net-token-positive >=200-line Python files in a >=8-file repo so NetTokenGate activates
    big_lines = [
        "def authenticate_user(token):",
        "    return verify_token(token)",
        "",
        "def verify_token(token):",
        "    return bool(token)",
        "",
    ]
    for i in range(210):
        big_lines.append(f"# auth verification audit comment padding line {i} for realistic token volume")
    big_lines.extend(["", "def refresh_session(uid):", "    return authenticate_user(uid)", ""])
    (repo / "auth.py").write_text("\n".join(big_lines), encoding="utf-8")
    (repo / "billing.py").write_text(
        "\n".join(
            [
                '"""Billing charge processor and ledger settlement helpers."""',
                "def charge_card(amount):",
                "    return amount",
            ]
            + [f"# billing ledger settlement padding line {i} for net-positive token volume" for i in range(215)]
        ),
        encoding="utf-8",
    )
    (repo / "small_util.py").write_text(
        "\n".join(["def helper_small():", "    return 1"] + [f"# pad {i}" for i in range(88)]),
        encoding="utf-8",
    )
    for idx in range(5):
        (repo / f"svc_{idx}.py").write_text(
            f"def service_op_{idx}(x):\n    return x + {idx}\n",
            encoding="utf-8",
        )

    env = dict(os.environ)
    env["GRAPHIFY_AUTO_HOME"] = str(tmp_path / "auto_home")
    env["GRAPHIFY_AUTO_ALLOW_ROOTS"] = str(tmp_path)

    # 1. Session A SessionStart -> cold build + compact seed (<=1500 tokens)
    out_a1 = _run_hook(
        "antigravity",
        "SessionStart",
        {"conversationId": "conv-A", "workspacePaths": [str(repo)], "cwd": str(repo)},
        env,
    )
    if not out_a1:
        # Cold build may exceed 2500ms on slow CI; wait for worker and verify Turn 1 picks up seed
        _wait_for_revision(repo / "graphify-out", 1)
        out_a1 = _run_hook(
            "antigravity",
            "PreInvocation",
            {"conversationId": "conv-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
            env,
        )
    assert "injectSteps" in out_a1
    seed_text = out_a1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert estimate_tokens(seed_text) <= 1500
    assert "Auto-Graphify Map" in seed_text

    # 2. Session A Turn 2 unchanged -> 0 tokens ({})
    out_a2 = _run_hook(
        "antigravity",
        "PreInvocation",
        {"conversationId": "conv-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
        env,
    )
    assert out_a2 == {}

    # 3. Session A mid-turn invocationNum=1 -> {} immediately
    out_mid = _run_hook(
        "antigravity",
        "PreInvocation",
        {"conversationId": "conv-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 1},
        env,
    )
    assert out_mid == {}

    # 4. Existing/current chat (conv-EXISTING) that NEVER got SessionStart -> receives seed on its next PreInvocation(0)!
    out_existing = _run_hook(
        "antigravity",
        "PreInvocation",
        {"conversationId": "conv-EXISTING", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
        env,
    )
    assert "injectSteps" in out_existing
    assert "Auto-Graphify Map" in out_existing["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 5. Polished Exploration Guard on Session A:
    # 5a. Narrow line range read -> always allowed
    g_narrow = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "read_file", "args": {"Path": str(repo / "auth.py"), "StartLine": 1, "EndLine": 30}},
        },
        env,
    )
    assert g_narrow == {"decision": "allow"}

    # 5a-2. Small file (<=100 lines) cleanly passes through under NetTokenGate
    g_small = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "read_file", "args": {"Path": str(repo / "small_util.py")}},
        },
        env,
    )
    assert g_small == {"decision": "allow"}

    # 5b. 1st untargeted full-file read without consulting graph -> immediately denied WITH exact symbol:line outline!
    g_first = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "read_file", "args": {"Path": str(repo / "billing.py")}},
        },
        env,
    )
    assert g_first["decision"] == "deny"
    assert "charge_card" in g_first["reason"]
    assert "StartLine/EndLine" in g_first["reason"]

    # 5c. Anti-loop guarantee: retrying the exact same blocked read passes so agent never traps
    g_retry = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "read_file", "args": {"Path": str(repo / "billing.py")}},
        },
        env,
    )
    assert g_retry == {"decision": "allow"}

    # 5e. Blind symbol grep -> denied WITH exact file:line matches from symbol index!
    g_grep = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "grep_search", "args": {"Query": "authenticate_user"}},
        },
        env,
    )
    assert g_grep["decision"] == "deny"
    assert "auth.py:1" in g_grep["reason"]

    # 5f. Once agent runs graphify CLI (PostToolUse observe), subsequent grep/read is allowed
    _run_hook(
        "antigravity",
        "PostToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "run_command", "args": {"CommandLine": "python -m graphify callers authenticate_user"}},
        },
        env,
    )
    g_after_query = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "grep_search", "args": {"Query": "refresh_session"}},
        },
        env,
    )
    assert g_after_query == {"decision": "allow"}

    # 6. PostToolUse file edit -> returns {} quickly, detached worker updates shared graph to rev 2
    time.sleep(0.05)
    (repo / "auth.py").write_text(
        "\n".join(big_lines + ["def revoke_session(uid):", "    return uid", ""]),
        encoding="utf-8",
    )
    out_edit = _run_hook(
        "antigravity",
        "PostToolUse",
        {
            "conversationId": "conv-A",
            "cwd": str(repo),
            "toolCall": {"name": "edit_file", "args": {"Path": str(repo / "auth.py")}},
        },
        env,
    )
    assert out_edit == {}
    _wait_for_revision(repo / "graphify-out", 2)

    # 7. Session A next PreInvocation(0) -> emits compact delta (<=300 tokens) mentioning revoke_session
    out_delta = _run_hook(
        "antigravity",
        "PreInvocation",
        {"conversationId": "conv-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
        env,
    )
    assert "injectSteps" in out_delta
    delta_text = out_delta["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert estimate_tokens(delta_text) <= 300
    assert "revoke_session" in delta_text

    # 8. Session B (new Cursor conversation on same repo) -> reuses shared graph immediately with rev 2 seed
    out_cursor_ss = _run_hook(
        "cursor",
        "sessionStart",
        {"conversation_id": "cur-B", "workspace_roots": [str(repo)]},
        env,
    )
    assert "additional_context" in out_cursor_ss
    assert "rev=2" in out_cursor_ss["additional_context"]

    # 9. Cursor beforeSubmitPrompt strictly returns {"continue": true}
    out_cursor_bsp = _run_hook(
        "cursor",
        "beforeSubmitPrompt",
        {"conversation_id": "cur-B", "workspace_roots": [str(repo)], "prompt": "check auth"},
        env,
    )
    assert out_cursor_bsp == {"continue": True}

    # 10. Malformed stdin fails open with exit 0
    bad = subprocess.run(
        [sys.executable, "-S", str(FASTPATH), "--host", "antigravity", "--event", "PreInvocation"],
        input="{not valid json",
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=True,
    )
    assert json.loads(bad.stdout.strip()) == {}

    bad_inv = subprocess.run(
        [sys.executable, "-S", str(FASTPATH), "--host", "antigravity", "--event", "PreInvocation"],
        input=json.dumps({"conversationId": "bad-inv", "invocationNum": "nope", "cwd": str(repo)}),
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=True,
    )
    assert bad_inv.returncode == 0
    json.loads(bad_inv.stdout.strip() or "{}")
