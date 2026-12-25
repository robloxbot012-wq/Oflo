from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from graphify.auto.config import read_json_resilient

REPO_ROOT = Path(__file__).resolve().parents[2]
FASTPATH = REPO_ROOT / "graphify" / "auto" / "hook_fastpath.py"


def _run_hook(host: str, event: str, payload: dict, env: dict[str, str]) -> dict:
    res = subprocess.run(
        [sys.executable, "-S", str(FASTPATH), "--host", host, "--event", event, "--auto-graphify-hook"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=True,
    )
    return json.loads(res.stdout.strip())


def _claim_delta(workspace: Path, env: dict[str, str]) -> str:
    res = subprocess.run(
        [sys.executable, "-S", "-m", "graphify", "auto", "delta", "--workspace", str(workspace), "--host", "cursor"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=15,
        check=True,
    )
    return res.stdout.strip()


def _wait_for_revision(out_dir: Path, min_rev: int, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = read_json_resilient(out_dir / "auto_state.json")
        if st and int(st.get("revision") or 0) >= min_rev:
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for revision >= {min_rev}")


def _make_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    repo = tmp_path / "app_repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='app'\n", encoding="utf-8")
    auth = ["def authenticate_user(token):", "    return verify_token(token)", "", "def verify_token(token):", "    return bool(token)", ""]
    auth += [f"# auth verification audit comment padding line {i} for realistic token volume" for i in range(210)]
    (repo / "auth.py").write_text("\n".join(auth), encoding="utf-8")
    billing = [
        '"""Billing charge processor and ledger settlement helpers."""',
        "def charge_card(amount):",
        "    return amount",
    ] + [f"# billing ledger settlement padding line {i} for net-positive token volume" for i in range(215)]
    (repo / "billing.py").write_text("\n".join(billing), encoding="utf-8")
    small = ["def small_helper():", "    return 1"] + [f"# pad {i}" for i in range(88)]
    (repo / "small_util.py").write_text("\n".join(small), encoding="utf-8")
    for idx in range(5):
        (repo / f"svc_{idx}.py").write_text(f"def service_op_{idx}(x):\n    return x + {idx}\n", encoding="utf-8")
    env = dict(os.environ)
    env["GRAPHIFY_AUTO_HOME"] = str(tmp_path / "auto_home")
    env["GRAPHIFY_AUTO_ALLOW_ROOTS"] = str(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return repo, env


def _seed(host: str, repo: Path, env: dict[str, str]) -> dict:
    out = _run_hook(host, "SessionStart", {"session_id": f"{host}-1", "cwd": str(repo), "source": "startup"}, env)
    if not out:
        # Cold build can exceed the SessionStart wait; the next prompt then carries the late seed.
        _wait_for_revision(repo / "graphify-out", 1)
        out = _run_hook(host, "UserPromptSubmit", {"session_id": f"{host}-1", "cwd": str(repo), "prompt": "hi"}, env)
    return out


def test_claude_seed_guard_and_delta_over_hook_specific_output(tmp_path):
    repo, env = _make_repo(tmp_path)
    seeded = _seed("claude", repo, env)
    assert "Auto-Graphify Map" in seeded["hookSpecificOutput"]["additionalContext"]

    def read(path: Path) -> dict:
        return _run_hook("claude", "PreToolUse", {"session_id": "claude-1", "cwd": str(repo), "tool_name": "Read", "tool_input": {"file_path": str(path)}}, env)

    # Small file (<=100 lines) cleanly passes through under NetTokenGate
    assert read(repo / "small_util.py") == {}

    denied = read(repo / "billing.py")["hookSpecificOutput"]
    assert denied["permissionDecision"] == "deny"
    assert "charge_card" in denied["permissionDecisionReason"]
    assert "offset/limit" in denied["permissionDecisionReason"]
    # Anti-loop retry passes
    assert read(repo / "billing.py") == {}

    (repo / "auth.py").write_text((repo / "auth.py").read_text(encoding="utf-8") + "\ndef revoke_session(uid):\n    return uid\n", encoding="utf-8")
    edited = _run_hook("claude", "PostToolUse", {"session_id": "claude-1", "cwd": str(repo), "tool_name": "Edit", "tool_input": {"file_path": str(repo / "auth.py")}, "tool_response": {}}, env)
    assert edited == {}
    _wait_for_revision(repo / "graphify-out", 2)
    delta = _run_hook("claude", "UserPromptSubmit", {"session_id": "claude-1", "cwd": str(repo), "prompt": "next"}, env)
    assert delta["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "revoke_session" in delta["hookSpecificOutput"]["additionalContext"]


def test_codex_bash_reads_and_greps_hit_the_graph_first_guard(tmp_path):
    repo, env = _make_repo(tmp_path)
    assert "Auto-Graphify Map" in _seed("codex", repo, env)["hookSpecificOutput"]["additionalContext"]

    def bash(command: str) -> dict:
        return _run_hook("codex", "PreToolUse", {"session_id": "codex-1", "turn_id": "t1", "cwd": str(repo), "tool_name": "Bash", "tool_input": {"command": command}}, env)

    denied = bash("Get-Content billing.py")["hookSpecificOutput"]
    assert denied["permissionDecision"] == "deny"
    assert "sed -n" in denied["permissionDecisionReason"]
    grep = bash("rg -n authenticate_user")["hookSpecificOutput"]
    assert grep["permissionDecision"] == "deny"
    assert "auth.py:1" in grep["permissionDecisionReason"]
    assert bash("git status --short") == {}


def test_cold_build_gate_and_no_workspace_path_fallback(tmp_path):
    repo, env = _make_repo(tmp_path)
    # 1. Cold-build gate: reading code before graph.json exists MUST deny with blocking worker command,
    # even when cwd is outside the repo (no-workspace session fallback via target file path!)
    outside_cwd = tmp_path / "unrelated_brain"
    outside_cwd.mkdir()
    cold_deny = _run_hook(
        "antigravity",
        "PreToolUse",
        {
            "conversationId": "cold-1",
            "cwd": str(outside_cwd),
            "toolCall": {"name": "read_file", "args": {"Path": str(repo / "billing.py")}},
        },
        env,
    )
    assert cold_deny["decision"] == "deny"
    assert "graphify.auto.worker" in cold_deny["reason"]
    assert "--blocking" in cold_deny["reason"]
    # Background worker was spawned by the cold gate; wait for it to finish
    _wait_for_revision(repo / "graphify-out", 1)

    # 2. Body-only edit via PostToolUse with outside cwd resolves repo & refreshes checked_at WITHOUT bumping revision
    st1 = read_json_resilient(repo / "graphify-out" / "auto_state.json")
    assert st1 is not None and st1["revision"] == 1
    prev_checked = float(st1.get("checked_at") or 0.0)
    time.sleep(0.05)
    (repo / "auth.py").write_text((repo / "auth.py").read_text(encoding="utf-8") + "\n# body tweak\n", encoding="utf-8")
    _run_hook(
        "antigravity",
        "PostToolUse",
        {
            "conversationId": "cold-1",
            "cwd": str(outside_cwd),
            "toolCall": {"name": "edit_file", "args": {"Path": str(repo / "auth.py")}},
        },
        env,
    )
    deadline = time.monotonic() + 15.0
    st_body = None
    while time.monotonic() < deadline:
        cand = read_json_resilient(repo / "graphify-out" / "auto_state.json")
        if cand and float(cand.get("checked_at") or 0.0) > prev_checked:
            st_body = cand
            break
        time.sleep(0.05)
    assert st_body is not None, "worker did not refresh auto_state.json after body-only edit"
    assert st_body["revision"] == 1, "body-only edit must not bump revision or inject empty delta"

    # 3. Structural edit via PostToolUse with outside cwd resolves repo via edited_paths & bumps revision to 2
    time.sleep(0.05)
    (repo / "auth.py").write_text(
        (repo / "auth.py").read_text(encoding="utf-8") + "\ndef rotate_key(uid):\n    return uid\n",
        encoding="utf-8",
    )
    _run_hook(
        "antigravity",
        "PostToolUse",
        {
            "conversationId": "cold-1",
            "cwd": str(outside_cwd),
            "toolCall": {"name": "edit_file", "args": {"Path": str(repo / "auth.py")}},
        },
        env,
    )
    _wait_for_revision(repo / "graphify-out", 2)
    st2 = read_json_resilient(repo / "graphify-out" / "auto_state.json")
    assert st2 is not None and "auth.py" in st2["revisions"][-1]["changed_files"]
    assert any("rotate_key" in s for s in st2["revisions"][-1]["added_symbols"])


def test_cursor_turn_delta_is_claimable_once_by_turn_context(tmp_path):
    repo, env = _make_repo(tmp_path)
    ss = _run_hook("cursor", "sessionStart", {"conversation_id": "cur-1", "workspace_roots": [str(repo)]}, env)
    if not ss:
        _wait_for_revision(repo / "graphify-out", 1)
        ss = _run_hook("cursor", "sessionStart", {"conversation_id": "cur-1", "workspace_roots": [str(repo)]}, env)
    assert "additional_context" in ss
    assert _claim_delta(repo, env) == ""

    (repo / "auth.py").write_text((repo / "auth.py").read_text(encoding="utf-8") + "\ndef revoke_session(uid):\n    return uid\n", encoding="utf-8")
    _run_hook("cursor", "afterFileEdit", {"conversation_id": "cur-1", "workspace_roots": [str(repo)], "file_path": str(repo / "auth.py")}, env)
    _wait_for_revision(repo / "graphify-out", 2)

    bsp = _run_hook("cursor", "beforeSubmitPrompt", {"conversation_id": "cur-1", "workspace_roots": [str(repo)], "prompt": "next"}, env)
    assert bsp == {"continue": True}
    claimed = _claim_delta(repo, env)
    assert "revoke_session" in claimed
    assert _claim_delta(repo, env) == ""

    # Also verify the standalone fastpath delta CLI works under `python -S` with no PYTHONPATH and cwd=repo.
    (repo / "billing.py").write_text((repo / "billing.py").read_text(encoding="utf-8") + "\ndef refund_card(amount):\n    return -amount\n", encoding="utf-8")
    _run_hook("cursor", "afterFileEdit", {"conversation_id": "cur-1", "workspace_roots": [str(repo)], "file_path": str(repo / "billing.py")}, env)
    _wait_for_revision(repo / "graphify-out", 3)
    assert _run_hook("cursor", "beforeSubmitPrompt", {"conversation_id": "cur-1", "workspace_roots": [str(repo)], "prompt": "refund"}, env) == {"continue": True}

    clean_env = {k: v for k, v in env.items() if k.upper() != "PYTHONPATH"}
    first = subprocess.run(
        [sys.executable, "-S", str(FASTPATH), "delta", "--workspace", str(repo), "--host", "cursor"],
        capture_output=True,
        text=True,
        env=clean_env,
        cwd=str(repo),
        timeout=15,
        check=True,
    )
    assert "refund_card" in first.stdout.strip()
    second = subprocess.run(
        [sys.executable, "-S", str(FASTPATH), "delta", "--workspace", str(repo), "--host", "cursor"],
        capture_output=True,
        text=True,
        env=clean_env,
        cwd=str(repo),
        timeout=15,
        check=True,
    )
    assert second.stdout == ""
