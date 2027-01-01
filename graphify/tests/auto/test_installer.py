from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from graphify.auto.config import is_windows_store_python, resolve_real_python
from graphify.auto.installer import HOOK_MARKER, auto_status, install_auto, uninstall_auto
from graphify.auto.worker import main as worker_main


def test_installer_idempotent_non_destructive_and_reversible(tmp_path):
    fake_home = tmp_path / "home"
    ag_migrated = fake_home / ".gemini" / "config" / "plugins" / "migrated-settings"
    (ag_migrated / "rules").mkdir(parents=True)
    (ag_migrated / "rules" / "graphify.md").write_text("# legacy graphify rule\n", encoding="utf-8")
    (ag_migrated / "hooks.json").write_text(json.dumps({"local-aide-read-guard": {"PreToolUse": []}}), encoding="utf-8")

    # Copy real ~/.cursor/hooks.json if present, else synthesize one with local-aide hooks
    cursor_dir = fake_home / ".cursor"
    (cursor_dir / "rules").mkdir(parents=True)
    (cursor_dir / "rules" / "graphify.mdc").write_text("# legacy cursor rule\n", encoding="utf-8")
    real_cursor_hooks = Path.home() / ".cursor" / "hooks.json"
    if real_cursor_hooks.is_file():
        original_cursor_text = real_cursor_hooks.read_text(encoding="utf-8")
    else:
        original_cursor_text = json.dumps(
            {
                "version": 1,
                "hooks": {
                    "beforeSubmitPrompt": [{"command": "node local-aide.mjs", "timeout": 3}],
                    "preToolUse": [{"command": "node guard-read.mjs", "matcher": "^Read$", "timeout": 5}],
                },
            },
            indent=2,
        )
    (cursor_dir / "hooks.json").write_text(original_cursor_text, encoding="utf-8")
    original_cursor_obj = json.loads(original_cursor_text)

    # First install with --cleanup-legacy
    res1 = install_auto(
        targets=("antigravity", "cursor"),
        cleanup_legacy=True,
        home_dir=fake_home,
        python_exe=sys.executable,
    )
    assert not is_windows_store_python(res1["python"])

    # Verify Antigravity plugin structure per plugins.md
    pdir = fake_home / ".gemini" / "config" / "plugins" / "auto-graphify"
    assert (pdir / "plugin.json").is_file()
    assert (pdir / "hooks.json").is_file()
    assert (pdir / "rules" / "AGENTS.md").is_file()
    assert (pdir / "skills" / "auto-graphify" / "SKILL.md").is_file()
    assert not (pdir / "mcp_config.json").exists(), "Must omit default MCP server"

    ag_hooks = json.loads((pdir / "hooks.json").read_text(encoding="utf-8"))
    assert set(ag_hooks.keys()) == {"auto-graphify"}
    assert "SessionStart" in ag_hooks["auto-graphify"]
    assert "PreInvocation" in ag_hooks["auto-graphify"]
    assert "PreToolUse" in ag_hooks["auto-graphify"]
    assert "PostToolUse" in ag_hooks["auto-graphify"]

    # Legacy rules archived, migrated-settings/hooks.json untouched
    assert not (ag_migrated / "rules" / "graphify.md").exists()
    assert (ag_migrated / "rules" / "graphify.md.disabled.bak").is_file()
    assert not (cursor_dir / "rules" / "graphify.mdc").exists()
    assert (cursor_dir / "rules" / "graphify.mdc.disabled.bak").is_file()
    assert json.loads((ag_migrated / "hooks.json").read_text(encoding="utf-8")) == {
        "local-aide-read-guard": {"PreToolUse": []}
    }

    # Cursor hooks preserved all original entries byte-for-byte
    cur_after_1 = json.loads((cursor_dir / "hooks.json").read_text(encoding="utf-8"))
    for ev_name, orig_list in original_cursor_obj.get("hooks", {}).items():
        merged_list = cur_after_1["hooks"][ev_name]
        preserved = [e for e in merged_list if HOOK_MARKER not in str(e.get("command", ""))]
        assert preserved == orig_list

    # Idempotent second install -> zero duplicate entries
    install_auto(
        targets=("antigravity", "cursor"),
        cleanup_legacy=True,
        home_dir=fake_home,
        python_exe=sys.executable,
    )
    cur_after_2 = json.loads((cursor_dir / "hooks.json").read_text(encoding="utf-8"))
    assert cur_after_2 == cur_after_1

    st = auto_status(tmp_path, home_dir=fake_home)
    assert st["antigravity_installed"] is True
    assert st["antigravity_rule_present"] is True
    assert st["cursor_hooks_managed"] == 5
    assert st["cursor_rule_present"] is True
    assert st["legacy_antigravity_rule_active"] is False
    assert st["legacy_cursor_rule_active"] is False

    # Clean reversible uninstall restores legacy rules and original Cursor hooks
    uninstall_auto(targets=("antigravity", "cursor"), home_dir=fake_home)
    assert not pdir.exists()
    assert (ag_migrated / "rules" / "graphify.md").is_file()
    assert (cursor_dir / "rules" / "graphify.mdc").is_file()
    assert not (cursor_dir / "rules" / "auto-graphify.mdc").exists()
    cur_after_un = json.loads((cursor_dir / "hooks.json").read_text(encoding="utf-8"))
    assert cur_after_un == original_cursor_obj


def test_resolve_real_python_keeps_venv_interpreter():
    resolved = resolve_real_python()
    assert resolved == sys.executable or Path(resolved).resolve() == Path(sys.executable).resolve()
    # Following a POSIX venv symlink would drop site-packages and break worker imports.
    probe = subprocess.run(
        [resolved, "-c", "import graphify, networkx, sys; print(sys.prefix)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert Path(probe.stdout.strip()).resolve() == Path(sys.prefix).resolve()


def test_worker_main_returns_nonzero_when_rebuild_fails(monkeypatch):
    monkeypatch.setattr("graphify.auto.worker.run_worker", lambda *args, **kwargs: False)
    assert worker_main(["--root", ".", "--blocking"]) == 1
