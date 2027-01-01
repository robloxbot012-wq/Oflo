"""Regressions from the install-hook bug hunt."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from graphify.auto.installer import _parse_targets, cli_install_auto, install_auto, uninstall_auto
from graphify.hooks import _HOOK_MARKER, _install_hook, install as hook_install


def test_install_platform_antigravity_writes_rules_and_workflow(tmp_path, monkeypatch):
    from graphify.__main__ import main

    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", ["graphify", "install", "--platform", "antigravity"])
    with patch("graphify.__main__.Path.home", return_value=home), patch(
        "graphify.install.Path.home", return_value=home
    ):
        main()
    assert (home / ".gemini" / "config" / "skills" / "graphify" / "SKILL.md").exists()
    assert (project / ".agents" / "rules" / "graphify.md").exists()
    assert (project / ".agents" / "workflows" / "graphify.md").exists()


def test_install_auto_refuses_malformed_cursor_hooks(tmp_path):
    home = tmp_path / "home"
    cursor = home / ".cursor"
    cursor.mkdir(parents=True)
    hooks = cursor / "hooks.json"
    original = "{not json"
    hooks.write_text(original, encoding="utf-8")
    report = install_auto(targets=("cursor",), home_dir=home, python_exe=sys.executable)
    assert hooks.read_text(encoding="utf-8") == original
    assert any("malformed" in w for w in report["warnings"])
    assert not (cursor / "rules" / "auto-graphify.mdc").exists()


def test_uninstall_auto_removes_cursor_skill(tmp_path):
    home = tmp_path / "home"
    install_auto(targets=("cursor",), home_dir=home, python_exe=sys.executable)
    skill = home / ".cursor" / "skills" / "graphify" / "SKILL.md"
    assert skill.exists()
    uninstall_auto(targets=("cursor",), home_dir=home)
    assert not skill.exists()


def test_parse_targets_rejects_unknown_hosts():
    assert _parse_targets(["--targets", "nope"]) is None
    assert _parse_targets(["--targets", "cursor"]) == ("cursor",)
    assert _parse_targets([]) == ("antigravity", "cursor")


def test_cli_install_auto_unknown_targets_exits(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["graphify", "install-auto"])
    try:
        cli_install_auto(["--targets", "nope"])
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("expected SystemExit")


def test_append_makes_existing_hook_executable(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    hook = repo / ".git" / "hooks" / "post-commit"
    hook.write_text("#!/bin/sh\necho existing\n", encoding="utf-8")
    hook.chmod(0o644)
    hook_install(repo)
    assert hook.stat().st_mode & 0o111
    assert _HOOK_MARKER in hook.read_text(encoding="utf-8")
    assert "existing" in hook.read_text(encoding="utf-8")


def test_install_hook_chmod_on_append(tmp_path):
    hook = tmp_path / "post-commit"
    hook.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    hook.chmod(0o644)
    _install_hook(tmp_path, "post-commit", "# graphify-hook-start\ntrue\n# graphify-hook-end\n", _HOOK_MARKER, "# graphify-hook-end")
    assert hook.stat().st_mode & 0o111
