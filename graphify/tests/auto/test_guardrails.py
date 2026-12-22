from __future__ import annotations

import os
import subprocess
from pathlib import Path

from graphify.auto.config import load_auto_config, normalize_for_compare, project_id_for
from graphify.auto.cursor_store import cursor_path, load_cursor, prune_stale_cursors, save_cursor
from graphify.auto.git_exclude import ensure_git_exclude, resolve_git_dirs
from graphify.auto.guardrails import evaluate_repo
from graphify.auto.models import AutoConfig


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def test_denylisted_windows_and_user_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    cfg = load_auto_config()
    home = Path.home()

    for blocked in (
        home,
        home / "Desktop",
        home / "Downloads",
        home / "Documents",
        home / ".gemini",
        home / ".gemini" / "config",
        home / ".gemini" / "antigravity" / "scratch",
        home / ".cursor",
        Path(os.environ.get("TEMP", str(tmp_path))),
    ):
        verdict = evaluate_repo(str(blocked), str(blocked), cfg)
        assert not verdict.eligible, f"expected denylist for {blocked}: {verdict}"
        assert verdict.status == "ineligible_denylist"


def test_scratch_subrepo_is_allowed_and_git_status_stays_clean(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    monkeypatch.setenv("GRAPHIFY_AUTO_ALLOW_ROOTS", str(tmp_path))
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")

    # Simulate scratch sub-repo allowance check by creating git repo outside denylist
    # and verifying real scratch/graphify checkout is eligible too.
    cfg = load_auto_config()
    verdict = evaluate_repo(str(repo), str(repo), cfg)
    assert verdict.eligible
    assert verdict.project_id == project_id_for(repo)

    # Verify idempotent .git/info/exclude without touching .gitignore
    assert ensure_git_exclude(repo) is True
    assert ensure_git_exclude(repo) is False
    exclude_text = (repo / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert exclude_text.count("graphify-out/") == 1
    assert not (repo / ".gitignore").exists()

    (repo / "graphify-out").mkdir()
    (repo / "graphify-out" / "graph.json").write_text("{}", encoding="utf-8")
    status = _git(repo, "status", "--porcelain")
    assert "graphify-out" not in status

    # Bundled graphify checkout itself must be eligible WITHOUT allow_roots
    real_fork = Path(__file__).resolve().parents[2]
    if real_fork.is_dir():
        real_v = evaluate_repo(str(real_fork), str(real_fork), AutoConfig())
        assert real_v.eligible, f"expected graphify repo eligible, got {real_v}"


def test_git_worktree_exclude_uses_commondir(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    main_repo = tmp_path / "main_repo"
    main_repo.mkdir()
    _git(main_repo, "init")
    _git(main_repo, "config", "user.email", "test@example.com")
    _git(main_repo, "config", "user.name", "Test")
    (main_repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(main_repo, "add", "a.py")
    _git(main_repo, "commit", "-m", "init")

    wt = tmp_path / "wt_branch"
    _git(main_repo, "worktree", "add", "-b", "feat-wt", str(wt))

    dirs = resolve_git_dirs(wt)
    assert dirs is not None
    git_dir, common_dir = dirs
    assert git_dir != common_dir
    assert ensure_git_exclude(wt) is True
    assert ensure_git_exclude(wt) is False
    assert "graphify-out/" in (common_dir / "info" / "exclude").read_text(encoding="utf-8")


def test_opt_out_and_oversized_guardrail_and_override(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = tmp_path / "big_repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='big'\n", encoding="utf-8")
    for i in range(12):
        (repo / f"f{i}.py").write_text(f"def fn_{i}(): return {i}\n", encoding="utf-8")

    cfg = AutoConfig(max_auto_code_files=10, allow_roots=(normalize_for_compare(tmp_path),))
    v1 = evaluate_repo(str(repo), str(repo), cfg)
    assert v1.status == "ineligible_oversized"
    # Second call hits 24h cache
    v2 = evaluate_repo(str(repo), str(repo), cfg)
    assert v2.status == "ineligible_oversized"
    assert "cached" in v2.reason

    # Explicit opt-in marker overrides oversized cap
    (repo / ".graphify-auto").write_text("", encoding="utf-8")
    v3 = evaluate_repo(str(repo), str(repo), cfg)
    assert v3.eligible

    # Opt-out marker wins over everything
    (repo / ".graphifyignore-auto").write_text("", encoding="utf-8")
    v4 = evaluate_repo(str(repo), str(repo), cfg)
    assert v4.status == "ineligible_opt_out"


def test_isolated_cursor_store_and_gc(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    c1 = load_cursor("antigravity", "proj1234", "conv-A", str(tmp_path))
    c2 = load_cursor("antigravity", "proj1234", "conv-B", str(tmp_path))
    p1 = save_cursor(c1)
    p2 = save_cursor(c2)
    assert p1 != p2
    assert p1 == cursor_path("antigravity", "proj1234", "conv-A")

    # Age c1 beyond 30 days and prune
    old_time = os.path.getmtime(p1) - (35 * 86400)
    os.utime(p1, (old_time, old_time))
    removed = prune_stale_cursors()
    assert removed == 1
    assert not p1.exists()
    assert p2.exists()
