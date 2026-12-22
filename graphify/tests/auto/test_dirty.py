from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from graphify.auto.config import read_json_resilient
from graphify.auto.dirty import check_dirty, enqueue_pending_drop
from graphify.auto.worker import run_worker


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "src").mkdir()
    (repo / "src" / "alpha.py").write_text(
        "def alpha_fn(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "src" / "beta.py").write_text(
        "from alpha import alpha_fn\n\ndef beta_fn(y):\n    return alpha_fn(y) * 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")


def test_dirty_lifecycle_edit_new_delete_git_and_ignored_antiloop(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / ".gitignore").write_text("ignored_gen.py\n", encoding="utf-8")
    (repo / "ignored_gen.py").write_text("def ignored_fn():\n    return 0\n", encoding="utf-8")

    # Cold -> dirty
    assert check_dirty(repo, None).reason == "cold"

    # First worker build
    assert run_worker(repo, reason="cold", blocking=True) is True
    out = repo / "graphify-out"
    assert (out / "graph.json").is_file()
    assert (out / "auto_state.json").is_file()
    assert not (out / "graph.html").exists(), "skip_html=True must skip graph.html"
    assert not (out / "GRAPH_REPORT.md").exists(), "skip_report=True must skip GRAPH_REPORT.md"

    # Git status stays clean (graphify-out excluded in .git/info/exclude)
    status = _git(repo, "status", "--porcelain")
    assert "graphify-out" not in status

    state1 = read_json_resilient(out / "auto_state.json")
    assert state1 is not None
    assert state1["revision"] == 1
    # Gitignored file must be captured in ignored_candidates so subsequent clean checks stay clean
    assert "ignored_gen.py" in state1["ignored_candidates"]
    clean_res = check_dirty(repo, state1)
    assert not clean_res.dirty, f"expected clean after build with gitignored file, got {clean_res}"

    # Body-only / comment edit -> dirty detected -> worker refreshes metadata without bumping revision or delta churn!
    time.sleep(0.02)
    (repo / "src" / "alpha.py").write_text(
        "def alpha_fn(x):\n    # comment only\n    return x + 1\n",
        encoding="utf-8",
    )
    d_ws = check_dirty(repo, state1)
    assert d_ws.dirty and d_ws.reason == "modified_or_deleted"
    assert run_worker(repo, reason="post_tool_use", blocking=True, coalesce_ms=0) is True
    state_ws = read_json_resilient(out / "auto_state.json")
    assert state_ws["revision"] == 1, "body-only edit with zero symbol/edge changes must not bump revision"
    assert state_ws["revisions"] == []
    assert not check_dirty(repo, state_ws).dirty

    # True no-op rebuild (zero file changes) -> revision stays at 1 (idempotent)
    assert run_worker(repo, reason="turn_start", blocking=True, coalesce_ms=0) is True
    state_noop = read_json_resilient(out / "auto_state.json")
    assert state_noop["revision"] == 1, "no-op rebuild with zero changed files must not bump revision"

    # Structural edit: add new function -> revision bumps to 2 with delta!
    time.sleep(0.02)
    (repo / "src" / "alpha.py").write_text(
        "def alpha_fn(x):\n    return x + 1\n\ndef gamma_fn(z):\n    return alpha_fn(z)\n",
        encoding="utf-8",
    )
    assert check_dirty(repo, state_noop).dirty
    assert run_worker(repo, reason="post_tool_use", blocking=True, coalesce_ms=0) is True
    state2 = read_json_resilient(out / "auto_state.json")
    assert state2["revision"] == 2
    assert any("gamma_fn" in s for s in state2["revisions"][-1]["added_symbols"])

    # New external untracked code file detected via dir_mtimes
    time.sleep(0.02)
    (repo / "src" / "delta_mod.py").write_text("def delta_fn():\n    return 42\n", encoding="utf-8")
    d_new = check_dirty(repo, state2)
    assert d_new.dirty and d_new.reason == "new_file"
    assert run_worker(repo, reason="turn_start", blocking=True, coalesce_ms=0) is True
    state3 = read_json_resilient(out / "auto_state.json")
    assert state3["revision"] == 3
    assert any("delta_fn" in s for s in state3["revisions"][-1]["added_symbols"])

    # Delete file detected
    (repo / "src" / "delta_mod.py").unlink()
    d_del = check_dirty(repo, state3)
    assert d_del.dirty
    assert run_worker(repo, reason="turn_start", blocking=True, coalesce_ms=0) is True
    state4 = read_json_resilient(out / "auto_state.json")
    assert state4["revision"] == 4
    assert any("delta_fn" in s for s in state4["revisions"][-1]["removed_symbols"])

    # Pending drop triggers queue dirty even if file untouched
    enqueue_pending_drop(repo, ("src/alpha.py",), reason="post_tool_use")
    d_q = check_dirty(repo, state4)
    assert d_q.dirty and d_q.reason == "queue"
    assert run_worker(repo, reason="post_tool_use", blocking=True, coalesce_ms=0) is True
    assert not list((out / ".auto_pending").glob("*.json"))

    # Branch switch detected via git_fingerprint
    _git(repo, "checkout", "-b", "feature-x")
    state_before_branch = read_json_resilient(out / "auto_state.json")
    d_git = check_dirty(repo, state_before_branch)
    assert d_git.dirty and d_git.reason == "git"
