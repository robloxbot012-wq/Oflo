from __future__ import annotations

from pathlib import Path

from graphify.auto.config import write_text_atomic_stdlib


def resolve_git_dirs(repo_root: str | Path) -> tuple[Path, Path] | None:
    """Return (git_dir, common_dir) for a normal repo or git worktree, else None."""
    root = Path(repo_root)
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git, dot_git
    if not dot_git.is_file():
        return None
    try:
        text = dot_git.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    if not text.lower().startswith("gitdir:"):
        return None
    raw_dir = text.split(":", 1)[1].strip()
    if not raw_dir:
        return None
    git_dir = Path(raw_dir)
    if not git_dir.is_absolute():
        git_dir = (root / git_dir).resolve()
    if not git_dir.is_dir():
        return None
    common_file = git_dir / "commondir"
    common_dir = git_dir
    if common_file.is_file():
        try:
            rel_common = common_file.read_text(encoding="utf-8-sig").strip()
            if rel_common:
                cand = Path(rel_common)
                common_dir = cand if cand.is_absolute() else (git_dir / cand).resolve()
        except OSError:
            common_dir = git_dir
    return git_dir, common_dir


def ensure_git_exclude(repo_root: str | Path, pattern: str = "graphify-out/") -> bool:
    """Idempotently add pattern to <git-common-dir>/info/exclude. Never touches .gitignore."""
    dirs = resolve_git_dirs(repo_root)
    if dirs is None:
        return False
    _, common_dir = dirs
    exclude_path = common_dir / "info" / "exclude"
    normalized = pattern.strip().rstrip("/")
    existing = ""
    if exclude_path.is_file():
        try:
            existing = exclude_path.read_text(encoding="utf-8-sig")
        except OSError:
            return False
    for line in existing.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.rstrip("/") == normalized:
            return False
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    updated = f"{existing}{prefix}{normalized}/\n"
    try:
        write_text_atomic_stdlib(exclude_path, updated)
        return True
    except OSError:
        return False
