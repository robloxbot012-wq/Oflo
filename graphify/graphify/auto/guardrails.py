from __future__ import annotations

import fnmatch
import os
import time
from pathlib import Path

from graphify.auto.config import (
    auto_home_dir,
    graphify_out_dir,
    normalize_for_compare,
    normalize_path,
    project_id_for,
    read_json_resilient,
    write_json_atomic_stdlib,
)
from graphify.auto.models import AutoConfig, GuardVerdict

# Mirrored from graphify.detect (kept stdlib-only for python -S; verified by test_import_budget.py).
CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".F", ".F03", ".F08", ".F90", ".F95",
    ".asd", ".astro", ".bash", ".c", ".cbl", ".cc", ".cjs", ".cl", ".cls",
    ".cob", ".cobol", ".cpp", ".cpy", ".cs", ".cshtml", ".csproj", ".css",
    ".cts", ".cu", ".cuh", ".cxx", ".dart", ".dfm", ".dm", ".dme", ".dmf",
    ".dmi", ".dmm", ".dpk", ".dpr", ".ejs", ".erl", ".escript", ".ets",
    ".ex", ".exs", ".f", ".f03", ".f08", ".f90", ".f95", ".fsproj", ".go",
    ".gradle", ".groovy", ".h", ".hcl", ".hpp", ".hrl", ".inc", ".java",
    ".jl", ".js", ".json", ".jsx", ".kt", ".kts", ".lfm", ".liquid", ".lisp",
    ".lpk", ".lpr", ".lsp", ".lua", ".luau", ".m", ".metal", ".mjs", ".ml",
    ".mli", ".mm", ".mts", ".pas", ".php", ".pp", ".ps1", ".psd1", ".psm1",
    ".py", ".r", ".rake", ".razor", ".rb", ".resource", ".robot", ".rs",
    ".scala", ".sh", ".sln", ".slnx", ".sol", ".sql", ".sv", ".svelte",
    ".svh", ".swift", ".tf", ".tfvars", ".toc", ".trigger", ".ts", ".tsx",
    ".v", ".vb", ".vbproj", ".vh", ".vue", ".xaml", ".yaml", ".yml", ".zig",
})

SKIP_DIRS: frozenset[str] = frozenset({
    "*.egg-info", ".angular", ".cache", ".eggs", ".git", ".graphify",
    ".idea", ".mypy_cache", ".next", ".nox", ".nuxt", ".obsidian",
    ".parcel-cache", ".pytest_cache", ".ruff_cache", ".serverless",
    ".smart-env", ".svelte-kit", ".terraform", ".tox", ".turbo", ".venv",
    ".worktrees", "__pycache__", "__snapshots__", "build", "dist",
    "dist-protected", "graphify-out", "lcov-report", "lib64",
    "node_modules", "site-packages", "storybook-static", "target",
    "venv", "visual-test", "visual-tests",
})

_MANIFEST_MARKERS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.py",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "CMakeLists.txt",
    "Makefile",
)

_GUARDRAIL_CACHE_TTL_S = 86400.0


def is_skipped_dir_name(name: str) -> bool:
    if name in SKIP_DIRS:
        return True
    return fnmatch.fnmatch(name, "*.egg-info")


def is_code_extension(path: str | Path) -> bool:
    ext = os.path.splitext(str(path))[1]
    if not ext:
        return False
    return ext in CODE_EXTENSIONS or ext.lower() in CODE_EXTENSIONS


def _home_prefix() -> str:
    return normalize_for_compare(Path.home())


def _is_under(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + "/")


def _is_denylisted_root(repo_cmp: str, config: AutoConfig) -> str | None:
    for custom in config.disabled_roots:
        if custom and _is_under(repo_cmp, custom):
            return f"user_disabled_root:{custom}"

    for allowed in config.allow_roots:
        if allowed and _is_under(repo_cmp, allowed):
            return None

    if not repo_cmp or len(repo_cmp) <= 3 and repo_cmp.endswith(":"):
        return "drive_root"
    if repo_cmp in ("/",):
        return "fs_root"

    home = _home_prefix()
    exact_denied = {
        home,
        f"{home}/desktop",
        f"{home}/downloads",
        f"{home}/documents",
        f"{home}/.gemini",
        f"{home}/.gemini/antigravity",
        f"{home}/.gemini/antigravity/scratch",
    }
    if repo_cmp in exact_denied:
        return "user_root_denylist"

    prefix_denied = [
        f"{home}/.gemini/config",
        f"{home}/.gemini/antigravity/brain",
        f"{home}/.gemini/antigravity/builtin",
        f"{home}/.cursor",
        f"{home}/.grok",
        f"{home}/.agents",
    ]
    if os.name == "nt":
        prefix_denied.extend([
            "c:/windows",
            "c:/program files",
            "c:/program files (x86)",
            "c:/programdata",
        ])
        for env_key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
            val = os.environ.get(env_key)
            if val:
                prefix_denied.append(normalize_for_compare(val))
    else:
        prefix_denied.extend(["/tmp", "/var", "/etc", "/usr", "/bin", "/sbin"])

    for pref in prefix_denied:
        if pref and _is_under(repo_cmp, pref):
            return f"denylist_prefix:{pref}"

    return None


def _has_manifest_marker(directory: Path) -> bool:
    for marker in _MANIFEST_MARKERS:
        if (directory / marker).is_file():
            return True
    try:
        for entry in os.scandir(directory):
            if entry.is_file() and entry.name.lower().endswith((".sln", ".csproj", ".fsproj")):
                return True
    except OSError:
        pass
    return False


def find_repo_root(start_path: str | Path) -> tuple[str | None, bool]:
    """Walk upward from start_path to find a .git or project manifest root."""
    cur = Path(normalize_path(start_path))
    if cur.is_file():
        cur = cur.parent
    if not cur.is_dir():
        return None, False

    home = _home_prefix()
    scratch_root = f"{home}/.gemini/antigravity/scratch"
    first_manifest: str | None = None

    while True:
        cur_cmp = normalize_for_compare(cur)
        if cur_cmp in (home, scratch_root) or (len(cur_cmp) <= 3 and cur_cmp.endswith(":")) or cur_cmp == "/":
            break
        if (cur / ".git").exists():
            return normalize_path(cur), True
        if first_manifest is None and _has_manifest_marker(cur):
            first_manifest = normalize_path(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent

    if first_manifest is not None:
        return first_manifest, True
    return None, False


def _guardrail_cache_path(project_id: str) -> Path:
    return auto_home_dir() / "guardrails" / f"{project_id}.json"


def _count_code_files_bounded(repo_root: Path, limit: int) -> int:
    count = 0
    stack: list[Path] = [repo_root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not is_skipped_dir_name(name):
                                stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            if is_code_extension(name):
                                count += 1
                                if count > limit:
                                    return count
                    except OSError:
                        continue
        except OSError:
            continue
    return count


def evaluate_repo(
    workspace_root: str | Path | None,
    cwd: str | Path | None,
    config: AutoConfig,
) -> GuardVerdict:
    if not config.enabled:
        return GuardVerdict(status="ineligible_disabled", reason="auto_disabled")

    anchor = workspace_root or cwd
    if not anchor:
        return GuardVerdict(status="ineligible_no_markers", reason="no_workspace_or_cwd")

    anchor_cmp = normalize_for_compare(anchor)
    early_deny = _is_denylisted_root(anchor_cmp, config)
    if early_deny:
        return GuardVerdict(status="ineligible_denylist", reason=early_deny)

    repo_root, has_markers = find_repo_root(anchor)
    if not has_markers or not repo_root:
        return GuardVerdict(status="ineligible_no_markers", reason="no_git_or_manifest")

    repo_cmp = normalize_for_compare(repo_root)
    root_deny = _is_denylisted_root(repo_cmp, config)
    if root_deny:
        return GuardVerdict(status="ineligible_denylist", reason=root_deny)

    root_path = Path(repo_root)
    if (root_path / ".graphifyignore-auto").exists():
        return GuardVerdict(status="ineligible_opt_out", repo_root=repo_root, reason="opt_out_marker")

    pid = project_id_for(repo_root)
    explicit_opt_in = (root_path / ".graphify-auto").exists() or (graphify_out_dir(root_path) / "graph.json").is_file()
    if explicit_opt_in:
        return GuardVerdict(status="eligible", repo_root=repo_root, project_id=pid, reason="eligible_opted_in")

    cache_file = _guardrail_cache_path(pid)
    cached = read_json_resilient(cache_file)
    now = time.time()
    if cached and (now - float(cached.get("checked_at", 0))) < _GUARDRAIL_CACHE_TTL_S:
        if cached.get("status") == "oversized":
            return GuardVerdict(
                status="ineligible_oversized",
                repo_root=repo_root,
                project_id=pid,
                reason=f"oversized_cached:>{config.max_auto_code_files}",
            )
        if cached.get("status") == "eligible":
            return GuardVerdict(status="eligible", repo_root=repo_root, project_id=pid, reason="eligible_cached")

    counted = _count_code_files_bounded(root_path, config.max_auto_code_files)
    if counted > config.max_auto_code_files:
        try:
            write_json_atomic_stdlib(
                cache_file,
                {
                    "project_root": repo_root,
                    "status": "oversized",
                    "code_files_sampled": counted,
                    "limit": config.max_auto_code_files,
                    "checked_at": now,
                },
                compact=True,
            )
        except OSError:
            pass
        return GuardVerdict(
            status="ineligible_oversized",
            repo_root=repo_root,
            project_id=pid,
            reason=f"oversized:>{config.max_auto_code_files}",
        )

    try:
        write_json_atomic_stdlib(
            cache_file,
            {
                "project_root": repo_root,
                "status": "eligible",
                "code_files_sampled": counted,
                "limit": config.max_auto_code_files,
                "checked_at": now,
            },
            compact=True,
        )
    except OSError:
        pass
    return GuardVerdict(status="eligible", repo_root=repo_root, project_id=pid, reason="eligible")
