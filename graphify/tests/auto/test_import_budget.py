from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from graphify import detect
from graphify.auto.guardrails import CODE_EXTENSIONS, SKIP_DIRS

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_HOT_MODULES = (
    "networkx",
    "numpy",
    "tree_sitter",
    "rapidfuzz",
    "tiktoken",
    "graphify.llm",
    "graphify.detect",
    "graphify.watch",
    "graphify.build",
    "graphify.extract",
)


def test_guardrails_constants_match_detect_exactly():
    assert CODE_EXTENSIONS == frozenset(detect.CODE_EXTENSIONS)
    assert SKIP_DIRS == frozenset(detect._SKIP_DIRS)


def test_stdlib_only_imports_under_python_dash_S():
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import graphify.auto.models, graphify.auto.config, graphify.auto.git_exclude, "
        "graphify.auto.guardrails, graphify.auto.cursor_store; "
        "loaded = sorted(sys.modules.keys()); "
        "import json; print(json.dumps(loaded))"
    )
    res = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    loaded = set(json.loads(res.stdout))
    for mod in FORBIDDEN_HOT_MODULES:
        assert mod not in loaded, f"Forbidden heavy module loaded on -S fast path: {mod}"


def test_hook_fastpath_self_check_imports_under_python_dash_S():
    import json

    script = REPO_ROOT / "graphify" / "auto" / "hook_fastpath.py"
    res = subprocess.run(
        [sys.executable, "-S", str(script), "--self-check-imports"],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = set(json.loads(res.stdout)["modules"])
    for mod in FORBIDDEN_HOT_MODULES:
        assert mod not in loaded, f"Forbidden heavy module loaded in hook_fastpath.py: {mod}"
