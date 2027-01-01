from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pytest

import graphify.build as graphify_build
from graphify.auto.adapters import parse_input
from graphify.auto.config import read_json_resilient, resolve_real_python
from graphify.auto.delta import (
    build_symbol_index,
    compute_structural_delta,
    lookup_symbol_locations,
    render_file_outline,
)
from graphify.auto.guard import (
    _is_narrow_read,
    evaluate_tool_guard,
    is_allowed_path,
    observe_tool_usage,
)
from graphify.auto.models import AutoConfig, NormalizedHookEvent, estimate_tokens
from graphify.auto.seed import (
    compute_dynamic_seed_budget,
    is_noise_source_path,
    is_non_symbol_node,
    render_seed,
)
from graphify.auto.worker import publish_after_rebuild, run_worker


def _make_noisy_graph(prod_file_count: int = 12) -> dict:
    nodes: list[dict] = []
    links: list[dict] = []
    for i in range(prod_file_count):
        fp = f"src/core/service_{i}.py"
        fn_id = f"prod_{i}_run"
        doc_id = f"doc_{i}_rationale"
        nodes.extend(
            [
                {
                    "id": fn_id,
                    "label": f"handle_request_{i}()",
                    "_callable": True,
                    "_origin": "ast",
                    "community": i % 4,
                    "community_name": f"CoreService{i % 4}",
                    "file_type": "code",
                    "source_file": fp,
                    "source_location": "L10",
                },
                {
                    "id": f"prod_{i}_helper",
                    "label": f"validate_payload_{i}()",
                    "_callable": True,
                    "_origin": "ast",
                    "community": i % 4,
                    "community_name": f"CoreService{i % 4}",
                    "file_type": "code",
                    "source_file": fp,
                    "source_location": "L40",
                },
                {
                    "id": doc_id,
                    "label": f"Exit in ~33ms docstring prose for service_{i}",
                    "_origin": "ast",
                    "community": i % 4,
                    "file_type": "rationale",
                    "source_file": fp,
                    "source_location": "L11",
                },
            ]
        )
        links.append(
            {
                "source": fn_id,
                "target": f"prod_{i}_helper",
                "relation": "calls",
                "source_file": fp,
            }
        )
        links.append(
            {
                "source": doc_id,
                "target": fn_id,
                "relation": "rationale_for",
                "source_file": fp,
            }
        )
        if i > 0:
            links.append(
                {
                    "source": fn_id,
                    "target": "prod_0_run",
                    "relation": "calls",
                    "source_file": fp,
                }
            )

    # Inject heavy noise: tests, worked manifests, changelogs, markdown headings, concept nodes
    noise_nodes = [
        {
            "id": "noise_test_1",
            "label": "test_giant_suite()",
            "_callable": True,
            "community": 99,
            "community_name": "test_extract.py",
            "file_type": "code",
            "source_file": "graphify/tests/test_extract.py",
            "source_location": "L15",
        },
        {
            "id": "noise_test_2",
            "label": "test_js_contract()",
            "_callable": True,
            "community": 99,
            "file_type": "code",
            "source_file": "test/hooks.test.mjs",
            "source_location": "L20",
        },
        {
            "id": "noise_test_cs",
            "label": "LanStatsTests",
            "_callable_class": True,
            "community": 99,
            "file_type": "code",
            "source_file": "local-aide/monitor/Tests/LanStatsTests.cs",
            "source_location": "L5",
        },
        {
            "id": "noise_worked",
            "label": "I:\\games\\raid\\siege-web\\alembic",
            "community": 98,
            "file_type": "code",
            "source_file": "graphify/worked/rsl-siege-manager/manifest.json",
            "source_location": "L1",
        },
        {
            "id": "noise_changelog",
            "label": "Release v0.9.42",
            "community": 97,
            "file_type": "document",
            "source_file": "graphify/CHANGELOG.md",
            "source_location": "L12",
        },
        {
            "id": "noise_skill_doc",
            "label": "Quick Install",
            "community": 97,
            "file_type": "document",
            "source_file": "SKILL.md",
            "source_location": "L15",
        },
        {
            "id": "noise_concept",
            "label": "Architectural Concept Prose",
            "community": 96,
            "file_type": "concept",
            "source_file": "src/core/service_0.py",
            "source_location": "L2",
        },
        {
            "id": "noise_fixture",
            "label": "fixture_payload()",
            "_callable": True,
            "community": 95,
            "file_type": "code",
            "source_file": "fixtures/sample_auth.py",
            "source_location": "L3",
        },
    ]
    nodes.extend(noise_nodes)
    # Give noise nodes artificially massive degree to prove filtering beats raw degree ranking
    for k in range(40):
        links.append({"source": "noise_test_1", "target": f"prod_{k % prod_file_count}_run", "relation": "calls"})
        links.append({"source": "noise_worked", "target": "noise_changelog", "relation": "references"})
    return {"nodes": nodes, "links": links}


def test_seed_and_symbol_index_filter_prose_docstrings_tests_and_manifests():
    g = _make_noisy_graph(prod_file_count=12)

    idx = build_symbol_index(g, revision=1)
    indexed_files = set(idx["files"].keys())
    assert indexed_files == {f"src/core/service_{i}.py" for i in range(12)}

    # Zero rationale/document/concept symbols anywhere in .auto_symbol_index.json
    for fp, syms in idx["files"].items():
        for entry in syms.values():
            assert entry["kind"] not in ("rationale", "document", "concept")
            assert "docstring prose" not in entry["label"].lower()
            assert "concept prose" not in entry["label"].lower()

    # Grep/outline helpers must never surface docstrings or test noise
    assert lookup_symbol_locations(idx, "docstring") == []
    assert lookup_symbol_locations(idx, "test_giant_suite") == []
    assert lookup_symbol_locations(idx, "Quick Install") == []
    outline = render_file_outline(idx, "src/core/service_0.py")
    assert "handle_request_0():10" in outline
    assert "docstring" not in outline.lower()

    # Editing a rationale docstring must NOT alter structural_hash or emit a delta
    g_doc_edit = _make_noisy_graph(prod_file_count=12)
    for n in g_doc_edit["nodes"]:
        if n["id"] == "doc_0_rationale":
            n["label"] = "Completely rewritten docstring sentence"
    idx2 = build_symbol_index(g_doc_edit, revision=2)
    assert idx2["structural_hash"] == idx["structural_hash"]
    assert compute_structural_delta(idx, idx2, rev=2, reason="edit") is None

    # Seed must contain zero test/worked/changelog/docstring noise and only prod core
    seed_text, seed_tok = render_seed(g, repo_name="JStack", revision=1, code_files=500)
    assert seed_tok == estimate_tokens(seed_text)
    assert seed_tok <= compute_dynamic_seed_budget(12)
    for banned in ("test_extract", "test_giant_suite", "rsl-siege-manager", "CHANGELOG", "SKILL.md", "Quick Install", "docstring prose", "fixture_payload", "LanStatsTests"):
        assert banned not in seed_text, f"noise leaked into seed: {banned}"
    assert "src/core/service_" in seed_text
    assert "Communities:" in seed_text
    assert "God Nodes:" in seed_text


def test_render_seed_dynamic_budget_scales_by_prod_files():
    assert compute_dynamic_seed_budget(30) == 330
    assert compute_dynamic_seed_budget(32) == 342
    assert compute_dynamic_seed_budget(100) == 700
    assert compute_dynamic_seed_budget(500) == 700

    # Tiny repo (30 prod files) -> ~300-350 tok even if caller passes legacy 1400 budget
    g_small = _make_noisy_graph(prod_file_count=30)
    small_text, small_tok = render_seed(
        g_small, repo_name="viralclip", revision=1, code_files=30, token_budget=1400, hard_cap=1500
    )
    assert small_tok <= 330
    assert "Communities:" in small_text
    assert "God Nodes:" in small_text

    # Large repo (150 prod files) -> strictly <= 700 tok even with legacy 1400 budget
    g_large = _make_noisy_graph(prod_file_count=150)
    large_text, large_tok = render_seed(
        g_large, repo_name="JStack", revision=1, code_files=150, token_budget=1400, hard_cap=1500
    )
    assert large_tok <= 700
    assert "Communities:" in large_text
    assert "God Nodes:" in large_text
    assert "File Hotspots:" in large_text


@pytest.mark.parametrize(
    "path,expected_exempt",
    [
        # Active scratch repos MUST be guarded (not exempt!)
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/hooks/jexec.mjs", False),
        ("C:/Users/dev/.gemini/antigravity/scratch/pluto/crates/pluto-core/src/engine.rs", False),
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/graphify/graphify/auto/guard.py", False),
        # Local-aide source dirs MUST be guarded
        ("C:/Users/dev/local-aide/scripts/local-aide-mcp.mjs", False),
        ("C:/Users/dev/local-aide/engine/switch-engine.mjs", False),
        ("C:/Users/dev/local-aide/monitor/Services/LanStatsServer.cs", False),
        ("C:/Users/dev/local-aide/training-staging/run-training.ps1", False),
        # Brain, config, runtime state, graphify-out, docs/skills MUST stay exempt
        ("C:/Users/dev/.gemini/antigravity/brain/conv-1/scratch/helper.py", True),
        ("C:/Users/dev/.gemini/config/plugins/jstack/helper.py", True),
        ("C:/Users/dev/.gemini/antigravity/builtin/tool.py", True),
        ("C:/Users/dev/local-aide/state/sessions/abc.py", True),
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/local-aide/state/debug.py", True),
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/graphify-out/graph.json", True),
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/hosts.json", True),
        ("C:/Users/dev/.gemini/antigravity/scratch/JStack/skills/poteto-mode/worker.md", True),
        ("C:/Users/dev/.cursor/hooks/foo.py", True),
        ("C:/Users/dev/.claude/hooks/foo.py", True),
        ("C:/Users/dev/.codex/hooks/foo.py", True),
    ],
)
def test_guard_force_guard_rx_precedes_allow_path_rx(path: str, expected_exempt: bool):
    assert is_allowed_path(path) is expected_exempt


def test_narrow_read_tolerates_non_numeric_ranges():
    assert _is_narrow_read({"StartLine": "10", "EndLine": "20"}) is True
    assert _is_narrow_read({"limit": "80"}) is True
    assert _is_narrow_read({"limit": "nope"}) is False
    assert _is_narrow_read({"StartLine": "x", "EndLine": "y"}) is False


def test_guard_enforces_on_scratch_repo_path_and_fixes_cold_gate_command(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    # Construct a path containing .gemini/antigravity/scratch/ inside tmp_path
    repo = tmp_path / ".gemini" / "antigravity" / "scratch" / "demo_repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    target = repo / "engine.py"
    lines = [
        '"""Core workflow engine coordinator for scheduled graph tasks."""',
        "def boot_engine(config_path: str, workers: int = 4) -> int:",
        "    return workers + len(config_path)",
        "",
    ] + [
        f"def step_handler_{i}(payload: dict) -> str: return f'processed-stage-{i}-{{payload}}'"
        for i in range(220)
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    small_target = repo / "small_helper.py"
    small_lines = ["def small_fn():", "    return 1", ""] + [f"# line {i}" for i in range(90)]
    small_target.write_text("\n".join(small_lines) + "\n", encoding="utf-8")
    for idx in range(6):
        (repo / f"module_{idx}.py").write_text(
            f"def module_entry_{idx}(x):\n    return x + {idx}\n",
            encoding="utf-8",
        )

    # 1. Cold-build gate with graphify binary mocked onto PATH must still emit real python -m graphify.auto.worker
    monkeypatch.setattr(shutil, "which", lambda name: "C:/fake/bin/graphify.exe" if name == "graphify" else None)
    ev = NormalizedHookEvent(
        host="antigravity",
        kind="tool_guard",
        raw_event="PreToolUse",
        conversation_id="scratch-conv-1",
        workspace_root=str(repo),
        cwd=str(repo),
        tool_name="read_file",
        tool_args={"Path": str(target)},
    )
    cold = evaluate_tool_guard(ev, str(repo), "proj_scratch", AutoConfig())
    assert cold.kind == "deny"
    assert "-m graphify.auto.worker" in cold.reason
    assert resolve_real_python() in cold.reason
    assert "graphify --root" not in cold.reason

    # 2. Build graph, then verify blind full-file read inside .gemini/antigravity/scratch/ IS DENIED (closing 0/9 hole!)
    assert run_worker(repo, reason="init", blocking=True, coalesce_ms=0) is True
    warm = evaluate_tool_guard(ev, str(repo), "proj_scratch", AutoConfig())
    assert warm.kind == "deny"
    assert "boot_engine" in warm.reason

    # 3. Small ~93-line file cleanly passes through (noop) under NetTokenGate
    ev_small = NormalizedHookEvent(
        host="antigravity",
        kind="tool_guard",
        raw_event="PreToolUse",
        conversation_id="scratch-conv-2",
        workspace_root=str(repo),
        cwd=str(repo),
        tool_name="read_file",
        tool_args={"Path": str(small_target)},
    )
    small_res = evaluate_tool_guard(ev_small, str(repo), "proj_scratch", AutoConfig())
    assert small_res.kind == "noop"
    assert small_res.reason == "small_file"


def test_observe_graphify_cli_touches_local_aide_session_call_with_20hex_sha256(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    state_dir = tmp_path / "local-aide-state"
    monkeypatch.setenv("LOCAL_AIDE_STATE_DIR", str(state_dir))
    monkeypatch.setenv("LOCAL_AIDE_TEST", "1")

    conv_id = "conv-graphify-sync-42"
    expected_key = hashlib.sha256(conv_id.encode("utf-8")).hexdigest()[:20]
    ev = NormalizedHookEvent(
        host="antigravity",
        kind="tool_observe",
        raw_event="PostToolUse",
        conversation_id=conv_id,
        workspace_root=str(tmp_path),
        cwd=str(tmp_path),
        tool_name="run_command",
        tool_args={"CommandLine": "python -m graphify outline src/core.py"},
    )
    observe_tool_usage(ev, str(tmp_path), "proj1")

    call_file = state_dir / "sessions" / f"{expected_key}.call"
    assert call_file.is_file(), f"expected {call_file} to be created on graphify CLI observation"
    assert len(expected_key) == 20
    assert call_file.read_text(encoding="utf-8").strip().endswith("Z")

    # Non-graphify shell command must NOT create a .call marker
    other_id = "conv-non-graphify-99"
    other_key = hashlib.sha256(other_id.encode("utf-8")).hexdigest()[:20]
    ev_other = NormalizedHookEvent(
        host="antigravity",
        kind="tool_observe",
        raw_event="PostToolUse",
        conversation_id=other_id,
        workspace_root=str(tmp_path),
        cwd=str(tmp_path),
        tool_name="run_command",
        tool_args={"CommandLine": "git status --short"},
    )
    observe_tool_usage(ev_other, str(tmp_path), "proj1")
    assert not (state_dir / "sessions" / f"{other_key}.call").exists()


@pytest.mark.parametrize("host", ("claude", "codex"))
def test_adapters_claude_and_codex_post_tool_use_handles_local_agent(host: str):
    repo = "C:/repo" if os.name == "nt" else "/repo"
    payload = json.dumps(
        {
            "session_id": f"{host}-s1",
            "cwd": repo,
            "hook_event_name": "PostToolUse",
            "tool_name": "mcp__local-aide__local_agent",
            "tool_input": {
                "action": "swarm",
                "tasks": [
                    {"workspace": repo, "owns": ["src/worker.py", "src/utils.py"]},
                ],
            },
        }
    )
    ev = parse_input(host, payload, "PostToolUse")
    assert ev.kind == "file_edit"
    norm_paths = [p.replace("\\", "/") for p in ev.edited_paths]
    assert any(p.endswith("src/worker.py") for p in norm_paths)
    assert any(p.endswith("src/utils.py") for p in norm_paths)

    single_payload = json.dumps(
        {
            "session_id": f"{host}-s2",
            "cwd": repo,
            "hook_event_name": "PostToolUse",
            "tool_name": "mcp__local-aide__local_agent",
            "tool_input": {
                "action": "start",
                "workspace": repo,
                "owns": ["src/single.py"],
            },
        }
    )
    ev2 = parse_input(host, single_payload, "PostToolUse")
    assert ev2.kind == "file_edit"
    assert any(p.replace("\\", "/").endswith("src/single.py") for p in ev2.edited_paths)


def test_worker_skips_graph_report_and_parses_existing_graph_at_most_once(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = tmp_path / "perf_repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='perf'\n", encoding="utf-8")
    (repo / "core.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n\n## Architecture\n", encoding="utf-8")

    assert run_worker(repo, reason="init", blocking=True, coalesce_ms=0) is True
    out_dir = repo / "graphify-out"
    assert (out_dir / "graph.json").is_file()
    assert not (out_dir / "GRAPH_REPORT.md").exists(), "background worker must skip GRAPH_REPORT.md"

    # Count parses of existing graph.json during an incremental structural rebuild
    read_calls = {"count": 0}
    orig_read = graphify_build._read_existing_graph_json

    def _counting_read(path):
        read_calls["count"] += 1
        return orig_read(path)

    monkeypatch.setattr(graphify_build, "_read_existing_graph_json", _counting_read)

    # Also ensure publish_after_rebuild does NOT re-read graph.json when worker passes graph_data
    import graphify.auto.worker as auto_worker

    orig_resilient = auto_worker.read_json_resilient
    graph_json_resilient_reads = {"count": 0}

    def _counting_resilient(path, *args, **kwargs):
        if Path(path).name == "graph.json":
            graph_json_resilient_reads["count"] += 1
        return orig_resilient(path, *args, **kwargs)

    monkeypatch.setattr(auto_worker, "read_json_resilient", _counting_resilient)

    time.sleep(0.05)
    (repo / "core.py").write_text(
        "def alpha():\n    return 1\n\ndef beta():\n    return alpha() + 2\n",
        encoding="utf-8",
    )
    assert run_worker(repo, reason="post_tool_use", blocking=True, coalesce_ms=0) is True
    assert read_calls["count"] == 1, f"expected exactly 1 existing graph.json parse, got {read_calls['count']}"
    assert graph_json_resilient_reads["count"] == 0, "publish_after_rebuild must reuse graph_data from watch.py"
    assert not (out_dir / "GRAPH_REPORT.md").exists()

    st = orig_resilient(out_dir / "auto_state.json")
    assert st is not None and st["revision"] == 2
    assert any("beta" in s for s in st["revisions"][-1]["added_symbols"])


def test_repo_graphifyignore_exclusions_when_present():
    repo_root = Path(__file__).resolve().parents[2]
    repo_ignore = repo_root / ".graphifyignore"
    if repo_ignore.is_file():
        txt = repo_ignore.read_text(encoding="utf-8")
        for pat in ("node_modules/", "target/"):
            assert pat in txt, f"missing {pat} in {repo_ignore}"
