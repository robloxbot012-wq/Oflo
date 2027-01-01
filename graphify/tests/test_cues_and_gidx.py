"""Tests for deterministic summaries, associative cues, GCUE v1 binary index, sidecar, enricher, and NetTokenGate."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from pathlib import Path

from graphify.auto.guard import (
    T_FRAME_TOKENS,
    evaluate_net_token_gate,
    evaluate_tool_guard,
)
from graphify.auto.models import AutoConfig, NormalizedHookEvent
from graphify.auto.seed import compute_dynamic_seed_budget
from graphify.auto.worker import run_worker
from graphify.cues import (
    FILE_DIR_FMT,
    FILE_DIR_SIZE,
    FLAG_SIDECAR_MERGED,
    GCUE_MAGIC,
    GCUE_VERSION,
    HEADER_FMT,
    HEADER_SIZE,
    MAX_CUES_PER_FILE,
    MAX_CUES_PER_REL,
    MAX_POSTINGS_PER_TOKEN,
    MAX_SUMMARY_CHARS,
    TOKEN_DIR_FMT,
    TOKEN_DIR_SIZE,
    VALID_CUE_RELS,
    build_and_write_cue_index,
    build_cue_records,
    extract_file_summary,
    fnv1a_64,
    _canonical_stem,
    lookup_file_gidx,
    read_gidx,
    search_token_gidx,
)
from graphify.cues_enrich import enrich_cues_sidecar
from graphify import terse


def test_canonical_stem_keeps_ordinary_test_suffix_words():
    assert _canonical_stem("src/contest.py") == "contest"
    assert _canonical_stem("src/latest.py") == "latest"
    assert _canonical_stem("src/greatest.py") == "greatest"
    assert _canonical_stem("tests/test_foo.py") == "foo"
    assert _canonical_stem("src/foo_test.py") == "foo"
    assert _canonical_stem("src/foo.test.ts") == "foo"


def test_deterministic_summaries_all_sources_and_length_cap(tmp_path: Path):
    py_file = tmp_path / "router.py"
    py_file.write_text(
        "# -*- coding: utf-8 -*-\n"
        "# Copyright 2026 Example Corp. All rights reserved.\n"
        '"""Adaptive local-vs-cloud cascade router with Beta-Bernoulli calibration.\n\n'
        'Extra paragraph that must not appear in the one-line summary."""\n'
        "def decide_route():\n    return True\n",
        encoding="utf-8",
    )
    s_py, src_py = extract_file_summary(tmp_path, "router.py")
    assert src_py == "docstring"
    assert s_py == "Adaptive local-vs-cloud cascade router with Beta-Bernoulli calibration."
    assert len(s_py) <= MAX_SUMMARY_CHARS
    assert "\n" not in s_py

    rs_file = tmp_path / "graph_cues.rs"
    rs_file.write_text(
        "//! Pure-Rust O(log N) reader for GCUE v1 binary cue indexes.\n"
        "//! Second line of module documentation.\n"
        "pub struct GraphCueReader;\n",
        encoding="utf-8",
    )
    s_rs, src_rs = extract_file_summary(tmp_path, "graph_cues.rs")
    assert src_rs == "docstring"
    assert "Pure-Rust O(log N) reader for GCUE v1 binary cue indexes." in s_rs
    assert len(s_rs) <= MAX_SUMMARY_CHARS

    ts_file = tmp_path / "client.ts"
    ts_file.write_text(
        "/**\n * Streams MCP JSON-RPC requests over stdio transport.\n * @param opts options\n */\n"
        "export function connect() {}\n",
        encoding="utf-8",
    )
    s_ts, src_ts = extract_file_summary(tmp_path, "client.ts")
    assert src_ts == "docstring"
    assert "Streams MCP JSON-RPC requests over stdio transport." in s_ts

    sh_file = tmp_path / "sync.py"
    sh_file.write_text(
        "#!/usr/bin/env python3\n"
        "# SPDX-License-Identifier: MIT\n"
        "# Synchronizes release binaries across workspace targets safely.\n"
        "def sync_bins(): pass\n",
        encoding="utf-8",
    )
    s_sh, src_sh = extract_file_summary(tmp_path, "sync.py")
    assert src_sh == "comment"
    assert "Synchronizes release binaries" in s_sh

    bare_file = tmp_path / "bare.py"
    bare_file.write_text("def alpha(): pass\ndef beta(): pass\ndef _priv(): pass\n", encoding="utf-8")
    s_ast, src_ast = extract_file_summary(
        tmp_path,
        "bare.py",
        symbols=[
            {"label": "_priv()", "line": 3, "kind": "callable", "degree": 9},
            {"label": "alpha()", "line": 1, "kind": "callable", "degree": 5},
            {"label": "beta()", "line": 2, "kind": "callable", "degree": 4},
        ],
        dominant_rel="calls",
        top_neighbors=["worker.py", "seed.py"],
        community_id=2,
    )
    assert src_ast == "ast"
    assert s_ast.startswith("Defines alpha(), beta()")
    assert "calls worker.py, seed.py" in s_ast
    assert len(s_ast) <= MAX_SUMMARY_CHARS

    long_file = tmp_path / "long_doc.py"
    long_file.write_text(f'"""{"word " * 80}"""\n', encoding="utf-8")
    s_long, _ = extract_file_summary(tmp_path, "long_doc.py")
    assert len(s_long) <= MAX_SUMMARY_CHARS
    assert s_long.endswith("...")


def test_god_node_dampening_beats_extract_deg_1646():
    nodes = [
        {"id": "target_fn", "label": "compile_pipeline()", "source_file": "src/pipeline.py",
         "source_location": "L10", "file_type": "code", "_callable": True, "community": 1},
        {"id": "spec_fn", "label": "verify_checksum()", "source_file": "src/checksum.py",
         "source_location": "L20", "file_type": "code", "_callable": True, "community": 1},
        {"id": "god_extract", "label": "extract()", "source_file": "src/extract.py",
         "source_location": "L5", "file_type": "code", "_callable": True, "community": 0},
    ]
    links = [
        {"source": "target_fn", "target": "spec_fn", "relation": "calls"},
        {"source": "target_fn", "target": "god_extract", "relation": "calls"},
    ]
    for i in range(1645):
        nid = f"caller_{i}"
        nodes.append({
            "id": nid,
            "label": f"fn_{i}()",
            "source_file": f"src/bulk/mod_{i % 200}.py",
            "source_location": f"L{(i % 50) + 1}",
            "file_type": "code",
            "_callable": True,
            "community": 2 + (i % 20),
        })
        links.append({"source": nid, "target": "god_extract", "relation": "calls"})

    records, _, _ = build_cue_records({"nodes": nodes, "links": links}, repo_root=None)
    by_path = {r["relPath"]: r for r in records}
    pipe_cues = by_path["src/pipeline.py"]["cues"]
    assert pipe_cues, "expected cues for src/pipeline.py"
    assert pipe_cues[0]["file"] == "src/checksum.py", f"expected specific neighbor #1, got {pipe_cues}"

    spec_score = next(c["score"] for c in pipe_cues if c["file"] == "src/checksum.py")
    god_cues = [c for c in pipe_cues if c["file"] == "src/extract.py"]
    if god_cues:
        assert spec_score > god_cues[0]["score"]


def test_ppr_edge_direction_reverse_call_rationale_exclusion_and_mmr(tmp_path: Path):
    file_specs = {
        "src/alpha.py": "def run_alpha():\n    return 1\n",
        "src/bridge.py": "def step_bridge():\n    return 2\n",
        "src/twohop_sink.py": "def finish_sink():\n    return 3\n",
        "src/flipped_caller.py": "def invoke_alpha():\n    return 4\n",
        "src/rev_caller.py": "def reverse_invoke():\n    return 5\n",
        "tests/test_alpha.py": "def test_run_alpha():\n    assert True\n",
        "src/callee_1.py": "def helper_one():\n    return 1\n",
        "src/callee_2.py": "def helper_two():\n    return 2\n",
        "src/callee_3.py": "def helper_three():\n    return 3\n",
    }
    for rel, content in file_specs.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    nodes = [
        {"id": "n_alpha", "label": "run_alpha()", "source_file": "src/alpha.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 1},
        {"id": "n_bridge", "label": "step_bridge()", "source_file": "src/bridge.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 2},
        {"id": "n_sink", "label": "finish_sink()", "source_file": "src/twohop_sink.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 3},
        {"id": "n_flip", "label": "invoke_alpha()", "source_file": "src/flipped_caller.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 4},
        {"id": "n_rev", "label": "reverse_invoke()", "source_file": "src/rev_caller.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 5},
        {"id": "n_test", "label": "test_run_alpha()", "source_file": "tests/test_alpha.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 6},
        {"id": "n_c1", "label": "helper_one()", "source_file": "src/callee_1.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 7},
        {"id": "n_c2", "label": "helper_two()", "source_file": "src/callee_2.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 8},
        {"id": "n_c3", "label": "helper_three()", "source_file": "src/callee_3.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 9},
        {"id": "n_rat", "label": "Prose rationale explaining alpha", "source_file": "src/alpha.py", "source_location": "L1", "file_type": "rationale"},
        {"id": "n_ghost", "label": "ghost_fn()", "source_file": "src/deleted_ghost.py", "source_location": "L1", "file_type": "code", "_callable": True},
    ]
    links = [
        {"source": "n_alpha", "target": "n_bridge", "relation": "calls"},
        {"source": "n_bridge", "target": "n_sink", "relation": "calls"},
        {"source": "n_alpha", "target": "n_flip", "_src": "n_flip", "_tgt": "n_alpha", "relation": "calls"},
        {"source": "n_alpha", "target": "n_rev", "relation": "calls", "reverse_call": {"source_file": "src/rev_caller.py", "source_location": "L1"}},
        {"source": "n_alpha", "target": "n_c1", "relation": "calls"},
        {"source": "n_alpha", "target": "n_c2", "relation": "calls"},
        {"source": "n_alpha", "target": "n_c3", "relation": "calls"},
        {"source": "n_rat", "target": "n_alpha", "relation": "rationale_for"},
        {"source": "n_alpha", "target": "n_ghost", "relation": "calls"},
    ]

    records, _, _ = build_cue_records({"nodes": nodes, "links": links}, repo_root=tmp_path)
    by_path = {r["relPath"]: r for r in records}
    alpha_rec = by_path["src/alpha.py"]

    assert all("rationale" not in s["label"].lower() for s in alpha_rec["symbols"])

    cues = alpha_rec["cues"]
    assert 1 <= len(cues) <= MAX_CUES_PER_FILE
    rel_counts: dict[str, int] = {}
    for c in cues:
        assert c["rel"] in VALID_CUE_RELS
        rel_counts[c["rel"]] = rel_counts.get(c["rel"], 0) + 1
        assert rel_counts[c["rel"]] <= MAX_CUES_PER_REL, f"MMR violated max 2 per rel: {cues}"
        assert (tmp_path / c["file"]).is_file(), f"cue anchor must exist on disk: {c}"
        assert c["file"] != "src/deleted_ghost.py"

    test_cues = [c for c in cues if c["file"] == "tests/test_alpha.py"]
    assert test_cues and test_cues[0]["rel"] == "test"

    flip_rec = by_path["src/flipped_caller.py"]
    flip_to_alpha = [c for c in flip_rec["cues"] if c["file"] == "src/alpha.py"]
    assert flip_to_alpha and flip_to_alpha[0]["rel"] == "callee"
    assert alpha_rec["inDegree"] >= 2

    chain_graph = {
        "nodes": [nodes[0], nodes[1], nodes[2]],
        "links": [
            {"source": "n_alpha", "target": "n_bridge", "relation": "calls"},
            {"source": "n_bridge", "target": "n_sink", "relation": "calls"},
        ],
    }
    chain_recs, _, _ = build_cue_records(chain_graph, repo_root=tmp_path)
    chain_alpha = next(r for r in chain_recs if r["relPath"] == "src/alpha.py")
    cue_files = [c["file"] for c in chain_alpha["cues"]]
    assert "src/bridge.py" in cue_files
    assert "src/twohop_sink.py" in cue_files, f"2-hop PPR missed sink: {chain_alpha['cues']}"


def test_fnv1a_64_exact_reference_vectors():
    assert fnv1a_64("") == 0xCBF29CE484222325
    assert fnv1a_64("a") == 0xAF63DC4C8601EC8C
    assert fnv1a_64("foobar") == 0x85944171F73967E8


def test_gidx_binary_roundtrip_and_sidecar_merge_staleness(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text(
        '"""Orchestrates state transitions for worker pipelines."""\n'
        "def run_pipeline(x):\n    return helper_step(x)\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "helper.py").write_text(
        "def helper_step(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    graph = {
        "nodes": [
            {"id": "n1", "label": "run_pipeline()", "source_file": "src/core.py", "source_location": "L2", "file_type": "code", "_callable": True, "community": 0},
            {"id": "n2", "label": "helper_step()", "source_file": "src/helper.py", "source_location": "L1", "file_type": "code", "_callable": True, "community": 0},
        ],
        "links": [
            {"source": "n1", "target": "n2", "relation": "calls"},
        ],
    }

    out_dir = tmp_path / "graphify-out"
    res = build_and_write_cue_index(
        tmp_path,
        graph,
        out_dir=out_dir,
        revision=7,
        graph_mtime_ns=123456789,
        graph_size=9999,
    )
    gidx_path = Path(res["path"])
    assert gidx_path.is_file()
    raw = gidx_path.read_bytes()

    assert HEADER_SIZE == 64
    assert FILE_DIR_SIZE == 24
    assert TOKEN_DIR_SIZE == 20
    (
        magic,
        version,
        flags,
        rev,
        gmtime,
        gsize,
        fcount,
        tcount,
        fdir_off,
        tdir_off,
        pay_off,
    ) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])
    assert magic == GCUE_MAGIC
    assert version == GCUE_VERSION
    assert flags == 0
    assert rev == 7
    assert gmtime == 123456789
    assert gsize == 9999
    assert fcount == 2
    assert tcount > 0
    assert fdir_off == 64
    assert tdir_off == 64 + fcount * FILE_DIR_SIZE
    assert pay_off == tdir_off + tcount * TOKEN_DIR_SIZE

    f_hashes = [
        struct.unpack(FILE_DIR_FMT, raw[fdir_off + i * FILE_DIR_SIZE : fdir_off + (i + 1) * FILE_DIR_SIZE])[0]
        for i in range(fcount)
    ]
    assert f_hashes == sorted(f_hashes)
    t_hashes = [
        struct.unpack(TOKEN_DIR_FMT, raw[tdir_off + i * TOKEN_DIR_SIZE : tdir_off + (i + 1) * TOKEN_DIR_SIZE])[0]
        for i in range(tcount)
    ]
    assert t_hashes == sorted(t_hashes)

    rec = lookup_file_gidx(gidx_path, r"SRC\CORE.PY")
    assert rec is not None
    expected_keys = {
        "relPath", "sigHash", "lines", "bytes", "rawTokens", "communityId",
        "inDegree", "outDegree", "affectedFilesEst", "summary", "summarySource",
        "symbols", "cues",
    }
    assert expected_keys.issubset(rec.keys())
    assert rec["relPath"] == "src/core.py"
    assert rec["summarySource"] == "docstring"

    tok_hits = search_token_gidx(gidx_path, "pipeline")
    assert any(r["relPath"] == "src/core.py" for r, _ in tok_hits)
    assert len(tok_hits) <= MAX_POSTINGS_PER_TOKEN

    sidecar_path = out_dir / "cues-sidecar.json"
    sidecar_path.write_text(
        json.dumps({
            "schemaVersion": 1,
            "modelTag": "qwen4-test",
            "entries": {
                "src/core.py": {
                    "sigHash": rec["sigHash"],
                    "summary": "Enriched hub summary for core pipeline orchestration.",
                },
                "src/helper.py": {
                    "sigHash": "stale_mismatch_00",
                    "summary": "Must NOT be applied because sigHash is stale.",
                },
            },
        }),
        encoding="utf-8",
    )
    res2 = build_and_write_cue_index(tmp_path, graph, out_dir=out_dir, revision=8)
    assert res2["sidecarMerged"] is True
    decoded = read_gidx(gidx_path)
    assert decoded["header"]["flags"] & FLAG_SIDECAR_MERGED
    core_rec = lookup_file_gidx(gidx_path, "src/core.py")
    helper_rec = lookup_file_gidx(gidx_path, "src/helper.py")
    assert core_rec["summary"] == "Enriched hub summary for core pipeline orchestration."
    assert core_rec["summarySource"] == "llm_sidecar"
    assert helper_rec["summarySource"] != "llm_sidecar"
    assert "Must NOT be applied" not in helper_rec["summary"]

    sidecar_path.write_text("{not valid json!!!", encoding="utf-8")
    res3 = build_and_write_cue_index(tmp_path, graph, out_dir=out_dir, revision=9)
    assert res3["sidecarMerged"] is False
    assert read_gidx(gidx_path)["header"]["flags"] == 0


def test_cues_enrich_fails_open_offline_and_blocks_cloud(tmp_path: Path):
    res = enrich_cues_sidecar(tmp_path, max_hubs=10, endpoint="http://127.0.0.1:19", timeout_s=0.3)
    assert res["skippedGpuOffline"] is True
    assert res["enrichedCount"] == 0

    cloud_res = enrich_cues_sidecar(tmp_path, endpoint="https://api.openai.com/v1", timeout_s=0.3)
    assert cloud_res["skippedGpuOffline"] is True
    assert cloud_res["reason"] == "non_local_endpoint_blocked"

    proc = subprocess.run(
        [sys.executable, "-m", "graphify", "enrich-cues", "--root", str(tmp_path), "--endpoint", "http://127.0.0.1:19", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout)
    assert parsed["skippedGpuOffline"] is True


def test_net_token_gate_and_worker_cues_preservation(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))

    assert compute_dynamic_seed_budget(7) == 0
    assert compute_dynamic_seed_budget(8) == 198
    ok_tiny, _, r_tiny = evaluate_net_token_gate(code_files=5, line_count=300, raw_tokens=4000, injected_tokens=100)
    assert not ok_tiny and r_tiny == "tiny_repo"
    ok_small, _, r_small = evaluate_net_token_gate(code_files=20, line_count=100, raw_tokens=2000, injected_tokens=100)
    assert not ok_small and r_small == "small_file"
    ok_neg, net_neg, r_neg = evaluate_net_token_gate(code_files=20, line_count=150, raw_tokens=300, injected_tokens=120, t_frame=T_FRAME_TOKENS)
    assert not ok_neg and r_neg == "net_negative" and net_neg < 0
    ok_pos, net_pos, r_pos = evaluate_net_token_gate(code_files=20, line_count=300, raw_tokens=2500, injected_tokens=120, t_frame=T_FRAME_TOKENS)
    assert ok_pos and r_pos == "net_positive" and net_pos > 0

    tiny_repo = tmp_path / "tiny_repo"
    tiny_repo.mkdir()
    (tiny_repo / "pyproject.toml").write_text("[project]\nname='tiny'\n", encoding="utf-8")
    (tiny_repo / "only.py").write_text(
        "\n".join(["def solo(): return 1"] + [f"def f_{i}(): return {i}" for i in range(180)]),
        encoding="utf-8",
    )
    assert run_worker(tiny_repo, reason="init", blocking=True, coalesce_ms=0) is True
    assert (tiny_repo / "graphify-out" / "cues.gidx").is_file()
    st_tiny = json.loads((tiny_repo / "graphify-out" / "auto_state.json").read_text(encoding="utf-8"))
    assert st_tiny["base_seed_cache"]["text"] == ""
    assert st_tiny["base_seed_cache"]["token_estimate"] == 0

    repo = tmp_path / ".gemini" / "antigravity" / "scratch" / "full_repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='full'\n", encoding="utf-8")
    (repo / "scheduler.py").write_text(
        '"""Schedules distributed graph rebuilds with priority queues."""\n'
        "from worker_mod import execute_job\n\n"
        "def dispatch_job(job_id: str) -> int:\n"
        "    return execute_job(job_id)\n\n"
        + "\n".join(
            f"def schedule_stage_{i}(payload: dict) -> str: return f'stage-{i}-{{payload}}'"
            for i in range(210)
        )
        + "\n",
        encoding="utf-8",
    )
    (repo / "worker_mod.py").write_text(
        '"""Executes queued background jobs safely."""\n'
        "def execute_job(job_id: str) -> int:\n    return len(job_id)\n",
        encoding="utf-8",
    )
    (repo / "test_scheduler.py").write_text(
        "from scheduler import dispatch_job\n\ndef test_dispatch():\n    assert dispatch_job('a') == 1\n",
        encoding="utf-8",
    )
    for i in range(6):
        (repo / f"svc_{i}.py").write_text(f"def svc_fn_{i}(v):\n    return v + {i}\n", encoding="utf-8")

    assert run_worker(repo, reason="init", blocking=True, coalesce_ms=0) is True
    out_dir = repo / "graphify-out"
    assert (out_dir / "cues.gidx").is_file()
    assert (out_dir / "auto_state.json").is_file()

    ev_big = NormalizedHookEvent(
        host="antigravity",
        kind="tool_guard",
        raw_event="PreToolUse",
        conversation_id="conv-cues-1",
        workspace_root=str(repo),
        cwd=str(repo),
        tool_name="read_file",
        tool_args={"Path": str(repo / "scheduler.py")},
    )
    dec_big = evaluate_tool_guard(ev_big, str(repo), "proj_full", AutoConfig())
    assert dec_big.kind == "deny"
    assert "Schedules distributed graph rebuilds" in dec_big.reason
    assert "See also:" in dec_big.reason

    gp = str(out_dir / "graph.json")
    out_buf, err_buf = io.StringIO(), io.StringIO()
    assert terse.dispatch_terse("outline", ["scheduler.py", "--graph", gp], out=out_buf, err=err_buf) == 0
    assert "Summary: Schedules distributed graph rebuilds" in out_buf.getvalue()
    assert "See also:" in out_buf.getvalue()

    out_def, err_def = io.StringIO(), io.StringIO()
    assert terse.dispatch_terse("def", ["dispatch_job", "--graph", gp], out=out_def, err=err_def) == 0
    assert "Summary: Schedules distributed graph rebuilds" in out_def.getvalue()

    out_cues, err_cues = io.StringIO(), io.StringIO()
    assert terse.cmd_cues(gp, "scheduler.py", out_cues, err_cues) == 0
    assert "Schedules distributed graph rebuilds" in out_cues.getvalue()
    assert "See also:" in out_cues.getvalue()
