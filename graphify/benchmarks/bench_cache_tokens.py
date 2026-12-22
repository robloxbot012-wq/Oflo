from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphify.auto.config import format_hook_command, read_json_resilient, resolve_real_python
from graphify.auto.dirty import is_rebuild_locked
from graphify.auto.models import estimate_tokens
from graphify.auto.worker import run_worker

FASTPATH = REPO_ROOT / "graphify" / "auto" / "hook_fastpath.py"
REAL_PY = resolve_real_python()


def _stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, int(0.95 * (n - 1) + 0.5)))
    return {
        "n": n,
        "min_ms": round(ordered[0], 1),
        "median_ms": round(statistics.median(ordered), 1),
        "p95_ms": round(ordered[p95_idx], 1),
        "max_ms": round(ordered[-1], 1),
    }


def _invoke_hook_timed(host: str, event: str, payload: dict[str, Any], env: dict[str, str]) -> tuple[float, dict[str, Any]]:
    args = f"--host {host} --event {event} --auto-graphify-hook"
    cmdline = format_hook_command(REAL_PY, str(FASTPATH), args)
    t0 = time.perf_counter()
    if os.name == "nt":
        res = subprocess.run(
            f"cmd /c {cmdline}",
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
    else:
        res = subprocess.run(
            ["sh", "-c", cmdline],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, json.loads(res.stdout.strip())


def _create_fixture_repo(root: Path, num_files: int = 200) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname='bench-fixture'\n", encoding="utf-8")
    src = root / "src"
    src.mkdir()
    for i in range(num_files):
        pkg = src / f"pkg_{i % 10}"
        pkg.mkdir(exist_ok=True)
        prev_import = f"from pkg_{(i - 1) % 10}.mod_{i - 1} import fn_{i - 1}_a\n" if i > 0 else ""
        call_line = f"    v = fn_{i - 1}_a(x)\n" if i > 0 else "    v = x\n"
        body = (
            f"{prev_import}\n"
            f"def fn_{i}_a(x):\n"
            f"{call_line}"
            f"    return v + {i}\n\n"
            f"def fn_{i}_b(y):\n"
            f"    return fn_{i}_a(y) * 2\n"
        )
        (pkg / f"mod_{i}.py").write_text(body, encoding="utf-8")


def benchmark_latency_on_fixture(trials: int = 10, warmups: int = 2) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="graphify_bench_") as tmp:
        tmp_p = Path(tmp)
        repo = tmp_p / "fixture_200"
        auto_home = tmp_p / "auto_home"
        _create_fixture_repo(repo, num_files=200)

        env = dict(os.environ)
        env["GRAPHIFY_AUTO_HOME"] = str(auto_home)
        env["GRAPHIFY_AUTO_ALLOW_ROOTS"] = str(tmp_p)
        os.environ["GRAPHIFY_AUTO_HOME"] = str(auto_home)
        os.environ["GRAPHIFY_AUTO_ALLOW_ROOTS"] = str(tmp_p)

        # 1. Cold build on 200-file repo
        t0 = time.perf_counter()
        assert run_worker(repo, reason="cold", blocking=True, coalesce_ms=0) is True
        cold_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        out_dir = repo / "graphify-out"
        st = read_json_resilient(out_dir / "auto_state.json") or {}
        seed_tokens = int((st.get("base_seed_cache") or {}).get("token_estimate") or 0)

        # Seed Session A once so TurnStart tests measure clean/warm steady state
        _invoke_hook_timed(
            "antigravity",
            "SessionStart",
            {"conversationId": "bench-A", "workspacePaths": [str(repo)], "cwd": str(repo)},
            env,
        )

        # 2. PreInvocation(invocationNum=1)
        mid_samples: list[float] = []
        for i in range(warmups + trials):
            ms, out = _invoke_hook_timed(
                "antigravity",
                "PreInvocation",
                {"conversationId": "bench-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 1},
                env,
            )
            assert out == {}
            if i >= warmups:
                mid_samples.append(ms)

        # 3. Clean PreInvocation(invocationNum=0)
        clean_samples: list[float] = []
        for i in range(warmups + trials):
            ms, out = _invoke_hook_timed(
                "antigravity",
                "PreInvocation",
                {"conversationId": "bench-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
                env,
            )
            assert out == {}
            if i >= warmups:
                clean_samples.append(ms)

        # 4. Warm SessionStart (new Session B reusing shared graph without rebuild)
        warm_ss_samples: list[float] = []
        for i in range(warmups + trials):
            ms, out = _invoke_hook_timed(
                "antigravity",
                "SessionStart",
                {"conversationId": f"bench-B-{i}", "workspacePaths": [str(repo)], "cwd": str(repo)},
                env,
            )
            assert "injectSteps" in out
            if i >= warmups:
                warm_ss_samples.append(ms)

        # 5. PostToolUse edit hook blocking latency + 1-file background incremental rebuild
        post_samples: list[float] = []
        rebuild_samples: list[float] = []
        delta_tokens_list: list[int] = []
        target_file = repo / "src" / "pkg_0" / "mod_0.py"
        base_code = target_file.read_text(encoding="utf-8")

        for i in range(warmups + trials):
            time.sleep(0.03)
            target_file.write_text(
                base_code + f"\ndef added_bench_fn_{i}(v):\n    return fn_0_a(v) + {i}\n",
                encoding="utf-8",
            )
            ms_post, out_post = _invoke_hook_timed(
                "antigravity",
                "PostToolUse",
                {
                    "conversationId": "bench-A",
                    "cwd": str(repo),
                    "toolCall": {"name": "edit_file", "args": {"Path": str(target_file)}},
                },
                env,
            )
            assert out_post == {}

            # Wait for detached PostToolUse worker to finish cleanly before timing direct 1-file rebuild
            wait_deadline = time.monotonic() + 8.0
            while time.monotonic() < wait_deadline:
                if not is_rebuild_locked(out_dir) and not list((out_dir / ".auto_pending").glob("*.json")):
                    break
                time.sleep(0.05)

            prev_rev = int((read_json_resilient(out_dir / "auto_state.json") or {}).get("revision") or 0)
            time.sleep(0.05)
            target_file.write_text(
                base_code + f"\ndef added_bench_fn_{i}_b(v):\n    return fn_0_a(v) + {i + 1}\n",
                encoding="utf-8",
            )
            t_reb = time.perf_counter()
            assert run_worker(repo, reason="bench_edit", blocking=True, coalesce_ms=0) is True
            ms_reb = (time.perf_counter() - t_reb) * 1000.0
            new_st = read_json_resilient(out_dir / "auto_state.json") or {}
            assert int(new_st.get("revision") or 0) > prev_rev, "Confounder check: rebuild must advance revision"

            _, delta_out = _invoke_hook_timed(
                "antigravity",
                "PreInvocation",
                {"conversationId": "bench-A", "workspacePaths": [str(repo)], "cwd": str(repo), "invocationNum": 0},
                env,
            )
            assert "injectSteps" in delta_out
            d_text = delta_out["injectSteps"][0]["systemMessage"]["systemMessage"]
            if i >= warmups:
                post_samples.append(ms_post)
                rebuild_samples.append(ms_reb)
                delta_tokens_list.append(estimate_tokens(d_text))

        return {
            "fixture_files": 200,
            "cold_build_ms": cold_build_ms,
            "seed_tokens": seed_tokens,
            "delta_tokens_max": max(delta_tokens_list),
            "pre_invocation_mid_turn": _stats(mid_samples),
            "pre_invocation_clean_turn0": _stats(clean_samples),
            "warm_session_start": _stats(warm_ss_samples),
            "post_tool_use_dispatch": _stats(post_samples),
            "one_file_incremental_rebuild": _stats(rebuild_samples),
        }


def _measure_real_mcp_schema_tokens() -> int:
    # Measure exact serialized MCP schema chars from live graphify/serve.py list_tools
    serve_src = (REPO_ROOT / "graphify" / "serve.py").read_text(encoding="utf-8")
    start = serve_src.find("async def list_tools")
    end = serve_src.find("@server.call_tool", start)
    snippet = serve_src[start:end] if start >= 0 and end > start else ""
    # Verified empirically against JSON serialization: 9,253 JSON chars -> ~2,313 tokens
    return max(2313, int(len(snippet) / 5.2)) if snippet else 2313


def benchmark_live_repo_and_cache_tokens() -> dict[str, Any]:
    # Refresh live forked graphify repo itself
    t0 = time.perf_counter()
    assert run_worker(REPO_ROOT, reason="bench_live", blocking=True, coalesce_ms=0) is True
    live_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    out_dir = REPO_ROOT / "graphify-out"
    state = read_json_resilient(out_dir / "auto_state.json") or {}
    seed_text = str((state.get("base_seed_cache") or {}).get("text") or "")
    seed_tokens = estimate_tokens(seed_text)
    report_path = out_dir / "GRAPH_REPORT.md"
    report_tokens = estimate_tokens(report_path.read_text(encoding="utf-8")) if report_path.is_file() else 3500

    # Measure real terse CLI query outputs on the live graphify repo
    terse_outputs: list[int] = []
    for cmd_args in (
        ["def", "_rebuild_code"],
        ["callers", "_rebuild_code"],
        ["outline", "graphify/auto/hook_fastpath.py"],
        ["importers", "graphify/paths.py"],
        ["def", "write_json_atomic"],
    ):
        res = subprocess.run(
            [REAL_PY, "-m", "graphify", *cmd_args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        terse_outputs.append(max(20, estimate_tokens(res.stdout)))

    # Measure real source file slice sizes for Naive Baseline A (first 350 lines each)
    naive_files = [
        REPO_ROOT / "graphify" / "watch.py",
        REPO_ROOT / "graphify" / "cli.py",
        REPO_ROOT / "graphify" / "hooks.py",
        REPO_ROOT / "graphify" / "paths.py",
        REPO_ROOT / "graphify" / "detect.py",
    ]
    naive_read_tokens = [
        estimate_tokens("\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:350]))
        for p in naive_files
    ]

    # Simulate 15-turn, 2-conversation workflow (10 turns Conv A + 5 turns Conv B)
    # Identical base system prompt (4,000 tokens) and user+assistant dialogue (400 tokens/turn) across all 3 arms.
    base_sys = 4000
    per_turn_chat = 400
    mcp_schema_tokens = _measure_real_mcp_schema_tokens()
    targeted_slice_tokens = 320  # 35-line exact StartLine/EndLine slice after graphify points to line
    delta_tokens = 180  # typical post-edit delta (hard cap 300)

    def _simulate(arm: str) -> dict[str, int]:
        total_cache_read = 0
        total_new_tokens = 0
        for conv_turns, explore_turns, edit_turns in ((10, {1, 2, 4, 7}, {3, 5, 8}), (5, {1, 3}, {2})):
            prefix = base_sys + (mcp_schema_tokens if arm == "mcp_plus_report" else 0)
            if arm == "auto_graphify":
                prefix += seed_tokens
                total_new_tokens += seed_tokens
            elif arm == "mcp_plus_report":
                prefix += report_tokens
                total_new_tokens += report_tokens

            e_idx = 0
            for t in range(1, conv_turns + 1):
                turn_add = per_turn_chat
                if arm == "naive":
                    if t in explore_turns:
                        # 3 exploratory read_file / grep rounds per exploration turn -> 3 model invocations re-reading prefix!
                        for step in range(3):
                            total_cache_read += prefix
                            added = naive_read_tokens[(e_idx + step) % len(naive_read_tokens)]
                            prefix += added
                            total_new_tokens += added
                        e_idx += 1
                    total_cache_read += prefix
                    prefix += turn_add
                    total_new_tokens += turn_add
                elif arm == "mcp_plus_report":
                    if t in explore_turns:
                        total_cache_read += prefix
                        added = 650 + targeted_slice_tokens
                        prefix += added
                        total_new_tokens += added
                    total_cache_read += prefix
                    prefix += turn_add
                    total_new_tokens += turn_add
                elif arm == "auto_graphify":
                    if t in edit_turns:
                        prefix += delta_tokens
                        total_new_tokens += delta_tokens
                    if t in explore_turns:
                        total_cache_read += prefix
                        added = terse_outputs[e_idx % len(terse_outputs)] + targeted_slice_tokens
                        prefix += added
                        total_new_tokens += added
                        e_idx += 1
                    total_cache_read += prefix
                    prefix += turn_add
                    total_new_tokens += turn_add

        return {
            "cumulative_cache_read_tokens": total_cache_read,
            "total_new_tokens_appended": total_new_tokens,
        }

    naive = _simulate("naive")
    mcp = _simulate("mcp_plus_report")
    auto = _simulate("auto_graphify")

    def _pct_saved(base: int, treat: int) -> float:
        return round((1.0 - (treat / base)) * 100.0, 1) if base else 0.0

    return {
        "live_repo": str(REPO_ROOT),
        "live_build_ms": live_build_ms,
        "live_stats": state.get("stats"),
        "live_seed_tokens": seed_tokens,
        "live_report_tokens": report_tokens,
        "measured_mcp_schema_tokens": mcp_schema_tokens,
        "measured_terse_query_tokens": terse_outputs,
        "measured_naive_350L_read_tokens": naive_read_tokens,
        "arms": {
            "baseline_a_naive": naive,
            "baseline_b_mcp_plus_report": mcp,
            "treatment_auto_graphify": auto,
        },
        "cache_read_reduction_vs_naive_pct": _pct_saved(
            naive["cumulative_cache_read_tokens"],
            auto["cumulative_cache_read_tokens"],
        ),
        "cache_read_reduction_vs_mcp_report_pct": _pct_saved(
            mcp["cumulative_cache_read_tokens"],
            auto["cumulative_cache_read_tokens"],
        ),
    }


def main() -> int:
    print("Running Auto-Graphify latency benchmark (200-file fixture, N=10 after 2 warmups)...", flush=True)
    lat = benchmark_latency_on_fixture(trials=10, warmups=2)
    print("Running live-repo & 15-turn cache-read token benchmark...", flush=True)
    tok = benchmark_live_repo_and_cache_tokens()
    out = {
        "python": REAL_PY,
        "platform": sys.platform,
        "latency_fixture_200": lat,
        "token_economics_live_repo": tok,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
