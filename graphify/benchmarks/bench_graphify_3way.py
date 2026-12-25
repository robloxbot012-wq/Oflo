"""Lab-style 3-way Graphify benchmark: Original vs Older Auto-Graphify Fork vs New Graphify (cues.gidx + NetTokenGate).

Evaluates real repositories (e.g. Offload 48 MB, JStack 13 MB) across:
  1. SWE-bench / RepoBench / CrossCodeEval-style multi-file localization (Recall@5, hop reduction, 100% disk anchors)
  2. Long-context NIAH / multi-hop retrieval & god-node spam reduction vs degree-sorted baseline
  3. Stratified small (<=100L), medium (101-350L), large (>350L) read/grep context-efficiency & p50/p95 ms latency
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure local graphify package is importable when invoked directly
_GRAPHIFY_ROOT = Path(__file__).resolve().parents[1]
if str(_GRAPHIFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_GRAPHIFY_ROOT))

from graphify.auto.delta import render_file_outline
from graphify.auto.guard import (
    NET_MARGIN_TOKENS,
    T_FRAME_TOKENS,
    evaluate_net_token_gate,
    projected_saved_tokens,
)
from graphify.auto.models import estimate_tokens
from graphify.auto.seed import is_noise_source_path, is_non_symbol_node
from graphify.cues import (
    _edge_src,
    _edge_tgt,
    lookup_file_gidx,
    normalize_rel_path,
    read_gidx,
    search_token_gidx,
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _load_graph_timed(graph_path: Path) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return data, dt_ms


def _benchmark_repo(
    repo_root: Path,
    *,
    rust_bin: Path | None = None,
    max_queries: int = 60,
) -> dict[str, Any]:
    out_dir = repo_root / "graphify-out"
    graph_path = out_dir / "graph.json"
    sym_idx_path = out_dir / ".auto_symbol_index.json"
    gidx_path = out_dir / "cues.gidx"

    if not graph_path.is_file():
        raise FileNotFoundError(f"Missing {graph_path}")
    if not gidx_path.is_file():
        raise FileNotFoundError(f"Missing {gidx_path} — run worker first on {repo_root}")

    graph_bytes = graph_path.stat().st_size
    gidx_bytes = gidx_path.stat().st_size
    sym_idx_bytes = sym_idx_path.stat().st_size if sym_idx_path.is_file() else 0

    # 1. Measure raw graph.json parse time (Original Graphify cold query cost)
    graph_data, orig_parse_ms = _load_graph_timed(graph_path)
    orig_parse_samples = [orig_parse_ms]
    # Run 2 additional loads only for smaller graphs (<25MB) to keep total runtime crisp
    if graph_bytes < 25_000_000:
        for _ in range(2):
            _, dt = _load_graph_timed(graph_path)
            orig_parse_samples.append(dt)

    # Load .auto_symbol_index.json (Older Auto-Graphify Fork)
    old_idx_samples: list[float] = []
    sym_index: dict[str, Any] = {}
    if sym_idx_path.is_file():
        for _ in range(5):
            t0 = time.perf_counter()
            sym_index = json.loads(sym_idx_path.read_text(encoding="utf-8"))
            old_idx_samples.append((time.perf_counter() - t0) * 1000.0)

    # Decode cues.gidx metadata for evaluation
    decoded = read_gidx(gidx_path)
    cue_records = {normalize_rel_path(r["relPath"]): r for r in decoded["files"]}

    # Build ground-truth structural graph (excluding rationale_for noise)
    nodes = graph_data.get("nodes") or []
    links = graph_data.get("links") or graph_data.get("edges") or []
    id_to_file: dict[str, str] = {}
    node_deg: Counter[str] = Counter()
    excluded: set[str] = set()

    for n in nodes:
        nid = str(n.get("id") or "")
        if not nid:
            continue
        if is_non_symbol_node(n):
            excluded.add(nid)
            continue
        rel = normalize_rel_path(str(n.get("source_file") or ""))
        if rel:
            id_to_file[nid] = rel

    file_neighbors_deg: dict[str, Counter[str]] = defaultdict(Counter)
    file_total_deg: Counter[str] = Counter()

    for e in links:
        rel = str(e.get("relation") or "").strip().lower()
        if rel == "rationale_for":
            continue
        u = _edge_src(e)
        v = _edge_tgt(e)
        if not u or not v or u == v or u in excluded or v in excluded:
            continue
        fu = id_to_file.get(u)
        fv = id_to_file.get(v)
        if not fu or not fv:
            continue
        node_deg[u] += 1
        node_deg[v] += 1
        if fu != fv:
            file_neighbors_deg[fu][fv] += 1
            file_neighbors_deg[fv][fu] += 1
            file_total_deg[fu] += 1
            file_total_deg[fv] += 1

    # Identify top-1% god-node files (highest cross-file degree hubs)
    ranked_hubs = sorted(file_total_deg.items(), key=lambda kv: (-kv[1], kv[0]))
    top1pct_k = max(3, int(math.ceil(len(ranked_hubs) * 0.01)))
    god_files = {f for f, _ in ranked_hubs[:top1pct_k]}

    # -----------------------------------------------------------------------
    # Suite 1 & 2: Multi-File Localization (SWE-bench/RepoBench) & God-Node Spam (NIAH)
    # -----------------------------------------------------------------------
    eval_files: list[str] = []
    for rel, rec in sorted(cue_records.items()):
        if is_noise_source_path(rel):
            continue
        if not (repo_root / rel).is_file():
            continue
        nbrs = file_neighbors_deg.get(rel)
        if not nbrs or len(nbrs) < 2:
            continue
        # Specific ground-truth dependencies = real disk neighbors outside top-1% god-nodes
        specific_nbrs = [f for f in nbrs if f not in god_files and (repo_root / f).is_file()]
        if len(specific_nbrs) >= 2:
            eval_files.append(rel)

    # Deterministic stride sampling up to max_queries
    if len(eval_files) > max_queries:
        step = len(eval_files) / max_queries
        eval_files = [eval_files[int(i * step)] for i in range(max_queries)]

    orig_recalls: list[float] = []
    old_recalls: list[float] = []
    new_recalls: list[float] = []

    orig_god_hits = 0
    orig_total_recs = 0
    new_god_hits = 0
    new_total_recs = 0

    valid_anchors = 0
    total_anchors = 0
    hops_saved_count = 0

    # Pre-index older auto_symbol_index files for quick label-to-file mapping
    old_label_to_files: dict[str, set[str]] = defaultdict(set)
    for fp, sym_map in (sym_index.get("files") or {}).items():
        nfp = normalize_rel_path(fp)
        for entry in sym_map.values():
            lbl = str(entry.get("label") or "").strip()
            if lbl:
                old_label_to_files[lbl].add(nfp)

    for rel in eval_files:
        nbrs = file_neighbors_deg[rel]
        specific_truth = {f for f in nbrs if f not in god_files and (repo_root / f).is_file()}
        denom = min(5, len(specific_truth))
        if denom == 0:
            continue

        # (A) Original Graphify baseline: degree-sorted neighbors (classic explain/query hub bias)
        orig_top5 = sorted(
            nbrs.keys(),
            key=lambda f: (-file_total_deg[f], -nbrs[f], f),
        )[:5]
        orig_recalls.append(len(set(orig_top5) & specific_truth) / denom)
        orig_god_hits += sum(1 for f in orig_top5 if f in god_files)
        orig_total_recs += len(orig_top5)

        # (B) Older Auto-Graphify Fork: direct outgoing symbol labels from .auto_symbol_index.json
        old_cands: Counter[str] = Counter()
        for entry in (sym_index.get("files") or {}).get(rel, {}).values():
            for out_tag in entry.get("outs") or ():
                if ":" in out_tag:
                    tgt_lbl = out_tag.split(":", 1)[1]
                    for tgt_f in old_label_to_files.get(tgt_lbl, ()):
                        if tgt_f != rel:
                            old_cands[tgt_f] += 1
        old_top5 = [f for f, _ in old_cands.most_common(5)]
        old_recalls.append(len(set(old_top5) & specific_truth) / denom)

        # (C) New Graphify: cues.gidx Adamic-Adar + 2-hop PPR + TF-IDF + Test + MMR
        rec = cue_records[rel]
        cues = rec.get("cues") or []
        new_top5 = [normalize_rel_path(c["file"]) for c in cues[:5]]
        hit_cnt = len(set(new_top5) & specific_truth)
        new_recalls.append(hit_cnt / denom)
        if hit_cnt >= 1:
            hops_saved_count += 1
        new_god_hits += sum(1 for f in new_top5 if f in god_files)
        new_total_recs += len(new_top5)

        for c in cues:
            total_anchors += 1
            cf = normalize_rel_path(c.get("file", ""))
            cl = int(c.get("line") or 0)
            if cf and cl >= 1 and (repo_root / cf).is_file():
                valid_anchors += 1

    orig_god_rate = (orig_god_hits / orig_total_recs) if orig_total_recs else 0.0
    new_god_rate = (new_god_hits / new_total_recs) if new_total_recs else 0.0
    god_spam_reduction = (
        (orig_god_rate - new_god_rate) / orig_god_rate * 100.0
        if orig_god_rate > 0.0
        else 0.0
    )

    # -----------------------------------------------------------------------
    # Suite 3: Stratified Small / Medium / Large Read & Grep Context Efficiency
    # -----------------------------------------------------------------------
    small_files: list[dict[str, Any]] = []
    med_files: list[dict[str, Any]] = []
    large_files: list[dict[str, Any]] = []

    for rel, rec in sorted(cue_records.items()):
        if is_noise_source_path(rel) or not (repo_root / rel).is_file():
            continue
        ln = int(rec.get("lines") or 0)
        if ln <= 0:
            continue
        if ln <= 100:
            small_files.append(rec)
        elif ln <= 350:
            med_files.append(rec)
        else:
            large_files.append(rec)

    def _pick(items: list[dict[str, Any]], k: int = 25) -> list[dict[str, Any]]:
        if len(items) <= k:
            return items
        step = len(items) / k
        return [items[int(i * step)] for i in range(k)]

    strata = {
        "small_le100L": _pick(small_files, 25),
        "medium_101_350L": _pick(med_files, 25),
        "large_gt350L": _pick(large_files, 25),
    }

    code_files_total = len(cue_records)
    old_net_tokens = 0
    old_net_neg_count = 0
    old_small_suppressed = 0
    new_net_tokens = 0
    new_net_neg_count = 0
    new_small_suppressed = 0
    strata_report: dict[str, dict[str, Any]] = {}

    for sname, sfiles in strata.items():
        s_old_net = 0
        s_old_neg = 0
        s_new_net = 0
        s_new_neg = 0

        for rec in sfiles:
            rel = rec["relPath"]
            ln = int(rec["lines"])
            raw_tok = int(rec["rawTokens"])

            # Older Auto-Graphify Fork: legacy 50-line threshold, no NetTokenGate / T_frame check
            old_outline = render_file_outline(sym_index, rel, max_symbols=18)
            if ln > 50 and old_outline:
                old_msg = (
                    f"Graph-first token guard: '{rel}' ({ln} lines) is already indexed in graphify-out/. "
                    f"Symbols: {old_outline}. Re-call read_file with StartLine/EndLine."
                )
                old_inj = estimate_tokens(old_msg)
                old_delta = projected_saved_tokens(ln, raw_tok) - (old_inj + T_FRAME_TOKENS)
                s_old_net += old_delta
                if old_delta < 0:
                    s_old_neg += 1
            elif sname == "small_le100L":
                old_small_suppressed += 1

            # New Graphify: compact cues.gidx summary + cues + NetTokenGate (<=100L, <8 files, T_frame=140)
            syms = rec.get("symbols") or []
            sym_str = ", ".join(f"{s['label']}:{s['line']}" for s in syms[:8])
            cue_str = "; ".join(f"{c['label']} ({c['file']}:{c['line']}, {c['rel']})" for c in (rec.get("cues") or [])[:2])
            short_sum = str(rec.get("summary") or "")
            if len(short_sum) > 110:
                short_sum = short_sum[:107].rstrip() + "..."
            new_msg = (
                f"Graph-first token guard: '{rel}' ({ln} lines). "
                f"Summary: {short_sum}. Symbols: {sym_str}. See also: {cue_str}."
            )
            new_inj = estimate_tokens(new_msg)
            allow_emit, net_saved, _reason = evaluate_net_token_gate(
                code_files=code_files_total,
                line_count=ln,
                raw_tokens=raw_tok,
                injected_tokens=new_inj,
                t_frame=T_FRAME_TOKENS,
                margin=NET_MARGIN_TOKENS,
            )
            if allow_emit:
                s_new_net += net_saved
                if net_saved < 0:
                    s_new_neg += 1
            elif sname == "small_le100L":
                new_small_suppressed += 1

        old_net_tokens += s_old_net
        old_net_neg_count += s_old_neg
        new_net_tokens += s_new_net
        new_net_neg_count += s_new_neg
        strata_report[sname] = {
            "files": len(sfiles),
            "originalNetTokens": 0,
            "olderAutoNetTokens": s_old_net,
            "olderAutoNetNegativeCount": s_old_neg,
            "newGraphifyNetTokens": s_new_net,
            "newGraphifyNetNegativeCount": s_new_neg,
        }

    # Tiny-repo (<8 files) suppression verification
    tiny_allow, _, tiny_reason = evaluate_net_token_gate(
        code_files=5, line_count=250, raw_tokens=3000, injected_tokens=110
    )

    # -----------------------------------------------------------------------
    # Latency Measurements (Python cues.gidx O(log N), Python hook cold start, optional Rust bin)
    # -----------------------------------------------------------------------
    gidx_lookup_ms: list[float] = []
    gidx_token_ms: list[float] = []
    sample_paths = eval_files[:40] if eval_files else list(cue_records.keys())[:40]
    for rp in sample_paths:
        t0 = time.perf_counter()
        got = lookup_file_gidx(gidx_path, rp)
        gidx_lookup_ms.append((time.perf_counter() - t0) * 1000.0)
        if got and got.get("symbols"):
            sym_tok = str(got["symbols"][0]["label"]).rstrip("()").lstrip(".")
            t1 = time.perf_counter()
            search_token_gidx(gidx_path, sym_tok)
            gidx_token_ms.append((time.perf_counter() - t1) * 1000.0)

    # Measure Older Auto-Graphify Python hook_fastpath.py subprocess cold start (3 trials)
    fastpath_script = _GRAPHIFY_ROOT / "graphify" / "auto" / "hook_fastpath.py"
    old_hook_ms: list[float] = []
    if fastpath_script.is_file() and sample_paths:
        probe_payload = json.dumps({
            "conversationId": "bench-3way-probe",
            "cwd": str(repo_root),
            "invocationNum": 1,
        })
        for _ in range(3):
            t0 = time.perf_counter()
            subprocess.run(
                [sys.executable, "-S", str(fastpath_script), "--host", "antigravity", "--event", "PreInvocation", "--auto-graphify-hook"],
                input=probe_payload,
                capture_output=True,
                text=True,
                timeout=15,
            )
            old_hook_ms.append((time.perf_counter() - t0) * 1000.0)

    # Optional Rust hot-path benchmark if --rust-bin passed
    rust_hot_ms: list[float] = []
    if rust_bin is not None and rust_bin.is_file() and sample_paths:
        target_abs = str(repo_root / sample_paths[0])
        hook_payload = json.dumps({
            "conversationId": "bench-3way-rust",
            "cwd": str(repo_root),
            "toolCall": {"name": "read_file", "args": {"Path": target_abs, "StartLine": 1, "EndLine": 40}},
        })
        for _ in range(5):
            t0 = time.perf_counter()
            subprocess.run(
                [str(rust_bin), "hook", "read"],
                input=hook_payload,
                capture_output=True,
                text=True,
                timeout=10,
            )
            rust_hot_ms.append((time.perf_counter() - t0) * 1000.0)

    small_total = len(strata["small_le100L"])
    return {
        "repo": repo_root.name,
        "repoRoot": str(repo_root),
        "artifacts": {
            "graphJsonMB": round(graph_bytes / 1_000_000, 2),
            "symbolIndexKB": round(sym_idx_bytes / 1024, 1),
            "cuesGidxKB": round(gidx_bytes / 1024, 1),
            "compressionVsGraphX": round(graph_bytes / max(1, gidx_bytes), 1),
            "indexedFiles": code_files_total,
            "evaluatedQueries": len(eval_files),
        },
        "localization": {
            "originalRecallAt5": round(statistics.mean(orig_recalls), 4) if orig_recalls else 0.0,
            "olderAutoRecallAt5": round(statistics.mean(old_recalls), 4) if old_recalls else 0.0,
            "newGraphifyRecallAt5": round(statistics.mean(new_recalls), 4) if new_recalls else 0.0,
            "oneShotHopReductionPct": round(100.0 * hops_saved_count / max(1, len(eval_files)), 1),
            "diskAnchorValidityPct": round(100.0 * valid_anchors / max(1, total_anchors), 2),
        },
        "niahGodNodeDampening": {
            "godNodeFilesTop1Pct": len(god_files),
            "originalGodNodeSpamPct": round(orig_god_rate * 100.0, 2),
            "newGraphifyGodNodeSpamPct": round(new_god_rate * 100.0, 2),
            "godNodeSpamReductionPct": round(god_spam_reduction, 1),
        },
        "contextEfficiency": {
            "tFrameTokens": T_FRAME_TOKENS,
            "originalNetCloudTokensSaved": 0,
            "olderAutoNetCloudTokensSaved": old_net_tokens,
            "olderAutoNetNegativeEmissions": old_net_neg_count,
            "olderAutoSmallFileSuppressionPct": round(100.0 * old_small_suppressed / max(1, small_total), 1),
            "newGraphifyNetCloudTokensSaved": new_net_tokens,
            "newGraphifyNetNegativeEmissions": new_net_neg_count,
            "newGraphifySmallFileSuppressionPct": round(100.0 * new_small_suppressed / max(1, small_total), 1),
            "tinyRepoSuppressed": (not tiny_allow) and tiny_reason == "tiny_repo",
            "strata": strata_report,
        },
        "latencyMs": {
            "originalGraphJsonParseP50": round(_percentile(orig_parse_samples, 50), 2),
            "olderAutoSymbolIndexP50": round(_percentile(old_idx_samples, 50), 2),
            "olderAutoPyHookColdP50": round(_percentile(old_hook_ms, 50), 2),
            "newGidxFileLookupP50": round(_percentile(gidx_lookup_ms, 50), 3),
            "newGidxFileLookupP95": round(_percentile(gidx_lookup_ms, 95), 3),
            "newGidxTokenLookupP50": round(_percentile(gidx_token_ms, 50), 3),
            "newGidxTokenLookupP95": round(_percentile(gidx_token_ms, 95), 3),
            "newRustHookSubprocessP50": round(_percentile(rust_hot_ms, 50), 2) if rust_hot_ms else None,
            "newRustHookSubprocessP95": round(_percentile(rust_hot_ms, 95), 2) if rust_hot_ms else None,
        },
    }


def _print_markdown_report(results: list[dict[str, Any]]) -> None:
    print("# 3-Way Graphify Lab Benchmark Report")
    print()
    for r in results:
        art = r["artifacts"]
        loc = r["localization"]
        god = r["niahGodNodeDampening"]
        eff = r["contextEfficiency"]
        lat = r["latencyMs"]
        print(f"## Repo: {r['repo']} (`graph.json` = {art['graphJsonMB']} MB, `cues.gidx` = {art['cuesGidxKB']} KB, {art['compressionVsGraphX']}x smaller, {art['indexedFiles']} files)")
        print()
        print("| Metric | (A) Original Graphify | (B) Older Auto-Graphify Fork | (C) New Graphify (`cues.gidx` + `NetTokenGate`) |")
        print("| --- | ---: | ---: | ---: |")
        print(f"| Multi-File Localization Recall@5 (n={art['evaluatedQueries']}) | {loc['originalRecallAt5']:.3f} | {loc['olderAutoRecallAt5']:.3f} | **{loc['newGraphifyRecallAt5']:.3f}** |")
        print(f"| 1-Shot Hop Reduction / Disk Anchor Validity | n/a | n/a | **{loc['oneShotHopReductionPct']}% / {loc['diskAnchorValidityPct']}%** |")
        print(f"| Top-1% God-Node Spam Rate | {god['originalGodNodeSpamPct']}% | n/a | **{god['newGraphifyGodNodeSpamPct']}% ({god['godNodeSpamReductionPct']}% reduction)** |")
        print(f"| Net Cloud Tokens Saved (incl. T_frame={eff['tFrameTokens']}) | {eff['originalNetCloudTokensSaved']} | {eff['olderAutoNetCloudTokensSaved']} | **{eff['newGraphifyNetCloudTokensSaved']}** |")
        print(f"| Net-Negative Guard Emissions | 0 | {eff['olderAutoNetNegativeEmissions']} | **{eff['newGraphifyNetNegativeEmissions']}** |")
        print(f"| Small-File (<=100L) Suppression | 100.0% | {eff['olderAutoSmallFileSuppressionPct']}% | **{eff['newGraphifySmallFileSuppressionPct']}%** |")
        print(f"| Warm Lookup Latency p50 / p95 (ms) | {lat['originalGraphJsonParseP50']} ms | {lat['olderAutoSymbolIndexP50']} ms (hook {lat['olderAutoPyHookColdP50']} ms) | **{lat['newGidxFileLookupP50']} / {lat['newGidxFileLookupP95']} ms** |")
        if lat["newRustHookSubprocessP50"] is not None:
            print(f"| Rust Subprocess Hook p50 / p95 (ms) | n/a | {lat['olderAutoPyHookColdP50']} ms (Python) | **{lat['newRustHookSubprocessP50']} / {lat['newRustHookSubprocessP95']} ms** |")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3-Way Graphify Lab Benchmark")
    parser.add_argument(
        "--repos",
        nargs="+",
        default=[
            str(Path(__file__).resolve().parents[2]),
            str(Path(__file__).resolve().parents[3] / "JStack"),
        ],
        help="Repository roots containing graphify-out/graph.json and cues.gidx",
    )
    parser.add_argument("--rust-bin", default=None, help="Optional path to jstack-fast.exe for Rust subprocess timing")
    parser.add_argument("--max-queries", type=int, default=60)
    parser.add_argument("--json-out", default=None, help="Optional path to write full JSON results")
    args = parser.parse_args(argv)

    rust_path = Path(args.rust_bin) if args.rust_bin else None
    results: list[dict[str, Any]] = []
    for raw_repo in args.repos:
        rp = Path(raw_repo).resolve()
        if not (rp / "graphify-out" / "graph.json").is_file():
            print(f"Skipping {rp}: missing graphify-out/graph.json", file=sys.stderr)
            continue
        results.append(_benchmark_repo(rp, rust_bin=rust_path, max_queries=args.max_queries))

    if not results:
        print("error: no benchmarkable repositories found", file=sys.stderr)
        return 1

    _print_markdown_report(results)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
