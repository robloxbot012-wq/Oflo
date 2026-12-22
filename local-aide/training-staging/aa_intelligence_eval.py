#!/usr/bin/env python3
"""Artificial Analysis Intelligence Index (AAII v5-style) evaluator for Local-Aide Qwen4.

Computes a hierarchical 0-100 Intelligence Score using the AAII v5 weighting structure:
  - Coding (25%): frontier_code (60% -> 15%) + terminal_bench (40% -> 10%)
  - Knowledge Work (25%): briefcase (60% -> 15%) + automation_doc (40% -> 10%)
  - Science (25%): stem_science (60% -> 15%) + hard_math (40% -> 10%)
  - General (25%): omniscience with anti-hallucination penalty (60% -> 15%) + hard_reasoning (40% -> 10%)

Runs standardized pass@1 at temperature=0 via Ollama /api/chat and updates
A:\\qwen4-lora\\reports\\base_intelligence.json, intelligence_latest.json,
and A:\\qwen4-lora\\state\\training-status.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import adapter_state  # noqa: E402
import probe_grader  # noqa: E402

BASE_DIR = adapter_state.training_dir()
DEFAULT_CONFIG = BASE_DIR / "config.json"
DEFAULT_PROBES = BASE_DIR / "benchmarks" / "aa_intelligence_probes.jsonl"
DEFAULT_OLLAMA = "http://127.0.0.1:11439"
BASE_CACHE_PATH = BASE_DIR / "reports" / "base_intelligence.json"
LATEST_PATH = BASE_DIR / "reports" / "intelligence_latest.json"
STATUS_PATH = BASE_DIR / "state" / "training-status.json"
DEFAULT_AA_OFFICIAL_BASELINE = 25.0
DEFAULT_SYSTEM_PROMPT = "You are a precise technical assistant. Follow output formatting instructions strictly."


class EvalInfraError(RuntimeError):
    """Raised on HTTP/timeout/endpoint/suite-identity failure so gates fail closed."""


def assert_native_ollama(ollama_url: str, timeout: int = 10) -> str:
    url = f"{ollama_url.rstrip('/')}/api/version"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8-sig"))
    except Exception as exc:
        raise EvalInfraError(f"Failed to query {url}: {exc}") from exc
    ver = str(body.get("version") or "")
    if ver.endswith("-llama-router"):
        raise EvalInfraError(f"Refusing AA eval against llama-router ({url} returned {ver!r}).")
    return ver


def load_official_baseline(config_path: Path = DEFAULT_CONFIG) -> float:
    try:
        if config_path.is_file():
            cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
            val = cfg.get("aa_official_baseline")
            if isinstance(val, (int, float)) and 0.0 < float(val) <= 100.0:
                return round(float(val), 1)
    except Exception:
        pass
    return DEFAULT_AA_OFFICIAL_BASELINE


def calibrate_to_aa_baseline(raw_score: float, raw_base: float, official_baseline: float) -> float:
    """Calibrate local probe suite score proportionally to the official AA Intelligence Index baseline (0.1 resolution)."""
    if raw_base <= 0.0:
        return round(max(0.0, min(100.0, official_baseline)), 1)
    scaled = official_baseline * (float(raw_score) / float(raw_base))
    return round(max(0.0, min(100.0, scaled)), 1)


def build_calibrated_report(
    base_res: Dict[str, Any],
    cur_res: Dict[str, Any],
    official_baseline: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a calibrated Artificial Analysis Intelligence Index v5.0.2 report from raw base/current probe results."""
    baseline = round(float(official_baseline), 1) if official_baseline is not None else load_official_baseline()
    raw_base = float(base_res.get("raw_intelligence_score", base_res.get("intelligence_score", 0.0)))
    raw_cur = float(cur_res.get("raw_intelligence_score", cur_res.get("intelligence_score", 0.0)))
    cal_base = round(baseline, 1)
    cal_cur = calibrate_to_aa_baseline(raw_cur, raw_base, baseline)
    scale = (baseline / raw_base) if raw_base > 0 else 1.0
    cal_breakdown = {
        k: round(max(0.0, min(100.0, float(v) * scale)), 1)
        for k, v in (cur_res.get("breakdown") or {}).items()
    }
    cal_base_breakdown = {
        k: round(max(0.0, min(100.0, float(v) * scale)), 1)
        for k, v in (base_res.get("breakdown") or {}).items()
    }
    return {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": (
            f"Artificial Analysis Intelligence Index v5.0.2 calibrated "
            f"(Qwen4-35B-A3B official baseline={cal_base:.1f}, 0.1-interval partial-credit probes)"
        ),
        "aaOfficialBaseline": cal_base,
        "baseIntelligenceScore": cal_base,
        "currentIntelligenceScore": cal_cur,
        "delta": round(cal_cur - cal_base, 1),
        "rawBaseScore": round(raw_base, 1),
        "rawCurrentScore": round(raw_cur, 1),
        "intelligenceBreakdown": cal_breakdown,
        "baseBreakdown": cal_base_breakdown,
        "base": base_res,
        "current": cur_res,
    }

CATEGORY_WEIGHTS = {
    "coding": 0.25,
    "knowledge_work": 0.25,
    "science": 0.25,
    "general": 0.25,
}
SUB_WEIGHTS = {
    "coding": {"frontier_code": 0.60, "terminal_bench": 0.40},
    "knowledge_work": {"briefcase": 0.60, "automation_doc": 0.40},
    "science": {"stem_science": 0.60, "hard_math": 0.40},
    "general": {"omniscience": 0.60, "hard_reasoning": 0.40},
}


def http_chat(ollama_url: str, model: str, prompt: str, max_tokens: int, system_prompt: str = DEFAULT_SYSTEM_PROMPT, timeout: int = 120, seed: int = 42, keep_alive: str = "5m") -> Tuple[str, float]:
    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": prompt}]
    payload = {
        "model": model, "messages": messages, "stream": False, "think": False, "keep_alive": keep_alive,
        "options": {"temperature": 0, "top_p": 1.0, "top_k": 0, "repeat_penalty": 1.0, "min_p": 0.0, "seed": int(seed), "num_predict": int(max_tokens)},
    }
    req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str((body.get("message") or {}).get("content") or "").strip(), round(time.time() - t0, 2)
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(2.0)
    raise EvalInfraError(f"AA HTTP error on model={model!r}: {last_exc}") from last_exc


def extract_code(text: str) -> str:
    return probe_grader.extract_code(text)


def extract_number(text: str) -> Optional[float]:
    return probe_grader.extract_number(text)


def is_abstain(text: str) -> bool:
    return probe_grader.is_abstain(text)


def grade_probe(probe: Dict[str, Any], response: str) -> Tuple[float, str]:
    return probe_grader.grade_probe(probe, response)


def compute_scores_from_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    sub_scores: Dict[str, Dict[str, List[float]]] = {cat: {sub: [] for sub in subs} for cat, subs in SUB_WEIGHTS.items()}
    for r in results:
        sub_scores[r["category"]][r["sub_benchmark"]].append(float(r["score"]))
    cat_clamped: Dict[str, float] = {}
    cat_unclamped: Dict[str, float] = {}
    sub_pcts: Dict[str, float] = {}
    for cat, subs in SUB_WEIGHTS.items():
        wc = wu = 0.0
        for sub, w in subs.items():
            vals = sub_scores[cat][sub]
            raw_pct = (sum(vals) / len(vals) * 100.0) if vals else 0.0
            sub_pcts[sub] = round(raw_pct, 2)
            wu += raw_pct * w
            wc += max(0.0, min(100.0, raw_pct)) * w
        cat_clamped[cat] = round(wc, 2)
        cat_unclamped[cat] = wu
    return {
        "raw_unclamped": round(sum(cat_unclamped[c] * CATEGORY_WEIGHTS[c] for c in CATEGORY_WEIGHTS), 4),
        "raw_clamped": round(sum(cat_clamped[c] * CATEGORY_WEIGHTS[c] for c in CATEGORY_WEIGHTS), 2),
        "breakdown": {"coding": round(cat_clamped["coding"], 1), "knowledgeWork": round(cat_clamped["knowledge_work"], 1), "science": round(cat_clamped["science"], 1), "general": round(cat_clamped["general"], 1)},
        "sub_scores": sub_pcts,
    }


def _mcnemar_exact_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)), 6)


def evaluate_model(
    ollama_url: str, model: str, probes: List[Dict[str, Any]],
    identity: Optional[probe_grader.SuiteIdentity] = None, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    timeout: int = 120, seed: int = 42, keep_alive: str = "5m", warmup: bool = True,
) -> Dict[str, Any]:
    if warmup:
        http_chat(ollama_url, model, "Reply OK.", 8, system_prompt="", timeout=timeout, seed=seed, keep_alive=keep_alive)
    results, t_start = [], time.time()
    for p in probes:
        resp, sec = http_chat(ollama_url, model, p["prompt"], int(p.get("max_tokens", 160)), system_prompt=system_prompt, timeout=timeout, seed=seed, keep_alive=keep_alive)
        sc, detail = probe_grader.grade_probe(p, resp)
        results.append({"id": p["id"], "category": p["aa_category"], "sub_benchmark": p["sub_benchmark"], "source_tag": p.get("source_tag", "unknown"), "score": sc, "passed": sc >= 1.0 - 1e-9, "detail": detail, "sec": sec, "response_preview": resp[:240]})
    agg = compute_scores_from_results(results)
    out: Dict[str, Any] = {"model": model, "ts_utc": datetime.now(timezone.utc).isoformat(), "elapsed_sec": round(time.time() - t_start, 1), "intelligence_score": agg["raw_clamped"], "raw_clamped": agg["raw_clamped"], "raw_unclamped": agg["raw_unclamped"], "breakdown": agg["breakdown"], "sub_scores": agg["sub_scores"], "probes_total": len(probes), "probes_passed": sum(1 for r in results if r["score"] >= 1.0 - 1e-9), "results": results}
    if identity is not None:
        out.update(identity.to_dict()); out["suite_identity"] = identity.to_dict()
    return out


def build_aa_diff(live_res: Dict[str, Any], cand_res: Dict[str, Any], identity: probe_grader.SuiteIdentity) -> Dict[str, Any]:
    lm = {r["id"]: r for r in live_res.get("results") or []}
    cm = {r["id"]: r for r in cand_res.get("results") or []}
    wins = losses = ties = 0
    per_probe: List[Dict[str, Any]] = []
    source_deltas: Dict[str, Dict[str, Any]] = {}
    for pid, lr in lm.items():
        cr = cm.get(pid)
        if cr is None:
            raise EvalInfraError(f"Missing candidate probe result for {pid!r}")
        ls, cs = float(lr["score"]), float(cr["score"])
        delta = round(cs - ls, 4)
        status = "improved" if delta > 1e-9 else ("regressed" if delta < -1e-9 else "unchanged")
        wins += status == "improved"; losses += status == "regressed"; ties += status == "unchanged"
        src = str(lr.get("source_tag") or cr.get("source_tag") or "unknown")
        b = source_deltas.setdefault(src, {"wins": 0, "losses": 0, "ties": 0, "delta_sum": 0.0})
        b["delta_sum"] = round(b["delta_sum"] + delta, 4)
        b["wins" if status == "improved" else ("losses" if status == "regressed" else "ties")] += 1
        per_probe.append({"id": pid, "aa_category": lr["category"], "sub_benchmark": lr["sub_benchmark"], "source_tag": src, "live_score": ls, "candidate_score": cs, "delta": delta, "status": status, "live_detail": lr.get("detail", ""), "candidate_detail": cr.get("detail", ""), "live_sec": lr.get("sec", 0.0), "candidate_sec": cr.get("sec", 0.0), "live_preview": str(lr.get("response_preview") or "")[:240], "candidate_preview": str(cr.get("response_preview") or "")[:240]})
    return {"suite_identity": identity.to_dict(), "live_raw_unclamped": live_res["raw_unclamped"], "candidate_raw_unclamped": cand_res["raw_unclamped"], "raw_delta": round(float(cand_res["raw_unclamped"]) - float(live_res["raw_unclamped"]), 4), "wins": wins, "losses": losses, "ties": ties, "mcnemar_p_two_sided": _mcnemar_exact_two_sided(wins, losses), "category_deltas": {k: round(float(cand_res["breakdown"].get(k, 0.0)) - float(live_res["breakdown"].get(k, 0.0)), 2) for k in ("coding", "knowledgeWork", "science", "general")}, "source_tag_summary": source_deltas, "top_regressions": [p["id"] for p in per_probe if p["status"] == "regressed"][:8], "top_improvements": [p["id"] for p in per_probe if p["status"] == "improved"][:8], "per_probe": per_probe}


def compact_diff_summary(diff: Dict[str, Any]) -> Dict[str, Any]:
    sid = diff.get("suite_identity") or {}
    return {"suiteHash": sid.get("suite_hash", ""), "probeCount": sid.get("probe_count", 0), "liveRaw": diff.get("live_raw_unclamped"), "candRaw": diff.get("candidate_raw_unclamped"), "rawDelta": diff.get("raw_delta"), "wins": diff.get("wins", 0), "losses": diff.get("losses", 0), "ties": diff.get("ties", 0), "mcnemarP": diff.get("mcnemar_p_two_sided"), "topRegressions": diff.get("top_regressions", []), "topImprovements": diff.get("top_improvements", [])}


def evaluate_side_by_side(ollama_url: str, live_model: str, candidate_model: str, probes: List[Dict[str, Any]], identity: probe_grader.SuiteIdentity, system_prompt: str = DEFAULT_SYSTEM_PROMPT, timeout: int = 120, seed: int = 42, keep_alive: str = "5m") -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    ollama_ver = assert_native_ollama(ollama_url)
    live_res = evaluate_model(ollama_url, live_model, probes, identity=identity, system_prompt=system_prompt, timeout=timeout, seed=seed, keep_alive=keep_alive, warmup=True)
    cand_res = evaluate_model(ollama_url, candidate_model, probes, identity=identity, system_prompt=system_prompt, timeout=timeout, seed=seed, keep_alive=keep_alive, warmup=True)
    diff = build_aa_diff(live_res, cand_res, identity)
    diff["ollama_version"] = ollama_ver
    return live_res, cand_res, diff


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Artificial Analysis-style Intelligence Index eval")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
    ap.add_argument("--base-model", default="qwen4-35b-a3b:iq4xs-base")
    ap.add_argument("--live-model", default="qwen4-35b-a3b:iq4xs")
    ap.add_argument("--candidate-model", default=None, help="Evaluate candidate tag without overwriting latest report/status")
    ap.add_argument("--side-by-side", action="store_true", help="Evaluate live and candidate together with full per-probe diff")
    ap.add_argument("--output-json", default=None, help="Optional path to write full AA eval JSON")
    ap.add_argument("--skip-status-patch", action="store_true")
    ap.add_argument("--probes", default=str(DEFAULT_PROBES))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-alive", default="5m")
    ap.add_argument("--recompute-base", action="store_true")
    args = ap.parse_args()

    ollama_ver = assert_native_ollama(args.ollama_url)
    probes, identity = probe_grader.load_probe_suite(Path(args.probes))
    BASE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.side_by_side:
        if not args.candidate_model:
            raise EvalInfraError("--side-by-side requires --candidate-model")
        live_res, cand_res, diff = evaluate_side_by_side(
            args.ollama_url, args.live_model, args.candidate_model, probes, identity,
            timeout=args.timeout, seed=args.seed, keep_alive=args.keep_alive,
        )
        out = {"ollama_version": ollama_ver, "suite_identity": identity.to_dict(), "live": live_res, "candidate": cand_res, "aa_diff": diff}
        if args.output_json:
            adapter_state.atomic_write_json(Path(args.output_json), out)
        print(json.dumps(compact_diff_summary(diff), indent=2))
        return 0
    base_res: Optional[Dict[str, Any]] = None
    if BASE_CACHE_PATH.is_file() and not args.recompute_base:
        cached = json.loads(BASE_CACHE_PATH.read_text(encoding="utf-8-sig"))
        if probe_grader.suites_match(identity, cached)[0]:
            base_res = cached
    if base_res is None:
        base_res = evaluate_model(
            args.ollama_url, args.base_model, probes, identity=identity,
            timeout=args.timeout, seed=args.seed, keep_alive=args.keep_alive, warmup=True,
        )
        adapter_state.atomic_write_json(BASE_CACHE_PATH, base_res)

    target_model = args.candidate_model or args.live_model
    cur_res = evaluate_model(
        args.ollama_url, target_model, probes, identity=identity,
        timeout=args.timeout, seed=args.seed, keep_alive=args.keep_alive, warmup=True,
    )
    combined = build_calibrated_report(base_res, cur_res)
    if args.output_json:
        adapter_state.atomic_write_json(Path(args.output_json), combined)
    if not args.candidate_model:
        adapter_state.atomic_write_json(LATEST_PATH, combined)
        if not args.skip_status_patch:
            patch_training_status(
                combined["baseIntelligenceScore"],
                combined["currentIntelligenceScore"],
                combined["intelligenceBreakdown"],
            )
    print(json.dumps({
        "baseIntelligenceScore": combined["baseIntelligenceScore"],
        "currentIntelligenceScore": combined["currentIntelligenceScore"],
        "delta": combined["delta"],
        "intelligenceBreakdown": combined["intelligenceBreakdown"],
        "baseBreakdown": combined["baseBreakdown"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
