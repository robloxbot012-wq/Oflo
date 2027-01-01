#!/usr/bin/env python3
"""
Evaluate Ollama live vs candidate models on deterministic Local Aide probes,
snapshot the base model tag once if missing, promote candidate to live ONLY
when candidate_score > live_score, and write a JSON report.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapter_state  # noqa: E402
import eval_metrics  # noqa: E402
import probe_grader  # noqa: E402
import status_writer  # noqa: E402


def _training_dir() -> Path:
    env = (os.environ.get("LOCAL_AIDE_TRAINING_DIR") or os.environ.get("OFLO_TRAINING_DIR") or "").strip()
    if env:
        return Path(env)
    return adapter_state.training_dir()


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _json_finite(val: Any) -> Optional[float]:
    return float(val) if _is_finite_number(val) else None


def _eval_score_percent(eval_obj: Any) -> float:
    """Normalize evaluate_model scores to 0-100.

    `evaluate_model` already emits `score` on a 0-100 scale. A legacy `score_pct`
    field is accepted as-is when present. Values strictly between 0 and 1 are
    treated as fractions so a 1.0 score (1%) is never inflated to 100%.
    """
    if not isinstance(eval_obj, dict):
        return 0.0
    if _is_finite_number(eval_obj.get("score_pct")):
        raw = float(eval_obj["score_pct"])
    elif _is_finite_number(eval_obj.get("score")):
        raw = float(eval_obj["score"])
    else:
        return 0.0
    if 0.0 < raw < 1.0:
        return raw * 100.0
    return raw


STATUS_FILE = _training_dir() / "state" / "training-status.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are Local Aide, a concise, accurate local coding and engineering assistant. "
    "Follow output formatting instructions strictly."
)

CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\s*\r?\n(.*?)```", re.DOTALL)


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def list_ollama_tags(ollama_url: str) -> List[str]:
    data = http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout=15)
    return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]


_ACTIVE_OLLAMA_URL: Optional[str] = None


def _ollama_cli_env(ollama_url: Optional[str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    target = (ollama_url or _ACTIVE_OLLAMA_URL or "").strip().rstrip("/")
    for prefix in ("http://", "https://"):
        if target.lower().startswith(prefix):
            target = target[len(prefix):]
    if target:
        env["OLLAMA_HOST"] = target
    return env


def run_ollama_cp(src: str, dst: str, ollama_url: Optional[str] = None) -> Tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["ollama", "cp", src, dst],
            env=_ollama_cli_env(ollama_url),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        return proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or "")).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_ollama_rm(tag: str, ollama_url: Optional[str] = None) -> bool:
    try:
        proc = subprocess.run(["ollama", "rm", tag], env=_ollama_cli_env(ollama_url), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        return proc.returncode == 0
    except Exception:
        return False


def cleanup_non_live_qwen4_tags(ollama_url: str, live_tag: str, delete_base: bool = True, base_tag: str = "qwen4-35b-a3b:iq4xs-base") -> int:
    tags = list_ollama_tags(ollama_url)
    for t in tags:
        if t.startswith("qwen4-35b-a3b:") and t != live_tag:
            if t == base_tag and not delete_base:
                continue
            run_ollama_rm(t, ollama_url=ollama_url)
    after = [t for t in list_ollama_tags(ollama_url) if t.startswith("qwen4-35b-a3b:")]
    return len(after)


def get_model_digest(ollama_url: str, model_tag: str) -> str:
    try:
        data = http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout=15)
        for m in data.get("models", []):
            if str(m.get("name", "")) == model_tag:
                return str(m.get("digest", ""))
    except Exception:
        pass
    return ""


def prune_adapters_and_sync_latest(
    adapters_dir: Path,
    promoted_version: Optional[str],
    keep_count: int = 2,
    state_dir: Optional[Path] = None,
) -> float:
    freed = 0
    if not adapters_dir.is_dir():
        return 0.0
    adapter_state.record_version_high_water(adapters_dir, promoted_version, state_dir=state_dir)
    if promoted_version:
        vdir = adapters_dir / promoted_version
        if vdir.is_dir():
            (vdir / "promoted.ok").write_text(datetime.datetime.now(datetime.timezone.utc).isoformat(), encoding="utf-8")
            (adapters_dir / "latest.txt").write_text(promoted_version, encoding="utf-8")
            peft_src = vdir / "peft"
            if not peft_src.is_dir():
                peft_src = vdir
            latest_dir = adapters_dir / "latest"
            if latest_dir.exists():
                shutil.rmtree(latest_dir, ignore_errors=True)
            latest_dir.mkdir(parents=True, exist_ok=True)
            for f in peft_src.iterdir():
                if f.is_file() and f.stat().st_size < 200 * 1024 * 1024:
                    shutil.copy2(f, latest_dir / f.name)

    ver_dirs = sorted(
        [d for d in adapters_dir.iterdir() if d.is_dir() and adapter_state.parse_version_num(d.name) > 0],
        key=lambda d: (adapter_state.parse_version_num(d.name), d.name),
        reverse=True,
    )
    kept = 0
    for d in ver_dirs:
        is_promoted = (d / "promoted.ok").is_file() or (promoted_version is not None and d.name == promoted_version)
        if is_promoted and kept < keep_count:
            kept += 1
            for leftover in d.glob("*.gguf"):
                if leftover.stat().st_size > 100 * 1024 * 1024:
                    freed += leftover.stat().st_size
                    leftover.unlink(missing_ok=True)
            continue
        sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        freed += sz
    return round(freed / (1024**3), 2)


def ensure_base_snapshot(
    ollama_url: str,
    live_tag: str,
    base_tag: str,
    delete_base_tag: bool = True,
    base_gguf_paths: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    if delete_base_tag:
        candidates: List[Path] = [Path(p) for p in (base_gguf_paths or [])]
        cold_dir = _training_dir() / "base-gguf"
        if cold_dir.is_dir():
            try:
                candidates.extend(p for p in cold_dir.glob("*.gguf") if p.is_file())
            except OSError:
                pass
        if any(p.is_file() for p in candidates):
            return {"status": "cold_backup_verified", "base_tag": "cold_backup"}
    tags = list_ollama_tags(ollama_url)
    if base_tag in tags:
        return {"status": "exists", "base_tag": base_tag}
    if live_tag not in tags:
        raise RuntimeError(f"Live tag '{live_tag}' not found in Ollama tags: {tags}")
    ok, msg = run_ollama_cp(live_tag, base_tag)
    if not ok:
        raise RuntimeError(f"Failed to snapshot '{live_tag}' -> '{base_tag}': {msg}")
    return {"status": "created", "base_tag": base_tag, "from": live_tag, "output": msg}


def query_model(
    ollama_url: str,
    model: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    timeout: int,
) -> Tuple[str, float, Optional[str]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": max_tokens,
        },
    }
    t0 = time.perf_counter()
    try:
        resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=timeout)
        elapsed = round(time.perf_counter() - t0, 3)
        msg = resp.get("message") or {}
        content = str(msg.get("content") or "").strip()
        return content, elapsed, None
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        return "", elapsed, f"{type(exc).__name__}: {exc}"


def extract_code(text: str) -> str:
    return probe_grader.extract_code(text)


def grade_probe(probe: Dict[str, Any], response: str) -> Tuple[bool, str]:
    """Strict (bool, str) wrapper over probe_grader.grade_probe() (passed iff score >= 1.0)."""
    return probe_grader.grade_probe_bool(probe, response)


def load_probes(path: Path) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s:
                probes.append(json.loads(s))
    return probes


def evaluate_model(
    ollama_url: str,
    model: str,
    probes: List[Dict[str, Any]],
    timeout: int,
    tag_label: str = "model",
    status_file: Optional[Path] = None,
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    passed = 0
    total_sec = 0.0
    n = len(probes)
    st_target = status_file or STATUS_FILE

    for i, probe in enumerate(probes, 1):
        if status_writer and n > 0:
            pct = int((i / n) * 100)
            try:
                status_writer.update_status(
                    str(st_target),
                    stage="eval_and_promote",
                    stageIndex=5,
                    stageTotal=5,
                    progressPct=pct,
                    stageDetail=f"Evaluating {tag_label} probe {i}/{n}",
                )
            except Exception:
                pass
            
        resp, elapsed, err = query_model(
            ollama_url=ollama_url,
            model=model,
            prompt=probe["prompt"],
            system_prompt=probe.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
            max_tokens=int(probe.get("max_tokens", 256)),
            timeout=timeout,
        )
        total_sec += elapsed
        if err:
            ok, reason = False, err
        else:
            ok, reason = grade_probe(probe, resp)
        if ok:
            passed += 1
        results.append(
            {
                "id": probe["id"],
                "category": probe.get("category", ""),
                "passed": ok,
                "reason": reason,
                "elapsed_sec": elapsed,
                "response_preview": resp[:240],
            }
        )
    total = len(probes)
    score = round((passed / total) * 100.0, 2) if total else 0.0
    return {
        "model": model,
        "passed": passed,
        "total": total,
        "score": score,
        "total_sec": round(total_sec, 2),
        "probes": results,
    }


def evaluate_aa_promotion_gate(
    cand_aa_raw: float,
    live_aa_raw: float,
    cand_probe_score: float = 100.0,
    live_probe_score: float = 100.0,
    **_unused: Any,
) -> Tuple[bool, str]:
    """Strict unrounded raw AA non-regression hard gate (no wobble or blind-audit bypass)."""
    if not (_is_finite_number(cand_aa_raw) and _is_finite_number(live_aa_raw)):
        return False, f"aa_non_finite (cand_raw={cand_aa_raw}, live_raw={live_aa_raw})"
    cand_v = float(cand_aa_raw)
    live_v = float(live_aa_raw)
    if cand_v + 1e-9 >= live_v:
        return True, f"aa_non_regressed (cand_raw={cand_v:.4f} >= live_raw={live_v:.4f})"
    return False, f"aa_regressed (cand_raw={cand_v:.4f} < live_raw={live_v:.4f})"


def evaluate_blind_audit_gate(
    audit_loss: Any,
    live_audit_loss: Any,
    paired_se: Any = None,
    paired_z: Any = None,
) -> Tuple[bool, str]:
    """Evaluate blind audit regression gate safely; non-finite candidate loss is always treated as regressed."""
    if audit_loss is not None and not _is_finite_number(audit_loss):
        return False, f"non_finite_candidate_audit_loss ({audit_loss})"
    if live_audit_loss is None or not _is_finite_number(live_audit_loss):
        return True, "no_live_audit_baseline"
    if audit_loss is None:
        return True, "no_candidate_audit_loss"
    clean_se = float(paired_se) if _is_finite_number(paired_se) else None
    clean_z = float(paired_z) if _is_finite_number(paired_z) else None
    regressed, reason = eval_metrics.is_audit_loss_regressed(
        float(audit_loss),
        float(live_audit_loss),
        paired_se=clean_se,
        paired_z=clean_z,
    )
    return (not regressed), reason


def main(argv: Optional[List[str]] = None) -> int:
    train_dir = _training_dir()
    parser = argparse.ArgumentParser(
        description="Evaluate live vs candidate on 10 probes + AA Intelligence Index, overwrite live tag on non-regression, clean tags/cache, and sync local-aide."
    )
    parser.add_argument("--config", default=str(train_dir / "config.json"))
    parser.add_argument("--version", default=None, help="Candidate adapter version (e.g. v5)")
    parser.add_argument("--testing-loss", type=float, default=None)
    parser.add_argument("--audit-loss", type=float, default=None)
    parser.add_argument("--live-audit-loss", type=float, default=None)
    parser.add_argument("--audit-paired-se", type=float, default=None)
    parser.add_argument("--audit-paired-z", type=float, default=None)
    parser.add_argument("--pending-promotion", default=None, help="Path to pending-promotion.json carrying per-task caches")
    parser.add_argument("--live-tag", default=None)
    parser.add_argument("--base-tag", default=None)
    parser.add_argument("--candidate-tag", default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11439")
    parser.add_argument("--probes", default=str(train_dir / "benchmarks" / "local_aide_probes.jsonl"))
    parser.add_argument("--aa-probes", default=None, help="Path to AA probe JSONL (defaults to config aa_probes_path)")
    parser.add_argument("--keep-rejected", type=int, default=None, help="Max quarantined rejected adapters to retain")
    parser.add_argument("--max-consecutive-rejections", type=int, default=None)
    parser.add_argument("--reports-dir", default=str(train_dir / "reports"))
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-aa", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)
    global _ACTIVE_OLLAMA_URL
    _ACTIVE_OLLAMA_URL = args.ollama_url

    cfg: Dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        try:
            loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded_cfg, dict):
                cfg = loaded_cfg
        except Exception as exc:
            print(f"[eval_and_promote] WARN: failed to parse config {cfg_path}: {exc}", file=sys.stderr, flush=True)

    status_file_path = Path(cfg["status_file"]) if cfg.get("status_file") else STATUS_FILE

    args.live_tag = args.live_tag or str(cfg.get("ollama_live_tag", "qwen4-35b-a3b:iq4xs"))
    args.base_tag = args.base_tag or str(cfg.get("ollama_base_tag", "qwen4-35b-a3b:iq4xs-base"))
    args.candidate_tag = args.candidate_tag or str(cfg.get("ollama_candidate_tag", "qwen4-35b-a3b:iq4xs-candidate"))
    delete_base = bool(cfg.get("delete_base_ollama_tag", True))
    keep_peft = int(cfg.get("keep_promoted_peft_count", 2))
    keep_rejected = int(args.keep_rejected if args.keep_rejected is not None else cfg.get("keep_rejected_count", 2))
    max_consec_rej = int(
        args.max_consecutive_rejections
        if args.max_consecutive_rejections is not None
        else cfg.get("max_consecutive_rejections", 3)
    )
    adapters_dir = Path(cfg.get("adapters_dir") or (train_dir / "adapters"))
    warn_c_gb = float(cfg.get("c_drive_warn_free_gb", 40.0))
    _c_free_gb, c_disk_warn = adapter_state.check_disk_warning(warn_free_gb=warn_c_gb)
    disk_warnings = [c_disk_warn] if c_disk_warn else []
    for w in disk_warnings:
        print(f"[eval_and_promote] DISK_WARN {w}", flush=True)

    ts_utc = datetime.datetime.now(datetime.timezone.utc)
    stamp = ts_utc.strftime("%Y%m%d-%H%M%S")
    probes = load_probes(Path(args.probes))
    if not probes:
        print("No probes loaded.", file=sys.stderr)
        return 2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aa_intelligence_eval as aa_mod  # type: ignore

    try:
        ollama_ver = aa_mod.assert_native_ollama(args.ollama_url)
    except aa_mod.EvalInfraError as exc:
        print(f"[eval_and_promote] EVAL_INFRA_ERROR: {exc}", file=sys.stderr, flush=True)
        return 3

    base_gguf_paths = [
        Path(p) for p in (cfg.get("base_gguf_shards") or []) if isinstance(p, str) and p.strip()
    ]
    if base_gguf_paths:
        snapshot_info = ensure_base_snapshot(
            args.ollama_url, args.live_tag, args.base_tag, delete_base_tag=delete_base, base_gguf_paths=base_gguf_paths
        )
    else:
        snapshot_info = ensure_base_snapshot(args.ollama_url, args.live_tag, args.base_tag, delete_base_tag=delete_base)
    live_eval = evaluate_model(
        args.ollama_url, args.live_tag, probes, args.timeout, tag_label="live", status_file=status_file_path
    )

    aa_probes_path = Path(args.aa_probes or cfg.get("aa_probes_path") or aa_mod.DEFAULT_PROBES)
    aa_seed = int(cfg.get("aa_eval_seed", 42))
    aa_timeout = int(cfg.get("aa_eval_timeout_sec", args.timeout))
    aa_keep_alive = str(cfg.get("aa_keep_alive", "5m"))
    live_aa_res: Optional[Dict[str, Any]] = None
    base_aa_res: Optional[Dict[str, Any]] = None
    cand_aa_res: Optional[Dict[str, Any]] = None
    aa_diff: Optional[Dict[str, Any]] = None
    aa_identity: Optional[probe_grader.SuiteIdentity] = None
    aa_probes: List[Dict[str, Any]] = []
    if not args.skip_aa and not args.baseline_only:
        aa_probes, aa_identity = probe_grader.load_probe_suite(aa_probes_path)
        if aa_mod.BASE_CACHE_PATH.is_file():
            try:
                cached_base = json.loads(aa_mod.BASE_CACHE_PATH.read_text(encoding="utf-8-sig"))
                if (
                    isinstance(cached_base, dict)
                    and aa_identity is not None
                    and probe_grader.suites_match(aa_identity, cached_base)[0]
                ):
                    base_aa_res = cached_base
            except Exception:
                base_aa_res = None

    live_aa_cal: Optional[Dict[str, Any]] = None
    cand_aa_cal: Optional[Dict[str, Any]] = None
    active_model_path = Path(cfg.get("active_model_file") or (train_dir / "state" / "active-model.json"))
    current_active_ver, _, _ = adapter_state.read_active_model(active_model_path)

    report: Dict[str, Any] = {
        "ts_utc": ts_utc.isoformat(),
        "version": args.version or "",
        "active_version_before": current_active_ver,
        "ollama_version": ollama_ver,
        "testing_loss": _json_finite(args.testing_loss),
        "audit_loss": _json_finite(args.audit_loss),
        "live_audit_loss": _json_finite(args.live_audit_loss),
        "audit_paired_se": _json_finite(args.audit_paired_se),
        "audit_paired_z": _json_finite(args.audit_paired_z),
        "mode": "baseline_only" if args.baseline_only else ("dry_run" if args.dry_run else "eval_and_promote"),
        "base_snapshot": snapshot_info,
        "live": live_eval,
        "candidate": None,
        "live_aa_score": None,
        "candidate_aa_score": None,
        "suite_identity": aa_identity.to_dict() if aa_identity is not None and hasattr(aa_identity, "to_dict") else None,
        "aa_diff": None,
        "disk_warnings": disk_warnings,
        "promoted": False,
        "decision": "baseline_only" if args.baseline_only else "pending",
    }

    cand_eval: Optional[Dict[str, Any]] = None
    freed_gb_extra = 0.0
    exit_code = 0
    prev_tag = f"{args.candidate_tag}-prev"
    has_prev = False
    if not args.baseline_only:
        tags = list_ollama_tags(args.ollama_url)
        if args.candidate_tag not in tags:
            report["decision"] = "candidate_missing"
            exit_code = 1
        else:
            cand_eval = evaluate_model(
                args.ollama_url, args.candidate_tag, probes, args.timeout, tag_label="candidate", status_file=status_file_path
            )
            report["candidate"] = cand_eval

            aa_ok = True
            if not args.skip_aa:
                if aa_identity is None:
                    aa_ok = False
                    report["aa_gate_reason"] = "incomplete_aa_result"
                else:
                    try:
                        live_aa_res, cand_aa_res, aa_diff = aa_mod.evaluate_side_by_side(
                            args.ollama_url, args.live_tag, args.candidate_tag, aa_probes, aa_identity,
                            timeout=aa_timeout, seed=aa_seed, keep_alive=aa_keep_alive,
                        )
                    except aa_mod.EvalInfraError as exc:
                        report["decision"] = f"eval_infra_error: {exc}"
                        report_path = Path(args.reports_dir) / f"eval-{stamp}.json"
                        report_path.parent.mkdir(parents=True, exist_ok=True)
                        adapter_state.atomic_write_json(report_path, report)
                        adapter_state.atomic_write_json(Path(args.reports_dir) / "latest.json", report)
                        print(f"[eval_and_promote] EVAL_INFRA_ERROR: {exc}", file=sys.stderr, flush=True)
                        return 3
                    cand_raw = cand_aa_res.get("raw_unclamped") if isinstance(cand_aa_res, dict) else None
                    live_raw = live_aa_res.get("raw_unclamped") if isinstance(live_aa_res, dict) else None
                    if isinstance(live_aa_res, dict) and isinstance(cand_aa_res, dict):
                        base_ref = base_aa_res if isinstance(base_aa_res, dict) else live_aa_res
                        try:
                            live_aa_cal = aa_mod.build_calibrated_report(base_ref, live_aa_res)
                            cand_aa_cal = aa_mod.build_calibrated_report(base_ref, cand_aa_res)
                            if isinstance(live_aa_cal, dict):
                                report["live_aa_score"] = live_aa_cal.get("currentIntelligenceScore")
                            if isinstance(cand_aa_cal, dict):
                                report["candidate_aa_score"] = cand_aa_cal.get("currentIntelligenceScore")
                        except Exception as cal_exc:
                            live_aa_cal = None
                            cand_aa_cal = None
                            report["aa_calibration_error"] = f"{type(cal_exc).__name__}: {cal_exc}"
                    report["aa_diff"] = aa_diff
                    if _is_finite_number(cand_raw) and _is_finite_number(live_raw):
                        aa_ok, aa_gate_reason = evaluate_aa_promotion_gate(
                            cand_aa_raw=float(cand_raw),
                            live_aa_raw=float(live_raw),
                            cand_probe_score=float(cand_eval.get("score", 0.0)) if isinstance(cand_eval, dict) else 0.0,
                            live_probe_score=float(live_eval.get("score", 0.0)) if isinstance(live_eval, dict) else 0.0,
                        )
                    else:
                        aa_ok = False
                        aa_gate_reason = "incomplete_aa_result"
                    report["aa_gate_reason"] = aa_gate_reason

            audit_ok, audit_reason = evaluate_blind_audit_gate(
                args.audit_loss,
                args.live_audit_loss,
                paired_se=args.audit_paired_se,
                paired_z=args.audit_paired_z,
            )
            report["audit_reason"] = audit_reason

            cand_score_num = float(cand_eval.get("score", 0.0)) if isinstance(cand_eval, dict) else 0.0
            live_score_num = float(live_eval.get("score", 0.0)) if isinstance(live_eval, dict) else 0.0
            if cand_score_num >= live_score_num and aa_ok and audit_ok:
                if args.dry_run:
                    report["decision"] = "would_promote"
                else:
                    try:
                        current_tags: Optional[List[str]] = list_ollama_tags(args.ollama_url)
                    except Exception:
                        current_tags = None
                    if current_tags is not None and args.candidate_tag not in current_tags:
                        report["decision"] = "promote_failed: candidate_tag_disappeared"
                        exit_code = 1
                    else:
                        try:
                            has_prev, _ = run_ollama_cp(args.live_tag, prev_tag, ollama_url=args.ollama_url)
                        except Exception:
                            has_prev = False
                        ok, msg = run_ollama_cp(args.candidate_tag, args.live_tag, ollama_url=args.ollama_url)
                        new_digest_check = get_model_digest(args.ollama_url, args.live_tag) if ok else ""
                        if ok and new_digest_check:
                            report["promoted"] = True
                            report["decision"] = "promoted"
                            report["promote_output"] = msg
                        else:
                            if has_prev:
                                run_ollama_cp(prev_tag, args.live_tag, ollama_url=args.ollama_url)
                            report["decision"] = f"promote_failed: {msg or 'empty_digest'}"
                            exit_code = 1
            else:
                if not audit_ok:
                    if _is_finite_number(args.audit_loss) and _is_finite_number(args.live_audit_loss):
                        report["decision"] = (
                            f"rejected_blind_audit_regression ({float(args.audit_loss):.4f} > {float(args.live_audit_loss):.4f})"
                        )
                    else:
                        cand_s = f"{float(args.audit_loss):.4f}" if _is_finite_number(args.audit_loss) else str(args.audit_loss)
                        live_s = f"{float(args.live_audit_loss):.4f}" if _is_finite_number(args.live_audit_loss) else str(args.live_audit_loss)
                        report["decision"] = (
                            f"rejected_blind_audit_regression ({audit_reason}; cand={cand_s}, live={live_s})"
                        )
                elif not aa_ok:
                    report["decision"] = (
                        f"rejected_aa_regression ({report.get('aa_gate_reason') or report.get('candidate_aa_score')})"
                    )
                else:
                    report["decision"] = "rejected_not_better"

            if not args.dry_run:
                run_ollama_rm(args.candidate_tag, ollama_url=args.ollama_url)

    new_digest = get_model_digest(args.ollama_url, args.live_tag)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    prefix = "baseline" if args.baseline_only else "eval"
    report_path = reports_dir / f"{prefix}-{stamp}.json"
    latest_path = reports_dir / "latest.json"
    metrics_p = Path(cfg.get("continuous_metrics_file") or (train_dir / "state" / "continuous-metrics.json"))
    consec_rejections = 0
    if metrics_p.is_file():
        try:
            m_obj = status_writer.read_json(metrics_p, {}) if status_writer else json.loads(metrics_p.read_text(encoding="utf-8-sig"))
            if isinstance(m_obj, dict):
                consec_rejections = int(m_obj.get("consecutiveRejections", 0) or 0)
        except Exception:
            consec_rejections = 0

    if not args.dry_run and not args.baseline_only:
        if report["promoted"]:
            cand_ver = args.version or current_active_ver
            suite_hash_val = getattr(aa_identity, "suite_hash", None) if aa_identity is not None else None
            active_meta = {
                "model": args.live_tag, "version": cand_ver, "digest": new_digest,
                "evalSchemaVersion": int(cfg.get("eval_schema_version", 2)),
                "testingLoss": _json_finite(args.testing_loss), "auditTestingLoss": _json_finite(args.audit_loss),
                "probeScore": cand_eval.get("score") if isinstance(cand_eval, dict) else (live_eval.get("score") if isinstance(live_eval, dict) else None),
                "aaScore": cand_aa_cal.get("currentIntelligenceScore") if isinstance(cand_aa_cal, dict) else None,
                "suiteHash": suite_hash_val,
                "promotedUtc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            local_aide_active_path = Path(
                cfg.get("local_aide_active_model_file") or (Path.home() / "local-aide" / "state" / "active-model.json")
            )
            targets = [active_model_path, local_aide_active_path]
            try:
                freed_gb_extra += adapter_state.promote_adapter_atomic(
                    adapters_dir, cand_ver, active_meta, targets, keep_promoted_count=keep_peft,
                    suite_hash=suite_hash_val, eval_report=str(report_path),
                    state_dir=active_model_path.parent,
                )
                current_active_ver = cand_ver
                consec_rejections = 0
            except Exception as exc:
                if has_prev:
                    run_ollama_cp(prev_tag, args.live_tag, ollama_url=args.ollama_url)
                new_digest = get_model_digest(args.ollama_url, args.live_tag)
                report["promoted"] = False
                report["decision"] = f"promote_state_failed: {exc}"
                exit_code = 1

        if report["promoted"]:
            if isinstance(cand_aa_res, dict):
                try:
                    combined_aa = cand_aa_cal or aa_mod.build_calibrated_report(
                        base_aa_res if isinstance(base_aa_res, dict) else (live_aa_res if isinstance(live_aa_res, dict) else cand_aa_res),
                        cand_aa_res,
                    )
                    adapter_state.atomic_write_json(aa_mod.LATEST_PATH, combined_aa)
                except Exception:
                    pass
            pending_p = (
                Path(args.pending_promotion)
                if args.pending_promotion
                else Path(cfg.get("pending_promotion_file") or (train_dir / "state" / "pending-promotion.json"))
            )
            if metrics_p.is_file():
                cm_patch: Dict[str, Any] = {"consecutiveRejections": 0}
                if pending_p.is_file():
                    pend_obj: Any = None
                    try:
                        pend_obj = json.loads(pending_p.read_text(encoding="utf-8-sig"))
                    except Exception:
                        pend_obj = None
                    if isinstance(pend_obj, dict):
                        if isinstance(pend_obj.get("valTaskLosses"), dict) and pend_obj["valTaskLosses"]:
                            cm_patch["liveTaskLosses"] = pend_obj["valTaskLosses"]
                            cm_patch["bestTaskLosses"] = dict(pend_obj["valTaskLosses"])
                        if isinstance(pend_obj.get("auditTaskLosses"), dict) and pend_obj["auditTaskLosses"]:
                            cm_patch["liveAuditTaskLosses"] = pend_obj["auditTaskLosses"]
                if _is_finite_number(args.audit_loss):
                    cm_patch["liveAuditTestingLoss"] = round(float(args.audit_loss), 4)
                    cm_patch["auditTestingLoss"] = round(float(args.audit_loss), 4)
                if status_writer:
                    status_writer.patch_json_file(metrics_p, cm_patch, touch_updated_utc=False)
            cache_dir = Path(cfg.get("local_aide_cache_dir") or (Path.home() / "local-aide" / "state" / "cache"))
            if cache_dir.is_dir():
                for f in cache_dir.iterdir():
                    if f.is_file():
                        f.unlink(missing_ok=True)
        elif str(report.get("decision") or "").startswith("rejected_") and args.version and args.version != current_active_ver:
            q_meta = {
                "decision": report.get("decision"),
                "aa_gate_reason": report.get("aa_gate_reason"),
                "live_aa_score": report.get("live_aa_score"),
                "candidate_aa_score": report.get("candidate_aa_score"),
                "report": str(report_path),
            }
            q_dst, q_freed = adapter_state.quarantine_rejected_adapter(
                adapters_dir, args.version, q_meta, aa_diff=aa_diff,
                keep_rejected_count=keep_rejected, stamp=stamp,
                state_dir=active_model_path.parent,
            )
            report["quarantine_path"] = str(q_dst) if q_dst else None
            freed_gb_extra += q_freed
            consec_rejections += 1
            if metrics_p.is_file() and status_writer:
                status_writer.patch_json_file(metrics_p, {"consecutiveRejections": consec_rejections}, touch_updated_utc=False)

    try:
        remaining_qwen_tags = cleanup_non_live_qwen4_tags(
            args.ollama_url, args.live_tag, delete_base=delete_base, base_tag=args.base_tag,
        ) if not args.dry_run else len([t for t in list_ollama_tags(args.ollama_url) if t.startswith("qwen4-35b-a3b:")])
    except Exception:
        remaining_qwen_tags = 0
    report["consecutive_rejections"] = consec_rejections
    adapter_state.atomic_write_json(report_path, report)
    adapter_state.atomic_write_json(latest_path, report)

    if status_writer:
        raw_live = _eval_score_percent(live_eval) if isinstance(live_eval, dict) else 0.0
        baseline_score = raw_live
        raw_cand = _eval_score_percent(cand_eval) if isinstance(cand_eval, dict) else baseline_score
        cand_score = raw_cand
        last_score = cand_score if isinstance(cand_eval, dict) and report.get("promoted") else baseline_score

        cur_st: Dict[str, Any] = {}
        if hasattr(status_writer, "read_status") and status_file_path.is_file():
            try:
                loaded_st = status_writer.read_status(str(status_file_path))
                if isinstance(loaded_st, dict):
                    cur_st = loaded_st
            except Exception:
                cur_st = {}
        prev_freed = float(cur_st.get("diskFreedGb", 0.0) or 0.0)
        promoted_cnt = int(cur_st.get("promotedCount", 0) or 0) + (1 if report.get("promoted") else 0)
        aa_compact = aa_mod.compact_diff_summary(aa_diff) if aa_diff is not None else None
        loop_health = "paused_rejections" if consec_rejections >= max_consec_rej else ("rejection_streak" if consec_rejections > 0 else "healthy")
        patch: Dict[str, Any] = {
            "baselineScore": round(baseline_score, 1),
            "lastScore": round(last_score, 1),
            "activeVersion": current_active_ver,
            "candidateVersion": args.version or "",
            "activeModelDigest": new_digest,
            "ollamaQwenTags": remaining_qwen_tags,
            "diskFreedGb": round(prev_freed + freed_gb_extra, 2),
            "promotedCount": promoted_cnt,
            "consecutiveRejections": consec_rejections,
            "maxConsecutiveRejections": max_consec_rej,
            "loopHealth": loop_health,
            "diskWarnings": disk_warnings,
            "progressPct": 100.0,
        }
        if aa_compact is not None:
            patch["aaProbeDelta"] = aa_compact
        if report.get("promoted"):
            patch["lastResult"] = f"Promoted {current_active_ver} ({last_score:.0f}% probes)"
            if _is_finite_number(args.testing_loss):
                patch["liveTestingLoss"] = round(float(args.testing_loss), 4)
            if _is_finite_number(args.audit_loss):
                patch["liveAuditTestingLoss"] = round(float(args.audit_loss), 4)
                patch["auditTestingLoss"] = round(float(args.audit_loss), 4)
            if isinstance(cand_aa_cal, dict):
                if "currentIntelligenceScore" in cand_aa_cal:
                    patch["currentIntelligenceScore"] = cand_aa_cal["currentIntelligenceScore"]
                if "intelligenceBreakdown" in cand_aa_cal:
                    patch["intelligenceBreakdown"] = cand_aa_cal["intelligenceBreakdown"]
                if "baseIntelligenceScore" in cand_aa_cal:
                    patch["baseIntelligenceScore"] = cand_aa_cal["baseIntelligenceScore"]
        elif not args.baseline_only:
            patch["lastResult"] = f"Kept live {current_active_ver} ({report.get('decision')})"

        status_writer.update_status(str(status_file_path), **patch)

    cand_report = report.get("candidate")
    summary = {
        "report": str(report_path),
        "base_snapshot": snapshot_info.get("status") if isinstance(snapshot_info, dict) else None,
        "live_score": live_eval.get("score") if isinstance(live_eval, dict) else None,
        "live_passed": f"{live_eval.get('passed', 0)}/{live_eval.get('total', 0)}" if isinstance(live_eval, dict) else "0/0",
        "candidate_score": cand_report.get("score") if isinstance(cand_report, dict) else None,
        "live_aa_score": report.get("live_aa_score"), "candidate_aa_score": report.get("candidate_aa_score"),
        "aa_probe_delta": aa_mod.compact_diff_summary(aa_diff) if aa_diff is not None else None,
        "consecutive_rejections": consec_rejections, "promoted": report.get("promoted", False),
        "active_version": current_active_ver, "digest": new_digest,
        "ollama_qwen_tags": remaining_qwen_tags, "decision": report.get("decision"),
    }
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
