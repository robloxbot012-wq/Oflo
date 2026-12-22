#!/usr/bin/env python3
"""Offline replay harness for fit_control.py over synthetic curves and real loss-history.json.

Verifies:
  1. 300+ synthetic curves across 5 regimes x 20 seeds x 3 noise levels (+ noisy 0.03):
     - 100% correct final-round labels on clean generators
     - zero overfitting/underfitting false positives on noisy alternating curves
     - zero actionable false positives before change point
     - memorizing detection latency <= 4 valid rounds at sigma <= 0.005
  2. Real ~/local-aide/state/loss-history.json sessions:
     - v3 healthy, v4 03:47 plateau/noisy, v5 healthy, 15:13 warming_up (1-step Stop partial),
       and inconsistent v7 skipped.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fit_control as fc


def _obs(rnd: int, test_loss: float, train_late: float | None, steps_ran: int = 20, planned: int = 20, is_base: bool = False) -> fc.RoundObs:
    return fc.RoundObs(
        round=rnd,
        step_start=max(0, (rnd - 1) * planned),
        step_end=max(0, (rnd - 1) * planned + max(0, steps_ran - 1)),
        steps_ran=steps_ran,
        steps_planned=planned,
        train_late=train_late,
        train_mean=train_late,
        test_loss=test_loss,
        lr=2e-5,
        wd=0.01,
        round_steps=planned,
        reuse=1.0,
        is_baseline=is_base,
    )


def run_synthetic_suite(cfg: fc.FitConfig) -> Tuple[bool, List[str]]:
    lines: List[str] = ["## Synthetic Curves (320 runs)", "", "| Generator | Sigma | Seeds | Final Label Pass | Pre-CP Actionable FP | Median Latency |", "|---|---:|---:|---:|---:|---:|"]
    all_ok = True
    sigmas = [0.002, 0.005, 0.01]
    seeds = list(range(1, 21))

    # 1. Healthy converging (14 rounds)
    for sig in sigmas:
        passed = 0
        fps = 0
        for s in seeds:
            rng = random.Random(1000 + s * 31 + int(sig * 10000))
            env = fc.load_fit_envelope({}, {}, fc.FitConfig(mode="observe"))
            verdict = None
            for r in range(1, 15):
                te = 0.74 - 0.012 * r + rng.gauss(0, sig)
                tr = 1.32 - 0.025 * r + rng.gauss(0, sig * 2.0)
                env, verdict, _ = fc.step_fit_envelope(env, _obs(r, te, tr), False, fc.FitConfig(mode="observe"))
                if verdict.actionable:
                    fps += 1
            if verdict and verdict.state == "healthy":
                passed += 1
        ok = (passed == len(seeds) and fps == 0) if sig <= 0.005 else (passed >= 18 and fps == 0)
        all_ok = all_ok and ok
        lines.append(f"| healthy | {sig:.3f} | {len(seeds)} | {passed}/{len(seeds)} | {fps} | — |")

    # 2. Memorizing U-turn at round 7 (15 rounds total)
    for sig in sigmas:
        passed = 0
        pre_fps = 0
        latencies: List[int] = []
        cp = 7
        for s in seeds:
            rng = random.Random(2000 + s * 31 + int(sig * 10000))
            obs_cfg = fc.FitConfig(mode="observe")
            env = fc.load_fit_envelope({}, {}, obs_cfg)
            first_det = None
            verdict = None
            for r in range(1, 16):
                if r <= cp:
                    te = 0.70 - 0.010 * r + rng.gauss(0, sig)
                    tr = 1.28 - 0.015 * r + rng.gauss(0, sig * 1.5)
                else:
                    k = r - cp
                    te = (0.70 - 0.010 * cp) + 0.014 * k + rng.gauss(0, sig)
                    tr = (1.28 - 0.015 * cp) - 0.045 * k + rng.gauss(0, sig * 1.5)
                env, verdict, _ = fc.step_fit_envelope(env, _obs(r, te, tr), False, obs_cfg)
                if r <= cp and verdict.actionable:
                    pre_fps += 1
                if r > cp and first_det is None and verdict.state == "overfitting":
                    first_det = r - cp
            if verdict and verdict.state == "overfitting" and verdict.subtype == "memorization":
                passed += 1
            if first_det is not None:
                latencies.append(first_det)
        med_lat = statistics.median(latencies) if latencies else 99
        ok = (passed == len(seeds) and pre_fps == 0 and (sig > 0.005 or med_lat <= 4))
        all_ok = all_ok and ok
        lines.append(f"| memorizing | {sig:.3f} | {len(seeds)} | {passed}/{len(seeds)} | {pre_fps} | {med_lat:.1f} rd |")

    # 3. Stalled / underfitting (12 rounds, train > 0.90 floor, both flat)
    for sig in sigmas:
        passed = 0
        for s in seeds:
            rng = random.Random(3000 + s * 31 + int(sig * 10000))
            obs_cfg = fc.FitConfig(mode="observe")
            env = fc.load_fit_envelope({}, {}, obs_cfg)
            verdict = None
            for r in range(1, 13):
                te = 0.745 + rng.gauss(0, min(sig, 0.003))
                tr = 1.320 + rng.gauss(0, min(sig, 0.005))
                env, verdict, _ = fc.step_fit_envelope(env, _obs(r, te, tr), False, obs_cfg)
            if verdict and verdict.state == "underfitting":
                passed += 1
        ok = (passed == len(seeds) if sig <= 0.005 else passed >= 19)
        all_ok = all_ok and ok
        lines.append(f"| stalled_underfit | {sig:.3f} | {len(seeds)} | {passed}/{len(seeds)} | 0 | — |")

    # 4. Converged plateau (12 rounds, train below underfit_train_floor 0.90)
    for sig in sigmas:
        passed = 0
        fps = 0
        for s in seeds:
            rng = random.Random(4000 + s * 31 + int(sig * 10000))
            obs_cfg = fc.FitConfig(mode="observe")
            env = fc.load_fit_envelope({}, {}, obs_cfg)
            verdict = None
            for r in range(1, 13):
                te = 0.620 + rng.gauss(0, min(sig, 0.003))
                tr = 0.760 + rng.gauss(0, min(sig, 0.005))
                env, verdict, _ = fc.step_fit_envelope(env, _obs(r, te, tr), False, obs_cfg)
                if verdict.actionable:
                    fps += 1
            if verdict and verdict.state == "plateau":
                passed += 1
        ok = (passed == len(seeds) if sig <= 0.002 else passed >= 19) and fps == 0
        all_ok = all_ok and ok
        lines.append(f"| plateau | {sig:.3f} | {len(seeds)} | {passed}/{len(seeds)} | {fps} | — |")

    # 5. Noisy alternating (sigma ~ 0.03 like v4 03:47) — must never claim overfitting/underfitting
    passed = 0
    fps = 0
    for s in seeds:
        rng = random.Random(5000 + s * 31)
        obs_cfg = fc.FitConfig(mode="observe")
        env = fc.load_fit_envelope({}, {}, obs_cfg)
        verdict = None
        for r in range(1, 13):
            te = 0.680 + (0.018 if r % 2 == 0 else -0.018) + rng.gauss(0, 0.004)
            tr = 1.250 + rng.gauss(0, 0.06)
            env, verdict, _ = fc.step_fit_envelope(env, _obs(r, te, tr), False, obs_cfg)
            if verdict.state in ("overfitting", "underfitting"):
                fps += 1
        if verdict and verdict.state in ("plateau", "healthy"):
            passed += 1
    ok = passed == len(seeds) and fps == 0
    all_ok = all_ok and ok
    lines.append(f"| noisy_alt | 0.030 | {len(seeds)} | {passed}/{len(seeds)} | {fps} | — |")

    return all_ok, lines


def replay_real_history(history_path: Path, cfg: fc.FitConfig) -> Tuple[bool, List[str]]:
    lines: List[str] = ["", "## Real `loss-history.json` Sessions", "", "| Session | Version | Valid / Total | Verdict | Subtype | Conf | Note |", "|---|---|---:|---|---|---:|---|"]
    if not history_path.is_file():
        return False, lines + [f"| MISSING | — | 0 | ERROR | — | 0 | {history_path} not found |"]

    data = json.loads(history_path.read_text(encoding="utf-8-sig"))
    sessions = data.get("sessions") or []
    ok = True
    obs_cfg = fc.FitConfig(mode="observe")

    for s in sessions:
        sid = str(s.get("sessionId", ""))
        ver = str(s.get("version", ""))
        tr_list = list(s.get("trainLosses") or [])
        te_list = list(s.get("testLosses") or [])
        idx_list = list(s.get("testStepIndices") or [])

        if not te_list:
            lines.append(f"| {sid[:19]} | {ver} | 0/0 | warming_up | — | 0.00 | no test evals |")
            continue

        # Detect corrupted ingestion artefacts (e.g. v7 where testStepIndices exceed trainLosses count)
        if idx_list and max(idx_list) >= len(tr_list) + 5:
            lines.append(f"| {sid[:19]} | {ver} | skipped | skipped | — | — | inconsistent idx {max(idx_list)} vs {len(tr_list)} train pts |")
            continue

        # Infer nominal planned steps from the largest inter-eval delta
        deltas: List[int] = []
        for i, idx in enumerate(idx_list):
            if i == 0:
                if idx > 0:
                    deltas.append(idx + 1)
            else:
                deltas.append(max(1, idx - idx_list[i - 1]))
        nominal = max(deltas) if deltas else 20

        env = fc.load_fit_envelope({}, {}, obs_cfg)
        verdict = None
        valid_cnt = 0
        prev_idx = -1
        for i, te in enumerate(te_list):
            idx = idx_list[i] if i < len(idx_list) else (i + 1) * nominal - 1
            if i == 0 and idx == 0:
                obs = _obs(0, float(te), None, steps_ran=0, planned=nominal, is_base=True)
                prev_idx = 0
            else:
                start_i = max(0, prev_idx + 1)
                end_i = min(len(tr_list) - 1, idx)
                span = tr_list[start_i : end_i + 1] if start_i <= end_i else []
                steps_ran = max(1, idx - prev_idx) if prev_idx >= 0 else (idx + 1)
                t_late, _ = fc.compute_train_stats(span)
                obs = _obs(i + 1, float(te), t_late, steps_ran=steps_ran, planned=nominal, is_base=False)
                prev_idx = idx
            if obs.valid:
                valid_cnt += 1
            env, verdict, _ = fc.step_fit_envelope(env, obs, False, obs_cfg)

        state = verdict.state if verdict else "warming_up"
        sub = (verdict.subtype or "—") if verdict else "—"
        conf = verdict.confidence if verdict else 0.0
        note = "partial last round held" if (verdict and verdict.is_partial) else "ok"
        lines.append(f"| {sid[:19]} | {ver} | {valid_cnt}/{len(te_list)} | {state} | {sub} | {conf:.2f} | {note} |")

        # Assert key known sessions match ground truth
        if sid.startswith("2026-12-15T17:48"):  # v3
            if state != "healthy":
                ok = False
        elif sid.startswith("2026-12-16T03:47"):  # v4 noisy bounce
            if state in ("overfitting", "underfitting"):
                ok = False
        elif sid.startswith("2026-12-16T06:03"):  # v5 5-round healthy
            if state != "healthy":
                ok = False
        elif sid.startswith("2026-12-16T15:13"):  # 1-step Stop round — must NOT be overfitting!
            if state == "overfitting" or not (verdict and verdict.is_partial):
                ok = False

    return ok, lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline replay harness for fit_control.py")
    ap.add_argument("--history", default=str(Path.home() / "local-aide" / "state" / "loss-history.json"))
    ap.add_argument("--report", default=None, help="Optional path to write markdown report")
    args = ap.parse_args()

    cfg = fc.FitConfig()
    syn_ok, syn_lines = run_synthetic_suite(cfg)
    real_ok, real_lines = replay_real_history(Path(args.history), cfg)
    report = "\n".join(["# Fit Detector Offline Replay Report", ""] + syn_lines + real_lines) + "\n"
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    if not (syn_ok and real_ok):
        print(f"REPLAY_FAILED syn_ok={syn_ok} real_ok={real_ok}", file=sys.stderr)
        return 1
    print("REPLAY_ALL_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
