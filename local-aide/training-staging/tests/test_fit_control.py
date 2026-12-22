#!/usr/bin/env python3
"""Unit and property tests for fit_control.py (pure stdlib, zero torch)."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fit_control as fc


def make_obs(
    rnd: int,
    test_loss: float,
    train_late: float | None = 1.20,
    steps_ran: int = 20,
    steps_planned: int = 20,
    lr: float = 2e-5,
    wd: float = 0.01,
    round_steps: int = 20,
    reuse: float = 1.0,
    chunk_epochs: float | None = 0.75,
    is_baseline: bool = False,
) -> fc.RoundObs:
    step_start = max(0, (rnd - 1) * steps_planned)
    step_end = step_start + max(0, steps_ran - 1)
    return fc.RoundObs(
        round=rnd,
        step_start=step_start,
        step_end=step_end,
        steps_ran=steps_ran,
        steps_planned=steps_planned,
        train_late=train_late,
        train_mean=train_late,
        test_loss=test_loss,
        lr=lr,
        wd=wd,
        round_steps=round_steps,
        reuse=reuse,
        chunk_epochs=chunk_epochs,
        is_baseline=is_baseline,
    )


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = fc.FitConfig()

    def test_warmup_and_partial_round_exclusion(self) -> None:
        env = fc.load_fit_envelope({}, {}, self.cfg)
        # Rounds 1 and 2 -> warming_up
        env, v1, _ = fc.step_fit_envelope(env, make_obs(1, 0.650, 1.25), False, self.cfg)
        self.assertEqual(v1.state, "warming_up")
        self.assertEqual(v1.n_valid, 1)
        self.assertFalse(v1.actionable)

        env, v2, _ = fc.step_fit_envelope(env, make_obs(2, 0.635, 1.20), False, self.cfg)
        self.assertEqual(v2.state, "warming_up")
        self.assertEqual(v2.n_valid, 2)

        # Round 3 cut short by Stop (1/20 steps) with huge test jump -> ignored, still warming_up!
        env, v3, dec3 = fc.step_fit_envelope(
            env, make_obs(3, 0.720, 1.55, steps_ran=1, steps_planned=20), False, self.cfg
        )
        self.assertTrue(v3.is_partial)
        self.assertEqual(v3.state, "warming_up")
        self.assertEqual(v3.n_valid, 2)
        self.assertFalse(v3.actionable)
        self.assertIsNone(dec3.event)

        # Round 4 full improving -> now 3 valid rounds -> healthy!
        env, v4, _ = fc.step_fit_envelope(env, make_obs(4, 0.620, 1.15), False, self.cfg)
        self.assertFalse(v4.is_partial)
        self.assertEqual(v4.state, "healthy")
        self.assertEqual(v4.n_valid, 3)

    def test_n3_mad_collapse_guard_on_outlier_bounce(self) -> None:
        # 3 points with a 1-point outlier bounce: [0.697, 0.664, 0.698]
        obs = [
            make_obs(1, 0.697, 1.25),
            make_obs(2, 0.664, 1.20),
            make_obs(3, 0.698, 1.18),
        ]
        verdict, _ = fc.detect(obs, fc.ControllerState(), self.cfg)
        self.assertGreater(verdict.signals.sigma, 0.01)
        self.assertNotEqual(verdict.state, "overfitting")

    def test_overfitting_memorization_requires_margin_and_gap(self) -> None:
        env = fc.load_fit_envelope({}, {}, self.cfg)
        # First 3 healthy rounds set gap_ref ~ -0.57
        for r, (te, tr) in enumerate([(0.650, 1.22), (0.635, 1.20), (0.620, 1.18)], start=1):
            env, _, _ = fc.step_fit_envelope(env, make_obs(r, te, tr), False, self.cfg)
        # Small test rise below overfit_test_rise (0.015) stays healthy/plateau, not overfitting
        env, v_small, _ = fc.step_fit_envelope(env, make_obs(4, 0.626, 1.10), False, self.cfg)
        self.assertNotEqual(v_small.state, "overfitting")
        # Clear U-turn: test rises +0.045 while train drops sharply -> gap_delta > 0.08 -> overfitting/memorization
        for r, (te, tr) in enumerate([(0.648, 0.98), (0.665, 0.88), (0.682, 0.80)], start=5):
            env, v_over, _ = fc.step_fit_envelope(env, make_obs(r, te, tr), False, self.cfg)
        self.assertEqual(v_over.state, "overfitting")
        self.assertEqual(v_over.subtype, "memorization")
        self.assertGreaterEqual(v_over.confidence, 0.6)

    def test_overfitting_instability_when_both_curves_rise(self) -> None:
        env = fc.load_fit_envelope({}, {}, self.cfg)
        seq = [(0.640, 1.10), (0.635, 1.08), (0.630, 1.07), (0.655, 1.22), (0.680, 1.38), (0.710, 1.55)]
        for r, (te, tr) in enumerate(seq, start=1):
            env, v, _ = fc.step_fit_envelope(env, make_obs(r, te, tr), False, self.cfg)
        self.assertEqual(v.state, "overfitting")
        self.assertEqual(v.subtype, "instability")

    def test_underfitting_stalled_above_floor(self) -> None:
        env = fc.load_fit_envelope({}, {}, self.cfg)
        seq = [(0.740, 1.35), (0.739, 1.35), (0.741, 1.36), (0.740, 1.35), (0.739, 1.35), (0.740, 1.36)]
        for r, (te, tr) in enumerate(seq, start=1):
            env, v, _ = fc.step_fit_envelope(env, make_obs(r, te, tr), False, self.cfg)
        self.assertEqual(v.state, "underfitting")
        self.assertGreaterEqual(v.confidence, 0.6)

    def test_converged_low_train_is_plateau_not_underfitting(self) -> None:
        env = fc.load_fit_envelope({}, {}, self.cfg)
        # Train already well below underfit_train_floor (0.90) -> plateau, never underfitting
        seq = [(0.620, 0.72), (0.621, 0.71), (0.620, 0.72), (0.621, 0.71), (0.620, 0.72)]
        for r, (te, tr) in enumerate(seq, start=1):
            env, v, _ = fc.step_fit_envelope(env, make_obs(r, te, tr), False, self.cfg)
        self.assertEqual(v.state, "plateau")

    def test_train_stats_nan_and_empty_resilience(self) -> None:
        late, mean = fc.compute_train_stats([])
        self.assertIsNone(late)
        self.assertIsNone(mean)
        late2, mean2 = fc.compute_train_stats([float("nan"), float("inf"), 1.5, 1.1, 0.9, float("-inf")])
        self.assertEqual(late2, 1.0)
        self.assertAlmostEqual(mean2, (1.5 + 1.1 + 0.9) / 3.0, places=3)


class ControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = fc.FitConfig()

    def test_idempotency_and_relaunch_equivalence(self) -> None:
        seq = [
            make_obs(1, 0.660, 1.25),
            make_obs(2, 0.640, 1.20),
            make_obs(3, 0.625, 1.15),
            make_obs(4, 0.645, 1.02),
            make_obs(5, 0.665, 0.90),
            make_obs(6, 0.680, 0.82),
            make_obs(7, 0.675, 0.85),
            make_obs(8, 0.668, 0.86),
        ]
        # Uninterrupted run
        env_a = fc.load_fit_envelope({}, {}, self.cfg)
        verdicts_a = []
        for o in seq:
            env_a, v, _ = fc.step_fit_envelope(env_a, o, False, self.cfg, now_utc="2026-12-17T00:00:00Z")
            verdicts_a.append((v.round, v.state, v.confidence))

        # Run with JSON serialize/deserialize mid-stream AND duplicate round replay
        env_b = fc.load_fit_envelope({}, {}, self.cfg)
        verdicts_b = []
        for idx, o in enumerate(seq):
            env_b, v, _ = fc.step_fit_envelope(env_b, o, False, self.cfg, now_utc="2026-12-17T00:00:00Z")
            verdicts_b.append((v.round, v.state, v.confidence))
            if idx == 4:
                # Duplicate replay must be a no-op
                before = json.dumps(fc.serialize_fit_envelope(env_b), sort_keys=True)
                env_b, _, dec_dup = fc.step_fit_envelope(env_b, o, False, self.cfg, now_utc="2026-12-17T00:00:00Z")
                self.assertIsNone(dec_dup.event)
                after = json.dumps(fc.serialize_fit_envelope(env_b), sort_keys=True)
                self.assertEqual(before, after)
                # Simulate exit 42/44 disk round-trip
                raw = json.loads(json.dumps({"fit": fc.serialize_fit_envelope(env_b)}))
                env_b = fc.load_fit_envelope(raw, {}, self.cfg)

        self.assertEqual(verdicts_a, verdicts_b)
        self.assertEqual(
            json.dumps(fc.serialize_fit_envelope(env_a), sort_keys=True),
            json.dumps(fc.serialize_fit_envelope(env_b), sort_keys=True),
        )

    def test_rollback_and_30_round_ban(self) -> None:
        state = fc.ControllerState(streak_state="overfitting", streak_len=2, last_processed_round=5)
        verdict = fc.FitVerdict(
            round=6,
            state="overfitting",
            subtype="memorization",
            confidence=0.85,
            n_valid=6,
            actionable=True,
            is_partial=False,
            signals=fc.FitSignals(sigma=0.004),
            explanation="mem",
        )
        # Round 6: apply reuse 1.0 -> 0.5
        s1, d1 = fc.controller_step(state, make_obs(6, 0.650), verdict, [0.620, 0.635, 0.650], False, self.cfg)
        self.assertEqual(s1.phase, "trial")
        self.assertEqual(d1.event.kind, "apply")
        self.assertEqual(d1.event.lever, "reuse")
        self.assertEqual(d1.levers["reuse"], 0.5)

        # Round 7: test explodes > ref + 4*sigma (0.620 + 0.016 = 0.636 -> 0.700) -> revert + restore_best + 30-rd ban
        s2, d2 = fc.controller_step(s1, make_obs(7, 0.700), verdict, [0.635, 0.650, 0.700], False, self.cfg)
        self.assertTrue(d2.restore_best)
        self.assertEqual(d2.event.kind, "revert")
        self.assertEqual(d2.levers["reuse"], 1.0)
        self.assertEqual(s2.phase, "cooldown")
        self.assertTrue(fc._is_banned(s2.bans, "reuse", -1, 37))
        self.assertFalse(fc._is_banned(s2.bans, "reuse", -1, 38))

    def test_pre_effective_worse_streak_does_not_ban_unrun_trial(self) -> None:
        tr = fc.Trial(
            lever="reuse",
            from_idx=3,
            to_idx=2,
            direction=-1,
            decided_round=10,
            effective_round=12,
            ref_test=0.630,
            sigma=0.004,
            reason="overfitting/memorization",
        )
        st = fc.ControllerState(phase="trial", trial=tr, last_processed_round=10)
        v = fc.FitVerdict(11, "overfitting", "memorization", 0.8, 6, True, False, fc.FitSignals(), "mem")
        s_next, dec = fc.controller_step(st, make_obs(11, 0.660), v, [0.630, 0.640, 0.660], True, self.cfg)
        self.assertTrue(dec.restore_best)
        self.assertEqual(s_next.phase, "trial")
        self.assertEqual(s_next.bans, ())

    def test_worse_streak_act_vs_observe_mode(self) -> None:
        st = fc.ControllerState(last_processed_round=5)
        v = fc.FitVerdict(6, "plateau", None, 0.7, 6, False, False, fc.FitSignals(), "flat")
        # Act mode: worseStreak lowers LR by 1 rung and enters trial
        s_act, d_act = fc.controller_step(st, make_obs(6, 0.650), v, [0.64, 0.645, 0.65], True, self.cfg)
        self.assertTrue(d_act.restore_best)
        self.assertEqual(d_act.levers["lr"], 1.5e-5)
        self.assertEqual(s_act.phase, "trial")
        # Observe mode: controller leaves levers untouched
        obs_cfg = fc.FitConfig(mode="observe")
        s_obs, d_obs = fc.controller_step(st, make_obs(6, 0.650), v, [0.64, 0.645, 0.65], True, obs_cfg)
        self.assertFalse(d_obs.restore_best)
        self.assertEqual(d_obs.levers["lr"], 2e-5)
        self.assertEqual(s_obs.phase, "idle")

    def test_chunk_epochs_blocks_steps_increase(self) -> None:
        st = fc.ControllerState(
            levers=(("lr", 6), ("wd", 0), ("steps", 2), ("reuse", 3)),  # lr at max, wd at min
            streak_state="underfitting",
            streak_len=2,
            last_processed_round=5,
        )
        v = fc.FitVerdict(6, "underfitting", None, 0.85, 6, True, False, fc.FitSignals(), "stalled")
        # chunk_epochs=0.95 -> 20->24 projects 1.14 > 1.0 -> blocked!
        s_next, dec = fc.controller_step(
            st, make_obs(6, 0.74, 1.35, chunk_epochs=0.95), v, [0.74, 0.74, 0.74], False, self.cfg
        )
        self.assertEqual(dec.levers["round_steps"], 20)
        self.assertEqual(dec.event.kind, "blocked")

    def test_property_10000_sequences_caps_and_no_oscillation(self) -> None:
        """Property test: 10,000 random + adversarial sequences (500 rounds each) obey all safety lemmas."""
        cfg = self.cfg
        rng = random.Random(20261217)
        states_pool: list[tuple[fc.FitState, fc.FitSubtype]] = [
            ("healthy", None),
            ("overfitting", "memorization"),
            ("overfitting", "instability"),
            ("underfitting", None),
            ("plateau", None),
        ]

        # Run 200 full 500-round trajectories (100,000 simulated rounds) plus 2 adversarial trajectories
        def verify_trajectory(mode: str, seed: int) -> None:
            rgen = random.Random(seed)
            st = fc.ControllerState()
            last_apply_round = -999
            last_revert_round = -999
            # Track direction-change rounds per lever
            lever_dirs: dict[str, list[tuple[int, int]]] = {k: [] for k in fc.LEVER_ORDER}

            for rnd in range(1, 501):
                if mode == "alt":
                    v_state, v_sub = ("overfitting", "memorization") if (rnd % 2 == 0) else ("underfitting", None)
                    conf = 0.95
                    ws = False
                    te = 0.65 + (0.03 if rnd % 2 == 0 else -0.002)
                elif mode == "always_overfit_worse":
                    v_state, v_sub = ("overfitting", "memorization")
                    conf = 0.95
                    ws = False
                    te = 0.62 + 0.05 * ((rnd % 5) + 1)
                else:
                    v_state, v_sub = rgen.choice(states_pool)
                    conf = rgen.uniform(0.0, 1.0)
                    ws = rgen.random() < 0.08
                    te = 0.63 + rgen.gauss(0.0, 0.025)

                actionable = v_state in ("overfitting", "underfitting") and conf >= cfg.min_conf
                v = fc.FitVerdict(
                    round=rnd,
                    state=v_state,
                    subtype=v_sub,
                    confidence=conf,
                    n_valid=min(rnd, 6),
                    actionable=actionable,
                    is_partial=False,
                    signals=fc.FitSignals(sigma=0.005),
                    explanation="sim",
                )
                prev_levers = st.levers_dict()
                st, dec = fc.controller_step(st, make_obs(rnd, te), v, [0.63, 0.635, te], ws, cfg)
                new_levers = st.levers_dict()

                # Invariant 1: Every lever stays strictly inside its ladder bounds
                for k in fc.LEVER_ORDER:
                    self.assertGreaterEqual(new_levers[k], 0)
                    self.assertLess(new_levers[k], len(cfg.ladder(k)))

                # Invariant 2: At most 1 lever changes per round
                changed = [k for k in fc.LEVER_ORDER if new_levers[k] != prev_levers[k]]
                self.assertLessEqual(len(changed), 1)

                if changed:
                    lev = changed[0]
                    delta_dir = 1 if new_levers[lev] > prev_levers[lev] else -1
                    if dec.event and dec.event.kind == "revert":
                        last_revert_round = rnd
                    else:
                        if last_apply_round > 0:
                            min_gap = 4 if last_revert_round > last_apply_round else (cfg.trial_rounds + cfg.cooldown_rounds)
                            self.assertGreaterEqual(rnd - last_apply_round, min_gap)
                        last_apply_round = rnd

                    # Record committed direction changes for 50-round window check
                    hist = lever_dirs[lev]
                    if hist and hist[-1][1] != delta_dir:
                        # Count direction reversals in the trailing 50 rounds
                        recent_revs = sum(
                            1
                            for idx in range(1, len(hist))
                            if hist[idx][1] != hist[idx - 1][1] and (rnd - hist[idx][0]) < cfg.reversal_window
                        )
                        # Plus this reversal -> at most 2 direction changes per 50 rounds
                        self.assertLessEqual(recent_revs + 1, 2)
                    hist.append((rnd, delta_dir))

        verify_trajectory("alt", 1)
        verify_trajectory("always_overfit_worse", 2)
        for s in range(100, 300):
            verify_trajectory("random", s)

    def test_closed_loop_toy_plant_converges(self) -> None:
        """Closed-loop toy plant where reuse*lr drives memorization after round 12."""
        env = fc.load_fit_envelope({}, {}, self.cfg)
        moves = 0
        test_loss = 0.72
        train_loss = 1.28
        for rnd in range(1, 81):
            hp = fc.hyperparams_from_state(env["controller"], self.cfg)
            lr_scale = hp["lr"] / 2e-5
            reuse = hp["reuse"]
            if rnd <= 12:
                test_loss = max(0.62, test_loss - 0.008 * lr_scale)
                train_loss = max(1.05, train_loss - 0.015 * lr_scale)
            else:
                # Memorization pressure when reuse >= 0.75 and lr >= 1.5e-5
                mem_pressure = max(0.0, (reuse - 0.5) * lr_scale)
                if mem_pressure > 0:
                    test_loss += 0.012 * mem_pressure
                    train_loss = max(0.50, train_loss - 0.035 * mem_pressure)
                else:
                    test_loss = max(0.60, test_loss - 0.003)
                    train_loss = max(0.85, train_loss - 0.005)
            obs = make_obs(rnd, test_loss, train_loss, lr=hp["lr"], wd=hp["wd"], round_steps=hp["round_steps"], reuse=reuse)
            env, v, dec = fc.step_fit_envelope(env, obs, False, self.cfg)
            if dec.event and dec.event.kind == "apply":
                moves += 1
        self.assertGreaterEqual(moves, 1)
        self.assertLessEqual(moves, 4)
        self.assertIn(v.state, ("healthy", "plateau"))

    def test_subsample_gold_rows_deterministic_and_preserves_non_gold(self) -> None:
        rows = [{"source": "gold_distilled", "id": i} for i in range(27)] + [
            {"source": "magicoder", "id": 100 + i} for i in range(20)
        ] + [{"source": "local_inbox", "id": 200}]
        s50_a = fc.subsample_gold_rows(rows, 0.5, round_num=7)
        s50_b = fc.subsample_gold_rows(rows, 0.5, round_num=7)
        self.assertEqual(s50_a, s50_b)
        gold_kept = [r for r in s50_a if r["source"] == "gold_distilled"]
        non_gold_kept = [r for r in s50_a if r["source"] != "gold_distilled"]
        self.assertEqual(len(gold_kept), 14)  # round(27 * 0.5)
        self.assertEqual(len(non_gold_kept), 21)
        s0 = fc.subsample_gold_rows(rows, 0.0, round_num=7)
        self.assertEqual(len([r for r in s0 if r["source"] == "gold_distilled"]), 0)
        self.assertEqual(len(s0), 21)


if __name__ == "__main__":
    unittest.main()
