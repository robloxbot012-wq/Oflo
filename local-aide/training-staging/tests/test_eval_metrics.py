#!/usr/bin/env python3
"""Pure-Python unit tests for eval_metrics.py (zero torch)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_metrics as em


class EvalMetricsTests(unittest.TestCase):
    def test_length_invariance_and_category_weighting(self) -> None:
        # 1 giant 1200-token reasoning task (loss 1.2) + 1 short 20-token reasoning task (loss 0.4)
        # + 2 short 25-token local_aide tasks (loss 0.5)
        results = [
            em.TaskEvalResult("r1", "reasoning", nll_sum=1200 * 1.2, token_count=1200),
            em.TaskEvalResult("r2", "reasoning", nll_sum=20 * 0.4, token_count=20),
            em.TaskEvalResult("l1", "local_aide", nll_sum=25 * 0.5, token_count=25),
            em.TaskEvalResult("l2", "local_aide", nll_sum=25 * 0.5, token_count=25),
        ]
        summary = em.summarize_eval(results, category_weights={"reasoning": 0.5, "local_aide": 0.5})
        # Raw micro average is completely hijacked by r1 (~1.16)
        self.assertGreater(summary.micro_loss, 1.14)
        # Category-balanced macro: reasoning mean = (1.2 + 0.4)/2 = 0.8, local_aide = 0.5 -> 0.5*0.8 + 0.5*0.5 = 0.65
        self.assertAlmostEqual(summary.macro_loss, 0.65, places=4)
        self.assertAlmostEqual(summary.categories["local_aide"].weight, 0.5, places=4)
        self.assertAlmostEqual(summary.categories["reasoning"].macro_loss, 0.8, places=4)

    def test_paired_se_is_much_tighter_than_unpaired_se(self) -> None:
        # Wide task difficulty spread (0.2 .. 1.4), but consistent -0.02 improvement across every task
        ref_losses = {}
        curr_results = []
        cats = ["coding", "reasoning", "science", "general", "local_aide"]
        for i in range(50):
            cat = cats[i % len(cats)]
            base_l = 0.2 + 0.025 * i
            tid = f"t{i}"
            ref_losses[tid] = base_l
            curr_l = base_l - 0.02 + (0.002 if i % 2 == 0 else -0.002)
            curr_results.append(em.TaskEvalResult(tid, cat, nll_sum=curr_l * 100, token_count=100))

        summary = em.summarize_eval(curr_results, ref_task_losses=ref_losses)
        self.assertGreater(summary.macro_se, 0.03)
        self.assertIsNotNone(summary.paired_se)
        self.assertLess(summary.paired_se, 0.002)
        self.assertLess(summary.paired_se, summary.macro_se / 10.0)
        self.assertAlmostEqual(summary.paired_delta, -0.02, places=3)
        self.assertLess(summary.paired_z, -10.0)

    def test_noise_gated_is_statistically_better(self) -> None:
        # Tiny noisy improvement (-0.002) with large paired SE (0.015) -> rejected!
        ref_losses = {}
        noisy_results = []
        for i in range(40):
            tid = f"t{i}"
            ref_losses[tid] = 0.65
            # Alternating +0.098 / -0.102 -> mean delta = -0.002, paired_se ~ 0.016, paired_z ~ -0.12
            delta = 0.098 if i % 2 == 0 else -0.102
            noisy_results.append(em.TaskEvalResult(tid, "coding", nll_sum=(0.65 + delta) * 50, token_count=50))
        noisy_sum = em.summarize_eval(noisy_results, ref_task_losses=ref_losses)
        ok_noisy, _ = em.is_statistically_better(noisy_sum, prev_best=0.65)
        self.assertFalse(ok_noisy)

        # Clean consistent -0.008 improvement -> accepted!
        clean_results = [
            em.TaskEvalResult(f"t{i}", "coding", nll_sum=(0.642 + (0.001 if i % 2 == 0 else -0.001)) * 50, token_count=50)
            for i in range(40)
        ]
        clean_sum = em.summarize_eval(clean_results, ref_task_losses=ref_losses)
        ok_clean, _ = em.is_statistically_better(clean_sum, prev_best=0.65)
        self.assertTrue(ok_clean)

    def test_audit_regression_gate(self) -> None:
        ref = {f"a{i}": 0.60 for i in range(40)}
        # Real +0.02 regression with tight SE -> blocked!
        bad_res = [em.TaskEvalResult(f"a{i}", "coding", nll_sum=(0.62 + (0.002 if i % 2 == 0 else -0.002)) * 80, token_count=80) for i in range(40)]
        bad_sum = em.summarize_eval(bad_res, ref_task_losses=ref)
        reg, _ = em.is_audit_regressed(bad_sum, live_audit_loss=0.60)
        self.assertTrue(reg)

        # Small noise bump (+0.003) -> allowed!
        ok_res = [em.TaskEvalResult(f"a{i}", "coding", nll_sum=0.603 * 80, token_count=80) for i in range(40)]
        ok_sum = em.summarize_eval(ok_res, ref_task_losses=ref)
        reg2, _ = em.is_audit_regressed(ok_sum, live_audit_loss=0.60)
        self.assertFalse(reg2)

    def test_anchor_fresh_drift_ema(self) -> None:
        d1, ema1 = em.compute_anchor_fresh_drift(0.58, 0.61)
        self.assertAlmostEqual(d1, 0.03, places=4)
        self.assertAlmostEqual(ema1, 0.03, places=4)
        d2, ema2 = em.compute_anchor_fresh_drift(0.56, 0.64, prev_drift_ema=ema1, alpha=0.4)
        self.assertAlmostEqual(d2, 0.08, places=4)
        self.assertAlmostEqual(ema2, 0.4 * 0.08 + 0.6 * 0.03, places=4)

    def test_aa_promotion_gate_strict_non_regression(self) -> None:
        import eval_and_promote as ep

        # Exact unrounded non-regression passes
        ok, _ = ep.evaluate_aa_promotion_gate(32.5, 32.5, 100.0, 100.0)
        self.assertTrue(ok)
        ok_up, _ = ep.evaluate_aa_promotion_gate(32.51, 32.5, 100.0, 100.0)
        self.assertTrue(ok_up)

        # Any AA regression is ALWAYS rejected (no wobble or blind-audit bypass)
        ok_small, reason = ep.evaluate_aa_promotion_gate(
            32.0, 32.5, 100.0, 100.0, audit_loss=0.6327, live_audit_loss=0.6636, audit_paired_z=-3.2
        )
        self.assertFalse(ok_small, reason)
        self.assertIn("aa_regressed", reason)

        ok_tiny, _ = ep.evaluate_aa_promotion_gate(32.499, 32.5, 100.0, 100.0)
        self.assertFalse(ok_tiny)

    def test_eval_and_promote_unpacks_audit_tuple_not_always_false(self) -> None:
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        import eval_and_promote as ep, aa_intelligence_eval as aa
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probes = root / "p.jsonl"; probes.write_text('{"id":"p1","prompt":"hi","check":{"type":"regex","must_match":["ok"]}}\n', encoding="utf-8")
            cfg = root / "cfg.json"; cfg.write_text(json.dumps({"adapters_dir": str(root / "ad"), "active_model_file": str(root / "am.json"), "continuous_metrics_file": str(root / "cm.json")}), encoding="utf-8")
            fake_eval = {"score": 100.0, "passed": 1, "total": 1, "results": []}
            with mock.patch.object(aa, "assert_native_ollama", return_value="0.40.22"), \
                 mock.patch.object(ep, "ensure_base_snapshot", return_value={"status": "ok"}), \
                 mock.patch.object(ep, "evaluate_model", return_value=fake_eval), \
                 mock.patch.object(ep, "list_ollama_tags", return_value=["qwen4-35b-a3b:iq4xs-cand"]), \
                 mock.patch.object(ep, "get_model_digest", return_value="abc"), \
                 mock.patch.object(ep, "cleanup_non_live_qwen4_tags", return_value=1), \
                 mock.patch.object(ep, "status_writer", None):
                rc = ep.main(["--config", str(cfg), "--version", "v13", "--candidate-tag", "qwen4-35b-a3b:iq4xs-cand", "--probes", str(probes), "--reports-dir", str(root / "rep"), "--skip-aa", "--dry-run", "--audit-loss", "0.6422", "--live-audit-loss", "0.6636", "--audit-paired-z", "-7.49"])
                self.assertEqual(rc, 0)
                rep = json.loads((root / "rep" / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(rep["decision"], "would_promote")
                ep.main(["--config", str(cfg), "--version", "v13", "--candidate-tag", "qwen4-35b-a3b:iq4xs-cand", "--probes", str(probes), "--reports-dir", str(root / "rep"), "--skip-aa", "--dry-run", "--audit-loss", "0.6800", "--live-audit-loss", "0.6636", "--audit-paired-z", "3.2"])
                rep2 = json.loads((root / "rep" / "latest.json").read_text(encoding="utf-8"))
                self.assertIn("rejected_blind_audit_regression", rep2["decision"])


if __name__ == "__main__":
    unittest.main()
