#!/usr/bin/env python3
"""Parity tests for training_advisor.py against test/fixtures/training-advisor-cases.json."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent.parent
FIXTURE_PATH = REPO_ROOT / "test" / "fixtures" / "training-advisor-cases.json"
PACKS_PATH = TRAINING_ROOT / "training-packs.json"

if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import training_advisor


class TrainingAdvisorParityTests(unittest.TestCase):
    def test_all_15_golden_cases_pass_with_full_contract(self) -> None:
        self.assertTrue(FIXTURE_PATH.is_file(), f"Missing fixture: {FIXTURE_PATH}")
        self.assertTrue(PACKS_PATH.is_file(), f"Missing packs catalog: {PACKS_PATH}")

        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8-sig"))
        cases = fixture["cases"]
        self.assertEqual(len(cases), 15, f"Expected 15 golden cases, found {len(cases)}")
        packs_cfg = training_advisor.load_packs_config(PACKS_PATH)

        for case in cases:
            name = case["name"]
            inp = case["input"]
            exp = case["expected"]
            with self.subTest(case=name):
                rec = training_advisor.recommend(
                    model_info=inp["model"],
                    dataset_selections=inp["datasets"],
                    vram_gb=float(inp["gpuVramGb"]),
                    history_summary=inp["history"],
                    packs_cfg=packs_cfg,
                )
                self.assertEqual(rec["recommendedMethod"], exp["recommendedMethod"], f"{name}: wrong method ({rec})")
                self.assertGreaterEqual(rec["confidence"], 0.0)
                self.assertLessEqual(rec["confidence"], 1.0)
                self.assertTrue(rec["headline"].strip(), f"{name}: empty headline")
                self.assertTrue(rec["rationale"].strip(), f"{name}: empty rationale")
                self.assertIsInstance(rec["warnings"], list)

                matrix = rec["methodMatrix"]
                self.assertEqual(set(matrix.keys()), {"sft", "grpo", "dpo"})
                self.assertEqual(matrix["sft"]["fitsVram"], exp["sftFits"], f"{name}: sftFits mismatch")
                self.assertEqual(matrix["grpo"]["fitsVram"], exp["grpoFits"], f"{name}: grpoFits mismatch")
                self.assertEqual(matrix["dpo"]["fitsVram"], exp["dpoFits"], f"{name}: dpoFits mismatch")

                for mid in ("sft", "grpo", "dpo"):
                    entry = matrix[mid]
                    self.assertIsInstance(entry["supportedByPacks"], bool)
                    self.assertIsInstance(entry["fitsVram"], bool)
                    self.assertGreater(entry["estimatedVramGb"], 0.0)
                    self.assertTrue(entry["note"].strip())

                if exp.get("expectWarning"):
                    self.assertGreater(len(rec["warnings"]), 0, f"{name}: expected at least one warning")

    def test_embedded_fallback_works_when_packs_file_missing(self) -> None:
        cfg = training_advisor.load_packs_config(Path("nonexistent_training_packs_12345.json"))
        rec = training_advisor.recommend(
            model_info={"tag": "llama3.1:8b-instruct", "isInstruct": True, "sizeGb": 4.9},
            dataset_selections=[{"packId": "coding", "weight": 1.0}],
            vram_gb=24.0,
            history_summary={"priorSftRounds": 1, "fitState": "healthy"},
            packs_cfg=cfg,
        )
        self.assertEqual(rec["recommendedMethod"], "grpo")

    def test_cli_invocation_outputs_valid_json(self) -> None:
        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8-sig"))
        sample_input = fixture["cases"][0]["input"]
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "input.json"
            in_path.write_text(json.dumps(sample_input), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-B", str(TRAINING_ROOT / "training_advisor.py"), "--input", str(in_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out["recommendedMethod"], "sft")


if __name__ == "__main__":
    unittest.main()
