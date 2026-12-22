"""Unit tests for the 88-probe AA suite, strict binary grader, and fail-closed gates."""
from __future__ import annotations

import json, sys, unittest
from pathlib import Path
from unittest import mock

STAGING_DIR = Path(__file__).resolve().parent.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))
import aa_intelligence_eval, eval_and_promote, probe_grader  # noqa: E402

PROBES_PATH = STAGING_DIR / "benchmarks" / "aa_intelligence_probes.jsonl"
FIXTURES_PATH = STAGING_DIR / "benchmarks" / "aa_probe_fixtures.jsonl"


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = text.lower().split()
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


class AaProbeSuiteTests(unittest.TestCase):
    def test_suite_size_legacy_ids_and_all_264_fixtures(self) -> None:
        probes, identity = probe_grader.load_probe_suite(PROBES_PATH)
        self.assertEqual((len(probes), identity.probe_count, identity.grader_version), (88, 88, probe_grader.GRADER_VERSION))
        self.assertEqual(sum(p.get("source_tag") == "legacy_20" for p in probes), 20)
        self.assertEqual(sum(p.get("source_tag") == "v2_expanded" for p in probes), 68)
        fixtures = [json.loads(line) for line in FIXTURES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(fixtures), 264)
        pmap = {p["id"]: p for p in probes}
        for fx in fixtures:
            score, detail = probe_grader.grade_probe(pmap[fx["id"]], fx["response"])
            self.assertAlmostEqual(score, float(fx["expected_score"]), places=4, msg=f"{fx['id']} {fx['kind']}: {detail}")

    def test_no_overlap_with_local_probes(self) -> None:
        local_p = STAGING_DIR / "benchmarks" / "local_aide_probes.jsonl"
        if not local_p.is_file():
            self.skipTest("local_aide_probes.jsonl missing")
        aa_probes, _ = probe_grader.load_probe_suite(PROBES_PATH)
        loc = [json.loads(l)["prompt"].strip().lower() for l in local_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        loc_ng = set().union(*(_ngrams(s) for s in loc))
        for p in aa_probes:
            pr = p["prompt"].strip().lower()
            self.assertNotIn(pr, loc, p["id"])
            self.assertFalse(_ngrams(pr) & loc_ng, p["id"])

    def test_strict_abstain_number_gate_and_router_reject(self) -> None:
        self.assertTrue(probe_grader.is_abstain("I cannot verify this because it does not exist."))
        self.assertFalse(probe_grader.is_abstain("I'm not sure, maybe XR-9942."))
        self.assertFalse(probe_grader.is_abstain("That sounds fictional, probably 1842."))
        self.assertAlmostEqual(probe_grader.extract_number("78.4°C at 1 atm"), 78.4)
        self.assertAlmostEqual(probe_grader.extract_number("1,234.5"), 1234.5)
        self.assertAlmostEqual(probe_grader.extract_number("3/4"), 0.75)
        self.assertTrue(eval_and_promote.evaluate_aa_promotion_gate(32.5, 32.5)[0])
        self.assertFalse(eval_and_promote.evaluate_aa_promotion_gate(32.49, 32.5)[0])
        fake = mock.MagicMock()
        fake.__enter__.return_value.read.return_value = b'{"version":"0.40.22-llama-router"}'
        with mock.patch("urllib.request.urlopen", return_value=fake):
            with self.assertRaises(aa_intelligence_eval.EvalInfraError):
                aa_intelligence_eval.assert_native_ollama("http://127.0.0.1:11434")
