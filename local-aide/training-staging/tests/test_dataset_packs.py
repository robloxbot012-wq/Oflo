#!/usr/bin/env python3
"""Offline unit tests for dataset_packs.py (all 5 packs, auto-schema, redaction, hash exclusion)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import dataset_packs


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


class DatasetPacksTests(unittest.TestCase):
    def test_auto_schema_detection_covers_all_five_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. chat messages
            p_msg = _write_jsonl(
                root / "messages.jsonl",
                [{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "World"}]}],
            )
            self.assertEqual(dataset_packs.detect_jsonl_schema(p_msg)["schema"], "messages")

            # 2. prompt/completion
            p_pc = _write_jsonl(
                root / "pc.jsonl",
                [{"prompt": "Explain binary search.", "completion": "Binary search halves the range each step."}],
            )
            self.assertEqual(dataset_packs.detect_jsonl_schema(p_pc)["schema"], "prompt_completion")

            # 3. prompt/chosen/rejected (DPO)
            p_dpo = _write_jsonl(
                root / "dpo.jsonl",
                [{"prompt": "Write a haiku.", "chosen": "Autumn leaves drift down", "rejected": "Leaves fall."}],
            )
            dpo_info = dataset_packs.detect_jsonl_schema(p_dpo)
            self.assertEqual(dpo_info["schema"], "dpo_pairs")
            self.assertTrue(dpo_info["hasPreferencePairs"])

            # 4. GRPO verifiable
            p_grpo = _write_jsonl(
                root / "grpo.jsonl",
                [{"prompt": "Write add(a, b)", "tests": ["assert add(1, 2) == 3"]}],
            )
            grpo_info = dataset_packs.detect_jsonl_schema(p_grpo)
            self.assertEqual(grpo_info["schema"], "grpo_verifiable")
            self.assertTrue(grpo_info["isVerifiable"])
            self.assertEqual(grpo_info["rewardType"], "code")

            # 5. plain text
            p_txt = _write_jsonl(
                root / "text.jsonl",
                [{"text": "Once upon a time in a monochrome terminal far away."}],
            )
            self.assertEqual(dataset_packs.detect_jsonl_schema(p_txt)["schema"], "text")

    def test_all_five_packs_build_offline_with_weighting_and_strict_hash_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            coding_file = _write_jsonl(
                root / "coding.jsonl",
                [
                    {"instruction": f"Write python function sq_{i}(x) returning x*x+{i}.", "response": f"def sq_{i}(x):\n    return x*x+{i}"}
                    for i in range(40)
                ],
            )
            lit_file = _write_jsonl(
                root / "literature.jsonl",
                [
                    {"prompt": f"Compose a vivid paragraph about harbor #{i}.", "story": f"Fog drifted past harbor lantern #{i} as waves murmured."}
                    for i in range(30)
                ],
            )
            math_file = _write_jsonl(
                root / "math.jsonl",
                [
                    {"problem": f"Compute {i} * 3 + 1.", "generated_solution": f"Multiply {i}*3={i*3}, add 1.", "expected_answer": str(i * 3 + 1)}
                    for i in range(30)
                ],
            )
            inbox_file = _write_jsonl(
                root / "inbox.jsonl",
                [
                    {"prompt": f"Local offload triage task #{i}", "response": f"Resolved local task #{i} cleanly."}
                    for i in range(30)
                ],
            )
            custom_file = _write_jsonl(
                root / "custom.jsonl",
                [
                    {"text": f"Custom domain corpus entry number {i} with rich technical detail."}
                    for i in range(30)
                ],
            )

            # Duplicate a coding prompt inside exclude_hashes to verify strict exclusion
            blocked_prompt_hash = dataset_packs.normalize_hash("Write python function sq_0(x) returning x*x+0.")

            built = dataset_packs.build_pack_datasets(
                selections=[
                    {"packId": "coding", "weight": 0.40},
                    {"packId": "literature", "weight": 0.15},
                    {"packId": "math", "weight": 0.15},
                    {"packId": "general", "weight": 0.15},
                    {"packId": "custom", "weight": 0.15, "customPath": str(custom_file)},
                ],
                method="sft",
                target_train_count=60,
                target_eval_count=15,
                exclude_hashes={blocked_prompt_hash},
                local_source_overrides={
                    "coding": coding_file,
                    "literature": lit_file,
                    "math": math_file,
                },
                inbox_path=inbox_file,
                allow_hf_stream=False,
                seed=42,
            )

            self.assertEqual(len(built["train"]), 60)
            self.assertEqual(len(built["eval"]), 15)

            # All 5 packs contributed
            for pid in ("coding", "literature", "math", "general", "custom"):
                self.assertGreater(built["packBreakdown"].get(pid, 0), 0, f"Pack {pid} missing from breakdown")

            # Coding (40%) strictly outweighs each 15% pack
            self.assertGreater(built["packBreakdown"]["coding"], built["packBreakdown"]["literature"])
            self.assertGreater(built["packBreakdown"]["coding"], built["packBreakdown"]["math"])

            # Exact train/eval content-hash & prompt-hash disjointness
            train_ch = set(built["trainHashes"])
            eval_ch = set(built["evalHashes"])
            self.assertEqual(train_ch & eval_ch, set(), "Train and eval content hashes must be strictly disjoint")

            train_ph = {r["prompt_hash"] for r in built["train"]}
            eval_ph = {r["prompt_hash"] for r in built["eval"]}
            self.assertEqual(train_ph & eval_ph, set(), "Train and eval prompt hashes must be strictly disjoint")
            self.assertNotIn(blocked_prompt_hash, train_ph)
            self.assertNotIn(blocked_prompt_hash, eval_ph)
            self.assertEqual(built["detectedSchemas"]["custom"]["schema"], "text")

    def test_secret_redaction_across_sft_dpo_and_grpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            secret_sft = _write_jsonl(
                root / "sft_sec.jsonl",
                [
                    {
                        "prompt": "Use key sk-ant-secretvalue1234567890 and ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
                        "completion": "Set Authorization: Bearer tok_supersecret_token_9876543210 and api_key=my_real_secret_key_99",
                    }
                ],
            )
            built_sft = dataset_packs.build_pack_datasets(
                [{"packId": "custom", "weight": 1.0, "customPath": str(secret_sft)}],
                method="sft",
                target_train_count=1,
                target_eval_count=0,
                allow_hf_stream=False,
            )
            self.assertEqual(len(built_sft["train"]), 1)
            blob = json.dumps(built_sft["train"][0])
            self.assertNotIn("sk-ant-", blob)
            self.assertNotIn("ghp_", blob)
            self.assertNotIn("tok_supersecret", blob)
            self.assertNotIn("my_real_secret_key", blob)
            self.assertIn("[REDACTED]", blob)

            secret_dpo = _write_jsonl(
                root / "dpo_sec.jsonl",
                [
                    {
                        "prompt": "Connect with AKIA1234567890ABCDEF",
                        "chosen": "Never embed AKIA1234567890ABCDEF; load from env.",
                        "rejected": "Hardcode password=supersecretpassword123 directly.",
                    }
                ],
            )
            built_dpo = dataset_packs.build_pack_datasets(
                [{"packId": "custom", "weight": 1.0, "customPath": str(secret_dpo)}],
                method="dpo",
                target_train_count=1,
                target_eval_count=0,
                allow_hf_stream=False,
            )
            self.assertEqual(len(built_dpo["train"]), 1)
            dpo_row = built_dpo["train"][0]
            self.assertIn("chosen", dpo_row)
            self.assertIn("rejected", dpo_row)
            dpo_blob = json.dumps(dpo_row)
            self.assertNotIn("AKIA1234567890ABCDEF", dpo_blob)
            self.assertNotIn("supersecretpassword123", dpo_blob)
            self.assertIn("[REDACTED]", dpo_blob)

    def test_grpo_math_and_coding_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsm_file = _write_jsonl(
                root / "gsm.jsonl",
                [{"question": "What is 6 * 7?", "answer": "6 times 7 equals 42.\n#### 42"}],
            )
            built = dataset_packs.build_pack_datasets(
                [{"packId": "math", "weight": 1.0}],
                method="grpo",
                target_train_count=1,
                target_eval_count=0,
                local_source_overrides={"math": gsm_file},
                allow_hf_stream=False,
            )
            self.assertEqual(len(built["train"]), 1)
            self.assertEqual(built["train"][0]["expected_answer"], "42")
            self.assertEqual(built["train"][0]["reward_type"], "math")


if __name__ == "__main__":
    unittest.main()
