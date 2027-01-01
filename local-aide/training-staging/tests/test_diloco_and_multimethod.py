#!/usr/bin/env python3
"""Tests for multi-method DiLoCo (SFT/GRPO/DPO), WarmOptimizerSlot, RoundScheduleSlice,
load_jsonl_rows schema preservation, and Tier-2/status_file/USERPROFILE fixes."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import cluster_worker_runner as cwr  # noqa: E402
import continuous_trainer as cont  # noqa: E402
import method_runners  # noqa: E402
import train_lora  # noqa: E402


class MultiMethodSchemaAndHelpersTests(unittest.TestCase):
    def test_load_jsonl_rows_preserves_prompt_hash_dpo_and_grpo_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed.jsonl"
            records = [
                {
                    "prompt_hash": "abc123",
                    "task_id": "t-1",
                    "category": "coding",
                    "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                },
                {
                    "prompt_hash": "dpo-1",
                    "prompt": "Explain GIL",
                    "chosen": "Good explanation",
                    "rejected": "Bad explanation",
                },
                {
                    "prompt_hash": "grpo-1",
                    "prompt": "Write add(a, b)",
                    "tests": ["assert add(1, 2) == 3"],
                    "gold_answer": "def add(a, b): return a + b",
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            rows = train_lora.load_jsonl_rows(p)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["prompt_hash"], "abc123")
            self.assertEqual(rows[0]["task_id"], "t-1")
            self.assertEqual(rows[1]["chosen"], "Good explanation")
            self.assertEqual(rows[1]["rejected"], "Bad explanation")
            self.assertEqual(rows[1]["prompt_hash"], "dpo-1")
            self.assertEqual(rows[2]["tests"], ["assert add(1, 2) == 3"])
            self.assertEqual(rows[2]["expected_answer"], "def add(a, b): return a + b")

    def test_expand_env_and_missing_drive_status_fallback(self) -> None:
        expanded = train_lora.expand_config_path(r"%USERPROFILE%\qwen4-fit\model.gguf")
        self.assertNotIn("%USERPROFILE%", expanded)
        with tempfile.TemporaryDirectory() as td:
            fb = Path(td) / "fallback-status.json"
            safe = train_lora.safe_status_path(r"Z:\no-such-drive-oflo\training-status.json", fallback=fb)
            self.assertEqual(safe, fb)

    def test_tier2_disk_offload_ignores_server_forbid_flag(self) -> None:
        plan = train_lora.build_tier2_offload_plan(
            {"forbid_disk_offload": True},
            tier="cpu_offload",
            has_unsloth=True,
            max_cpu_ram_gb=32.0,
        )
        self.assertEqual(plan["tier"], "cpu_offload")
        self.assertEqual(plan["env"]["UNSLOTH_OFFLOAD_DISK"], "1")
        self.assertTrue(plan["allow_disk_offload"])

    def test_round_schedule_slice_global_lr_continuity_and_warm_optimizer_reset(self) -> None:
        sl = method_runners.RoundScheduleSlice(
            round_num=2,
            global_step_start=10,
            steps_this_round=4,
            total_horizon_steps=100,
            warmup_steps_total=5,
            lr_peak=2e-5,
            lr_end=2e-6,
        )
        # Mid-horizon LR must NOT collapse to 0 inside a small 4-step shard
        lr_start = sl.lr_at_global_step(10)
        lr_end_shard = sl.lr_at_global_step(14)
        self.assertGreater(lr_start, 1e-5)
        self.assertGreater(lr_end_shard, 1e-5)
        self.assertGreaterEqual(lr_start, lr_end_shard)
        self.assertEqual(sl.warmup_steps_remaining, 0)

        slot = method_runners.WarmOptimizerSlot(model_digest="sha256:aaa", method="sft")
        slot.state_dict = {"step": 10}
        slot.reset(reason="fit_control_rollback")
        self.assertIsNone(slot.state_dict)
        self.assertEqual(slot.reset_count, 1)

    def test_worker_status_file_fix_and_actual_trained_samples_weighting(self) -> None:
        class _DummyClient:
            def __init__(self) -> None:
                self.uploaded = None
            def report_worker_phase(self, *args: Any, **kwargs: Any) -> bool:
                return True
            def get_shard_spec(self, *args: Any, **kwargs: Any):
                return None
            def download_shard(self, rd: int, nid: str, dest_path: Path):
                dest_path.write_text(json.dumps({"prompt": "hi", "chosen": "a", "rejected": "b"}) + "\n", encoding="utf-8")
                return {"sampleCount": 100, "shardPath": str(dest_path)}
            def download_checkpoint(self, *args: Any, **kwargs: Any):
                return {"notModified": True, "sha256": "abc"}
            def upload_delta(self, rd: int, **kwargs: Any) -> Dict[str, Any]:
                self.uploaded = dict(kwargs)
                return {"ok": True}

        with tempfile.TemporaryDirectory() as td:
            cli = _DummyClient()
            seen_load_cfg: Dict[str, Any] = {}
            def _loader(load_cfg: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
                seen_load_cfg.update(load_cfg)
                return {"model": object(), "tokenizer": object(), "base_label": "m", "has_unsloth": False}
            def _runner(**kwargs: Any) -> Dict[str, Any]:
                return {
                    "ok": True,
                    "stepsCompleted": 3,
                    "sampleCount": 100,
                    "actualTrainedSamples": 24,
                    "batchSize": 2,
                    "gradAccum": 4,
                    "stepsPerSec": 1.5,
                    "weights": {"layer.lora_A.weight": [[1.0, 2.0], [3.0, 4.0]]},
                    "adapterConfig": {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]},
                }

            worker = cwr.PersistentClusterWorker(
                cli,  # type: ignore[arg-type]
                node_id="w-1",
                tier="full_gpu",
                cfg={"status_file": r"Z:\missing\training-status.json", "lora_r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]},
                work_dir=Path(td),
                model_loader=_loader,
                round_runner=_runner,
            )
            worker.run_train_round(1, round_spec={"trainMethod": "dpo", "learningRate": 3e-5, "loraR": 2, "loraAlpha": 4, "targetModules": ["q_proj"]})
            self.assertIn("status_file", seen_load_cfg)
            self.assertFalse(seen_load_cfg["status_file"].startswith("Z:"))
            self.assertIsNotNone(cli.uploaded)
            self.assertEqual(cli.uploaded["actual_trained_samples"], 24)
            self.assertEqual(cli.uploaded["sample_count"], 24)

    def test_tier3_anchor_and_fresh_eval_workunit_kinds(self) -> None:
        res_anchor = cwr.execute_eval_workunit(
            {"kind": "anchor_eval", "checkpointSha256": "deadbeef", "payload": {"items": [{"id": "t1", "loss": 0.42}, {"id": "t2", "loss": 0.58}]}}
        )
        self.assertEqual(res_anchor["kind"], "anchor_eval")
        self.assertAlmostEqual(res_anchor["macroLoss"], 0.5, places=4)
        self.assertEqual(res_anchor["checkpointSha256"], "deadbeef")

    def test_cluster_worker_runner_accepts_all_rust_flags_and_cli_fallbacks(self) -> None:
        shard_argv = [
            "--coordinator-url", "http://192.168.137.1:11438",
            "--node-id", "node-desktop-ug77e1i",
            "--session-id", "sess-1",
            "--round", "13",
            "--workspace", r"C:\OfloClusterWorker",
            "--model-cache-dir", r"C:\OfloClusterWorker\model-cache",
            "--local-agent-url", "http://127.0.0.1:11438",
            "--tier", "cpu_offload",
            "--base-model-tag", "qwen4-35b-a3b:iq4xs",
            "--base-model-digest", "sha256:abc123",
            "--lora-r", "32",
            "--lora-alpha", "16",
            "--target-modules", "q_proj,k_proj,v_proj",
            "--batch-size", "1",
            "--grad-accum", "8",
            "--max-seq-len", "1536",
            "--offload-layers", "20",
            "--offload-embedding",
            "--sync-every-steps", "18",
            "--allow-disk-offload",
            "--assigned-steps", "18",
            "--base-checkpoint-round", "0",
            "--base-checkpoint-sha256", "6b6efd26",
            "--gpu-device-index", "0",
            "--train-method", "dpo",
            "--learning-rate", "0.00002",
            "--learning-rate-end", "0.000005",
            "--weight-decay", "0.01",
            "--max-grad-norm", "1.0",
            "--train-on-responses-only", "false",
            "--packing", "false",
            "--grpo-beta", "0.04",
            "--dpo-beta", "0.1",
        ]
        args, unknown = cwr.build_parser().parse_known_args(shard_argv)
        self.assertEqual(unknown, [])
        self.assertTrue(args.allow_disk_offload)
        self.assertEqual(args.assigned_steps, 18)
        self.assertEqual(args.base_checkpoint_round, 0)
        self.assertEqual(args.base_checkpoint_sha256, "6b6efd26")
        self.assertEqual(args.gpu_device_index, 0)
        self.assertEqual(args.train_method, "dpo")
        self.assertAlmostEqual(args.learning_rate, 2e-5)
        self.assertAlmostEqual(args.learning_rate_end, 5e-6)
        self.assertAlmostEqual(args.weight_decay, 0.01)
        self.assertAlmostEqual(args.max_grad_norm, 1.0)
        self.assertIs(args.train_on_responses_only, False)
        self.assertIs(args.packing, False)
        self.assertAlmostEqual(args.grpo_beta, 0.04)
        self.assertAlmostEqual(args.dpo_beta, 0.1)

        eval_argv = [
            "--coordinator-url", "http://192.168.137.1:11438",
            "--node-id", "node-desktop-ug77e1i",
            "--session-id", "sess-1",
            "--round", "14",
            "--workspace", r"C:\OfloClusterWorker",
            "--model-cache-dir", r"C:\OfloClusterWorker\model-cache",
            "--local-agent-url", "http://127.0.0.1:11438",
            "--tier", "eval_offload",
            "--eval-offload",
            "--base-model-tag", "qwen4-35b-a3b:iq4xs",
            "--base-model-digest", "sha256:abc123",
            "--task-kinds", "anchor_eval,fresh_eval",
            "--checkpoint-round", "13",
            "--checkpoint-sha256", "2b83c00ec6fb",
            "--gpu-device-index", "1",
        ]
        eval_args, eval_unknown = cwr.build_parser().parse_known_args(eval_argv)
        self.assertEqual(eval_unknown, [])
        self.assertEqual(eval_args.checkpoint_round, 13)
        self.assertEqual(eval_args.checkpoint_sha256, "2b83c00ec6fb")
        self.assertEqual(eval_args.gpu_device_index, 1)

        with tempfile.TemporaryDirectory() as td:
            worker = cwr.PersistentClusterWorker(
                cc.ClusterControlClient("http://127.0.0.1:11438"),
                node_id="w-cli",
                tier="cpu_offload",
                cfg={"learning_rate": 9e-5, "packing": True, "weight_decay": 0.2},
                work_dir=Path(td),
                allow_disk_offload=True,
                assigned_steps=13,
                base_checkpoint_round=2,
                base_checkpoint_sha256="deadbeef",
                checkpoint_round=13,
                checkpoint_sha256="cafebabe",
                gpu_device_index=0,
                train_method="dpo",
                learning_rate=3e-5,
                learning_rate_end=5e-6,
                weight_decay=0.05,
                max_grad_norm=0.8,
                train_on_responses_only=False,
                packing=False,
                grpo_beta=0.07,
                dpo_beta=0.2,
            )
            hp_cli = worker._resolve_round_hyperparams({})
            self.assertEqual(hp_cli["method"], "dpo")
            self.assertAlmostEqual(hp_cli["learning_rate"], 3e-5)
            self.assertAlmostEqual(hp_cli["learning_rate_end"], 5e-6)
            self.assertAlmostEqual(hp_cli["weight_decay"], 0.05)
            self.assertAlmostEqual(hp_cli["max_grad_norm"], 0.8)
            self.assertIs(hp_cli["train_on_responses_only"], False)
            self.assertIs(hp_cli["packing"], False)
            self.assertAlmostEqual(hp_cli["grpo_beta"], 0.07)
            self.assertAlmostEqual(hp_cli["dpo_beta"], 0.2)
            self.assertEqual(hp_cli["explicit_steps"], 13)
            self.assertEqual(hp_cli["base_checkpoint_round"], 2)
            self.assertEqual(hp_cli["base_checkpoint_sha256"], "deadbeef")
            self.assertEqual(hp_cli["checkpoint_round"], 13)
            self.assertEqual(hp_cli["checkpoint_sha256"], "cafebabe")
            self.assertIs(hp_cli["allow_disk_offload"], True)
            self.assertEqual(hp_cli["gpu_device_index"], 0)

            hp_spec = worker._resolve_round_hyperparams(
                {
                    "trainMethod": "grpo",
                    "learningRate": 1e-5,
                    "weightDecay": 0.01,
                    "packing": True,
                    "trainOnResponsesOnly": True,
                    "assignedSteps": 18,
                    "grpoBeta": 0.03,
                }
            )
            self.assertEqual(hp_spec["method"], "grpo")
            self.assertAlmostEqual(hp_spec["learning_rate"], 1e-5)
            self.assertAlmostEqual(hp_spec["weight_decay"], 0.01)
            self.assertIs(hp_spec["packing"], True)
            self.assertIs(hp_spec["train_on_responses_only"], True)
            self.assertEqual(hp_spec["explicit_steps"], 18)
            self.assertAlmostEqual(hp_spec["grpo_beta"], 0.03)

    def test_begin_round_barrier_eval_offload_and_hamilton_steps(self) -> None:
        cli = cc.ClusterControlClient("http://127.0.0.1:11438")
        cli._request_json = lambda *args, **kwargs: {  # type: ignore[method-assign]
            "ok": True,
            "round": 14,
            "soloMode": False,
            "expectedTrainerNodeIds": ["node-serverpc"],
            "plan": {
                "participants": [
                    {
                        "nodeId": "node-serverpc",
                        "nodeMode": "server",
                        "assignedSteps": 18,
                        "shardRatio": 0.55,
                        "fit": {
                            "tier": "full_gpu",
                            "batchSize": 1,
                            "gradAccumSteps": 8,
                            "maxSeqLen": 1536,
                        },
                    },
                    {
                        "nodeId": "node-desktop-ug77e1i",
                        "assignedSteps": 0,
                        "fit": {"tier": "eval_offload"},
                    },
                ],
            },
        }
        info = cli.begin_round(14, server_node_id="node-serverpc")
        self.assertEqual(info["expectedTrainerNodeIds"], ["node-serverpc"])
        self.assertEqual(info["tier3Nodes"], ["node-desktop-ug77e1i"])
        self.assertEqual(info["serverProfile"]["assignedSteps"], 18)
        self.assertEqual(info["serverProfile"]["batchSize"], 1)
        self.assertEqual(info["serverProfile"]["gradAccumSteps"], 8)
        self.assertEqual(info["serverProfile"]["maxSeqLen"], 1536)
        self.assertEqual(info["serverProfile"]["tier"], "full_gpu")
        self.assertAlmostEqual(info["serverProfile"]["shardRatio"], 0.55)

        # Without isSolo/soloMode/expectedTrainerNodeIds, eval_offload is excluded from solo count.
        cli._request_json = lambda *args, **kwargs: {  # type: ignore[method-assign]
            "round": 14,
            "plan": {
                "participants": [
                    {"nodeId": "node-serverpc", "assignedSteps": 14, "fit": {"tier": "full_gpu"}},
                    {"nodeId": "node-desktop-ug77e1i", "fit": {"tier": "eval_offload"}},
                ],
            },
        }
        info_derived = cli.begin_round(14, server_node_id="node-serverpc")
        self.assertTrue(info_derived["isSolo"])
        self.assertEqual(info_derived["tier3Nodes"], ["node-desktop-ug77e1i"])
        self.assertEqual(info_derived["serverProfile"]["assignedSteps"], 14)

        # Hamilton assignedSteps wins first over shard_ratio scaling when not solo.
        self.assertEqual(
            cont.compute_proportional_node_steps(
                20, 120, 240, server_profile={"assignedSteps": 18}, is_solo=False
            ),
            18,
        )
        self.assertEqual(
            cont.compute_proportional_node_steps(
                20, 120, 240, server_profile={"assigned_steps": 14}, is_solo=False
            ),
            14,
        )
        self.assertEqual(
            cont.compute_proportional_node_steps(
                20, 240, 240, server_profile={"assignedSteps": 14}, is_solo=True
            ),
            20,
        )

        # _wait_for_round_barrier must NOT treat eval_offload nodes as expected remote trainers.
        class _BarrierClient:
            def poll_barrier(self, round_num: int, wait_sec: int = 0) -> Dict[str, Any]:
                return {
                    "round": round_num,
                    "readyToMerge": True,
                    "pendingNodes": [],
                    "completedNodes": ["node-serverpc"],
                    "droppedNodes": [],
                    "deltas": [],
                }

        sess = cont.DynamicClusterRoundSession(
            coordinator_url="http://127.0.0.1:11438",
            server_node_id="node-serverpc",
        )
        sess.client = _BarrierClient()  # type: ignore[assignment]
        res_no_ids = sess._wait_for_round_barrier(
            14,
            round_info={
                "participants": [
                    {"nodeId": "node-serverpc", "fit": {"tier": "full_gpu"}},
                    {"nodeId": "node-desktop-ug77e1i", "fit": {"tier": "eval_offload"}},
                ]
            },
        )
        self.assertTrue(res_no_ids["readyToMerge"])
        self.assertEqual(res_no_ids["droppedNodes"], [])
        self.assertNotIn("node-desktop-ug77e1i", sess._warm_remote_nodes)

        # With expectedTrainerNodeIds only naming ServerPC, an extra remote participant is also ignored.
        class _DropCheckClient:
            def __init__(self) -> None:
                self.polls = 0

            def poll_barrier(self, round_num: int, wait_sec: int = 0) -> Dict[str, Any]:
                self.polls += 1
                return {
                    "round": round_num,
                    "readyToMerge": False,
                    "pendingNodes": ["node-desktop-ug77e1i"],
                    "completedNodes": ["node-serverpc"],
                    "droppedNodes": [],
                    "deltas": [],
                }

        sess2 = cont.DynamicClusterRoundSession(
            coordinator_url="http://127.0.0.1:11438",
            server_node_id="node-serverpc",
            barrier_max_wait_sec=0.05,
            unhealthy_drop_sec=0.01,
        )
        sess2.client = _DropCheckClient()  # type: ignore[assignment]
        res_with_ids = sess2._wait_for_round_barrier(
            14,
            round_info={
                "expectedTrainerNodeIds": ["node-serverpc"],
                "participants": [
                    {"nodeId": "node-serverpc", "fit": {"tier": "full_gpu"}},
                    {"nodeId": "node-desktop-ug77e1i", "fit": {"tier": "cpu_offload"}},
                ],
            },
        )
        self.assertEqual(res_with_ids["droppedNodes"], [])

    def test_fresh_session_reset_and_duplicate_boundary_eval_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td)
            metrics_path = state_dir / "metrics.json"
            ckpt_path = cont.checkpoint_meta_path(state_dir)
            ckpt_path.write_text(json.dumps({"round": 12, "checkpointDir": "x"}), encoding="utf-8")
            metrics = {
                "round": 12,
                "globalStep": 216,
                "trainingSessionId": "old-session-id",
                "lossHistory": [1.1, 0.9, 0.7],
                "lossStepIndices": [213, 214, 215],
                "testingLossHistory": [0.7257, 0.7232, 0.7206],
                "testingLossStepIndices": [180, 198, 216],
                "improvedSincePromote": 3,
                "worseStreak": 1,
                "startLoss": 1.5,
                "bestTrainLoss": 0.65,
                "liveTestingLoss": 0.7206,
                "bestTestingLoss": 0.7206,
                "promotedCount": 5,
                "diskFreedGb": 12.3,
                "highestVersionNum": 29,
                "baseModelDigest": "sha256:abc",
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "evalSchemaVersion": 2,
                "baseTestingLoss": 0.78,
            }
            did_reset = cont.apply_fresh_session_reset_if_needed(
                metrics,
                state_dir=state_dir,
                metrics_path=metrics_path,
                is_fresh_session=True,
                requested_session_id="new-session-id",
            )
            self.assertTrue(did_reset)
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(metrics["round"], 0)
            self.assertEqual(metrics["globalStep"], 0)
            self.assertEqual(metrics["lossHistory"], [])
            self.assertEqual(metrics["lossStepIndices"], [])
            self.assertEqual(metrics["testingLossHistory"], [])
            self.assertEqual(metrics["testingLossStepIndices"], [])
            self.assertEqual(metrics["improvedSincePromote"], 0)
            self.assertEqual(metrics["worseStreak"], 0)
            self.assertIsNone(metrics["startLoss"])
            self.assertIsNone(metrics["bestTrainLoss"])
            self.assertIsNone(metrics["liveTestingLoss"])
            self.assertIsNone(metrics["bestTestingLoss"])
            self.assertEqual(metrics["trainingSessionId"], "new-session-id")
            self.assertEqual(metrics["runOrigin"], "new")
            # Preserved cumulative / model-scoped fields
            self.assertEqual(metrics["promotedCount"], 5)
            self.assertAlmostEqual(metrics["diskFreedGb"], 12.3)
            self.assertEqual(metrics["highestVersionNum"], 29)
            self.assertEqual(metrics["baseModelDigest"], "sha256:abc")
            self.assertEqual(metrics["baseModelTag"], "qwen4-35b-a3b:iq4xs")
            self.assertEqual(metrics["evalSchemaVersion"], 2)
            self.assertAlmostEqual(metrics["baseTestingLoss"], 0.78)
            persisted = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["round"], 0)
            self.assertEqual(persisted["trainingSessionId"], "new-session-id")

            # Profile-2 retry at round=0 with same session_id stays reset cleanly & dedupes boundary loss.
            hist: list[float] = []
            steps: list[int] = []
            cont.append_eval_point(hist, steps, 0.7206, 0)
            cont.append_eval_point(hist, steps, 0.7206, 0)
            self.assertEqual(hist, [0.7206])
            self.assertEqual(steps, [0])
            cont.append_eval_point(hist, steps, 0.7314, 18)
            self.assertEqual(hist, [0.7206, 0.7314])
            self.assertEqual(steps, [0, 18])

            # Retry after round >= 1 with same session_id must NOT wipe progress.
            metrics["round"] = 1
            metrics["globalStep"] = 18
            metrics["lossHistory"] = [0.71]
            metrics["testingLossHistory"] = [0.7206, 0.7314]
            ckpt_path.write_text(json.dumps({"round": 1}), encoding="utf-8")
            did_reset_again = cont.apply_fresh_session_reset_if_needed(
                metrics,
                state_dir=state_dir,
                metrics_path=metrics_path,
                is_fresh_session=True,
                requested_session_id="new-session-id",
            )
            self.assertFalse(did_reset_again)
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(metrics["round"], 1)
            self.assertEqual(metrics["testingLossHistory"], [0.7206, 0.7314])

        # Verify skip-prewarm CLI flag exists and run-training.ps1 wires it on retry.
        self.assertTrue(cont.build_parser().parse_args(["--skip-prewarm"]).skip_prewarm)
        ps1_text = (STAGING_DIR / "run-training.ps1").read_text(encoding="utf-8")
        self.assertIn("--skip-prewarm", ps1_text)
        self.assertIn("$continuousPrewarmSent", ps1_text)
        self.assertIn("$effectiveSessionId", ps1_text)

    def test_finish_round_and_merge_forwards_samples_per_sec(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeClient:
            def upload_delta(self, round_num: int, **kwargs: Any) -> dict[str, Any]:
                captured["round_num"] = round_num
                captured.update(kwargs)
                return {"ok": True}

            def wait_barrier(self, round_num: int, **_kwargs: Any) -> dict[str, Any]:
                return {"readyToMerge": True, "completedNodes": ["node-serverpc", "node-host"], "droppedNodes": [], "deltas": []}

        sess = cont.DynamicClusterRoundSession(coordinator_url="http://127.0.0.1:11438", server_node_id="node-serverpc")
        sess.client = _FakeClient()
        sess._wait_for_round_barrier = lambda *_a, **_kw: {
            "readyToMerge": True,
            "completedNodes": ["node-serverpc", "node-host"],
            "droppedNodes": [],
            "deltas": [],
        }
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        base_w = {"base_model.q_proj.lora_A.weight": torch.zeros((2, 2), dtype=torch.float32)}
        local_w = {"base_model.q_proj.lora_A.weight": torch.ones((2, 2), dtype=torch.float32) * 0.1}
        sess.finish_round_and_merge(
            2,
            base_weights=base_w,
            local_weights=local_w,
            local_sample_count=96,
            steps_completed=12,
            steps_per_sec=0.094,
            local_samples_per_sec=0.755,
            local_tokens_per_sec=610.0,
            adapter_config={"r": 32, "lora_alpha": 16, "target_modules": ["q_proj"]},
            round_info={
                "isSolo": False,
                "expectedTrainerNodeIds": ["node-serverpc", "node-host"],
                "participants": [{"nodeId": "node-serverpc"}, {"nodeId": "node-host"}],
            },
        )
        self.assertAlmostEqual(captured["samples_per_sec"], 0.755, places=4)
        self.assertAlmostEqual(captured["steps_per_sec"], 0.094, places=4)

    def test_clamp_batch_size_for_vram_headroom_prevents_wddm_paging(self) -> None:
        # 24 GB card with only 2.0 GiB free (91.6% used) must clamp bs=2,ga=4 -> bs=1,ga=8
        bs_low, ga_low, reason_low = cont.clamp_batch_size_for_vram_headroom(
            2,
            4,
            free_mb=2048.0,
            total_mb=24467.0,
            target_eff_batch=8,
            min_free_mb_for_bs2=4096.0,
        )
        self.assertEqual(bs_low, 1)
        self.assertEqual(ga_low, 8)
        self.assertIsNotNone(reason_low)
        self.assertIn("Avoiding Windows WDDM silent VRAM paging", reason_low or "")
        self.assertIn("2048", reason_low or "")

        # 24 GB card with 8.0 GiB free (66.5% used) preserves bs=2,ga=4 cleanly
        bs_ok, ga_ok, reason_ok = cont.clamp_batch_size_for_vram_headroom(
            2,
            4,
            free_mb=8192.0,
            total_mb=24467.0,
            target_eff_batch=8,
            min_free_mb_for_bs2=4096.0,
        )
        self.assertEqual(bs_ok, 2)
        self.assertEqual(ga_ok, 4)
        self.assertIsNone(reason_ok)

        # Already bs=1 is never downgraded further
        bs_one, ga_one, reason_one = cont.clamp_batch_size_for_vram_headroom(
            1,
            8,
            free_mb=1500.0,
            total_mb=24467.0,
            target_eff_batch=8,
        )
        self.assertEqual(bs_one, 1)
        self.assertEqual(ga_one, 8)
        self.assertIsNone(reason_one)

        # Used > 80% triggers clamp even on a large GPU with >4096 MiB free
        bs_ratio, ga_ratio, reason_ratio = cont.clamp_batch_size_for_vram_headroom(
            2,
            4,
            free_mb=5000.0,
            total_mb=32768.0,
            target_eff_batch=8,
        )
        self.assertEqual(bs_ratio, 1)
        self.assertEqual(ga_ratio, 8)
        self.assertIsNotNone(reason_ratio)

    def test_cluster_client_prewarm_and_begin_round_forward_pipeline_fields(self) -> None:
        calls: list[tuple[str, str, Dict[str, Any]]] = []
        cli = cc.ClusterControlClient("http://127.0.0.1:11438")

        def _fake_request(method: str, path: str, *, payload: Any = None, **_kw: Any) -> Dict[str, Any]:
            calls.append((method, path, dict(payload or {})))
            if path.endswith("/prewarm"):
                return {
                    "ok": True,
                    "sessionId": payload["sessionId"],
                    "round": 0,
                    "plan": {
                        "parallelismMode": "pipeline_model_parallel",
                        "pipelineStages": [
                            {
                                "nodeId": "node-serverpc",
                                "stageIndex": 0,
                                "totalStages": 2,
                                "layerStart": 0,
                                "layerEnd": 24,
                                "masterAddr": payload["masterAddr"],
                                "masterPort": payload["masterPort"],
                            },
                            {
                                "nodeId": "node-desktop-ug77e1i",
                                "stageIndex": 1,
                                "totalStages": 2,
                                "layerStart": 24,
                                "layerEnd": 40,
                                "masterAddr": payload["masterAddr"],
                                "masterPort": payload["masterPort"],
                            },
                        ],
                        "participants": [],
                    },
                }
            return {
                "ok": True,
                "round": payload["round"],
                "soloMode": False,
                "expectedTrainerNodeIds": ["node-serverpc"],
                "plan": {
                    "parallelismMode": "pipeline_model_parallel",
                    "pipelineStages": [
                        {"nodeId": "node-serverpc", "stageIndex": 0, "layerStart": 0, "layerEnd": 24},
                        {"nodeId": "node-desktop-ug77e1i", "stageIndex": 1, "layerStart": 24, "layerEnd": 40},
                    ],
                    "participants": [],
                },
            }

        cli._request_json = _fake_request  # type: ignore[method-assign]

        prewarm_out = cli.prewarm_session(
            "sess-pp-client",
            base_model_tag="qwen4-35b-a3b:iq4xs",
            parallelism_mode="auto",
            pipeline_stage0_supported=True,
            master_addr="192.168.137.1",
            master_port=29510,
            start_round=0,
        )
        self.assertIsNotNone(prewarm_out)
        assert prewarm_out is not None
        self.assertEqual(calls[0][1], "/oflo/cluster/train/prewarm")
        self.assertEqual(calls[0][2]["parallelismMode"], "auto")
        self.assertIs(calls[0][2]["pipelineStage0Supported"], True)
        self.assertEqual(calls[0][2]["masterAddr"], "192.168.137.1")
        self.assertEqual(calls[0][2]["masterPort"], 29510)
        self.assertEqual(prewarm_out["plan"]["parallelismMode"], "pipeline_model_parallel")
        self.assertEqual(len(prewarm_out["plan"]["pipelineStages"]), 2)
        self.assertEqual(len(prewarm_out["pipelineStages"]), 2)

        begin_out = cli.begin_round(
            1,
            session_id="sess-pp-client",
            parallelism_mode="pipeline_model_parallel",
            pipeline_stage0_supported=True,
            master_addr="192.168.137.1",
            master_port=29510,
            sample_count=100,
        )
        self.assertEqual(calls[1][1], "/oflo/cluster/train/rounds/begin")
        self.assertEqual(calls[1][2]["parallelismMode"], "pipeline_model_parallel")
        self.assertIs(calls[1][2]["pipelineStage0Supported"], True)
        self.assertEqual(calls[1][2]["masterAddr"], "192.168.137.1")
        self.assertEqual(calls[1][2]["masterPort"], 29510)
        self.assertFalse(begin_out["isSolo"])
        self.assertEqual(begin_out["parallelismMode"], "pipeline_model_parallel")
        self.assertEqual(len(begin_out["pipelineStages"]), 2)

    def test_stage0_pipeline_detection_escape_hatch_and_connect_fallback(self) -> None:
        # Eligibility & OFLO_DISABLE_AUTO_PIPELINE=1 escape hatch
        self.assertTrue(cont.is_pipeline_stage0_enabled("sft", "auto", env={}))
        self.assertFalse(
            cont.is_pipeline_stage0_enabled("sft", "auto", env={"OFLO_DISABLE_AUTO_PIPELINE": "1"})
        )
        self.assertTrue(
            cont.is_pipeline_stage0_enabled("sft", "pipeline_model_parallel", env={"OFLO_DISABLE_AUTO_PIPELINE": "1"})
        )
        self.assertFalse(cont.is_pipeline_stage0_enabled("dpo", "auto", env={}))
        self.assertFalse(cont.is_pipeline_stage0_enabled("sft", "data_parallel", env={}))

        # Master addr resolver prefers status Direct Ethernet over loopback
        class _StatusCli:
            def _request_json(self, method: str, path: str, **_kw: Any) -> Dict[str, Any]:
                return {"preferredIp": "192.168.137.1", "coordinatorIp": "192.168.1.50"}

        prev_env = os.environ.pop("OFLO_PIPELINE_MASTER_ADDR", None)
        try:
            self.assertEqual(
                cont._resolve_pipeline_master_addr("http://127.0.0.1:11438", _StatusCli()),
                "192.168.137.1",
            )
        finally:
            if prev_env is not None:
                os.environ["OFLO_PIPELINE_MASTER_ADDR"] = prev_env

        # Stage-0 detection from prewarm response
        prewarm_resp = {
            "ok": True,
            "plan": {
                "parallelismMode": "pipeline_model_parallel",
                "pipelineStages": [
                    {
                        "nodeId": "node-serverpc",
                        "stageIndex": 0,
                        "totalStages": 2,
                        "layerStart": 0,
                        "layerEnd": 24,
                        "masterAddr": "192.168.137.1",
                        "masterPort": 29515,
                    },
                    {
                        "nodeId": "node-desktop-ug77e1i",
                        "stageIndex": 1,
                        "totalStages": 2,
                        "layerStart": 24,
                        "layerEnd": 40,
                        "masterAddr": "192.168.137.1",
                        "masterPort": 29515,
                    },
                ],
            },
        }
        s0 = cont.extract_stage0_pipeline_plan(prewarm_resp, server_node_id="ServerPC")
        self.assertIsNotNone(s0)
        assert s0 is not None
        self.assertEqual(s0["stageSlice"], (0, 24, 40, True, False))
        self.assertEqual(s0["masterPort"], 29515)
        self.assertEqual(s0["stageNodeIds"], ["node-serverpc", "node-desktop-ug77e1i"])

        # Data parallel response returns None
        self.assertIsNone(
            cont.extract_stage0_pipeline_plan({"plan": {"parallelismMode": "data_parallel", "pipelineStages": []}})
        )

        # Clean fallback when Stage 1 times out & require_cluster=False (cleanup callback runs!)
        cleaned = {"called": False}

        def _timeout_accept(_host: str, _port: int, _timeout: float) -> Any:
            raise TimeoutError("Stage 1 did not connect")

        link, err = cont.try_connect_pipeline_stage0(
            s0,
            require_cluster=False,
            timeout_sec=0.1,
            accept_fn=_timeout_accept,
            on_fallback_cleanup=lambda: cleaned.__setitem__("called", True),
        )
        self.assertIsNone(link)
        self.assertIsNotNone(err)
        self.assertTrue(cleaned["called"])

        # When require_cluster=True, connect failure raises instead of silent fallback
        with self.assertRaises(TimeoutError):
            cont.try_connect_pipeline_stage0(
                s0,
                require_cluster=True,
                timeout_sec=0.1,
                accept_fn=_timeout_accept,
            )

        # Pipeline forward-only eval routing via pp_coord.run_eval_batches
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        class _FakePPCoord:
            def __init__(self) -> None:
                self.seen_batches = 0

            def run_eval_batches(self, mbs: Any) -> list[float]:
                self.seen_batches += len(mbs)
                return [0.5 for _ in mbs]

        fake_pp = _FakePPCoord()
        fake_tensors = [
            ("t1", "coding", torch.tensor([[1, 2, 3, 4, 5, 6]]), torch.tensor([[-100, -100, 3, 4, 5, 6]])),
            ("t2", "math", torch.tensor([[1, 2, 3, 4, 5, 6]]), torch.tensor([[-100, -100, 3, 4, 5, 6]])),
        ]
        summary, _sec = cont.evaluate_testing_loss(
            object(),
            fake_tensors,
            pp_coord=fake_pp,
        )
        self.assertEqual(fake_pp.seen_batches, 2)
        self.assertEqual(summary.task_count, 2)
        self.assertAlmostEqual(summary.macro_loss, 0.5, places=4)

    def test_shard_spec_flattens_work_unit_and_no_stale_round1_ckpt_reuse_on_round2(self) -> None:
        # (a) cluster_client.get_shard_spec flattens participant.workUnit + recipe
        raw_payload = json.dumps(
            {
                "ok": True,
                "round": 2,
                "participant": {
                    "nodeId": "node-host",
                    "shardRatio": 0.42,
                    "fit": {"tier": "cpu_offload", "batchSize": 1, "gradAccumSteps": 8, "maxSeqLen": 1536},
                    "workUnit": {
                        "kind": "trainShard",
                        "loraR": 32,
                        "loraAlpha": 16,
                        "baseCheckpointRound": 1,
                        "baseCheckpointSha256": "sha_r1_fresh",
                        "recipe": {"trainMethod": "sft", "learningRate": 2e-5},
                    },
                },
            }
        ).encode("utf-8")
        cli = cc.ClusterControlClient("http://127.0.0.1:11438", auth_token="tok")
        cli._request_raw = lambda *_a, **_kw: (200, {"Content-Type": "application/json"}, raw_payload)  # type: ignore[assignment]
        spec = cli.get_shard_spec(2, "node-host")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec["baseCheckpointRound"], 1)
        self.assertEqual(spec["baseCheckpointSha256"], "sha_r1_fresh")
        self.assertEqual(spec["tier"], "cpu_offload")
        self.assertEqual(spec["trainMethod"], "sft")

        # (b) Round 2 must NOT reuse stale Round-1 CLI base_checkpoint_* defaults when omitted in spec
        worker = cwr.PersistentClusterWorker(
            cli,
            node_id="node-host",
            tier="cpu_offload",
            base_checkpoint_round=0,
            base_checkpoint_sha256="dc6ad9e3e58d_r0_stale",
        )
        hp_r1 = worker._resolve_round_hyperparams({}, round_num=1)
        self.assertEqual(hp_r1["base_checkpoint_round"], 0)
        self.assertEqual(hp_r1["base_checkpoint_sha256"], "dc6ad9e3e58d_r0_stale")
        hp_r2 = worker._resolve_round_hyperparams({}, round_num=2)
        self.assertIsNone(hp_r2["base_checkpoint_round"])
        self.assertEqual(hp_r2["base_checkpoint_sha256"], "")

        # (c) HTTP 409 invalidates cached checkpoint SHA and clears launch-time defaults
        worker.loaded_checkpoint_sha256 = "dc6ad9e3e58d_r0_stale"
        worker.last_synced_checkpoint_round = 0
        worker.client = type(
            "_C409",
            (),
            {
                "get_shard_spec": lambda *_a, **_kw: None,
                "download_shard": lambda *_a, **_kw: (_ for _ in ()).throw(
                    cc.ClusterHttpError(409, "http://x", "base_checkpoint_sha256 mismatch")
                ),
                "report_worker_phase": lambda *_a, **_kw: None,
            },
        )()
        with self.assertRaises(cc.ClusterHttpError) as ctx_err:
            worker.run_train_round(2)
        self.assertEqual(ctx_err.exception.status, 409)
        self.assertEqual(worker.loaded_checkpoint_sha256, "")
        self.assertIsNone(worker.base_checkpoint_round)
        self.assertIsNone(worker.base_checkpoint_sha256)


if __name__ == "__main__":
    unittest.main()
