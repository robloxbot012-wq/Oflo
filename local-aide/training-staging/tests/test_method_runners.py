#!/usr/bin/env python3
"""Unit tests for method_runners.py, digest scoping, status_writer metrics, and script contracts."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import continuous_trainer
import export_adapter
import method_runners
import status_writer


# Strict mock TRL classes (NO **kwargs) to prove inspect.signature filtering prevents TypeErrors
class ModernSFTConfig:
    def __init__(
        self,
        output_dir: str,
        per_device_train_batch_size: int = 1,
        gradient_accumulation_steps: int = 1,
        learning_rate: float = 2e-5,
        max_steps: int = 10,
        max_length: int = 1024,
        packing: bool = True,
        dataset_text_field: str = "text",
        eval_strategy: str = "no",
        bf16: bool = True,
        seed: int = 42,
    ) -> None:
        self.kwargs = dict(locals())


class ModernSFTTrainer:
    def __init__(self, model: Any, args: Any, train_dataset: Any, processing_class: Any, callbacks: Any = None) -> None:
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.processing_class = processing_class
        self.callbacks = callbacks


class LegacySFTConfig:
    def __init__(
        self,
        output_dir: str,
        per_device_train_batch_size: int = 1,
        max_seq_length: int = 1024,
        evaluation_strategy: str = "no",
    ) -> None:
        self.max_seq_length = max_seq_length
        self.evaluation_strategy = evaluation_strategy


class LegacySFTTrainer:
    def __init__(self, model: Any, args: Any, train_dataset: Any, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.args = args


class StrictGRPOConfig:
    def __init__(
        self,
        output_dir: str,
        per_device_train_batch_size: int = 1,
        gradient_accumulation_steps: int = 1,
        learning_rate: float = 2e-5,
        max_steps: int = 10,
        num_generations: int = 4,
        max_prompt_length: int = 512,
        max_completion_length: int = 512,
        beta: float = 0.04,
    ) -> None:
        self.num_generations = num_generations
        self.beta = beta


class StrictGRPOTrainer:
    def __init__(
        self,
        model: Any,
        args: Any,
        reward_funcs: Any,
        train_dataset: Any,
        processing_class: Any,
        callbacks: Any = None,
    ) -> None:
        self.reward_funcs = reward_funcs
        self.args = args
        self.processing_class = processing_class


class StrictDPOConfig:
    def __init__(
        self,
        output_dir: str,
        per_device_train_batch_size: int = 1,
        learning_rate: float = 2e-5,
        max_steps: int = 10,
        beta: float = 0.1,
        loss_type: str = "sigmoid",
        max_length: int = 1536,
        max_prompt_length: int = 512,
    ) -> None:
        self.beta = beta
        self.max_length = max_length


class StrictDPOTrainer:
    def __init__(
        self,
        model: Any,
        ref_model: Any,
        args: Any,
        train_dataset: Any,
        processing_class: Any,
        callbacks: Any = None,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.args = args
        self.processing_class = processing_class


class LegacyDPOTrainer:
    def __init__(self, model: Any, ref_model: Any, args: Any, train_dataset: Any, tokenizer: Any, beta: float = 0.1) -> None:
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.beta = beta


class _FakeLinear:
    def __init__(self) -> None:
        self.in_features = 64
        self.out_features = 64


class _FakeModel:
    def __init__(self, module_names: List[str]) -> None:
        self._mods = [(n, _FakeLinear()) for n in module_names]

    def named_modules(self):
        return iter(self._mods)


class MethodRunnersTests(unittest.TestCase):
    def test_sft_signature_filtering_modern_and_legacy_trl(self) -> None:
        cfg = {"batch_size": 2, "max_seq_len": 2048, "round_steps": 16}

        modern = method_runners.create_trainer(
            "sft",
            cfg=cfg,
            output_dir="/tmp/out",
            model="M",
            tokenizer="TOK",
            train_dataset=["row"],
            trl_classes={"SFTConfig": ModernSFTConfig, "SFTTrainer": ModernSFTTrainer},
        )
        self.assertIsInstance(modern, ModernSFTTrainer)
        self.assertEqual(modern.processing_class, "TOK")
        self.assertEqual(modern.args.kwargs["max_length"], 2048)

        legacy = method_runners.create_trainer(
            "sft",
            cfg=cfg,
            output_dir="/tmp/out",
            model="M",
            tokenizer="TOK",
            train_dataset=["row"],
            trl_classes={"SFTConfig": LegacySFTConfig, "SFTTrainer": LegacySFTTrainer},
        )
        self.assertIsInstance(legacy, LegacySFTTrainer)
        self.assertEqual(legacy.tokenizer, "TOK")
        self.assertEqual(legacy.args.max_seq_length, 2048)
        self.assertEqual(legacy.args.evaluation_strategy, "no")

    def test_dpo_always_enforces_ref_model_none_for_peft_implicit_reference(self) -> None:
        cfg = {"batch_size": 2, "max_seq_len": 1536, "dpo_beta": 0.15}

        plan = method_runners.create_trainer(
            "dpo",
            cfg=cfg,
            output_dir="/tmp/out",
            model="PEFT_MODEL",
            tokenizer="TOK",
            train_dataset=["pair"],
            trl_classes={"DPOConfig": StrictDPOConfig, "DPOTrainer": StrictDPOTrainer},
            dry_run=True,
        )
        self.assertTrue(plan.ref_model_is_none)
        self.assertIn("ref_model", plan.trainer_kwargs)
        self.assertIsNone(plan.trainer_kwargs["ref_model"])

        trainer = method_runners.create_trainer(
            "dpo",
            cfg=cfg,
            output_dir="/tmp/out",
            model="PEFT_MODEL",
            tokenizer="TOK",
            train_dataset=["pair"],
            trl_classes={"DPOConfig": StrictDPOConfig, "DPOTrainer": StrictDPOTrainer},
        )
        self.assertIsInstance(trainer, StrictDPOTrainer)
        self.assertIsNone(trainer.ref_model, "DPOTrainer MUST use ref_model=None so base model is not duplicated in VRAM")
        self.assertEqual(trainer.args.beta, 0.15)

        legacy_dpo = method_runners.create_trainer(
            "dpo",
            cfg=cfg,
            output_dir="/tmp/out",
            model="PEFT_MODEL",
            tokenizer="TOK",
            train_dataset=["pair"],
            trl_classes={"DPOConfig": LegacySFTConfig, "DPOTrainer": LegacyDPOTrainer},
        )
        self.assertIsNone(legacy_dpo.ref_model)
        self.assertEqual(legacy_dpo.tokenizer, "TOK")
        self.assertEqual(legacy_dpo.beta, 0.15)

    def test_grpo_verifiable_rewards_and_tight_vram_num_generations_stepdown(self) -> None:
        cfg = {
            "datasets": [{"packId": "coding", "weight": 0.6}, {"packId": "math", "weight": 0.4}],
            "batch_size": 1,
            "round_steps": 8,
        }
        # Tight 24 GB GPU with 35B MoE (17.2 GB) -> auto num_generations = 2
        trainer_tight = method_runners.create_trainer(
            "grpo",
            cfg=cfg,
            output_dir="/tmp/out",
            model="M",
            tokenizer="TOK",
            train_dataset=["prompt"],
            trl_classes={"GRPOConfig": StrictGRPOConfig, "GRPOTrainer": StrictGRPOTrainer},
            vram_gb=24.0,
            model_size_gb=17.2,
            is_moe=True,
        )
        self.assertEqual(trainer_tight.args.num_generations, 2)
        fn_names = [fn.__name__ for fn in trainer_tight.reward_funcs]
        self.assertIn("code_execution_reward", fn_names)
        self.assertIn("math_exact_reward", fn_names)
        self.assertIn("format_compliance_reward", fn_names)

        # Roomy 24 GB GPU with 8B dense (4.9 GB) -> num_generations = 4
        trainer_roomy = method_runners.create_trainer(
            "grpo",
            cfg=cfg,
            output_dir="/tmp/out",
            model="M",
            tokenizer="TOK",
            train_dataset=["prompt"],
            trl_classes={"GRPOConfig": StrictGRPOConfig, "GRPOTrainer": StrictGRPOTrainer},
            vram_gb=24.0,
            model_size_gb=4.9,
            is_moe=False,
        )
        self.assertEqual(trainer_roomy.args.num_generations, 4)

    def test_dynamic_target_modules_discovery(self) -> None:
        # 1. Dense Llama/Qwen2 model
        llama_model = _FakeModel(
            [
                "model.embed_tokens",
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.up_proj",
                "model.layers.0.mlp.down_proj",
                "lm_head",
            ]
        )
        plan_llama = method_runners.discover_target_modules(llama_model, arch="llama")
        self.assertFalse(plan_llama.is_regex)
        self.assertEqual(
            plan_llama.target_modules,
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

        # 2. Hybrid SSM/attention model
        hybrid_model = _FakeModel(
            [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.1.mixer.in_proj",
                "model.layers.1.mixer.x_proj",
                "model.layers.1.mixer.dt_proj",
                "model.layers.1.mixer.out_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.down_proj",
                "mtp.layers.0.self_attn.qkv_proj",
            ]
        )
        plan_hybrid = method_runners.discover_target_modules(hybrid_model, arch="hybrid")
        self.assertIn("out_proj", plan_hybrid.target_modules)
        self.assertIn("x_proj", plan_hybrid.target_modules)
        self.assertIn("dt_proj", plan_hybrid.target_modules)
        self.assertNotIn("qkv_proj", plan_hybrid.target_modules, "MTP layer projections must be skipped")

        # 3. Qwen4 shared_expert MoE model preserves regex and skips routed experts
        q4_plan = method_runners.discover_target_modules(None, arch="qwen4exp")
        self.assertTrue(q4_plan.is_regex)
        self.assertEqual(q4_plan.target_modules, method_runners.QWEN4_TARGET_REGEX)
        self.assertEqual(q4_plan.target_parameters, [])

    def test_digest_scoping_and_status_writer_wave5_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_a = {
                "method": "grpo",
                "datasets": [{"packId": "coding", "weight": 1.0}],
                "baseModelTag": "qwen2.5-coder:14b",
                "baseModelDigest": "sha256:aaaaaaaaaaaaaaaa1111111111111111",
                "adapters_dir": str(root / "adapters"),
            }
            cfg_b = dict(cfg_a, baseModelDigest="sha256:bbbbbbbbbbbbbbbb2222222222222222")

            ctx_a = continuous_trainer.resolve_run_context(cfg_a, training_root=root)
            ctx_b = continuous_trainer.resolve_run_context(cfg_b, training_root=root)

            self.assertEqual(ctx_a["method"], "grpo")
            self.assertEqual(ctx_a["baseModelTag"], "qwen2.5-coder:14b")
            self.assertNotEqual(ctx_a["adapters_dir"], ctx_b["adapters_dir"])
            self.assertNotEqual(ctx_a["metrics_path"], ctx_b["metrics_path"])
            self.assertNotEqual(ctx_a["checkpoints_dir"], ctx_b["checkpoints_dir"])
            self.assertEqual(export_adapter.resolve_scoped_adapters_dir(cfg_a), ctx_a["adapters_dir"])

            # Verify status_writer emits all Wave 5 keys
            st_path = root / "state" / "training-status.json"
            status_writer.update_method_metrics(
                st_path,
                method="grpo",
                datasets=cfg_a["datasets"],
                base_model_tag=cfg_a["baseModelTag"],
                base_model_digest=cfg_a["baseModelDigest"],
                grpo_mean_reward=0.78,
                grpo_pass_rate=0.75,
                grpo_kl_divergence=0.012,
                dpo_reward_margin=1.42,
                dpo_win_accuracy=0.84,
            )
            saved = json.loads(st_path.read_text(encoding="utf-8"))
            for key in (
                "method",
                "datasets",
                "baseModelTag",
                "baseModelDigest",
                "grpoMeanReward",
                "grpoPassRate",
                "grpoKlDivergence",
                "dpoRewardMargin",
                "dpoWinAccuracy",
            ):
                self.assertIn(key, saved)
            self.assertEqual(saved["grpoMeanReward"], 0.78)
            self.assertEqual(saved["dpoWinAccuracy"], 0.84)
            # TrainingStatus.Datasets in C# MonitorModels.cs is List<string> (pack-ID strings)
            self.assertEqual(saved["datasets"], ["coding"])
            self.assertTrue(all(isinstance(x, str) for x in saved["datasets"]))
            # Verify patch_json_file also normalizes dict datasets for training-status.json
            status_writer.patch_json_file(
                st_path,
                {"datasets": [{"packId": "coding", "weight": 0.6}, {"packId": "math", "weight": 0.4}]},
            )
            patched = json.loads(st_path.read_text(encoding="utf-8"))
            self.assertEqual(patched["datasets"], ["coding", "math"])

    def test_deploy_and_run_scripts_contracts_and_no_personal_hardcodes(self) -> None:
        deploy_txt = (TRAINING_ROOT / "deploy-training.ps1").read_text(encoding="utf-8")
        for required_file in (
            "training-packs.json",
            "training_advisor.py",
            "dataset_packs.py",
            "grpo_rewards.py",
            "method_runners.py",
        ):
            self.assertIn(required_file, deploy_txt, f"deploy-training.ps1 missing {required_file}")

        run_txt = (TRAINING_ROOT / "run-training.ps1").read_text(encoding="utf-8")
        self.assertIn("$EvalOllamaPort = 11439", run_txt)

        # Ensure zero personal hardcodes across all Wave 5 owned files
        owned_files = [
            "training_advisor.py",
            "dataset_packs.py",
            "grpo_rewards.py",
            "method_runners.py",
            "continuous_trainer.py",
            "run-training.ps1",
            "status_writer.py",
            "export_adapter.py",
            "deploy-training.ps1",
        ]
        forbidden = (
            "jay" + "don",
            "192.168." + "137.1",
            "192.168." + "1.29",
            "100.68." + "207.44",
            "server" + "pc",
            "desktop-" + "ug77e1i",
        )
        for fname in owned_files:
            body_low = (TRAINING_ROOT / fname).read_text(encoding="utf-8").lower()
            for bad in forbidden:
                self.assertNotIn(bad, body_low, f"Personal hardcode {bad!r} found in {fname}")


if __name__ == "__main__":
    unittest.main()
