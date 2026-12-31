"""HuggingFace TRL TrainerBackend adapter (SFTTrainer, DPOTrainer, GRPOTrainer).

Supports ``solo`` and ``weighted_diloco`` by running ``H_sync`` local TRL steps
and exchanging canonical PEFT ``adapter_model.safetensors`` deltas through
``WeightedDiLoCo`` without monkey-patching TRL internals.
"""
from __future__ import annotations

import importlib.util
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from oflo_train.trainer_backends.base import (
    BackendUnsupportedError,
    TrainerBackend,
    TrainerBackendCapabilities,
    TrainerRoundConfig,
    TrainerRoundResult,
)
from oflo_train.trainer_backends.native import extract_peft_state_dict, load_peft_state_dict


class TrlTrainerBackend(TrainerBackend):
    """Adapter for HuggingFace TRL (SFTTrainer / DPOTrainer / GRPOTrainer)."""

    name = "trl"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="trl",
            workloads=frozenset({"sft", "dpo", "grpo"}),
            parallelism_modes=frozenset({"solo", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm", "xpu", "mps", "cpu"}),
            requires_external_cli=False,
            description="HuggingFace TRL SFTTrainer/DPOTrainer/GRPOTrainer with Weighted DiLoCo PEFT delta sync.",
        )

    def is_available(self) -> Tuple[bool, str]:
        if importlib.util.find_spec("trl") is None:
            return False, "Package 'trl' is not installed (pip install trl)."
        try:
            import trl

            return True, f"trl {getattr(trl, '__version__', 'installed')}"
        except Exception as exc:
            return False, f"trl import failed: {exc}"

    def build_trl_trainer(
        self,
        config: TrainerRoundConfig,
        *,
        model: torch.nn.Module,
        tokenizer: Any,
        train_dataset: Any,
        reward_funcs: Optional[Sequence[Any]] = None,
    ) -> Any:
        """Construct the appropriate TRL Trainer instance matching TRL 1.x APIs."""
        import trl

        out_dir = str(config.output_dir / f"trl_round_{config.round_index}")
        use_cpu = config.device_backend == "cpu"
        common_args: Dict[str, Any] = {
            "output_dir": out_dir,
            "max_steps": max(1, int(config.steps)),
            "learning_rate": float(config.learning_rate),
            "per_device_train_batch_size": max(1, int(config.micro_batch_size)),
            "gradient_accumulation_steps": max(1, int(config.grad_accum_steps)),
            "logging_steps": 1,
            "save_strategy": "no",
            "report_to": "none",
            "use_cpu": use_cpu,
        }

        if config.workload == "sft":
            sft_cfg = trl.SFTConfig(**common_args)
            return trl.SFTTrainer(
                model=model,
                args=sft_cfg,
                train_dataset=train_dataset,
                processing_class=tokenizer,
            )
        if config.workload == "dpo":
            dpo_cfg = trl.DPOConfig(beta=float(config.dpo_beta), **common_args)
            return trl.DPOTrainer(
                model=model,
                ref_model=None,
                args=dpo_cfg,
                train_dataset=train_dataset,
                processing_class=tokenizer,
            )
        if config.workload == "grpo":
            grpo_cfg = trl.GRPOConfig(
                num_generations=max(2, int(config.grpo_group_size)),
                beta=float(config.grpo_kl_beta),
                **common_args,
            )
            return trl.GRPOTrainer(
                model=model,
                reward_funcs=list(reward_funcs or []),
                args=grpo_cfg,
                train_dataset=train_dataset,
                processing_class=tokenizer,
            )
        raise BackendUnsupportedError(f"Unsupported TRL workload: {config.workload}")

    def run_round(
        self,
        config: TrainerRoundConfig,
        *,
        initial_adapter_state: Optional[Mapping[str, torch.Tensor]] = None,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[Any] = None,
        batches: Optional[Sequence[Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> TrainerRoundResult:
        self.validate_plan(config.workload, config.parallelism_mode, config.device_backend)
        avail, detail = self.is_available()
        if not avail:
            raise BackendUnsupportedError(detail)
        if model is None:
            raise ValueError("TrlTrainerBackend.run_round requires model")

        if initial_adapter_state:
            load_peft_state_dict(model, initial_adapter_state)
        before = extract_peft_state_dict(model)

        trainer_factory = config.extra.get("trl_trainer_factory")
        train_dataset = config.extra.get("train_dataset")
        if trainer_factory is not None:
            trainer = trainer_factory(model=model, tokenizer=tokenizer, config=config)
        elif train_dataset is not None:
            trainer = self.build_trl_trainer(
                config,
                model=model,
                tokenizer=tokenizer,
                train_dataset=train_dataset,
                reward_funcs=config.extra.get("reward_funcs"),
            )
        else:
            raise ValueError(
                "TrlTrainerBackend.run_round requires config.extra['train_dataset'] or "
                "config.extra['trl_trainer_factory']."
            )

        train_out = trainer.train()
        loss_val = float(getattr(train_out, "training_loss", 0.0) or 0.0)
        steps_done = int(getattr(train_out, "global_step", config.steps) or config.steps)
        after = extract_peft_state_dict(model)
        deltas = {k: (after[k].float() - before[k].float()) for k in after if k in before}

        return TrainerRoundResult(
            backend_name=self.name,
            steps_completed=steps_done,
            loss=loss_val,
            tokens_processed=int(config.extra.get("estimated_tokens", steps_done * config.max_seq_len)),
            adapter_state_dict=after,
            delta_state_dict=deltas,
        )
