"""Capability-gated Unsloth fast-kernel TrainerBackend adapter (CUDA/ROCm only)."""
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


class UnslothTrainerBackend(TrainerBackend):
    """Optional Unsloth FastLanguageModel adapter strictly gated to CUDA/ROCm GPUs."""

    name = "unsloth"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="unsloth",
            workloads=frozenset({"sft", "dpo", "grpo"}),
            parallelism_modes=frozenset({"solo", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm"}),
            requires_external_cli=False,
            description="Unsloth Triton/CUDA fast-kernel LoRA/QLoRA adapter (CUDA/ROCm only, Weighted DiLoCo compatible).",
        )

    def is_available(self) -> Tuple[bool, str]:
        if not torch.cuda.is_available():
            return False, "Unsloth requires a CUDA or ROCm GPU; none detected on this host."
        if importlib.util.find_spec("unsloth") is None:
            return False, "Package 'unsloth' is not installed."
        return True, "unsloth available on CUDA/ROCm"

    def load_fast_model(self, config: TrainerRoundConfig) -> Tuple[torch.nn.Module, Any]:
        """Load base model + PEFT LoRA via ``unsloth.FastLanguageModel``."""
        self.validate_plan(config.workload, config.parallelism_mode, config.device_backend)
        avail, detail = self.is_available()
        if not avail:
            raise BackendUnsupportedError(detail)
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.model_id_or_path,
            max_seq_length=int(config.max_seq_len),
            dtype=None,
            load_in_4bit=bool(config.extra.get("load_in_4bit", True)),
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(config.lora_r),
            lora_alpha=int(config.lora_alpha),
            use_rslora=bool(config.use_rslora),
            target_modules=list(config.lora_target_modules),
            use_gradient_checkpointing="unsloth",
        )
        return model, tokenizer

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
        # Enforce strict hardware + topology capability gate before touching weights
        self.validate_plan(config.workload, config.parallelism_mode, config.device_backend)

        runner_fn = config.extra.get("unsloth_round_runner")
        if runner_fn is None:
            avail, detail = self.is_available()
            if not avail:
                raise BackendUnsupportedError(detail)

        if model is None:
            model, tokenizer = self.load_fast_model(config)

        if initial_adapter_state:
            load_peft_state_dict(model, initial_adapter_state)
        before = extract_peft_state_dict(model)

        if runner_fn is not None:
            out_dict = runner_fn(model=model, tokenizer=tokenizer, config=config)
            loss_val = float(out_dict.get("loss", 0.0))
            steps_done = int(out_dict.get("steps", config.steps))
            toks = int(out_dict.get("tokens", steps_done * config.max_seq_len))
        else:
            from oflo_train.trainer_backends.trl_adapter import TrlTrainerBackend

            trl_backend = TrlTrainerBackend()
            trl_res = trl_backend.run_round(
                config,
                initial_adapter_state=None,
                model=model,
                tokenizer=tokenizer,
                batches=batches,
                optimizer=optimizer,
            )
            loss_val = trl_res.loss
            steps_done = trl_res.steps_completed
            toks = trl_res.tokens_processed

        after = extract_peft_state_dict(model)
        deltas = {k: (after[k].float() - before[k].float()) for k in after if k in before}
        return TrainerRoundResult(
            backend_name=self.name,
            steps_completed=steps_done,
            loss=loss_val,
            tokens_processed=toks,
            adapter_state_dict=after,
            delta_state_dict=deltas,
        )
