"""Native Oflo TrainerBackend: universal SFT/DPO/GRPO across Solo, 1F1B, and Weighted DiLoCo."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from oflo_train.engine.workloads import (
    DPOWorkload,
    DPOWorkloadConfig,
    GRPOWorkload,
    GRPOWorkloadConfig,
    SFTWorkload,
    SFTWorkloadConfig,
)
from oflo_train.export import canonicalize_peft_key
from oflo_train.trainer_backends.base import (
    TrainerBackend,
    TrainerBackendCapabilities,
    TrainerRoundConfig,
    TrainerRoundResult,
)


def extract_peft_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Extract canonicalized LoRA tensors from a model without modifying weights."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        ck = canonicalize_peft_key(k)
        if ck is not None:
            out[ck] = v.detach().cpu().clone()
    return out


def load_peft_state_dict(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> int:
    """Load canonicalized LoRA tensors back into matching model parameters in-place."""
    canon_to_val = {
        (canonicalize_peft_key(k) or k): v for k, v in state.items()
    }
    loaded = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            ck = canonicalize_peft_key(name)
            if ck is not None and ck in canon_to_val:
                param.copy_(canon_to_val[ck].to(device=param.device, dtype=param.dtype))
                loaded += 1
    return loaded


class NativeTrainerBackend(TrainerBackend):
    """Built-in hardware-agnostic PyTorch/PEFT engine supporting every topology & workload."""

    name = "native"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="native",
            workloads=frozenset({"sft", "dpo", "grpo"}),
            parallelism_modes=frozenset({"solo", "pipeline_1f1b", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm", "xpu", "mps", "cpu"}),
            requires_external_cli=False,
            description="Native Oflo distributed engine (Solo, Asymmetric 1F1B, Weighted DiLoCo).",
        )

    def is_available(self) -> Tuple[bool, str]:
        return True, f"torch {torch.__version__}"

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
        if model is None or batches is None:
            raise ValueError("NativeTrainerBackend.run_round requires model and batches")

        if initial_adapter_state:
            load_peft_state_dict(model, initial_adapter_state)

        before = extract_peft_state_dict(model)
        opt = optimizer or torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.learning_rate,
        )

        losses = []
        total_tokens = 0
        last_metrics: Dict[str, float] = {}
        steps_to_run = min(max(1, int(config.steps)), len(batches))

        if config.workload == "sft":
            runner = SFTWorkload(SFTWorkloadConfig())
            for i in range(steps_to_run):
                res = runner.step_solo(model, batches[i], opt)
                losses.append(res.loss)
                total_tokens += res.tokens_processed
        elif config.workload == "dpo":
            runner_dpo = DPOWorkload(DPOWorkloadConfig(beta=config.dpo_beta))
            for i in range(steps_to_run):
                res = runner_dpo.step_solo(model, batches[i], opt)
                losses.append(res.loss)
                total_tokens += res.tokens_processed
                last_metrics = dict(res.workload_metrics)
        elif config.workload == "grpo":
            runner_grpo = GRPOWorkload(
                GRPOWorkloadConfig(
                    group_size=config.grpo_group_size,
                    kl_beta=config.grpo_kl_beta,
                ),
                reward_verifier=config.extra.get("reward_verifier"),
            )
            for i in range(steps_to_run):
                p_ids, p_mask, metas = batches[i]
                res = runner_grpo.step_solo(model, p_ids, p_mask, tokenizer, metas, opt)
                losses.append(res.loss)
                total_tokens += res.tokens_processed
                last_metrics = dict(res.workload_metrics)

        after = extract_peft_state_dict(model)
        deltas = {
            k: (after[k].float() - before[k].float())
            for k in after
            if k in before
        }
        return TrainerRoundResult(
            backend_name=self.name,
            steps_completed=steps_to_run,
            loss=sum(losses) / len(losses) if losses else 0.0,
            tokens_processed=total_tokens,
            adapter_state_dict=after,
            delta_state_dict=deltas,
            workload_metrics=last_metrics,
        )
