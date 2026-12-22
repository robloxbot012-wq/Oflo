#!/usr/bin/env python3
"""Multi-Method TRL/PEFT Training Dispatch (SFT, GRPO, DPO).

Features:
- ``inspect.signature`` parameter filtering for TRL version resilience
  (e.g., ``processing_class`` vs ``tokenizer``, ``max_length`` vs ``max_seq_length``, ``beta``).
- Enforces ``ref_model=None`` on ``DPOTrainer`` (PEFT implicit reference so no duplicate
  base model copy blows single-GPU VRAM).
- Verifiable RL rewards from ``grpo_rewards.py`` for ``GRPOTrainer`` with automatic
  ``num_generations`` reduction (4 -> 2) on tight VRAM.
- Dynamic ``target_modules`` discovery for arbitrary non-Qwen4 Ollama/HF architectures
  (plus hybrid SSM / MoE shared-expert detection).
- Digest-scoped artifact/checkpoint/metrics path helpers so switching Ollama models
  never mixes incompatible LoRA weights or eval baselines.
- Dry-run & config-builder helpers so unit tests validate dispatch & kwargs without
  requiring torch, trl, or a GPU.

Stdlib-only at import time (lazy-imports ``trl`` only when instantiating live trainers).
"""
from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import grpo_rewards

VALID_METHODS = ("sft", "grpo", "dpo")

QWEN4_TARGET_REGEX = r".*\.(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.shared_expert\.(gate|up|down)_proj)$"

STANDARD_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

OPTIONAL_HYBRID_MODULES = (
    "out_proj",
    "in_proj",
    "in_proj_qkv",
    "x_proj",
    "dt_proj",
    "qkv_proj",
    "gate_up_proj",
    "c_attn",
    "c_proj",
    "w1",
    "w2",
    "w3",
)

# Parameter alias pairs (canonical_key -> ordered fallback keys)
PARAM_ALIASES: Dict[str, Tuple[str, ...]] = {
    "processing_class": ("processing_class", "tokenizer"),
    "tokenizer": ("tokenizer", "processing_class"),
    "max_length": ("max_length", "max_seq_length"),
    "max_seq_length": ("max_seq_length", "max_length"),
    "eval_strategy": ("eval_strategy", "evaluation_strategy"),
    "max_completion_length": ("max_completion_length", "max_new_tokens"),
}


@dataclasses.dataclass(frozen=True)
class TargetModulePlan:
    target_modules: Any  # List[str] or regex str
    is_regex: bool
    target_parameters: List[str]
    discovered_hybrid: List[str]
    architecture_mode: str  # "qwen4_shared_expert" | "dynamic_modules" | "fallback_standard"


@dataclasses.dataclass(frozen=True)
class TrainerDispatchPlan:
    method: str
    config_cls_name: str
    trainer_cls_name: str
    config_kwargs: Dict[str, Any]
    trainer_kwargs: Dict[str, Any]
    reward_func_names: List[str]
    num_generations: Optional[int] = None
    ref_model_is_none: bool = False


# ---------------------------------------------------------------------------
# Digest scoping helpers
# ---------------------------------------------------------------------------
def sanitize_digest_key(digest: Optional[str]) -> str:
    """Convert an Ollama sha256 digest into a safe, short directory key (or '' if unset)."""
    raw = str(digest or "").strip().lower()
    if raw.startswith("sha256:"):
        raw = raw[len("sha256:") :]
    cleaned = re.sub(r"[^a-z0-9_-]+", "", raw)
    return cleaned[:16] if cleaned else ""


def scope_adapters_dir(adapters_dir: Path, base_model_digest: Optional[str]) -> Path:
    """Scope an adapters directory under ``by-digest/<digest16>`` when a model digest is set."""
    key = sanitize_digest_key(base_model_digest)
    if not key:
        return adapters_dir
    if adapters_dir.name == key and adapters_dir.parent.name == "by-digest":
        return adapters_dir
    return adapters_dir / "by-digest" / key


def resolve_digest_scoped_paths(
    cfg: Dict[str, Any],
    training_root: Path,
) -> Dict[str, Path]:
    """Resolve adapters, metrics, active-model, pending-promotion, and checkpoint paths scoped by digest."""
    digest = str(cfg.get("baseModelDigest") or cfg.get("base_model_digest") or "").strip()
    key = sanitize_digest_key(digest)

    base_adapters = Path(cfg.get("adapters_dir") or (training_root / "adapters"))
    base_state = training_root / "state"
    base_metrics = Path(cfg.get("continuous_metrics_file") or (base_state / "continuous-metrics.json"))
    base_active = Path(cfg.get("active_model_file") or (base_state / "active-model.json"))
    base_pending = Path(cfg.get("pending_promotion_file") or (base_state / "pending-promotion.json"))

    if not key:
        adapters_dir = base_adapters
        return {
            "adapters_dir": adapters_dir,
            "checkpoints_dir": adapters_dir / "_checkpoints",
            "metrics_file": base_metrics,
            "active_model_file": base_active,
            "pending_promotion_file": base_pending,
        }

    scoped_adapters = scope_adapters_dir(base_adapters, key)
    scoped_state_dir = base_metrics.parent / "by-digest" / key
    return {
        "adapters_dir": scoped_adapters,
        "checkpoints_dir": scoped_adapters / "_checkpoints",
        "metrics_file": scoped_state_dir / base_metrics.name,
        "active_model_file": scoped_state_dir / base_active.name,
        "pending_promotion_file": scoped_state_dir / base_pending.name,
    }


# ---------------------------------------------------------------------------
# inspect.signature resilient kwargs filtering
# ---------------------------------------------------------------------------
def _get_callable_signature(target: Any) -> Tuple[Dict[str, inspect.Parameter], bool]:
    fn = target.__init__ if inspect.isclass(target) else target
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}, True
    params = dict(sig.parameters)
    params.pop("self", None)
    params.pop("cls", None)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return params, has_var_kw


def filter_kwargs_for_callable(
    target: Any,
    desired_kwargs: Dict[str, Any],
    aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> Dict[str, Any]:
    """Filter and alias-adapt ``desired_kwargs`` against ``inspect.signature(target)``."""
    params, has_var_kw = _get_callable_signature(target)
    alias_map = aliases if aliases is not None else PARAM_ALIASES
    filtered: Dict[str, Any] = {}

    for key, val in desired_kwargs.items():
        if key in params:
            filtered[key] = val
            continue

        # Check aliases in priority order
        matched_alias: Optional[str] = None
        for cand in alias_map.get(key, ()):
            if cand in params:
                matched_alias = cand
                break
        if matched_alias is not None:
            filtered.setdefault(matched_alias, val)
        elif has_var_kw:
            filtered[key] = val

    return filtered


# ---------------------------------------------------------------------------
# Dynamic target_modules discovery for arbitrary architectures
# ---------------------------------------------------------------------------
def _is_linear_like_module(mod: Any) -> bool:
    if mod is None:
        return True
    cls_name = type(mod).__name__.lower()
    if any(tok in cls_name for tok in ("linear", "lora", "conv1d", "proj", "mock")):
        return True
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return True
    if hasattr(mod, "weight"):
        return True
    return False


def discover_target_modules(
    model: Any = None,
    arch: Optional[str] = None,
    configured_modules: Optional[Sequence[str]] = None,
) -> TargetModulePlan:
    """Dynamically discover LoRA target modules across dense, hybrid SSM, and MoE models.

    Preserves ``QWEN4_TARGET_REGEX`` + ``target_parameters=[]`` for ``qwen4exp`` /
    shared-expert models so routed IQ4_XS experts are never mutated, and dynamically
    discovers standard attention/MLP + optional SSM/MoE projections for all other models.
    """
    arch_norm = str(arch or "").strip().lower()
    if arch_norm == "qwen4exp":
        return TargetModulePlan(
            target_modules=QWEN4_TARGET_REGEX,
            is_regex=True,
            target_parameters=[],
            discovered_hybrid=["linear_attn.out_proj", "mlp.shared_expert"],
            architecture_mode="qwen4_shared_expert",
        )

    module_names: List[Tuple[str, Any]] = []
    if model is not None:
        if hasattr(model, "named_modules") and callable(model.named_modules):
            try:
                module_names = [(str(n), m) for n, m in model.named_modules() if n]
            except Exception:
                module_names = []
        if not module_names and hasattr(model, "named_parameters") and callable(model.named_parameters):
            try:
                seen_p = set()
                for pname, _ in model.named_parameters():
                    mod_name = str(pname).rsplit(".", 1)[0]
                    if mod_name and mod_name not in seen_p:
                        seen_p.add(mod_name)
                        module_names.append((mod_name, None))
            except Exception:
                module_names = []

    if module_names:
        has_shared_expert = any("mlp.shared_expert." in n for n, _ in module_names)
        has_routed_experts = any("mlp.experts." in n for n, _ in module_names)
        has_linear_attn = any("linear_attn.out_proj" in n for n, _ in module_names)
        if has_shared_expert and has_routed_experts and has_linear_attn:
            return TargetModulePlan(
                target_modules=QWEN4_TARGET_REGEX,
                is_regex=True,
                target_parameters=[],
                discovered_hybrid=["linear_attn.out_proj", "mlp.shared_expert"],
                architecture_mode="qwen4_shared_expert",
            )

        found_standard: List[str] = []
        found_hybrid: List[str] = []
        std_set = set(STANDARD_TARGET_MODULES)
        hyb_set = set(OPTIONAL_HYBRID_MODULES)

        for full_name, mod in module_names:
            low = full_name.lower()
            if ".mtp." in low or low.startswith("mtp.") or "lm_head" in low or "embed_tokens" in low:
                continue
            if has_shared_expert and "mlp.experts." in low:
                continue
            leaf = full_name.rsplit(".", 1)[-1]
            if not _is_linear_like_module(mod):
                continue
            if leaf in std_set and leaf not in found_standard:
                found_standard.append(leaf)
            elif leaf in hyb_set and leaf not in found_hybrid:
                found_hybrid.append(leaf)

        ordered_std = [m for m in STANDARD_TARGET_MODULES if m in found_standard]
        ordered_hyb = [m for m in OPTIONAL_HYBRID_MODULES if m in found_hybrid]
        combined = ordered_std + ordered_hyb
        if combined:
            return TargetModulePlan(
                target_modules=combined,
                is_regex=False,
                target_parameters=[],
                discovered_hybrid=ordered_hyb,
                architecture_mode="dynamic_modules",
            )

    fallback = [str(m) for m in (configured_modules or STANDARD_TARGET_MODULES) if str(m).strip()]
    if not fallback:
        fallback = list(STANDARD_TARGET_MODULES)
    return TargetModulePlan(
        target_modules=fallback,
        is_regex=False,
        target_parameters=[],
        discovered_hybrid=[],
        architecture_mode="fallback_standard",
    )


# ---------------------------------------------------------------------------
# Reward selection for GRPO
# ---------------------------------------------------------------------------
def resolve_grpo_reward_funcs(
    cfg: Dict[str, Any],
    dataset_selections: Optional[Sequence[Dict[str, Any]]] = None,
    explicit_rewards: Optional[Sequence[Callable[..., List[float]]]] = None,
) -> List[Callable[..., List[float]]]:
    if explicit_rewards:
        return list(explicit_rewards)

    sels = list(dataset_selections or cfg.get("datasets") or cfg.get("dataset_packs") or [])
    pack_ids = {str(s.get("packId") or s.get("pack_id") or "").strip().lower() for s in sels if isinstance(s, dict)}
    custom_fmts = {str(s.get("customFormat") or s.get("custom_format") or "").strip().lower() for s in sels if isinstance(s, dict)}

    funcs: List[Callable[..., List[float]]] = []
    if "coding" in pack_ids or "code_tests" in custom_fmts or "grpo_verifiable" in custom_fmts:
        funcs.append(grpo_rewards.code_execution_reward)
    if "math" in pack_ids or "math_exact" in custom_fmts:
        funcs.append(grpo_rewards.math_exact_reward)
    funcs.append(grpo_rewards.format_compliance_reward)
    return funcs


def resolve_grpo_num_generations(
    cfg: Dict[str, Any],
    *,
    vram_gb: Optional[float] = None,
    model_size_gb: Optional[float] = None,
    is_moe: bool = False,
) -> int:
    """Choose GRPO ``num_generations``: default 4, auto-reduced to 2 when VRAM headroom is tight."""
    explicit = cfg.get("grpo_num_generations")
    if explicit is not None:
        return max(2, int(explicit))

    if vram_gb is not None and vram_gb > 0 and model_size_gb is not None and model_size_gb > 0:
        est_grpo = model_size_gb * 1.20 + 4.2
        moe_bonus = 2.5 if (is_moe and vram_gb >= 20.0) else 0.0
        effective_vram = max(0.0, vram_gb - 0.5 + moe_bonus)
        headroom = effective_vram - est_grpo
        if headroom < 2.5:
            return 2
    return 4


# ---------------------------------------------------------------------------
# Method dispatch builders (SFT, GRPO, DPO)
# ---------------------------------------------------------------------------
def _load_trl_classes(method: str, trl_classes: Optional[Dict[str, Any]] = None) -> Tuple[Any, Any]:
    m = method.strip().lower()
    if trl_classes:
        if m == "sft":
            return trl_classes["SFTConfig"], trl_classes["SFTTrainer"]
        if m == "grpo":
            return trl_classes["GRPOConfig"], trl_classes["GRPOTrainer"]
        if m == "dpo":
            return trl_classes["DPOConfig"], trl_classes["DPOTrainer"]
        raise ValueError(f"Unsupported training method: {method!r}")

    import trl

    if m == "sft":
        return trl.SFTConfig, trl.SFTTrainer
    if m == "grpo":
        return trl.GRPOConfig, trl.GRPOTrainer
    if m == "dpo":
        return trl.DPOConfig, trl.DPOTrainer
    raise ValueError(f"Unsupported training method: {method!r}")


def build_dispatch_plan(
    method: str,
    *,
    cfg: Dict[str, Any],
    output_dir: Path | str,
    model: Any = None,
    tokenizer: Any = None,
    train_dataset: Any = None,
    callbacks: Optional[List[Any]] = None,
    reward_funcs: Optional[Sequence[Callable[..., List[float]]]] = None,
    trl_classes: Optional[Dict[str, Any]] = None,
    batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    learning_rate: Optional[float] = None,
    max_steps: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    weight_decay: Optional[float] = None,
    packing: Optional[bool] = None,
    seed: int = 3407,
    vram_gb: Optional[float] = None,
    model_size_gb: Optional[float] = None,
    is_moe: bool = False,
) -> Tuple[TrainerDispatchPlan, Any, Any]:
    """Build signature-filtered config & trainer kwargs for ``sft``, ``grpo``, or ``dpo``."""
    clean_method = str(method or "sft").strip().lower()
    if clean_method not in VALID_METHODS:
        raise ValueError(f"Unsupported training method {method!r}; expected one of {VALID_METHODS}")

    config_cls, trainer_cls = _load_trl_classes(clean_method, trl_classes=trl_classes)

    eff_bs = max(1, int(batch_size if batch_size is not None else cfg.get("batch_size", 2)))
    eff_ga = max(1, int(grad_accum if grad_accum is not None else cfg.get("gradient_accumulation_steps", 4)))
    eff_lr = float(learning_rate if learning_rate is not None else cfg.get("learning_rate", 2e-5))
    eff_steps = max(1, int(max_steps if max_steps is not None else cfg.get("round_steps", 20)))
    eff_seq = max(128, int(max_seq_len if max_seq_len is not None else cfg.get("max_seq_len", 1536)))
    eff_wd = float(weight_decay if weight_decay is not None else cfg.get("weight_decay", 0.01))
    eff_max_grad = float(cfg.get("max_grad_norm", 1.0))

    common_cfg: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": eff_bs,
        "gradient_accumulation_steps": eff_ga,
        "learning_rate": eff_lr,
        "max_steps": eff_steps,
        "logging_steps": int(cfg.get("logging_steps", 1)),
        "optim": str(cfg.get("optim", "adamw_8bit")),
        "lr_scheduler_type": "cosine",
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.08)),
        "weight_decay": eff_wd,
        "max_grad_norm": eff_max_grad,
        "bf16": True,
        "fp16": False,
        "save_strategy": "no",
        "eval_strategy": "no",
        "report_to": [],
        "dataloader_num_workers": 0,
        "seed": int(seed),
    }

    reward_names: List[str] = []
    num_gens: Optional[int] = None
    ref_is_none = False

    if clean_method == "sft":
        desired_cfg = dict(common_cfg)
        desired_cfg.update(
            {
                "dataset_text_field": "text",
                "packing": bool(cfg.get("packing", True) if packing is None else packing),
                "max_length": eff_seq,
            }
        )
        desired_trainer: Dict[str, Any] = {
            "model": model,
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
            "callbacks": list(callbacks or []),
        }

    elif clean_method == "grpo":
        num_gens = resolve_grpo_num_generations(
            cfg, vram_gb=vram_gb, model_size_gb=model_size_gb, is_moe=is_moe
        )
        resolved_rewards = resolve_grpo_reward_funcs(cfg, explicit_rewards=reward_funcs)
        reward_names = [getattr(fn, "__name__", str(fn)) for fn in resolved_rewards]
        grpo_beta = float(cfg.get("grpo_beta", 0.04))
        max_prompt = int(cfg.get("grpo_max_prompt_length", min(512, eff_seq // 2)))
        max_comp = int(cfg.get("grpo_max_completion_length", min(512, eff_seq // 2)))

        desired_cfg = dict(common_cfg)
        desired_cfg.update(
            {
                "num_generations": num_gens,
                "max_prompt_length": max_prompt,
                "max_completion_length": max_comp,
                "beta": grpo_beta,
            }
        )
        desired_trainer = {
            "model": model,
            "reward_funcs": resolved_rewards,
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
            "callbacks": list(callbacks or []),
        }

    else:  # "dpo"
        ref_is_none = True
        dpo_beta = float(cfg.get("dpo_beta", 0.1))
        dpo_loss = str(cfg.get("dpo_loss_type", "sigmoid"))
        max_prompt = int(cfg.get("dpo_max_prompt_length", min(768, eff_seq // 2)))

        desired_cfg = dict(common_cfg)
        desired_cfg.update(
            {
                "beta": dpo_beta,
                "loss_type": dpo_loss,
                "max_length": eff_seq,
                "max_prompt_length": max_prompt,
            }
        )
        desired_trainer = {
            "model": model,
            "ref_model": None,  # CRITICAL: PEFT implicit reference (zero duplicate base model VRAM!)
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
            "beta": dpo_beta,
            "callbacks": list(callbacks or []),
        }

    cfg_kwargs = filter_kwargs_for_callable(config_cls, desired_cfg)
    tr_kwargs = filter_kwargs_for_callable(trainer_cls, desired_trainer)
    # Remove beta from trainer kwargs if config already accepted it and trainer doesn't explicitly declare it
    tr_params, _ = _get_callable_signature(trainer_cls)
    if clean_method == "dpo":
        if "beta" in cfg_kwargs and "beta" not in tr_params:
            tr_kwargs.pop("beta", None)
        # Always guarantee ref_model=None when trainer supports ref_model (or **kwargs)
        if "ref_model" in tr_kwargs or "ref_model" in tr_params:
            tr_kwargs["ref_model"] = None

    plan = TrainerDispatchPlan(
        method=clean_method,
        config_cls_name=getattr(config_cls, "__name__", str(config_cls)),
        trainer_cls_name=getattr(trainer_cls, "__name__", str(trainer_cls)),
        config_kwargs=cfg_kwargs,
        trainer_kwargs=tr_kwargs,
        reward_func_names=reward_names,
        num_generations=num_gens,
        ref_model_is_none=ref_is_none,
    )
    return plan, config_cls, trainer_cls


def create_trainer(
    method: str,
    *,
    cfg: Dict[str, Any],
    output_dir: Path | str,
    model: Any = None,
    tokenizer: Any = None,
    train_dataset: Any = None,
    callbacks: Optional[List[Any]] = None,
    reward_funcs: Optional[Sequence[Callable[..., List[float]]]] = None,
    trl_classes: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
    **kwargs: Any,
) -> Any:
    """Create a TRL ``SFTTrainer``, ``GRPOTrainer``, or ``DPOTrainer`` (or return dry-run plan)."""
    plan, config_cls, trainer_cls = build_dispatch_plan(
        method,
        cfg=cfg,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        callbacks=callbacks,
        reward_funcs=reward_funcs,
        trl_classes=trl_classes,
        **kwargs,
    )
    if dry_run:
        return plan

    config_obj = config_cls(**plan.config_kwargs)
    tr_kwargs = dict(plan.trainer_kwargs)
    tr_kwargs["args"] = config_obj
    tr_kwargs = filter_kwargs_for_callable(trainer_cls, tr_kwargs)
    if plan.method == "dpo" and "ref_model" in tr_kwargs:
        tr_kwargs["ref_model"] = None
    return trainer_cls(**tr_kwargs)


def extract_method_log_metrics(method: str, logs: Dict[str, Any]) -> Dict[str, Any]:
    """Extract method-specific telemetry fields from TRL ``on_log`` dicts for ``status_writer.py``."""
    out: Dict[str, Any] = {}
    if not isinstance(logs, dict):
        return out
    m = (method or "sft").strip().lower()

    def _finite(val: Any) -> Optional[float]:
        try:
            f = float(val)
            return f if (f == f and abs(f) != float("inf")) else None
        except (TypeError, ValueError):
            return None

    if m == "grpo":
        for key in ("reward", "rewards/mean", "reward_mean", "train/reward"):
            v = _finite(logs.get(key))
            if v is not None:
                out["grpoMeanReward"] = round(v, 4)
                break
        for key in ("rewards/code_execution_reward", "rewards/math_exact_reward", "pass_rate", "verifier_pass_rate"):
            v = _finite(logs.get(key))
            if v is not None:
                out["grpoPassRate"] = round(v, 4)
                break
        for key in ("kl", "kl_divergence", "train/kl", "objective/kl"):
            v = _finite(logs.get(key))
            if v is not None:
                out["grpoKlDivergence"] = round(v, 5)
                break
    elif m == "dpo":
        for key in ("rewards/margins", "dpo/rewards/margins", "reward_margin"):
            v = _finite(logs.get(key))
            if v is not None:
                out["dpoRewardMargin"] = round(v, 4)
                break
        for key in ("rewards/accuracies", "dpo/rewards/accuracies", "win_accuracy"):
            v = _finite(logs.get(key))
            if v is not None:
                out["dpoWinAccuracy"] = round(v, 4)
                break

    return out
