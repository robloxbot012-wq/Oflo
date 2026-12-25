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
import gc
import inspect
import math
import re
import sys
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


@dataclasses.dataclass
class WarmOptimizerSlot:
    """Holds optimizer & LR-scheduler state across DiLoCo rounds on a warm model.

    Reset cleanly whenever a model digest changes or after a ``fit_control`` rollback
    so stale momentum never pushes weights back toward a regressed basin.
    """

    optimizer: Any = None
    scheduler: Any = None
    state_dict: Optional[Dict[str, Any]] = None
    optimizer_name: str = ""
    global_step: int = 0
    model_digest: str = ""
    method: str = ""
    last_lr: Optional[float] = None
    reset_count: int = 0

    def reset(self, reason: str = "") -> None:
        del reason
        self.optimizer = None
        self.scheduler = None
        self.state_dict = None
        self.global_step = 0
        self.last_lr = None
        self.reset_count += 1

    def bind(
        self,
        *,
        optimizer: Any = None,
        scheduler: Any = None,
        model_digest: str = "",
        method: str = "",
        global_step: Optional[int] = None,
    ) -> None:
        if model_digest and self.model_digest and model_digest != self.model_digest:
            self.reset(reason="model_digest_changed")
        if method and self.method and method != self.method:
            self.reset(reason="method_changed")
        if model_digest:
            self.model_digest = str(model_digest)
        if method:
            self.method = str(method)
        if optimizer is not None:
            self.optimizer = optimizer
        if scheduler is not None:
            self.scheduler = scheduler
        if global_step is not None:
            self.global_step = max(0, int(global_step))

    def snapshot_state(self) -> Optional[Dict[str, Any]]:
        opt = self.optimizer
        if opt is None or not hasattr(opt, "state_dict"):
            return self.state_dict
        try:
            sd = opt.state_dict()
            self.state_dict = sd
            return sd
        except Exception:
            return self.state_dict

    def restore_into(self, optimizer: Any) -> bool:
        if optimizer is None:
            return False
        sd = self.state_dict
        if not sd or not hasattr(optimizer, "load_state_dict"):
            return False
        try:
            optimizer.load_state_dict(sd)
            self.optimizer = optimizer
            return True
        except Exception:
            return False


@dataclasses.dataclass(frozen=True)
class RoundScheduleSlice:
    """Global LR schedule slice for a single round (prevents per-round cosine collapse)."""

    round_num: int
    global_step_start: int
    steps_this_round: int
    total_horizon_steps: int
    warmup_steps_total: int
    lr_peak: float
    lr_end: float
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    train_on_responses_only: bool = True
    packing: bool = True
    grpo_beta: float = 0.04
    dpo_beta: float = 0.1

    @property
    def warmup_steps_remaining(self) -> int:
        return max(0, int(self.warmup_steps_total) - max(0, int(self.global_step_start)))

    def lr_at_global_step(self, global_step: int) -> float:
        g = max(0, int(global_step))
        peak = max(0.0, float(self.lr_peak))
        end = max(0.0, min(peak, float(self.lr_end)))
        warm = max(0, int(self.warmup_steps_total))
        horizon = max(warm + 1, int(self.total_horizon_steps))
        if warm > 0 and g < warm:
            return peak * float(g + 1) / float(warm)
        if g >= horizon:
            return end
        progress = float(g - warm) / float(max(1, horizon - warm))
        progress = max(0.0, min(1.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end + (peak - end) * cosine

    def to_recipe_dict(self) -> Dict[str, Any]:
        return {
            "learningRate": float(self.lr_peak),
            "learningRateEnd": float(self.lr_end),
            "weightDecay": float(self.weight_decay),
            "maxGradNorm": float(self.max_grad_norm),
            "trainOnResponsesOnly": bool(self.train_on_responses_only),
            "packing": bool(self.packing),
            "grpoBeta": float(self.grpo_beta),
            "dpoBeta": float(self.dpo_beta),
            "globalStepStart": int(self.global_step_start),
            "warmupStepsRemaining": int(self.warmup_steps_remaining),
            "totalHorizonSteps": int(self.total_horizon_steps),
        }


def build_round_lr_scheduler(
    optimizer: Any,
    schedule_slice: RoundScheduleSlice,
) -> Any:
    """Build a global-continuity cosine LambdaLR scheduler covering ``schedule_slice``.

    Unlike per-round TRL cosine reset (which collapses LR to 0 within small-step shards),
    every round computes its exact multiplier relative to ``global_step_start`` and
    ``total_horizon_steps``. Returns ``None`` if ``torch`` is unavailable.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as _torch

            torch_mod = _torch
        except Exception:
            return None
    if optimizer is None:
        return None
    peak = max(1e-12, float(schedule_slice.lr_peak))
    g0 = max(0, int(schedule_slice.global_step_start))

    def _lr_lambda(local_step: int) -> float:
        target = schedule_slice.lr_at_global_step(g0 + max(0, int(local_step)))
        return max(0.0, min(1.0, float(target) / peak))

    return torch_mod.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def apply_response_only_masking(
    trainer: Any,
    *,
    method: str = "sft",
    enabled: bool = True,
    instruction_part: str = "<|im_start|>user\n",
    response_part: str = "<|im_start|>assistant\n",
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Any, bool]:
    """Apply unified assistant-response-only label masking across SFT Server & Workers.

    Returns ``(trainer, applied_bool)``. Reverts safely if masking eliminates 100% of
    supervision tokens or if ``method != 'sft'``.
    """
    clean_method = str(method or "sft").strip().lower()
    if not enabled or clean_method != "sft" or trainer is None:
        return trainer, False

    def _emit(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    orig_train_ds = getattr(trainer, "train_dataset", None)
    orig_eval_ds = getattr(trainer, "eval_dataset", None)
    if orig_train_ds is None:
        return trainer, False

    try:
        from unsloth.chat_templates import train_on_responses_only

        masked_trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part,
            response_part=response_part,
        )
        ds_after = getattr(masked_trainer, "train_dataset", None)
        if ds_after is not None and len(ds_after) > 0:
            sample0 = ds_after[0]
            labels0 = sample0.get("labels") if isinstance(sample0, dict) else None
            if labels0 is not None and not any(int(x) != -100 for x in labels0):
                _emit("train_on_responses_only masked 100% of labels; reverting to full-sequence SFT.")
                masked_trainer.train_dataset = orig_train_ds
                if orig_eval_ds is not None:
                    masked_trainer.eval_dataset = orig_eval_ds
                return masked_trainer, False
        _emit(f"Enabled unified train_on_responses_only ({instruction_part!r} -> {response_part!r}).")
        return masked_trainer, True
    except Exception as exc:
        _emit(f"train_on_responses_only unavailable/skipped ({type(exc).__name__}: {exc}); keeping full-sequence SFT.")
        return trainer, False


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


OOM_SEQ_LEN_LADDER: Tuple[int, ...] = (2048, 1024, 512)
_OOM_ERROR_TOKENS: Tuple[str, ...] = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cuda_error_out_of_memory",
    "hip out of memory",
)


def resolve_base_model_config(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Resolve base model fields dynamically from config.json without Qwen4 hardcodes."""
    conf = cfg if isinstance(cfg, dict) else {}
    base_model_tag = str(
        conf.get("base_model_tag")
        or conf.get("baseModelTag")
        or conf.get("ollama_live_tag")
        or ""
    ).strip()
    ollama_live_tag = str(
        conf.get("ollama_live_tag")
        or base_model_tag
        or ""
    ).strip()
    base_model_digest = str(
        conf.get("baseModelDigest")
        or conf.get("base_model_digest")
        or ""
    ).strip()

    gguf_paths: List[str] = []
    raw_paths = conf.get("base_model_gguf_paths")
    if isinstance(raw_paths, (list, tuple)):
        gguf_paths.extend(str(p).strip() for p in raw_paths if str(p or "").strip())
    elif isinstance(raw_paths, str) and raw_paths.strip():
        gguf_paths.append(raw_paths.strip())
    if not gguf_paths:
        raw_shards = conf.get("base_gguf_shards")
        if isinstance(raw_shards, (list, tuple)):
            gguf_paths.extend(str(p).strip() for p in raw_shards if str(p or "").strip())
        single_shard = str(conf.get("local_gguf_shard1") or "").strip()
        if single_shard and single_shard not in gguf_paths:
            gguf_paths.insert(0, single_shard)

    base_model_hf_repo = str(
        conf.get("base_model_hf_repo")
        or conf.get("base_model")
        or conf.get("official_hf_model")
        or conf.get("fallback_gguf_repo")
        or ""
    ).strip()

    return {
        "base_model_tag": base_model_tag,
        "base_model_gguf_paths": gguf_paths,
        "base_model_hf_repo": base_model_hf_repo,
        "ollama_live_tag": ollama_live_tag,
        "base_model_digest": base_model_digest,
    }


def resolve_num_hidden_layers(model: Any, default: int = 40) -> int:
    """Safely read model.config.num_hidden_layers, falling back to default (40)."""
    if model is not None:
        m_cfg = getattr(model, "config", None)
        raw = getattr(m_cfg, "num_hidden_layers", None)
        if raw is not None:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    return max(1, int(default))


def is_oom_exception(exc: BaseException) -> bool:
    """Detect torch.cuda.OutOfMemoryError or CUDA OOM RuntimeError without hard-importing torch."""
    torch_mod = sys.modules.get("torch")
    oom_types: List[type] = []
    if torch_mod is not None:
        for path in (("cuda", "OutOfMemoryError"), ("OutOfMemoryError",)):
            cur: Any = torch_mod
            for part in path:
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if isinstance(cur, type) and issubclass(cur, BaseException):
                oom_types.append(cur)
    seen: set[int] = set()
    cur_exc: Optional[BaseException] = exc
    while cur_exc is not None and id(cur_exc) not in seen:
        seen.add(id(cur_exc))
        if oom_types and isinstance(cur_exc, tuple(oom_types)):
            return True
        msg = str(cur_exc).lower()
        cls_name = type(cur_exc).__name__.lower()
        if "outofmemory" in cls_name or any(tok in msg for tok in _OOM_ERROR_TOKENS):
            return True
        cur_exc = cur_exc.__cause__ or cur_exc.__context__
    return False


def clear_cuda_cache() -> None:
    """Reclaim Python objects and release cached CUDA memory blocks if torch is loaded."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return
    try:
        if cuda.is_available():
            cuda.empty_cache()
            if hasattr(cuda, "ipc_collect"):
                cuda.ipc_collect()
    except Exception:
        pass


def enable_gradient_checkpointing(model: Any) -> bool:
    """Turn on gradient checkpointing on the loaded model (safe no-op if unsupported)."""
    enabled = False
    if model is None:
        return False
    gc_fn = getattr(model, "gradient_checkpointing_enable", None)
    if callable(gc_fn):
        try:
            gc_fn()
            enabled = True
        except Exception:
            pass
    in_grad_fn = getattr(model, "enable_input_require_grads", None)
    if callable(in_grad_fn):
        try:
            in_grad_fn()
        except Exception:
            pass
    m_cfg = getattr(model, "config", None)
    if m_cfg is not None and hasattr(m_cfg, "use_cache"):
        try:
            m_cfg.use_cache = False
        except Exception:
            pass
    return enabled


def next_oom_stepdown(
    batch_size: int,
    max_seq_len: int,
    seq_ladder: Sequence[int] = OOM_SEQ_LEN_LADDER,
) -> Optional[Tuple[int, int]]:
    """Return the next smaller (batch_size, max_seq_len) step or None when floor is reached.

    Order: step batch_size down first (e.g. 2 -> 1), then step max_seq_len down
    along ``2048 -> 1024 -> 512``.
    """
    cur_bs = max(1, int(batch_size))
    cur_seq = max(1, int(max_seq_len))
    if cur_bs > 1:
        return max(1, cur_bs // 2), cur_seq
    sorted_ladder = sorted((int(x) for x in seq_ladder if int(x) > 0), reverse=True)
    for cand in sorted_ladder:
        if cand < cur_seq:
            return 1, cand
    return None


def run_with_oom_backoff(
    step_fn: Callable[[int, int], Any],
    *,
    batch_size: int,
    max_seq_len: int,
    model: Any = None,
    seq_ladder: Sequence[int] = OOM_SEQ_LEN_LADDER,
    on_stepdown: Optional[Callable[[int, int, BaseException], None]] = None,
    on_checkpoint: Optional[Callable[[int, int], None]] = None,
    cleanup_fn: Optional[Callable[[], Any]] = None,
) -> Tuple[Any, int, int, int]:
    """Execute an SFT/GRPO/DPO step with automatic CUDA OOM step-down ladder.

    On OOM: ``gc.collect()`` + ``torch.cuda.empty_cache()``, enables gradient checkpointing,
    steps down ``(batch_size, max_seq_len)`` (``bs 2 -> 1``, ``2048 -> 1024 -> 512``),
    invokes ``on_checkpoint`` so progress is preserved, and retries.
    Returns ``(result, final_batch_size, final_max_seq_len, oom_retries)``.
    """
    cur_bs = max(1, int(batch_size))
    cur_seq = max(1, int(max_seq_len))
    retries = 0
    while True:
        try:
            res = step_fn(cur_bs, cur_seq)
            return res, cur_bs, cur_seq, retries
        except Exception as exc:
            if not is_oom_exception(exc):
                raise
            clear_cuda_cache()
            if cleanup_fn is not None:
                cleanup_fn()
            nxt = next_oom_stepdown(cur_bs, cur_seq, seq_ladder=seq_ladder)
            if nxt is None:
                raise
            enable_gradient_checkpointing(model)
            cur_bs, cur_seq = nxt
            retries += 1
            if on_stepdown is not None:
                on_stepdown(cur_bs, cur_seq, exc)
            if on_checkpoint is not None:
                on_checkpoint(cur_bs, cur_seq)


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

    if model is None and arch_norm == "qwen4exp":
        return TargetModulePlan(
            target_modules=QWEN4_TARGET_REGEX,
            is_regex=True,
            target_parameters=[],
            discovered_hybrid=["linear_attn.out_proj", "mlp.shared_expert"],
            architecture_mode="qwen4_shared_expert",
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
    schedule_slice: Optional[RoundScheduleSlice] = None,
    lr_scheduler_type: Optional[str] = None,
    warmup_ratio: Optional[float] = None,
    max_grad_norm: Optional[float] = None,
    grpo_beta: Optional[float] = None,
    dpo_beta: Optional[float] = None,
    optimizers: Optional[Tuple[Any, Any]] = None,
) -> Tuple[TrainerDispatchPlan, Any, Any]:
    """Build signature-filtered config & trainer kwargs for ``sft``, ``grpo``, or ``dpo``."""
    clean_method = str(method or "sft").strip().lower()
    if clean_method not in VALID_METHODS:
        raise ValueError(f"Unsupported training method {method!r}; expected one of {VALID_METHODS}")

    config_cls, trainer_cls = _load_trl_classes(clean_method, trl_classes=trl_classes)

    eff_bs = max(1, int(batch_size if batch_size is not None else cfg.get("batch_size", 2)))
    eff_ga = max(1, int(grad_accum if grad_accum is not None else cfg.get("gradient_accumulation_steps", 4)))
    if schedule_slice is not None:
        eff_lr = float(
            learning_rate
            if learning_rate is not None
            else schedule_slice.lr_at_global_step(schedule_slice.global_step_start)
        )
        eff_wd = float(weight_decay if weight_decay is not None else schedule_slice.weight_decay)
        eff_max_grad = float(max_grad_norm if max_grad_norm is not None else schedule_slice.max_grad_norm)
        eff_sched_type = str(lr_scheduler_type or "constant")
        eff_warmup_ratio = 0.0 if warmup_ratio is None else float(warmup_ratio)
        eff_steps = max(1, int(max_steps if max_steps is not None else schedule_slice.steps_this_round))
    else:
        eff_lr = float(learning_rate if learning_rate is not None else cfg.get("learning_rate", 2e-5))
        eff_steps = max(1, int(max_steps if max_steps is not None else cfg.get("round_steps", 20)))
        eff_wd = float(weight_decay if weight_decay is not None else cfg.get("weight_decay", 0.01))
        eff_max_grad = float(max_grad_norm if max_grad_norm is not None else cfg.get("max_grad_norm", 1.0))
        eff_sched_type = str(lr_scheduler_type or cfg.get("lr_scheduler_type", "cosine"))
        eff_warmup_ratio = float(cfg.get("warmup_ratio", 0.08) if warmup_ratio is None else warmup_ratio)
    eff_seq = max(128, int(max_seq_len if max_seq_len is not None else cfg.get("max_seq_len", 1536)))

    common_cfg: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": eff_bs,
        "gradient_accumulation_steps": eff_ga,
        "learning_rate": eff_lr,
        "max_steps": eff_steps,
        "logging_steps": int(cfg.get("logging_steps", 1)),
        "optim": str(cfg.get("optim", "adamw_8bit")),
        "lr_scheduler_type": eff_sched_type,
        "warmup_ratio": eff_warmup_ratio,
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
    if schedule_slice is not None:
        common_cfg["warmup_steps"] = int(schedule_slice.warmup_steps_remaining)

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
        eff_grpo_beta = float(
            grpo_beta
            if grpo_beta is not None
            else (schedule_slice.grpo_beta if schedule_slice is not None else cfg.get("grpo_beta", 0.04))
        )
        max_prompt = int(cfg.get("grpo_max_prompt_length", min(512, eff_seq // 2)))
        max_comp = int(cfg.get("grpo_max_completion_length", min(512, eff_seq // 2)))

        desired_cfg = dict(common_cfg)
        desired_cfg.update(
            {
                "num_generations": num_gens,
                "max_prompt_length": max_prompt,
                "max_completion_length": max_comp,
                "beta": eff_grpo_beta,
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
        eff_dpo_beta = float(
            dpo_beta
            if dpo_beta is not None
            else (schedule_slice.dpo_beta if schedule_slice is not None else cfg.get("dpo_beta", 0.1))
        )
        dpo_loss = str(cfg.get("dpo_loss_type", "sigmoid"))
        max_prompt = int(cfg.get("dpo_max_prompt_length", min(768, eff_seq // 2)))

        desired_cfg = dict(common_cfg)
        desired_cfg.update(
            {
                "beta": eff_dpo_beta,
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
            "beta": eff_dpo_beta,
            "callbacks": list(callbacks or []),
        }

    if optimizers is not None:
        desired_trainer["optimizers"] = optimizers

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


# ---------------------------------------------------------------------------
# Tier-3 Wi-Fi Offload Helpers: DPO Implicit-Ref Scoring & Precomputed GRPO Rollouts
# ---------------------------------------------------------------------------
def _disable_peft_adapters_context(model: Any) -> Tuple[Any, bool]:
    """Return ``(context_manager, implicit_ref_used)`` for PEFT ``ref_model=None`` scoring."""
    import contextlib

    disable_cm = getattr(model, "disable_adapter", None)
    if callable(disable_cm):
        return disable_cm(), True

    disable_fn = getattr(model, "disable_adapters", None)
    enable_fn = getattr(model, "enable_adapters", None)
    if callable(disable_fn) and callable(enable_fn):
        @contextlib.contextmanager
        def _toggle():
            disable_fn()
            try:
                yield
            finally:
                enable_fn()

        return _toggle(), True

    return contextlib.nullcontext(), False


def _tokenize_prompt_and_response(
    tokenizer: Any,
    prompt: str,
    response: str,
    *,
    max_length: int,
) -> Tuple[List[int], int]:
    """Tokenize ``prompt`` and ``prompt + response``, returning ``(full_ids, prompt_len)``."""
    def _encode_ids(text: str) -> List[int]:
        if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
            try:
                ids = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(text)
            if isinstance(ids, dict) and "input_ids" in ids:
                ids = ids["input_ids"]
            return [int(x) for x in ids]
        out = tokenizer(text, add_special_tokens=False)
        ids = out["input_ids"] if isinstance(out, dict) else getattr(out, "input_ids", out)
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    prompt_ids = _encode_ids(prompt) if prompt else []
    resp_ids = _encode_ids(response) if response else []
    if not resp_ids:
        return [], 0

    cap = max(2, int(max_length))
    if len(prompt_ids) + len(resp_ids) > cap:
        # Preserve response tokens first, truncating excess prompt context from the left
        keep_resp = min(len(resp_ids), max(1, cap - 1))
        keep_prompt = max(0, cap - keep_resp)
        if keep_prompt > 0:
            prompt_ids = prompt_ids[-keep_prompt:]
        else:
            prompt_ids = []
        resp_ids = resp_ids[:keep_resp]

    full_ids = prompt_ids + resp_ids
    if len(full_ids) < 2:
        bos = getattr(tokenizer, "bos_token_id", None)
        pad = getattr(tokenizer, "pad_token_id", None)
        prefix_id = int(bos if bos is not None else (pad if pad is not None else 0))
        full_ids = [prefix_id] + full_ids
        prompt_len = len(prompt_ids) + 1
    else:
        prompt_len = len(prompt_ids)
    return full_ids, prompt_len


def _forward_sequence_logp_and_nll(
    model: Any,
    token_ids: Sequence[int],
    prompt_len: int,
    *,
    device: Any,
    torch_mod: Any,
) -> Tuple[float, float, int]:
    """Compute forward-only conditional log-prob sum and mean NLL over response tokens."""
    if len(token_ids) < 2:
        return 0.0, float("nan"), 0

    input_ids = torch_mod.tensor([list(token_ids)], dtype=torch_mod.long, device=device)
    attn_mask = torch_mod.ones_like(input_ids)
    try:
        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
    except TypeError:
        outputs = model(input_ids)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

    # Predict token t from logits at position t - 1
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = torch_mod.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)[0]

    # Response tokens start at index `prompt_len` in `input_ids`, which corresponds to
    # index `max(0, prompt_len - 1)` in `shift_labels` (when prompt_len > 0).
    start_idx = max(0, int(prompt_len) - 1) if int(prompt_len) > 0 else 0
    resp_log_probs = token_log_probs[start_idx:]
    resp_count = int(resp_log_probs.numel())
    if resp_count <= 0:
        return 0.0, float("nan"), 0

    logp_sum = float(resp_log_probs.sum().item())
    mean_nll = float((-resp_log_probs.mean()).item())
    return logp_sum, mean_nll, resp_count


def score_dpo_preference_batch(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Dict[str, Any]],
    *,
    beta: float = 0.1,
    max_length: int = 1536,
    min_margin: float = -2.0,
    filter_inverted: bool = True,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score DPO ``(prompt, chosen, rejected)`` preference pairs forward-only using PEFT implicit ``ref_model=None``.

    Computes exact staleness-invariant DPO reward margins by toggling ``model.disable_adapter()``
    for the frozen base reference without duplicating the base model in VRAM:
      ``margin = beta * [(log pi_theta(y_w|x) - log pi_ref(y_w|x)) - (log pi_theta(y_l|x) - log pi_ref(y_l|x))]``.
    """
    import torch

    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cpu")

    eff_beta = float(beta)
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()

    scored_items: List[Dict[str, Any]] = []
    kept_pairs: List[Dict[str, Any]] = []
    finite_margins: List[float] = []
    wins = 0
    implicit_ref_used = False

    try:
        with torch.no_grad():
            for idx, raw_pair in enumerate(pairs):
                if not isinstance(raw_pair, dict):
                    continue
                item_id = raw_pair.get("id") or raw_pair.get("prompt_hash") or f"dpo-{idx}"
                prompt = str(raw_pair.get("prompt") or "")
                chosen = str(raw_pair.get("chosen") or "")
                rejected = str(raw_pair.get("rejected") or "")

                if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
                    scored_items.append(
                        {
                            "index": idx,
                            "id": item_id,
                            "margin": 0.0,
                            "chosenLogp": None,
                            "rejectedLogp": None,
                            "refChosenLogp": None,
                            "refRejectedLogp": None,
                            "chosenNll": None,
                            "rejectedNll": None,
                            "keep": False,
                            "reason": "degenerate_pair",
                        }
                    )
                    continue

                chosen_ids, chosen_plen = _tokenize_prompt_and_response(
                    tokenizer, prompt, chosen, max_length=max_length
                )
                rejected_ids, rejected_plen = _tokenize_prompt_and_response(
                    tokenizer, prompt, rejected, max_length=max_length
                )
                if len(chosen_ids) < 2 or len(rejected_ids) < 2:
                    scored_items.append(
                        {
                            "index": idx,
                            "id": item_id,
                            "margin": 0.0,
                            "chosenLogp": None,
                            "rejectedLogp": None,
                            "refChosenLogp": None,
                            "refRejectedLogp": None,
                            "chosenNll": None,
                            "rejectedNll": None,
                            "keep": False,
                            "reason": "empty_tokenization",
                        }
                    )
                    continue

                pol_c_logp, pol_c_nll, _ = _forward_sequence_logp_and_nll(
                    model, chosen_ids, chosen_plen, device=device, torch_mod=torch
                )
                pol_r_logp, pol_r_nll, _ = _forward_sequence_logp_and_nll(
                    model, rejected_ids, rejected_plen, device=device, torch_mod=torch
                )

                ref_cm, used_implicit = _disable_peft_adapters_context(model)
                if used_implicit:
                    implicit_ref_used = True
                    with ref_cm:
                        ref_c_logp, _, _ = _forward_sequence_logp_and_nll(
                            model, chosen_ids, chosen_plen, device=device, torch_mod=torch
                        )
                        ref_r_logp, _, _ = _forward_sequence_logp_and_nll(
                            model, rejected_ids, rejected_plen, device=device, torch_mod=torch
                        )
                else:
                    ref_c_logp = 0.0
                    ref_r_logp = 0.0

                chosen_reward = eff_beta * (pol_c_logp - ref_c_logp)
                rejected_reward = eff_beta * (pol_r_logp - ref_r_logp)
                margin = chosen_reward - rejected_reward

                vals_finite = all(
                    math.isfinite(v)
                    for v in (pol_c_logp, pol_r_logp, pol_c_nll, pol_r_nll, ref_c_logp, ref_r_logp, margin)
                )
                if not vals_finite:
                    keep = False
                    reason = "non_finite"
                elif filter_inverted and margin < float(min_margin):
                    keep = False
                    reason = "below_min_margin"
                else:
                    keep = True
                    reason = "ok"

                if vals_finite:
                    finite_margins.append(margin)
                    if margin > 0.0:
                        wins += 1

                scored_items.append(
                    {
                        "index": idx,
                        "id": item_id,
                        "margin": round(margin, 6) if vals_finite else None,
                        "chosenReward": round(chosen_reward, 6) if vals_finite else None,
                        "rejectedReward": round(rejected_reward, 6) if vals_finite else None,
                        "chosenLogp": round(pol_c_logp, 6) if math.isfinite(pol_c_logp) else None,
                        "rejectedLogp": round(pol_r_logp, 6) if math.isfinite(pol_r_logp) else None,
                        "refChosenLogp": round(ref_c_logp, 6) if math.isfinite(ref_c_logp) else None,
                        "refRejectedLogp": round(ref_r_logp, 6) if math.isfinite(ref_r_logp) else None,
                        "chosenNll": round(pol_c_nll, 6) if math.isfinite(pol_c_nll) else None,
                        "rejectedNll": round(pol_r_nll, 6) if math.isfinite(pol_r_nll) else None,
                        "keep": keep,
                        "reason": reason,
                    }
                )
                if keep:
                    kept_pairs.append(dict(raw_pair))
    finally:
        if was_training and hasattr(model, "train") and callable(model.train):
            model.train()

    mean_margin = round(sum(finite_margins) / len(finite_margins), 6) if finite_margins else 0.0
    win_acc = round(float(wins) / float(len(finite_margins)), 4) if finite_margins else 0.0
    return {
        "itemCount": len(scored_items),
        "keptCount": len(kept_pairs),
        "filteredCount": len(scored_items) - len(kept_pairs),
        "meanMargin": mean_margin,
        "winAccuracy": win_acc,
        "implicitRefUsed": implicit_ref_used,
        "beta": eff_beta,
        "items": scored_items,
        "keptPairs": kept_pairs,
    }


def apply_precomputed_grpo_rollouts(
    train_rows: Sequence[Dict[str, Any]],
    precomputed_rollouts: Sequence[Dict[str, Any]],
    *,
    min_reward_std: float = 0.0,
    group_size: Optional[int] = None,
    drop_zero_variance: bool = False,
) -> Dict[str, Any]:
    """Attach Tier-3 precomputed GRPO completion rollouts & normalized group advantages to training rows.

    Returns enriched rows, group-advantage statistics, and a lookup ``rewardFunc`` compatible
    with ``TRL GRPOTrainer`` (falling back cleanly to ``grpo_rewards`` on cache misses).
    """
    # Unwrap either a raw list of rollout dicts or a list of workunit result envelopes
    flat_rollouts: List[Dict[str, Any]] = []
    for entry in precomputed_rollouts:
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("rollouts"), list):
            flat_rollouts.extend(r for r in entry["rollouts"] if isinstance(r, dict))
        elif isinstance(entry.get("result"), dict) and isinstance(entry["result"].get("rollouts"), list):
            flat_rollouts.extend(r for r in entry["result"]["rollouts"] if isinstance(r, dict))
        else:
            flat_rollouts.append(entry)

    by_id: Dict[str, Dict[str, Any]] = {}
    by_prompt: Dict[str, Dict[str, Any]] = {}
    by_index: Dict[int, Dict[str, Any]] = {}

    for r in flat_rollouts:
        rid = str(r.get("id") or r.get("prompt_hash") or "").strip()
        if rid:
            by_id[rid] = r
        rp = str(r.get("prompt") or "").strip()
        if rp:
            by_prompt[rp] = r
        if r.get("index") is not None:
            try:
                by_index[int(r["index"])] = r
            except (TypeError, ValueError):
                pass

    enriched_rows: List[Dict[str, Any]] = []
    reward_lookup: Dict[Tuple[str, str], float] = {}
    completion_only_lookup: Dict[str, float] = {}
    matched_count = 0
    unmatched_count = 0
    dropped_zero_var = 0
    all_rewards: List[float] = []

    for idx, raw_row in enumerate(train_rows):
        if not isinstance(raw_row, dict):
            continue
        row = dict(raw_row)
        row_id = str(row.get("id") or row.get("prompt_hash") or "").strip()
        row_prompt = str(row.get("prompt") or "").strip()

        matched: Optional[Dict[str, Any]] = None
        if row_id and row_id in by_id:
            matched = by_id[row_id]
        elif row_prompt and row_prompt in by_prompt:
            matched = by_prompt[row_prompt]
        elif idx in by_index:
            matched = by_index[idx]

        if matched is None:
            row.setdefault("rollout_source", "inline")
            enriched_rows.append(row)
            unmatched_count += 1
            continue

        raw_comps = matched.get("completions") or []
        completions: List[str] = []
        rewards: List[float] = []
        for item in raw_comps:
            if isinstance(item, dict):
                c_txt = str(item.get("completion") or item.get("response") or "")
                try:
                    r_val = float(item.get("reward", 0.0))
                except (TypeError, ValueError):
                    r_val = 0.0
                if not math.isfinite(r_val):
                    r_val = 0.0
                completions.append(c_txt)
                rewards.append(r_val)
            elif isinstance(item, str):
                completions.append(item)
                rewards.append(0.0)

        if group_size is not None and int(group_size) > 0:
            cap = int(group_size)
            completions = completions[:cap]
            rewards = rewards[:cap]

        if not completions:
            row.setdefault("rollout_source", "inline")
            enriched_rows.append(row)
            unmatched_count += 1
            continue

        mean_r = sum(rewards) / float(len(rewards))
        var_r = sum((rv - mean_r) ** 2 for rv in rewards) / float(len(rewards))
        std_r = math.sqrt(max(0.0, var_r))
        advantages = [(rv - mean_r) / (std_r + 1e-8) for rv in rewards]

        if drop_zero_variance and std_r <= float(min_reward_std):
            dropped_zero_var += 1
            continue

        for c_txt, r_val in zip(completions, rewards):
            reward_lookup[(row_prompt, c_txt)] = r_val
            completion_only_lookup[c_txt] = r_val
        all_rewards.extend(rewards)
        matched_count += 1

        row["precomputed_completions"] = completions
        row["precomputed_rewards"] = [round(rv, 6) for rv in rewards]
        row["precomputed_advantages"] = [round(av, 6) for av in advantages]
        row["precomputed_mean_reward"] = round(mean_r, 6)
        row["precomputed_reward_std"] = round(std_r, 6)
        row["rollout_source"] = "tier3_offload"
        enriched_rows.append(row)

    def precomputed_reward_func(
        completions: Sequence[Any],
        prompts: Optional[Sequence[Any]] = None,
        **_kwargs: Any,
    ) -> List[float]:
        out_scores: List[float] = []
        p_list = list(prompts) if prompts is not None else [""] * len(completions)
        for i, comp in enumerate(completions):
            c_str = comp[-1]["content"] if (isinstance(comp, list) and comp and isinstance(comp[-1], dict)) else str(comp)
            p_raw = p_list[i] if i < len(p_list) else ""
            p_str = str(p_raw or "").strip()
            if (p_str, c_str) in reward_lookup:
                out_scores.append(reward_lookup[(p_str, c_str)])
            elif c_str in completion_only_lookup:
                out_scores.append(completion_only_lookup[c_str])
            else:
                # Graceful fallback to format_compliance_reward on cache miss
                out_scores.append(grpo_rewards.format_compliance_reward([c_str])[0])
        return out_scores

    mean_reward = round(sum(all_rewards) / float(len(all_rewards)), 6) if all_rewards else 0.0
    return {
        "rows": enriched_rows,
        "matchedCount": matched_count,
        "unmatchedCount": unmatched_count,
        "droppedZeroVarianceCount": dropped_zero_var,
        "totalCompletions": len(all_rewards),
        "meanReward": mean_reward,
        "rewardLookup": reward_lookup,
        "rewardFunc": precomputed_reward_func,
    }
