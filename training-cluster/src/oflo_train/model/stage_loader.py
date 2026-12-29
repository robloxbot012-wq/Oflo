"""Selective direct-to-device HF stage loader, PEFT parity injection, and 512-token chunked CE."""

from __future__ import annotations

import copy
import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import peft
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, DynamicCache

from oflo_train.backends.base import DeviceBackend
from oflo_train.model.introspect import (
    ModelArchitectureSpec,
    build_meta_model_from_config,
    get_effective_text_config,
    resolve_dotted_module,
)
from oflo_train.model.strata_experts import (
    ExpertDiskLocator,
    MoELayerTopology,
    StrataExpertStore,
    StrataOffloadProxy,
    attach_strata_proxies_to_stage_layers,
    is_router_module,
    resolve_disk_key_with_renamings,
)
from oflo_train.schemas import ComputeDtype, LoraConfigSpec, QuantizationMode, StrataOffloadConfig
from oflo_train.transport.base import TensorTransport

try:
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )
    _CAUSAL_MASK_PARAMS = frozenset(inspect.signature(create_causal_mask).parameters.keys())
except ImportError:  # pragma: no cover - transformers 4.x fallback
    create_causal_mask = None
    create_sliding_window_causal_mask = None
    _CAUSAL_MASK_PARAMS = frozenset()

try:
    import bitsandbytes as _bnb
except ImportError:  # pragma: no cover - optional on CPU/MPS
    _bnb = None

_COMPUTE_DTYPE_MAP: dict[ComputeDtype, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def compute_dtype_to_torch(compute_dtype: ComputeDtype) -> torch.dtype:
    return _COMPUTE_DTYPE_MAP[compute_dtype]


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact 512-token chunked linear + FP32 cross-entropy avoiding full (N, V) logits allocation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden_flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels_flat: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        reduction: str,
        logit_softcap: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_tokens = int(labels_flat.shape[0])
        device = hidden_flat.device
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        valid_count = 0

        w_f32 = weight.detach().float()
        b_f32 = bias.detach().float() if bias is not None else None

        with torch.no_grad():
            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                y_chunk = labels_flat[start:end]
                mask = y_chunk != ignore_index
                if not bool(mask.any()):
                    continue
                x_valid = hidden_flat[start:end][mask].detach().float()
                y_valid = y_chunk[mask]
                logits = F.linear(x_valid, w_f32, b_f32)
                if logit_softcap is not None:
                    logits = logit_softcap * torch.tanh(logits / logit_softcap)
                total_loss = total_loss + F.cross_entropy(logits, y_valid, reduction="sum")
                valid_count += int(y_valid.numel())

        if reduction == "mean" and valid_count > 0:
            out_loss = total_loss / float(valid_count)
        else:
            out_loss = total_loss

        valid_tensor = torch.tensor(valid_count, dtype=torch.int64, device=device)
        ctx.save_for_backward(
            hidden_flat,
            weight,
            bias if bias is not None else torch.empty(0, device=device),
            labels_flat,
        )
        ctx.has_bias = bias is not None
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.logit_softcap = logit_softcap
        ctx.valid_count = valid_count
        return out_loss, valid_tensor

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_loss: torch.Tensor,
        _grad_valid: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        hidden_flat, weight, saved_bias, labels_flat = ctx.saved_tensors
        bias = saved_bias if ctx.has_bias else None
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        reduction: str = ctx.reduction
        logit_softcap: float | None = ctx.logit_softcap
        valid_count: int = ctx.valid_count

        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        dx = torch.zeros_like(hidden_flat) if need_dx else None
        dw_f32 = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if need_dw else None
        db_f32 = torch.zeros(bias.shape, dtype=torch.float32, device=bias.device) if (need_db and bias is not None) else None

        if valid_count == 0:
            return (
                dx,
                dw_f32.to(weight.dtype) if dw_f32 is not None else None,
                db_f32.to(bias.dtype) if (db_f32 is not None and bias is not None) else None,
                None,
                None,
                None,
                None,
                None,
            )

        scale = grad_loss.detach().float()
        if reduction == "mean":
            scale = scale / float(valid_count)

        w_f32 = weight.detach().float()
        b_f32 = bias.detach().float() if bias is not None else None
        total_tokens = int(labels_flat.shape[0])

        with torch.no_grad():
            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                y_chunk = labels_flat[start:end]
                mask = y_chunk != ignore_index
                if not bool(mask.any()):
                    continue
                x_valid = hidden_flat[start:end][mask].detach().float()
                y_valid = y_chunk[mask]

                raw_logits = F.linear(x_valid, w_f32, b_f32)
                if logit_softcap is not None:
                    tanh_val = torch.tanh(raw_logits / logit_softcap)
                    logits = logit_softcap * tanh_val
                else:
                    tanh_val = None
                    logits = raw_logits

                probs = torch.softmax(logits, dim=-1)
                probs.scatter_add_(
                    -1,
                    y_valid.unsqueeze(-1),
                    torch.full((y_valid.shape[0], 1), -1.0, dtype=torch.float32, device=probs.device),
                )
                d_logits = probs * scale
                if tanh_val is not None:
                    d_logits = d_logits * (1.0 - tanh_val * tanh_val)

                if dx is not None:
                    dx_valid = d_logits.matmul(w_f32).to(hidden_flat.dtype)
                    dx_slice = dx[start:end]
                    dx_slice[mask] = dx_valid
                if dw_f32 is not None:
                    dw_f32.addmm_(d_logits.T, x_valid)
                if db_f32 is not None:
                    db_f32.add_(d_logits.sum(dim=0))

        return (
            dx,
            dw_f32.to(weight.dtype) if dw_f32 is not None else None,
            db_f32.to(bias.dtype) if (db_f32 is not None and bias is not None) else None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 512,
    ignore_index: int = -100,
    reduction: str = "sum",
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute exact FP32 cross-entropy over `(..., H)` hidden states in `chunk_size`-token slices."""
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
    labels_flat = labels.reshape(-1).contiguous()
    loss, valid_t = _ChunkedLinearCrossEntropyFn.apply(
        hidden_flat,
        weight,
        bias,
        labels_flat,
        int(chunk_size),
        int(ignore_index),
        reduction,
        logit_softcap,
    )
    return loss, int(valid_t.item())


def chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
    reduction: str = "sum",
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute shifted causal LM cross-entropy in 512-token chunks without materializing full logits."""
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            f"Expected hidden_states (B, S, H) and labels (B, S), got {hidden_states.shape} and {labels.shape}."
        )
    if hidden_states.shape[1] < 2:
        return torch.zeros((), dtype=torch.float32, device=hidden_states.device), 0

    shift_hidden = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Fast exact custom-autograd path for plain nn.Linear lm_head
    if type(lm_head) is nn.Linear:
        return chunked_linear_cross_entropy(
            shift_hidden,
            lm_head.weight,
            shift_labels,
            bias=lm_head.bias,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            reduction=reduction,
            logit_softcap=logit_softcap,
        )

    # Fallback for PEFT-adapted or quantized lm_head using activation-checkpointed chunks
    flat_h = shift_hidden.reshape(-1, shift_hidden.shape[-1])
    flat_y = shift_labels.reshape(-1)
    total_tokens = int(flat_y.shape[0])
    total_loss = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    valid_count = 0

    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        y_chunk = flat_y[start:end]
        mask = y_chunk != ignore_index
        if not bool(mask.any()):
            continue
        h_valid = flat_h[start:end][mask]
        y_valid = y_chunk[mask]
        valid_count += int(y_valid.numel())

        def _chunk_ce(h_in: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h_in).float()
            if logit_softcap is not None:
                logits = logit_softcap * torch.tanh(logits / logit_softcap)
            return F.cross_entropy(logits, y_in, reduction="sum")

        if torch.is_grad_enabled() and h_valid.requires_grad:
            chunk_loss = grad_checkpoint(_chunk_ce, h_valid, y_valid, use_reentrant=False)
        else:
            chunk_loss = _chunk_ce(h_valid, y_valid)
        total_loss = total_loss + chunk_loss

    if reduction == "mean" and valid_count > 0:
        return total_loss / float(valid_count), valid_count
    return total_loss, valid_count


def chunked_token_logprobs(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    *,
    chunk_size: int = 512,
    temperature: float = 1.0,
    logit_softcap: float | None = None,
) -> torch.Tensor:
    """Compute exact differentiable per-token log-probs `(B, S-1)` in 512-token chunks (for DPO/GRPO)."""
    if hidden_states.ndim != 3 or target_ids.ndim != 2:
        raise ValueError(
            f"Expected hidden_states (B, S, H) and target_ids (B, S), got {hidden_states.shape} and {target_ids.shape}."
        )
    bsz, seq_len, hidden_dim = hidden_states.shape
    if seq_len < 2:
        return torch.empty((bsz, 0), dtype=torch.float32, device=hidden_states.device)

    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_dim)
    shift_ids = target_ids[:, 1:].reshape(-1)
    inv_temp = 1.0 / max(1e-6, float(temperature))

    out_chunks: list[torch.Tensor] = []
    n_tok = int(shift_ids.shape[0])
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_chunk = shift_h[start:end]
        id_chunk = shift_ids[start:end]

        def _chunk_logp(h_in: torch.Tensor, ids_in: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h_in).float()
            if logit_softcap is not None:
                logits = logit_softcap * torch.tanh(logits / logit_softcap)
            if inv_temp != 1.0:
                logits = logits * inv_temp
            log_probs = F.log_softmax(logits, dim=-1)
            return log_probs.gather(-1, ids_in.unsqueeze(-1)).squeeze(-1)

        if torch.is_grad_enabled() and h_chunk.requires_grad:
            out_chunks.append(grad_checkpoint(_chunk_logp, h_chunk, id_chunk, use_reentrant=False))
        else:
            out_chunks.append(_chunk_logp(h_chunk, id_chunk))

    return torch.cat(out_chunks, dim=0).view(bsz, seq_len - 1)


class StageLocalDynamicCache(DynamicCache):
    """DynamicCache whose default seq_length tracks `first_layer_idx` for non-zero pipeline stages."""

    def __init__(self, config: Any | None = None, *, first_layer_idx: int = 0) -> None:
        super().__init__(config=config)
        self._first_layer_idx = int(first_layer_idx)

    def get_seq_length(self, layer_idx: int | None = None) -> int:
        idx = self._first_layer_idx if layer_idx is None else layer_idx
        return super().get_seq_length(idx)

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0) -> tuple[int, int]:
        # In transformers 5.x, create_causal_mask passes layer_idx=0 even on stage s > 0.
        effective_idx = self._first_layer_idx if layer_idx < self._first_layer_idx else layer_idx
        return super().get_mask_sizes(cache_position, effective_idx)


@dataclass
class StageForwardOutput:
    """Output of a single PipelineStageModule forward pass."""

    hidden_states: torch.Tensor
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    valid_tokens: int = 0
    past_key_values: Any | None = None


def build_peft_lora_config(
    lora_spec: LoraConfigSpec,
    *,
    default_target_modules: list[str] | None = None,
) -> peft.LoraConfig:
    """Convert frozen `LoraConfigSpec` to official `peft.LoraConfig`."""
    targets = list(lora_spec.target_modules)
    if default_target_modules:
        available = set(default_target_modules)
        matched = [t for t in targets if t in available]
        targets = matched if matched else list(default_target_modules)
    return peft.LoraConfig(
        r=int(lora_spec.r),
        lora_alpha=int(lora_spec.alpha),
        lora_dropout=float(lora_spec.dropout),
        use_rslora=bool(lora_spec.use_rslora),
        target_modules=targets,
        bias=lora_spec.bias,
        task_type="CAUSAL_LM",
    )


class _StageBackbone(nn.Module):
    """Container holding only this stage's embedding/layers(ModuleDict)/rotary/norm submodules."""

    def __init__(self) -> None:
        super().__init__()


class PipelineStageModule(nn.Module):
    """Zero-monkey-patch HuggingFace pipeline stage preserving exact 1-GPU PEFT parameter names."""

    def __init__(
        self,
        spec: ModelArchitectureSpec,
        *,
        stage_index: int,
        num_stages: int,
        layer_start: int,
        layer_end: int,
        backbone: _StageBackbone,
        lm_head: nn.Module | None,
        device: torch.device,
        compute_dtype: ComputeDtype,
        quantization_mode: QuantizationMode,
        grad_checkpointing: bool = False,
        adapter_name: str = "default",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.stage_index = int(stage_index)
        self.num_stages = int(num_stages)
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.is_first_stage = self.stage_index == 0
        self.is_last_stage = self.stage_index == self.num_stages - 1
        self.device = device
        self.compute_dtype = compute_dtype
        self.torch_dtype = compute_dtype_to_torch(compute_dtype)
        self.quantization_mode = quantization_mode
        self.gradient_checkpointing = bool(grad_checkpointing)
        self.adapter_name = adapter_name
        self.lora_injected = False
        self.strata_store: StrataExpertStore | None = None
        self.strata_proxies: list[StrataOffloadProxy] = []

        # Preserve EXACT top-level HF attribute names (including nested VLM paths like `model.language_model`)
        parts = spec.backbone_attr.split(".")
        if len(parts) == 1:
            setattr(self, parts[0], backbone)
        else:
            parent: nn.Module = self
            for part in parts[:-1]:
                child = getattr(parent, part, None)
                if not isinstance(child, nn.Module):
                    child = _StageBackbone()
                    setattr(parent, part, child)
                parent = child
            setattr(parent, parts[-1], backbone)
        if lm_head is not None:
            setattr(self, spec.lm_head_attr, lm_head)

    @property
    def backbone(self) -> nn.Module:
        mod = resolve_dotted_module(self, self.spec.backbone_attr)
        if mod is None:
            raise AttributeError(f"Backbone '{self.spec.backbone_attr}' not attached on stage")
        return mod

    @property
    def layers_dict(self) -> nn.ModuleDict:
        return getattr(self.backbone, self.spec.layers_attr)

    @property
    def lm_head_module(self) -> nn.Module | None:
        return getattr(self, self.spec.lm_head_attr, None)

    @property
    def embed_module(self) -> nn.Module | None:
        return getattr(self.backbone, self.spec.embed_attr, None)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def create_kv_cache(self) -> StageLocalDynamicCache:
        """Create a stage-local DynamicCache for pipelined GRPO decode waves."""
        return StageLocalDynamicCache(
            config=get_effective_text_config(self.spec.config),
            first_layer_idx=self.layer_start,
        )

    def inject_lora(self, lora_spec: LoraConfigSpec) -> None:
        """Inject official PEFT LoRA adapters directly into this stage while keeping 1-GPU key names."""
        peft_cfg = build_peft_lora_config(
            lora_spec,
            default_target_modules=self.spec.linear_target_modules,
        )
        # Freeze all base weights before injecting LoRA
        for p in self.parameters():
            p.requires_grad_(False)
        peft.inject_adapter_in_model(peft_cfg, self, adapter_name=self.adapter_name)
        for name, p in self.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
        self.lora_injected = True

    @contextmanager
    def disable_adapters(self) -> Iterator[None]:
        """Temporarily disable all LoRA adapters in-place (zero VRAM overhead for DPO/GRPO ref sweeps)."""
        tuner_layers: list[tuple[Any, bool]] = []
        for mod in self.modules():
            if hasattr(mod, "enable_adapters") and hasattr(mod, "disable_adapters"):
                was_disabled = bool(getattr(mod, "disable_adapters", False))
                tuner_layers.append((mod, was_disabled))
                mod.enable_adapters(False)
        proxy_prev = [(p, p.adapters_disabled) for p in self.strata_proxies]
        for p, _ in proxy_prev:
            p.adapters_disabled = True
        try:
            yield
        finally:
            for mod, was_disabled in tuner_layers:
                mod.enable_adapters(not was_disabled)
            for p, prev in proxy_prev:
                p.adapters_disabled = prev

    def release_strata_gpu(self) -> None:
        if self.strata_store is not None:
            self.strata_store.release_all_gpu()

    def close_strata(self) -> None:
        if self.strata_store is not None:
            self.strata_store.close()

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Deterministic list of trainable parameters on this stage."""
        return [p for _, p in sorted(self.named_parameters()) if p.requires_grad]

    def global_grad_norm_sq_local(self) -> float:
        """Exact IEEE-754 FP64 sum of squared gradients across GPU dense LoRA + CPU routed LoRA."""
        total = 0.0
        for p in self.trainable_parameters():
            if p.grad is not None:
                total += float(p.grad.detach().double().pow(2).sum().item())
        if self.strata_store is not None and self.strata_store.lora_bank is not None:
            total += self.strata_store.lora_bank.grad_norm_sq_f64()
        return total

    def scale_all_grads(self, coef: float) -> None:
        """Scale gradients across BOTH GPU trainable params and CPU routed-expert LoRA bank."""
        for p in self.trainable_parameters():
            if p.grad is not None:
                p.grad.mul_(coef)
        if self.strata_store is not None and self.strata_store.lora_bank is not None:
            self.strata_store.lora_bank.scale_grads_(coef)

    def adapter_state_dict(
        self,
        *,
        canonical_peft_keys: bool = True,
        detach_cpu: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Extract this stage's LoRA adapter tensors using exact 1-GPU PEFT key names."""
        out: dict[str, torch.Tensor] = {}
        adapter_seg = f".{self.adapter_name}."
        for name, param in sorted(self.named_parameters()):
            if not param.requires_grad and "lora_" not in name:
                continue
            key = name
            if canonical_peft_keys:
                key = key.replace(adapter_seg, ".")
                if not key.startswith("base_model.model."):
                    key = f"base_model.model.{key}"
            tensor = param.detach().cpu().clone() if detach_cpu else param.detach().clone()
            out[key] = tensor
        if self.strata_store is not None and self.strata_store.lora_bank is not None:
            if self.strata_store.sparse_optimizer is not None:
                self.strata_store.sparse_optimizer.flush_lazy_weight_decay()
            routed_sd = self.strata_store.lora_bank.export_state_dict(
                canonical_peft_keys=canonical_peft_keys
            )
            out.update(routed_sd)
        return out

    def load_adapter_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        strict: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Load canonical (`base_model.model.*.lora_A.weight`) or local adapter tensors into this stage."""
        adapter_seg = f".{self.adapter_name}."
        local_params = dict(self.named_parameters())
        canonical_to_local: dict[str, str] = {}
        for local_name in local_params:
            if "lora_" in local_name or local_params[local_name].requires_grad:
                stripped = local_name.replace(adapter_seg, ".")
                canonical_to_local[local_name] = local_name
                canonical_to_local[stripped] = local_name
                canonical_to_local[f"base_model.model.{stripped}"] = local_name

        routed_loaded_keys: set[str] = set()
        if self.strata_store is not None and self.strata_store.lora_bank is not None:
            routed_sd = {k: v for k, v in state_dict.items() if k not in canonical_to_local}
            if routed_sd:
                n_routed = self.strata_store.lora_bank.load_state_dict(routed_sd)
                if n_routed > 0:
                    routed_loaded_keys = set(routed_sd.keys())

        loaded: set[str] = set()
        unexpected: list[str] = []
        with torch.no_grad():
            for incoming_key, tensor in state_dict.items():
                target_name = canonical_to_local.get(incoming_key)
                if target_name is None:
                    if incoming_key not in routed_loaded_keys:
                        unexpected.append(incoming_key)
                    continue
                param = local_params[target_name]
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded.add(target_name)

        expected = {
            k for k, p in local_params.items() if "lora_" in k or p.requires_grad
        }
        missing = sorted(expected - loaded)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Adapter state_dict mismatch on stage {self.stage_index}: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        return missing, unexpected

    def sync_tied_embedding_grads(
        self,
        transport: TensorTransport,
        *,
        step_id: int,
    ) -> bool:
        """Sum gradients between Stage 0 `embed_tokens` and Stage P-1 `lm_head` if tied & trainable."""
        if not self.spec.tie_word_embeddings or self.num_stages <= 1:
            return False

        # Determine if tied weights actually carry gradients on either endpoint
        local_has_grad = 0.0
        tied_param: nn.Parameter | None = None
        if self.is_first_stage and self.embed_module is not None:
            w = getattr(self.embed_module, "weight", None)
            if isinstance(w, nn.Parameter) and w.requires_grad and w.grad is not None:
                local_has_grad = 1.0
                tied_param = w
        elif self.is_last_stage and self.lm_head_module is not None:
            w = getattr(self.lm_head_module, "weight", None)
            if isinstance(w, nn.Parameter) and w.requires_grad and w.grad is not None:
                local_has_grad = 1.0
                tied_param = w

        any_grad = transport.allreduce_scalar_f64(
            local_has_grad,
            op="max",
            step_id=step_id,
            tag="tied_emb_has_grad",
        )
        if any_grad <= 0.0:
            return False

        last_rank = self.num_stages - 1
        if self.is_last_stage and tied_param is not None:
            grad_to_send = (
                tied_param.grad.detach().float()
                if tied_param.grad is not None
                else torch.zeros_like(tied_param, dtype=torch.float32)
            )
            transport.send_tensor(
                0,
                grad_to_send,
                tag="tied_emb_grad_to_0",
                step_id=step_id,
                channel="COLL",
                codec="fp32_raw",
            )
            summed = transport.recv_tensor(
                0,
                tag="tied_emb_grad_sum",
                step_id=step_id,
                channel="COLL",
                device=tied_param.device,
                dtype=tied_param.dtype,
            )
            tied_param.grad = summed
            return True

        if self.is_first_stage and tied_param is not None:
            remote_grad = transport.recv_tensor(
                last_rank,
                tag="tied_emb_grad_to_0",
                step_id=step_id,
                channel="COLL",
                device=tied_param.device,
                dtype=torch.float32,
            )
            local_grad = (
                tied_param.grad.detach().float()
                if tied_param.grad is not None
                else torch.zeros_like(tied_param, dtype=torch.float32)
            )
            summed_f32 = local_grad + remote_grad
            tied_param.grad = summed_f32.to(tied_param.dtype)
            transport.send_tensor(
                last_rank,
                summed_f32,
                tag="tied_emb_grad_sum",
                step_id=step_id,
                channel="COLL",
                codec="fp32_raw",
            )
            return True

        return False

    def _prepare_masks(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any | None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None] | None:
        # 4D pre-built additive mask (e.g., packed block-diagonal SFT mask)
        if attention_mask is not None and attention_mask.ndim == 4:
            mask_4d = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if self.spec.hybrid_layer_types is not None:
                return {
                    "full_attention": mask_4d,
                    "sliding_attention": mask_4d,
                }
            return mask_4d

        if create_causal_mask is None:
            return attention_mask

        mask_kwargs: dict[str, Any] = {
            "config": get_effective_text_config(self.spec.config),
            "inputs_embeds": hidden_states,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        # transformers >=5.20 renamed `past_key_values` -> `cache` in create_causal_mask
        if "cache" in _CAUSAL_MASK_PARAMS:
            mask_kwargs["cache"] = past_key_values
        elif "past_key_values" in _CAUSAL_MASK_PARAMS:
            mask_kwargs["past_key_values"] = past_key_values
        if "cache_position" in _CAUSAL_MASK_PARAMS:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            mask_kwargs["cache_position"] = (
                torch.arange(hidden_states.shape[1], device=hidden_states.device, dtype=torch.long) + past_seen
            )
        if self.spec.hybrid_layer_types is not None:
            full_mask = create_causal_mask(**mask_kwargs)
            masks: dict[str, torch.Tensor | None] = {"full_attention": full_mask}
            if (
                "sliding_attention" in self.spec.hybrid_layer_types
                and create_sliding_window_causal_mask is not None
                and getattr(get_effective_text_config(self.spec.config), "sliding_window", None) is not None
            ):
                masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            if "chunked_attention" in self.spec.hybrid_layer_types:
                try:
                    from transformers.masking_utils import create_chunked_causal_mask

                    masks["chunked_attention"] = create_chunked_causal_mask(**mask_kwargs)
                except Exception:
                    masks["chunked_attention"] = full_mask
            return masks
        return create_causal_mask(**mask_kwargs)

    def _compute_rotary_embeddings(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for attr in self.spec.rotary_attrs:
            rot = getattr(self.backbone, attr, None)
            if rot is not None:
                out[attr] = rot(hidden_states, position_ids=position_ids)
        return out

    def _run_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        *,
        prepared_mask: torch.Tensor | dict[str, torch.Tensor | None] | None,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        rotary_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
        past_key_values: Any | None,
        use_cache: bool,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        call_spec = self.spec.layer_call_spec
        kwargs: dict[str, Any] = {}

        if call_spec.accepts_attention_mask:
            if call_spec.dict_attention_mask:
                kwargs["attention_mask"] = (
                    prepared_mask if isinstance(prepared_mask, dict) else {"full_attention": prepared_mask}
                )
            elif isinstance(prepared_mask, dict):
                ltype = (
                    self.spec.hybrid_layer_types[layer_idx]
                    if self.spec.hybrid_layer_types is not None
                    else "full_attention"
                )
                kwargs["attention_mask"] = prepared_mask.get(ltype, prepared_mask.get("full_attention"))
            else:
                kwargs["attention_mask"] = prepared_mask

        if call_spec.accepts_position_ids:
            kwargs["position_ids"] = position_ids
        if call_spec.accepts_cache_position:
            kwargs["cache_position"] = cache_position
        if call_spec.accepts_use_cache:
            kwargs["use_cache"] = use_cache
        if call_spec.cache_kwarg is not None:
            kwargs[call_spec.cache_kwarg] = past_key_values
        if call_spec.accepts_input_ids and input_ids is not None:
            kwargs["input_ids"] = input_ids
        if call_spec.accepts_position_embeddings and rotary_map:
            if call_spec.dict_position_embeddings:
                kwargs["position_embeddings"] = rotary_map
            elif (
                self.spec.hybrid_layer_types is not None
                and self.spec.hybrid_layer_types[layer_idx] == "sliding_attention"
                and "rotary_emb_local" in rotary_map
            ):
                kwargs["position_embeddings"] = rotary_map["rotary_emb_local"]
            elif "rotary_emb" in rotary_map:
                kwargs["position_embeddings"] = rotary_map["rotary_emb"]

        out = layer(hidden_states, **kwargs)
        if isinstance(out, tuple):
            return out[0]
        return out

    def forward(
        self,
        hidden_states: torch.Tensor | None = None,
        *,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        use_cache: bool = False,
        return_logits: bool = False,
        labels: torch.Tensor | None = None,
        chunk_size: int = 512,
        loss_reduction: str = "sum",
    ) -> StageForwardOutput:
        if self.is_first_stage:
            if hidden_states is None:
                if input_ids is None:
                    raise ValueError("Stage 0 requires either `input_ids` or `hidden_states`.")
                embed_mod = self.embed_module
                assert embed_mod is not None
                hidden_states = embed_mod(input_ids)
                if self.spec.embed_scale is not None:
                    hidden_states = hidden_states * self.spec.embed_scale
                if self.spec.pos_embed_attr is not None:
                    pos_mod = getattr(self.backbone, self.spec.pos_embed_attr)
                    if position_ids is None:
                        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
                        pos_for_embed = (
                            torch.arange(hidden_states.shape[1], device=hidden_states.device) + past_seen
                        ).unsqueeze(0)
                    else:
                        pos_for_embed = position_ids
                    hidden_states = hidden_states + pos_mod(pos_for_embed)
                if self.spec.emb_dropout_attr is not None:
                    drop_mod = getattr(self.backbone, self.spec.emb_dropout_attr)
                    hidden_states = drop_mod(hidden_states)
        else:
            if hidden_states is None:
                raise ValueError(f"Stage {self.stage_index} requires `hidden_states`.")

        bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0

        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=hidden_states.device, dtype=torch.long) + past_seen
            ).unsqueeze(0).expand(bsz, -1)
        else:
            position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)

        cache_position = (
            torch.arange(seq_len, device=hidden_states.device, dtype=torch.long) + past_seen
        )

        if attention_mask is not None:
            attention_mask = attention_mask.to(device=hidden_states.device)

        prepared_mask = self._prepare_masks(
            hidden_states,
            attention_mask,
            position_ids,
            past_key_values,
        )
        rotary_map = self._compute_rotary_embeddings(hidden_states, position_ids)

        layers = self.layers_dict
        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not use_cache
        )

        for idx in range(self.layer_start, self.layer_end):
            layer = layers[str(idx)]
            if (
                self.strata_store is not None
                and self.spec.has_hash_moe
                and input_ids is not None
                and (idx + 1) < self.layer_end
            ):
                nxt_layer = layers[str(idx + 1)]
                for _, child_m in nxt_layer.named_modules():
                    tid2eid = getattr(child_m, "tid2eid", None)
                    if isinstance(tid2eid, torch.Tensor):
                        self.strata_store.prefetch_hash_moe_forward(idx + 1, input_ids, tid2eid)
                        break

            if use_ckpt:
                # PyTorch checkpoint requires at least one tensor input with requires_grad=True
                if not hidden_states.requires_grad:
                    hidden_states = hidden_states.detach().requires_grad_(True)

                def _ckpt_fn(
                    h_in: torch.Tensor,
                    _layer: nn.Module = layer,
                    _idx: int = idx,
                ) -> torch.Tensor:
                    return self._run_layer(
                        _layer,
                        _idx,
                        h_in,
                        prepared_mask=prepared_mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        rotary_map=rotary_map,
                        past_key_values=None,
                        use_cache=False,
                        input_ids=input_ids,
                    )

                hidden_states = grad_checkpoint(_ckpt_fn, hidden_states, use_reentrant=False)
            else:
                hidden_states = self._run_layer(
                    layer,
                    idx,
                    hidden_states,
                    prepared_mask=prepared_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    rotary_map=rotary_map,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    input_ids=input_ids,
                )

        logits: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        valid_tokens = 0

        if self.is_last_stage:
            if self.spec.norm_attr is not None:
                norm_mod = getattr(self.backbone, self.spec.norm_attr)
                hidden_states = norm_mod(hidden_states)

            lm_head = self.lm_head_module
            if labels is not None and lm_head is not None:
                loss, valid_tokens = chunked_causal_lm_loss(
                    hidden_states,
                    lm_head,
                    labels.to(device=hidden_states.device),
                    chunk_size=chunk_size,
                    reduction=loss_reduction,
                    logit_softcap=self.spec.logit_softcap,
                )
            if return_logits and lm_head is not None:
                logits = lm_head(hidden_states)
                if self.spec.logit_softcap is not None:
                    logits = self.spec.logit_softcap * torch.tanh(logits / self.spec.logit_softcap)

        return StageForwardOutput(
            hidden_states=hidden_states,
            logits=logits,
            loss=loss,
            valid_tokens=valid_tokens,
            past_key_values=past_key_values if use_cache else None,
        )


def _quantize_decoder_linears_nf4(
    layers_dict: nn.ModuleDict,
    weight_lookup: dict[str, torch.Tensor],
    *,
    layers_prefix: str,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> set[str]:
    """Replace decoder-layer nn.Linear modules with bitsandbytes Linear4bit NF4 directly on `device`."""
    if _bnb is None:
        raise RuntimeError("NF4 quantization requested but bitsandbytes is not installed.")
    consumed_keys: set[str] = set()

    for layer_key, layer_mod in layers_dict.items():
        # Collect parent/child linear replacements first to avoid mutating while iterating
        targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
        for sub_name, sub_mod in layer_mod.named_modules():
            if type(sub_mod) is nn.Linear:
                if is_router_module(sub_name, sub_mod, sub_mod.in_features):
                    continue
                parts = sub_name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = layer_mod.get_submodule(parts[0])
                    attr = parts[1]
                else:
                    parent = layer_mod
                    attr = parts[0]
                full_prefix = f"{layers_prefix}.{layer_key}.{sub_name}"
                targets.append((parent, attr, full_prefix, sub_mod))

        for parent, attr, full_prefix, lin in targets:
            w_key = f"{full_prefix}.weight"
            b_key = f"{full_prefix}.bias"
            w_tensor = weight_lookup.get(w_key)
            if w_tensor is None:
                continue
            has_bias = lin.bias is not None and b_key in weight_lookup
            q_lin = _bnb.nn.Linear4bit(
                lin.in_features,
                lin.out_features,
                bias=has_bias,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )
            q_lin.weight = _bnb.nn.Params4bit(
                w_tensor.detach().to(device="cpu", dtype=torch.float16).contiguous(),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            ).to(device)
            consumed_keys.add(w_key)
            if has_bias:
                q_lin.bias = nn.Parameter(
                    weight_lookup[b_key].detach().to(device=device, dtype=compute_dtype),
                    requires_grad=False,
                )
                consumed_keys.add(b_key)
            setattr(parent, attr, q_lin)

    return consumed_keys


def _load_selective_safetensors_keys(
    spec: ModelArchitectureSpec,
    owned_keys: set[str],
    *,
    fallback_tied_lm_head: bool,
) -> dict[str, torch.Tensor]:
    """Open ONLY the safetensors shards containing `owned_keys` and read them onto CPU."""
    if spec.model_dir is None or not spec.safetensors_weight_map:
        return {}

    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for target_key in sorted(owned_keys):
        source_key = resolve_disk_key_with_renamings(
            target_key,
            spec.safetensors_weight_map,
            spec.weight_renamings,
        )
        if source_key is None:
            if fallback_tied_lm_head and target_key == spec.lm_head_weight_key:
                source_key = resolve_disk_key_with_renamings(
                    spec.embed_weight_key,
                    spec.safetensors_weight_map,
                    spec.weight_renamings,
                )
        if source_key is None:
            continue
        shard_name = spec.safetensors_weight_map.get(source_key)
        if shard_name is None:
            continue
        shard_to_keys.setdefault(shard_name, []).append((target_key, source_key))

    loaded: dict[str, torch.Tensor] = {}
    for shard_name, key_pairs in shard_to_keys.items():
        shard_path = spec.model_dir / shard_name
        if not shard_path.is_file() and spec.hf_repo_id:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=spec.hf_repo_id,
                filename=shard_name,
                revision=spec.hf_revision,
            )
            shard_path = Path(downloaded)
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for target_key, source_key in key_pairs:
                loaded[target_key] = fh.get_tensor(source_key)
    return loaded


def _reinitialize_rotary_modules(
    backbone: _StageBackbone,
    spec: ModelArchitectureSpec,
    device: torch.device,
) -> None:
    """Re-materialize non-persistent rotary buffers (e.g. inv_freq) cleanly on `device`."""
    for attr in spec.rotary_attrs:
        rot = getattr(backbone, attr, None)
        if rot is None:
            continue
        rot_cls = type(rot)
        # Re-instantiate the tiny rotary module directly on device to populate non-persistent buffers
        text_cfg = get_effective_text_config(spec.config)
        try:
            fresh = rot_cls(config=text_cfg, device=device)
        except TypeError:
            try:
                fresh = rot_cls(text_cfg).to(device)
            except Exception:
                try:
                    fresh = rot_cls(config=spec.config, device=device)
                except Exception:
                    fresh = rot.to_empty(device=device)
        setattr(backbone, attr, fresh)


def _select_stage_strata_topologies(
    spec: ModelArchitectureSpec,
    layer_start: int,
    layer_end: int,
    strata_config: StrataOffloadConfig | None,
) -> list[MoELayerTopology]:
    if strata_config is None or not strata_config.active:
        return []
    moe_stage = [t for t in spec.moe_topologies if layer_start <= t.layer_idx < layer_end]
    if moe_stage:
        return moe_stage
    if strata_config.offload_dense_ffn or not spec.moe_topologies:
        return [t for t in spec.dense_ffn_topologies if layer_start <= t.layer_idx < layer_end]
    return []


def load_pipeline_stage(
    spec: ModelArchitectureSpec,
    *,
    stage_index: int,
    num_stages: int,
    layer_start: int,
    layer_end: int,
    device: torch.device | str = "cpu",
    compute_dtype: ComputeDtype = "bf16",
    quantization_mode: QuantizationMode = "none",
    lora_config: LoraConfigSpec | None = None,
    grad_checkpointing: bool = False,
    source_model: nn.Module | None = None,
    backend: DeviceBackend | None = None,
    trust_remote_code: bool = False,
    strata_config: StrataOffloadConfig | None = None,
    strata_vram_cache_mb: int | None = None,
    strata_ram_cache_mb: int | None = None,
    strata_nvme_cache_dir: str | None = None,
) -> PipelineStageModule:
    """Build a zero-monkey-patch `PipelineStageModule` selectively loading ONLY this stage's weights."""
    target_device = torch.device(device)
    torch_dtype = compute_dtype_to_torch(compute_dtype)
    is_first = stage_index == 0
    is_last = stage_index == num_stages - 1

    # Validate NF4 capability against actual hardware backend
    effective_quant: QuantizationMode = quantization_mode
    if effective_quant == "nf4":
        can_nf4 = _bnb is not None and target_device.type in ("cuda",)
        if backend is not None:
            desc = backend.get_device_descriptor(target_device.index or 0)
            can_nf4 = can_nf4 and desc.supports_nf4
        if not can_nf4:
            effective_quant = "none"

    stage_strata_topos = _select_stage_strata_topologies(spec, layer_start, layer_end, strata_config)

    def _build_and_attach_strata(
        stage_mod: PipelineStageModule,
        mem_source: nn.Module | None,
    ) -> None:
        if not stage_strata_topos or strata_config is None:
            return
        topo_map = {t.layer_idx: t for t in stage_strata_topos}
        locator = ExpertDiskLocator(
            topo_map,
            model_dir=spec.model_dir,
            safetensors_weight_map=spec.safetensors_weight_map,
            hf_repo_id=spec.hf_repo_id,
            hf_revision=spec.hf_revision,
            layers_prefix=spec.layers_prefix,
            renamings=spec.weight_renamings,
            source_model=mem_source,
        )
        eff_vram_mb = strata_vram_cache_mb if strata_vram_cache_mb is not None else strata_config.vram_cache_mb
        eff_ram_mb = strata_ram_cache_mb if strata_ram_cache_mb is not None else strata_config.ram_cache_mb
        eff_nvme_dir = strata_nvme_cache_dir if strata_nvme_cache_dir is not None else strata_config.nvme_cache_dir
        strata_quant: str = "nf4" if effective_quant == "nf4" else "none"
        model_hash = f"{spec.model_type}_{spec.num_layers}l_{spec.hidden_size}h"
        store = StrataExpertStore(
            topo_map,
            locator,
            device=target_device,
            compute_dtype=torch_dtype,
            quantization_mode="nf4" if strata_quant == "nf4" else "none",
            vram_cache_mb=eff_vram_mb,
            ram_cache_mb=eff_ram_mb,
            nvme_cache_dir=eff_nvme_dir,
            nvme_cache_cap_gb=strata_config.nvme_cache_cap_gb,
            model_hash=model_hash,
            routed_expert_lora=strata_config.routed_expert_lora,
            lora_r=lora_config.r if lora_config is not None else 16,
            lora_alpha=lora_config.alpha if lora_config is not None else 32,
            lora_use_rslora=lora_config.use_rslora if lora_config is not None else True,
            layers_prefix=spec.layers_prefix,
            fit_tier=strata_config.fit_tier,
        )
        proxies = attach_strata_proxies_to_stage_layers(stage_mod.layers_dict, stage_strata_topos, store)
        stage_mod.strata_store = store
        stage_mod.strata_proxies = proxies

    if source_model is not None:
        # Fast in-memory slice (used for unit/equivalence tests and in-memory models)
        src_backbone = resolve_dotted_module(source_model, spec.backbone_attr)
        if src_backbone is None:
            raise AttributeError(f"Backbone '{spec.backbone_attr}' not found on source_model")
        src_layers = getattr(src_backbone, spec.layers_attr)
        stage_backbone = _StageBackbone()
        if is_first:
            setattr(stage_backbone, spec.embed_attr, copy.deepcopy(getattr(src_backbone, spec.embed_attr)))
            if spec.pos_embed_attr is not None:
                setattr(stage_backbone, spec.pos_embed_attr, copy.deepcopy(getattr(src_backbone, spec.pos_embed_attr)))
            if spec.emb_dropout_attr is not None:
                setattr(stage_backbone, spec.emb_dropout_attr, copy.deepcopy(getattr(src_backbone, spec.emb_dropout_attr)))
        setattr(
            stage_backbone,
            spec.layers_attr,
            nn.ModuleDict({str(i): copy.deepcopy(src_layers[i]) for i in range(layer_start, layer_end)}),
        )
        for attr in spec.rotary_attrs:
            setattr(stage_backbone, attr, copy.deepcopy(getattr(src_backbone, attr)))
        if is_last and spec.norm_attr is not None:
            setattr(stage_backbone, spec.norm_attr, copy.deepcopy(getattr(src_backbone, spec.norm_attr)))

        lm_head = copy.deepcopy(getattr(source_model, spec.lm_head_attr)) if is_last else None
        stage = PipelineStageModule(
            spec,
            stage_index=stage_index,
            num_stages=num_stages,
            layer_start=layer_start,
            layer_end=layer_end,
            backbone=stage_backbone,
            lm_head=lm_head,
            device=target_device,
            compute_dtype=compute_dtype,
            quantization_mode=effective_quant,
            grad_checkpointing=grad_checkpointing,
        )
        _build_and_attach_strata(stage, source_model)
        if effective_quant == "nf4":
            src_sd = {k: v.detach().cpu() for k, v in stage.state_dict().items()}
            _quantize_decoder_linears_nf4(
                stage.layers_dict,
                src_sd,
                layers_prefix=spec.layers_prefix,
                device=target_device,
                compute_dtype=torch_dtype,
            )
            stage.to(device=target_device)
        else:
            stage.to(device=target_device, dtype=torch_dtype)
            # Re-ensure rotary buffers remain in their native float32 precision
            _reinitialize_rotary_modules(stage_backbone, spec, target_device)

        if spec.tie_word_embeddings and is_first and is_last and stage.lm_head_module is not None and stage.embed_module is not None:
            stage.lm_head_module.weight = stage.embed_module.weight

        if lora_config is not None:
            stage.inject_lora(lora_config)
        return stage

    # Zero-RAM meta-skeleton -> selective direct-to-device safetensors shard load
    with init_empty_weights():
        meta_model = build_meta_model_from_config(
            spec.config,
            trust_remote_code=trust_remote_code,
        )
        meta_backbone = resolve_dotted_module(meta_model, spec.backbone_attr)
        if meta_backbone is None:
            raise AttributeError(f"Backbone '{spec.backbone_attr}' not found on meta_model")
        meta_layers = getattr(meta_backbone, spec.layers_attr)

        stage_backbone = _StageBackbone()
        if is_first:
            setattr(stage_backbone, spec.embed_attr, getattr(meta_backbone, spec.embed_attr))
            if spec.pos_embed_attr is not None:
                setattr(stage_backbone, spec.pos_embed_attr, getattr(meta_backbone, spec.pos_embed_attr))
            if spec.emb_dropout_attr is not None:
                setattr(stage_backbone, spec.emb_dropout_attr, getattr(meta_backbone, spec.emb_dropout_attr))

        setattr(
            stage_backbone,
            spec.layers_attr,
            nn.ModuleDict({str(i): meta_layers[i] for i in range(layer_start, layer_end)}),
        )
        for attr in spec.rotary_attrs:
            setattr(stage_backbone, attr, getattr(meta_backbone, attr))
        if is_last and spec.norm_attr is not None:
            setattr(stage_backbone, spec.norm_attr, getattr(meta_backbone, spec.norm_attr))

        lm_head = getattr(meta_model, spec.lm_head_attr) if is_last else None
        stage = PipelineStageModule(
            spec,
            stage_index=stage_index,
            num_stages=num_stages,
            layer_start=layer_start,
            layer_end=layer_end,
            backbone=stage_backbone,
            lm_head=lm_head,
            device=target_device,
            compute_dtype=compute_dtype,
            quantization_mode=effective_quant,
            grad_checkpointing=grad_checkpointing,
        )

    # Swap StrataOffloadProxy AFTER exiting init_empty_weights() and BEFORE enumerating owned_keys
    _build_and_attach_strata(stage, None)

    # Enumerate exact owned parameter & buffer keys on this stage
    owned_param_keys = {k for k, _ in stage.named_parameters()}
    owned_buffer_keys = {k for k, _ in stage.named_buffers()}
    owned_keys = owned_param_keys | owned_buffer_keys

    loaded_weights = _load_selective_safetensors_keys(
        spec,
        owned_keys,
        fallback_tied_lm_head=spec.tie_word_embeddings,
    )

    consumed_nf4_keys: set[str] = set()
    if effective_quant == "nf4" and loaded_weights:
        consumed_nf4_keys = _quantize_decoder_linears_nf4(
            stage.layers_dict,
            loaded_weights,
            layers_prefix=spec.layers_prefix,
            device=target_device,
            compute_dtype=torch_dtype,
        )

    # Materialize remaining meta tensors directly on target_device (never instantiating other stages!)
    def _materialize_meta_submodules(module: nn.Module) -> None:
        for child in module.children():
            _materialize_meta_submodules(child)
        for pname, param in list(module._parameters.items()):
            if param is not None and param.is_meta:
                module._parameters[pname] = nn.Parameter(
                    torch.empty(param.shape, dtype=torch_dtype, device=target_device),
                    requires_grad=param.requires_grad,
                )
        for bname, buf in list(module._buffers.items()):
            if buf is not None and buf.is_meta:
                module._buffers[bname] = torch.empty(buf.shape, dtype=buf.dtype, device=target_device)

    _materialize_meta_submodules(stage)

    # Copy selectively read safetensors into materialized parameters/buffers
    named_params = dict(stage.named_parameters())
    named_bufs = dict(stage.named_buffers())
    with torch.no_grad():
        for key, tensor in loaded_weights.items():
            if key in consumed_nf4_keys:
                continue
            if key in named_params:
                p = named_params[key]
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
            elif key in named_bufs:
                b = named_bufs[key]
                b.copy_(tensor.to(device=b.device, dtype=b.dtype))

    # If no safetensors were found (e.g. synthetic empty-weight init for calibration), initialize safely
    if not loaded_weights:
        with torch.no_grad():
            for p in stage.parameters():
                if p.is_floating_point():
                    nn.init.normal_(p, mean=0.0, std=0.02)

    # Re-populate non-persistent rotary buffers (e.g. inv_freq) on target_device
    _reinitialize_rotary_modules(stage_backbone, spec, target_device)

    # Re-tie embedding & lm_head when solo (P == 1)
    if (
        spec.tie_word_embeddings
        and is_first
        and is_last
        and stage.lm_head_module is not None
        and stage.embed_module is not None
    ):
        stage.lm_head_module.weight = stage.embed_module.weight

    if lora_config is not None:
        stage.inject_lora(lora_config)

    return stage


__all__ = [
    "compute_dtype_to_torch",
    "chunked_linear_cross_entropy",
    "chunked_causal_lm_loss",
    "chunked_token_logprobs",
    "StageLocalDynamicCache",
    "StageForwardOutput",
    "build_peft_lora_config",
    "PipelineStageModule",
    "load_pipeline_stage",
]
