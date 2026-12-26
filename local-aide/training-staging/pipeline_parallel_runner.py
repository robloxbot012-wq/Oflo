#!/usr/bin/env python3
"""
Generalized Split-Layer 1F1B Pipeline Model Parallelism Runner for Oflo.

Pools VRAM across arbitrary multi-PC and multi-PCIe heterogeneous GPUs by splitting
transformer decoder layers proportionally (`layers_per_stage = [...]`) so each stage
holds ONLY its assigned slice of layers plus boundary modules:
  - Stage 0:         embed_tokens + layers[0 : l0]
  - Middle stage s:  layers[start : end]
  - Final stage P-1: layers[last_start : total] + hyper_connection_mixer / norm + lm_head + CE loss

Key guarantees:
  1. `stage_sharded_gguf_loading(...)`: Mirrors Unsloth's `pp_load._load_quantizing(..., gguf=True)`
     WITHOUT requiring `torch.distributed`. Off-stage decoder layers, off-stage `embed_tokens`,
     and off-stage `lm_head` become zero-stride 1-byte placeholders and are NEVER read from disk
     or allocated in VRAM.
  2. `PipelineStageWrapper`: Cuts off-stage layers/embed/lm_head using Unsloth's `pp_native`
     building blocks (with clean pure-PyTorch fallback for synthetic models), closes off-stage
     `FrozenTableStore` (`ple`), freezes foreign modules, computes final-stage loss via
     `_fused_stage_loss` (packed `UnslothGGUFOutputHead` with ZERO `[B, S, V]` logits allocation),
     and extracts unprefixed 1-GPU PEFT state dicts.
  3. Deadlock-free Async `TcpPipelineLink`: Dedicated daemon reader thread + per-type queues +
     dedicated daemon writer thread + 8 MiB `SO_SNDBUF`/`SO_RCVBUF` + `TCP_NODELAY=1` + compact
     `<BB6I` binary tensor framing (default `wire_bf16=True`). Eliminates full-duplex TCP deadlock
     at `P=2, M>=2` with large 25 MB+ activations and overlaps transfer with GPU compute.
  4. `PipelineStage0Coordinator` & `run_stage1_worker_loop`: Complete persistent warm multi-round
     1F1B training, exact global `MSG_GRAD_NORM` clipping, forward-only `run_eval_batches`,
     unprefixed `gather_full_peft_state`, `broadcast_lora_state(reset_optimizer=...)` rollback,
     and standard 1-GPU `save_gathered_peft_adapter`.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import dataclasses
import gc
import inspect
import io
import json
import math
import os
import queue
import re
import socket
import struct
import sys
import tempfile
import threading
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cluster_client as cc  # noqa: E402

# ---------------------------------------------------------------------------
# Wire Frame & Protocol Constants
# ---------------------------------------------------------------------------
_FRAME_HEADER = struct.Struct("<B I")       # msg_type (u8), payload_len (u32)
_TENSOR_HEADER = struct.Struct("<BB6I")     # dtype_code (u8), ndim (u8), shape[6] (6 x u32)
_TCP_BUF_BYTES = 8 * 1024 * 1024            # 8 MiB send/recv socket buffers
_SEND_QUEUE_MAX = 64
_WRITER_STOP = object()
_WRITER_FLUSH = object()

MSG_FWD_TENSOR = 1
MSG_BWD_GRAD = 2
MSG_LORA_GATHER = 3
MSG_LOSS_META = 4
MSG_DONE = 5
MSG_ERROR = 6
MSG_INIT_SESSION = 10
MSG_LOAD_LORA = 11
MSG_STEP_META = 12
MSG_MB_TOKENS = 13
MSG_GRAD_NORM = 14

_PLACEHOLDER_ATTR = "_unsloth_pp_placeholder"
_POST_LAYER_MODULES = ("hyper_connection_mixer",)


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [pipeline_parallel_runner] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Generalized Asymmetric Layer Allocation
# ---------------------------------------------------------------------------
def compute_proportional_layers_per_stage(
    total_layers: int,
    stage_vram_free_mb: Sequence[float],
    *,
    embed_cost_equiv_layers: float = 1.5,
    head_cost_equiv_layers: float = 1.5,
) -> List[int]:
    """Apportion `total_layers` asymmetrically across `P` stages proportional to VRAM.

    Accounts for `embed_tokens` memory overhead on Stage 0 and `lm_head` overhead on
    Stage P-1, guaranteeing every stage receives at least 1 layer when `total_layers >= P`.
    """
    n_layers = max(1, int(total_layers))
    n_stages = len(stage_vram_free_mb)
    if n_stages <= 0:
        raise ValueError("stage_vram_free_mb must contain at least 1 stage.")
    if n_stages == 1:
        return [n_layers]
    if n_layers < n_stages:
        raise ValueError(
            f"Cannot split {n_layers} layers across {n_stages} pipeline stages (need >= 1 layer/stage)."
        )

    vrams = [max(256.0, float(v)) for v in stage_vram_free_mb]
    total_vram = sum(vrams)
    effective_total = float(n_layers) + float(embed_cost_equiv_layers) + float(head_cost_equiv_layers)

    ideal: List[float] = []
    for idx, v in enumerate(vrams):
        raw_share = (v / total_vram) * effective_total
        if idx == 0:
            raw_share -= float(embed_cost_equiv_layers)
        if idx == n_stages - 1:
            raw_share -= float(head_cost_equiv_layers)
        ideal.append(max(1.0, raw_share))

    ideal_sum = sum(ideal)
    scaled = [(x / ideal_sum) * float(n_layers) for x in ideal]
    floors = [max(1, int(math.floor(x))) for x in scaled]

    while sum(floors) < n_layers:
        order = sorted(range(n_stages), key=lambda i: (scaled[i] - floors[i], vrams[i]), reverse=True)
        floors[order[0]] += 1
    while sum(floors) > n_layers:
        donors = [i for i in range(n_stages) if floors[i] > 1]
        if not donors:
            break
        donors.sort(key=lambda i: (floors[i] - scaled[i], floors[i]), reverse=True)
        floors[donors[0]] -= 1
    return floors


def stage_layer_bounds(layers_per_stage: Sequence[int], stage_index: int) -> Tuple[int, int]:
    """Return `(layer_start, layer_end)` (end-exclusive) for `stage_index`."""
    idx = int(stage_index)
    if idx < 0 or idx >= len(layers_per_stage):
        raise IndexError(f"stage_index {idx} out of range for {len(layers_per_stage)} stages")
    start = sum(int(x) for x in layers_per_stage[:idx])
    end = start + int(layers_per_stage[idx])
    return start, end


# ---------------------------------------------------------------------------
# Backend Detection (Unsloth pp_native vs Windows-safe raw-TCP 1F1B)
# ---------------------------------------------------------------------------
def probe_pp_native_available() -> Tuple[bool, str]:
    """Check whether `unsloth.models.pp_native` + `torch.distributed` gloo are usable."""
    try:
        import torch
        import unsloth.models.pp_native as ppn  # type: ignore

        has_cfg = hasattr(ppn, "PPConfig") and hasattr(ppn, "apply_pipeline_parallel")
        gloo_ok = bool(torch.distributed.is_available() and torch.distributed.is_gloo_available())
        if not has_cfg:
            return False, "pp_native_missing_symbols"
        if not gloo_ok:
            return False, "gloo_unavailable"
        return True, "pp_native_gloo"
    except Exception as exc:
        return False, f"pp_native_unavailable:{type(exc).__name__}"


def select_pipeline_backend(requested: str = "auto", *, is_gguf: bool = False) -> str:
    """Choose `pp_native` or `tcp_1f1b` cleanly.

    On Windows or GGUF-packed models, defaults to the verified raw-TCP 1F1B transport
    unless `pp_native` is explicitly requested and available.
    """
    req = str(requested or "auto").strip().lower()
    if req in ("tcp", "tcp_1f1b", "tcp1f1b", "raw_tcp"):
        return "tcp_1f1b"
    if req in ("pp_native", "gloo", "unsloth_pp"):
        ok, _ = probe_pp_native_available()
        return "pp_native" if ok else "tcp_1f1b"
    if os.name == "nt" or is_gguf:
        return "tcp_1f1b"
    ok, _ = probe_pp_native_available()
    return "pp_native" if ok else "tcp_1f1b"


# ---------------------------------------------------------------------------
# Model Introspection & Standalone Sharded GGUF Loading (NO torch.distributed)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class _ModelParts:
    inner: Any
    decoder: Any
    layers: Any
    layers_name: str
    embed: Any
    lm_head: Any
    norms: List[Tuple[str, Any]]
    tied: bool = False
    ple: Any = None


def _unwrap_model(model: Any) -> Any:
    inner = model
    if hasattr(inner, "get_base_model"):
        try:
            inner = inner.get_base_model()
        except Exception:
            pass
    return inner


def _owner_of(root: Any, target: Any) -> Tuple[Optional[Any], Optional[str]]:
    if root is None or target is None:
        return None, None
    for _, module in root.named_modules():
        for attr, child in module._modules.items():
            if child is target:
                return module, attr
    return None, None


def _find_parts_fallback(model: Any) -> _ModelParts:
    """Pure-PyTorch structural part finder when Unsloth `_find_parts` is unavailable or rejects a stub."""
    import torch.nn as nn

    inner = _unwrap_model(model)
    decoder = None
    get_dec = getattr(inner, "get_decoder", None)
    if callable(get_dec):
        try:
            cand = get_dec()
            if isinstance(cand, nn.Module) and cand is not inner:
                decoder = cand
        except Exception:
            pass
    if decoder is None:
        for attr in (getattr(inner, "base_model_prefix", None), "model", "transformer", "decoder"):
            if isinstance(attr, str) and attr:
                cand = getattr(inner, attr, None)
                if isinstance(cand, nn.Module) and cand is not inner:
                    decoder = cand
                    break
    if decoder is None:
        decoder = inner

    layers_name = None
    layers = None
    for name, child in decoder.named_children():
        if isinstance(child, nn.ModuleList) and len(child) > 0:
            layers_name = name
            layers = child
            break
    if layers is None or layers_name is None:
        raise ValueError(f"Could not find decoder nn.ModuleList layers in {type(decoder).__name__}")

    embed = None
    if hasattr(inner, "get_input_embeddings") and callable(inner.get_input_embeddings):
        try:
            embed = inner.get_input_embeddings()
        except Exception:
            embed = None
    if embed is None:
        for attr in ("embed_tokens", "wte", "embed_in", "tok_embeddings", "embeddings"):
            cand = getattr(decoder, attr, None)
            if isinstance(cand, nn.Module):
                embed = cand
                break

    lm_head = None
    if hasattr(inner, "get_output_embeddings") and callable(inner.get_output_embeddings):
        try:
            lm_head = inner.get_output_embeddings()
        except Exception:
            lm_head = None
    if lm_head is None:
        for attr in ("lm_head", "output", "embed_out"):
            cand = getattr(inner, attr, None)
            if isinstance(cand, nn.Module):
                lm_head = cand
                break

    norms: List[Tuple[str, Any]] = []
    for name, child in decoder.named_children():
        if child is layers or child is embed or child is lm_head:
            continue
        if next(child.parameters(), None) is None:
            continue
        if embed is not None and _owner_of(child, embed)[0] is not None:
            continue
        norms.append((name, child))

    e_w = getattr(embed, "weight", None) if embed is not None else None
    h_w = (
        None
        if (lm_head is None or getattr(lm_head, "_unsloth_packed_lm_head", False))
        else getattr(lm_head, "weight", None)
    )
    tied = e_w is not None and h_w is not None and e_w is h_w
    return _ModelParts(
        inner=inner,
        decoder=decoder,
        layers=layers,
        layers_name=layers_name,
        embed=embed,
        lm_head=lm_head,
        norms=norms,
        tied=tied,
        ple=None,
    )


def _find_parts_unified(model: Any) -> Any:
    """Use Unsloth `pp_native._find_parts` when available, else pure-PyTorch structural fallback."""
    try:
        from unsloth.models import pp_native as _ppn  # type: ignore

        return _ppn._find_parts(model)
    except Exception:
        return _find_parts_fallback(model)


def _is_zero_stride(tensor: Any) -> bool:
    import torch

    return isinstance(tensor, torch.Tensor) and tensor.numel() > 1 and all(s == 0 for s in tensor.stride())


def _make_placeholder_param(old: Any, device: Any) -> Any:
    import torch
    import torch.nn as nn

    val = torch.zeros((), dtype=old.dtype, device=device).expand(old.shape)
    new = nn.Parameter(val, requires_grad=old.requires_grad)
    setattr(new, _PLACEHOLDER_ATTR, True)
    for attr in ("_is_hf_initialized",):
        if hasattr(old, attr):
            setattr(new, attr, getattr(old, attr))
    return new


def _is_placeholder(tensor: Any) -> bool:
    return bool(getattr(tensor, _PLACEHOLDER_ATTR, False))


def _gguf_lazy_nbytes(lazy: Any) -> int:
    data = getattr(lazy, "data", None)
    nbytes = getattr(data, "nbytes", None)
    return int(nbytes) if nbytes is not None else 0


class _OffStageGgufLazy:
    """Zero-read stand-in for off-stage GGUF tensors inside `stage_sharded_gguf_loading`."""

    __slots__ = ("shape", "ggml_type", "nbytes")

    def __init__(self, lazy: Any) -> None:
        self.shape = tuple(getattr(lazy, "shape", ()))
        self.ggml_type = getattr(lazy, "ggml_type", None)
        self.nbytes = _gguf_lazy_nbytes(lazy)

    def __getitem__(self, _: Any) -> Any:
        import torch

        return torch.empty(0, dtype=torch.uint8)


def _check_embeddings_tied(model: Any, parts: Any, names: Mapping[int, str]) -> bool:
    try:
        from unsloth.models.pp_load import _ties_embeddings  # type: ignore

        if parts.embed is not None and parts.lm_head is not None:
            return bool(_ties_embeddings(model, parts, names))
    except Exception:
        pass
    if parts.embed is None or parts.lm_head is None:
        return False
    if not getattr(parts.lm_head, "_unsloth_packed_lm_head", False):
        e_w = getattr(parts.embed, "weight", None)
        h_w = getattr(parts.lm_head, "weight", None)
        if e_w is not None and e_w is h_w:
            return True
    cfg = getattr(model, "config", None)
    flags = [getattr(cfg, "tie_word_embeddings", None)]
    get_text = getattr(cfg, "get_text_config", None)
    if callable(get_text):
        try:
            flags.append(getattr(get_text(), "tie_word_embeddings", None))
        except Exception:
            pass
    return any(f is True for f in flags)


def _compute_offstage_prefixes(
    model: Any,
    layer_start: int,
    layer_end: int,
    is_first: bool,
    is_last: bool,
) -> Dict[str, Any]:
    parts = _find_parts_unified(model)
    n_layers = len(parts.layers)
    owned = set(range(max(0, int(layer_start)), min(n_layers, int(layer_end))))
    names = {id(m): name for name, m in model.named_modules(remove_duplicate=False)}
    prefixes: List[str] = []
    for i, layer in enumerate(parts.layers):
        if i not in owned:
            lname = names.get(id(layer), "")
            if lname:
                prefixes.append(lname + ".")
    tied = _check_embeddings_tied(model, parts, names)
    for mod, holds in ((parts.embed, bool(is_first)), (parts.lm_head, bool(is_last))):
        if mod is None:
            continue
        if not (holds or (tied and (bool(is_first) or bool(is_last)))):
            mname = names.get(id(mod), "")
            if mname:
                prefixes.append(mname + ".")
    unique_prefixes = tuple(p for p in dict.fromkeys(prefixes) if p and p != ".")
    return {
        "model": model,
        "parts": parts,
        "owned": owned,
        "tied": tied,
        "prefixes": unique_prefixes,
    }


@contextlib.contextmanager
def stage_sharded_gguf_loading(
    layer_start: int,
    layer_end: int,
    total_layers: int,
    is_first: bool,
    is_last: bool,
):
    """Context manager mirroring `unsloth.models.pp_load._load_quantizing(..., gguf=True)` WITHOUT `torch.distributed`.

    Hooks:
      - `transformers.quantizers.quantizer_gguf.GgufHfQuantizer.get_state_dict`
      - `transformers.core_model_loading.WeightConverter.convert` (and `WeightRenaming.convert`)
      - `transformers.core_model_loading.set_param_for_module`
      - `unsloth.models.gguf_packed._dequantize_gguf_rows`

    Off-stage decoder layers, off-stage `embed_tokens` (when not first, unless tied & last),
    and off-stage `lm_head` (when not last, unless tied & first) become zero-stride 1-byte
    placeholders and are NEVER read from disk or allocated in VRAM.

    Also sets `UNSLOTH_GGUF_AUTO_OFFLOAD=0` and `UNSLOTH_OFFLOAD_DISK=0` inside the context
    and restores environment variables on exit. Safe no-op fallback if Unsloth / transformers 5.x
    symbols are unavailable (e.g. CPU synthetic tests).
    """
    managed_env = {
        "UNSLOTH_GGUF_AUTO_OFFLOAD": "0",
        "UNSLOTH_OFFLOAD_DISK": "0",
        "HF_DEACTIVATE_ASYNC_LOAD": "1",
    }
    saved_env: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in managed_env}
    for k, v in managed_env.items():
        os.environ[k] = v

    stats: Dict[str, Any] = {
        "layer_start": int(layer_start),
        "layer_end": int(layer_end),
        "total_layers": int(total_layers),
        "is_first": bool(is_first),
        "is_last": bool(is_last),
        "loaded_bytes": 0,
        "kept_bytes": 0,
        "placeholder_tensors": 0,
        "placeholder_numel": 0,
        "gguf_read_bytes": 0,
        "gguf_skipped_tensors": 0,
        "gguf_skipped_bytes": 0,
        "dropped_after_load": 0,
        "hooks_installed": False,
    }

    plan: Dict[str, Any] = {}
    warm: Dict[str, Any] = {}
    gguf_skip: set[str] = set()
    hooks: List[Tuple[Any, str, Any]] = []
    warmup_ctx: Any = contextlib.nullcontext()

    try:
        import torch

        try:
            from transformers import core_model_loading as loading  # type: ignore
        except Exception:
            loading = None

        try:
            import transformers.quantizers.quantizer_gguf as quantizer_module  # type: ignore
        except Exception:
            quantizer_module = None

        try:
            from unsloth.models import gguf_packed as _gguf_packed  # type: ignore
        except Exception:
            _gguf_packed = None

        try:
            from unsloth.models import pp_load as _pp_load  # type: ignore
        except Exception:
            _pp_load = None

        def _ensure_plan(model: Any) -> Dict[str, Any]:
            if plan.get("model") is not model:
                plan.clear()
                plan.update(_compute_offstage_prefixes(model, layer_start, layer_end, is_first, is_last))
            return plan

        def _keep_for_warmup(model: Any, target_name: str) -> bool:
            if warm.get("model") is not model:
                warm.clear()
                warm.update(_compute_offstage_prefixes(model, layer_start, layer_end, is_first, is_last))
            return not target_name.startswith(warm["prefixes"])

        # Keep transformers 5.x caching_allocator_warmup sized to THIS stage's slice only
        try:
            from unsloth.models.fsdp2_load import sharded_load_memory  # type: ignore

            slice_layers = max(1, int(layer_end) - int(layer_start))
            est_world = max(1, int(math.ceil(float(max(1, int(total_layers))) / float(slice_layers))))
            warmup_ctx = sharded_load_memory(est_world, _keep_for_warmup)
        except Exception:
            warmup_ctx = contextlib.nullcontext()

        if loading is not None and callable(getattr(loading, "set_param_for_module", None)):
            orig_set_param = loading.set_param_for_module

            def _set_and_drop(model: Any, target_name: str, param_value: Any, *rest: Any, **more: Any) -> Any:
                res = orig_set_param(model, target_name, param_value, *rest, **more)
                try:
                    cur_plan = _ensure_plan(model)
                except Exception:
                    return res
                module_path, _, pname = target_name.rpartition(".")
                try:
                    module = model.get_submodule(module_path) if module_path else model
                except AttributeError:
                    return res
                p = module._parameters.get(pname)
                if not isinstance(p, torch.Tensor) or p.is_meta:
                    return res
                nbytes = int(p.numel() * p.element_size())
                stats["loaded_bytes"] += nbytes
                if not target_name.startswith(cur_plan["prefixes"]):
                    stats["kept_bytes"] += nbytes
                    return res
                if _pp_load is not None and any(c.__name__ == "Params4bit" for c in type(p).__mro__):
                    new = _pp_load._quantized_placeholder(p, module)
                else:
                    new = _make_placeholder_param(p, p.device)
                setattr(new, _PLACEHOLDER_ATTR, True)
                module._parameters[pname] = new
                stats["placeholder_tensors"] += 1
                stats["placeholder_numel"] += int(p.numel())
                return res

            hooks.append((loading, "set_param_for_module", orig_set_param))
            loading.set_param_for_module = _set_and_drop

        if (
            quantizer_module is not None
            and loading is not None
            and hasattr(quantizer_module, "GgufHfQuantizer")
            and "get_state_dict" in quantizer_module.GgufHfQuantizer.__dict__
            and hasattr(loading, "WeightConverter")
            and "convert" in loading.WeightConverter.__dict__
        ):
            quantizer_cls = quantizer_module.GgufHfQuantizer
            converter_cls = loading.WeightConverter
            renaming_cls = getattr(loading, "WeightRenaming", None)
            orig_get_state_dict = quantizer_cls.__dict__["get_state_dict"]
            orig_converter_convert = converter_cls.__dict__["convert"]

            def _stage_state_dict(self: Any, checkpoint_file: Any, model: Any) -> Any:
                state_dict = orig_get_state_dict(self, checkpoint_file, model)
                mapping = getattr(self, "mapping", None)
                if not isinstance(state_dict, dict) or not mapping:
                    return state_dict
                cur_plan = _ensure_plan(model)
                copied_mapping = copy.deepcopy(mapping)
                renamings = [
                    e for e in copied_mapping if renaming_cls is not None and isinstance(e, renaming_cls)
                ]
                converters = [e for e in copied_mapping if isinstance(e, converter_cls)]
                many = {
                    p for c in converters if len(getattr(c, "target_patterns", ())) > 1 for p in c.source_patterns
                }
                params = {n for n, _ in model.named_parameters()}
                out: Dict[str, Any] = {}
                for key, lazy in state_dict.items():
                    target, pattern = loading.rename_source_key(key, renamings, converters)
                    if target in params and target.startswith(cur_plan["prefixes"]) and pattern not in many:
                        gguf_skip.add(target)
                        stub = _OffStageGgufLazy(lazy)
                        out[key] = stub
                        stats["gguf_skipped_tensors"] += 1
                        stats["gguf_skipped_bytes"] += stub.nbytes
                    else:
                        out[key] = lazy
                        stats["gguf_read_bytes"] += _gguf_lazy_nbytes(lazy)
                return out

            def _convert_off_stage(self: Any, layer_name: str, *args: Any, **kwargs: Any) -> Any:
                model = kwargs.get("model")
                if layer_name not in gguf_skip or model is None:
                    return orig_converter_convert(self, layer_name, *args, **kwargs)
                stand_ins = [
                    t
                    for reads in self.materialize_tensors().values()
                    for t in reads
                    if isinstance(t, torch.Tensor)
                ]
                old = model.get_parameter(layer_name)
                device = stand_ins[0].device if stand_ins else torch.device("cpu")
                return {layer_name: torch.zeros((), dtype=old.dtype, device=device).expand(old.shape)}

            hooks.append((quantizer_cls, "get_state_dict", orig_get_state_dict))
            hooks.append((converter_cls, "convert", orig_converter_convert))
            setattr(quantizer_cls, "get_state_dict", _stage_state_dict)
            setattr(converter_cls, "convert", _convert_off_stage)

            if renaming_cls is not None and "convert" in renaming_cls.__dict__:
                orig_renaming_convert = renaming_cls.__dict__["convert"]

                def _rename_off_stage(self: Any, layer_name: str, *args: Any, **kwargs: Any) -> Any:
                    model = kwargs.get("model")
                    target_key = self.target_patterns[0] if getattr(self, "target_patterns", None) else layer_name
                    if (layer_name in gguf_skip or target_key in gguf_skip) and model is not None:
                        stand_ins = [
                            t
                            for reads in self.materialize_tensors().values()
                            for t in reads
                            if isinstance(t, torch.Tensor)
                        ]
                        old = model.get_parameter(target_key)
                        device = stand_ins[0].device if stand_ins else torch.device("cpu")
                        return {target_key: torch.zeros((), dtype=old.dtype, device=device).expand(old.shape)}
                    return orig_renaming_convert(self, layer_name, *args, **kwargs)

                hooks.append((renaming_cls, "convert", orig_renaming_convert))
                setattr(renaming_cls, "convert", _rename_off_stage)

        if _gguf_packed is not None and callable(getattr(_gguf_packed, "_dequantize_gguf_rows", None)):
            orig_dequant_rows = _gguf_packed._dequantize_gguf_rows

            def _stage_dequantize_rows(
                packed: Any,
                ggml_type: Any,
                rows: int,
                cols: int,
                dtype: Any,
                *rest: Any,
                **more: Any,
            ) -> Any:
                if _is_zero_stride(packed):
                    dev = more.get("device")
                    return torch.zeros(
                        (), dtype=dtype, device=packed.device if dev is None else dev
                    ).expand(rows, cols)
                return orig_dequant_rows(packed, ggml_type, rows, cols, dtype, *rest, **more)

            hooks.append((_gguf_packed, "_dequantize_gguf_rows", orig_dequant_rows))
            setattr(_gguf_packed, "_dequantize_gguf_rows", _stage_dequantize_rows)

        stats["hooks_installed"] = bool(hooks)
        with warmup_ctx:
            yield stats

        # Post-load sweep: guarantee every off-stage param on loaded model is a zero-stride placeholder
        loaded_model = plan.get("model")
        if loaded_model is not None and plan.get("prefixes"):
            for pname, p in list(loaded_model.named_parameters()):
                if not pname.startswith(plan["prefixes"]) or _is_placeholder(p):
                    continue
                if not _is_zero_stride(p):
                    module_path, _, leaf = pname.rpartition(".")
                    mod = loaded_model.get_submodule(module_path) if module_path else loaded_model
                    p = mod._parameters[leaf] = _make_placeholder_param(p, p.device)
                    stats["dropped_after_load"] += 1
                setattr(p, _PLACEHOLDER_ATTR, True)
            if _pp_load is not None and callable(getattr(_pp_load, "install_placeholder_aware_lora_init", None)):
                try:
                    _pp_load.install_placeholder_aware_lora_init()
                except Exception:
                    pass
    finally:
        for owner_obj, attr_name, orig_val in reversed(hooks):
            try:
                setattr(owner_obj, attr_name, orig_val)
            except Exception:
                pass
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# ---------------------------------------------------------------------------
# PipelineStageWrapper (Unsloth pp_native + pure-PyTorch fallback)
# ---------------------------------------------------------------------------
class _LocalStageOutput(BaseException):
    """Fallback BaseException matching `unsloth.models.pp_native._StageOutput`."""


def _resolve_stage_output_exc() -> type:
    try:
        from unsloth.models.pp_native import _StageOutput  # type: ignore

        return _StageOutput
    except Exception:
        return _LocalStageOutput


class _LocalStageContext:
    """Fallback stage context matching `unsloth.models.pp_native._StageContext`."""

    def __init__(
        self,
        start: int,
        end: int,
        is_first: bool,
        is_last: bool,
        tuple_format: bool,
        stage_output_cls: type,
    ) -> None:
        self.start = int(start)
        self.end = int(end)
        self.is_first = bool(is_first)
        self.is_last = bool(is_last)
        self.tuple_format = bool(tuple_format)
        self.carry = None
        self.active = False
        self.stage_input = None
        self.num_items_in_batch = None
        self._stage_output_cls = stage_output_cls

    def configure(self, start: int, end: int, is_first: bool, is_last: bool) -> None:
        self.start = int(start)
        self.end = int(end)
        self.is_first = bool(is_first)
        self.is_last = bool(is_last)

    def pass_through(self, index: int, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if not self.active:
            raise RuntimeError("PipelineStageWrapper model called while stage context is inactive.")
        if index < self.start:
            hidden = self.stage_input
        else:
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not self.is_last:
                raise self._stage_output_cls(hidden)
        return (hidden,) if self.tuple_format else hidden


def _make_passthrough_layer(index: int, ctx: Any, source: Any) -> Any:
    try:
        from unsloth.models.pp_native import _PPPassThrough  # type: ignore

        return _PPPassThrough(index, ctx, source)
    except Exception:
        import torch.nn as nn

        class _LocalPassThrough(nn.Module):
            _unsloth_pipeline_stand_in = True

            def __init__(self, idx: int, stage_ctx: Any, src: Any) -> None:
                super().__init__()
                for k, v in src.__dict__.items():
                    if not k.startswith("_") and isinstance(v, (bool, int, float, str, type(None))):
                        self.__dict__[k] = v
                self.__dict__["_pp_index"] = idx
                self.__dict__["_pp_ctx"] = stage_ctx
                self.__dict__["_unsloth_skip_checkpoint"] = True

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self._pp_ctx.pass_through(self._pp_index, args, kwargs)

        return _LocalPassThrough(index, ctx, source)


def _make_embedding_stub(source: Any) -> Any:
    try:
        from unsloth.models.pp_native import _PPEmbeddingStub  # type: ignore

        if isinstance(getattr(source, "weight", None), object) and getattr(source, "weight", None) is not None:
            return _PPEmbeddingStub(source)
    except Exception:
        pass
    import torch
    import torch.nn as nn

    class _LocalEmbeddingStub(nn.Module):
        def __init__(self, src: Any) -> None:
            super().__init__()
            weight = getattr(src, "weight", None)
            if isinstance(weight, torch.Tensor):
                self.__dict__["weight"] = torch.zeros((), dtype=weight.dtype, device=weight.device).expand(
                    weight.shape
                )
                self.__dict__["_pp_width"] = int(weight.shape[-1])
                self.__dict__["_pp_out_dtype"] = weight.dtype
            else:
                width = int(getattr(src, "embedding_dim", 1))
                self.__dict__["weight"] = torch.zeros((1, width), dtype=torch.float32)
                self.__dict__["_pp_width"] = width
                self.__dict__["_pp_out_dtype"] = torch.float32

        def forward(self, input_ids: Any, *args: Any, **kwargs: Any) -> Any:
            return torch.zeros(
                (*input_ids.shape, self._pp_width),
                dtype=self._pp_out_dtype,
                device=input_ids.device,
            )

    return _LocalEmbeddingStub(source)


def _make_head_stub(source: Any) -> Any:
    """Create a storage-free lm_head stub WITHOUT decoding `UnslothGGUFOutputHead.weight`."""
    import torch
    import torch.nn as nn

    # CRITICAL: Never read `.weight` on a packed `UnslothGGUFOutputHead`, because that property
    # decodes the entire [vocab, hidden] matrix! Use `unsloth_weight_meta()` instead.
    is_packed_head = bool(getattr(source, "_unsloth_packed_lm_head", False))
    if not is_packed_head:
        try:
            from unsloth.models.pp_native import _PPHeadStub  # type: ignore

            if isinstance(source._parameters.get("weight"), torch.Tensor):
                return _PPHeadStub(source)
        except Exception:
            pass

    class _SafePPHeadStub(nn.Module):
        def __init__(self, src: Any) -> None:
            super().__init__()
            for k, v in src.__dict__.items():
                if not k.startswith("_") and isinstance(v, (bool, int, float, str, type(None))):
                    self.__dict__[k] = v
            if is_packed_head and callable(getattr(src, "unsloth_weight_meta", None)):
                meta = src.unsloth_weight_meta()
                out_f = int(getattr(src, "out_features", 1))
                in_f = int(getattr(src, "in_features", 1))
                self.__dict__["weight"] = torch.zeros((), dtype=meta.dtype, device=meta.device).expand(out_f, in_f)
            else:
                w = src._parameters.get("weight") if hasattr(src, "_parameters") else getattr(src, "weight", None)
                if isinstance(w, torch.Tensor):
                    self.__dict__["weight"] = torch.zeros((), dtype=w.dtype, device=w.device).expand(w.shape)
                else:
                    self.__dict__["weight"] = torch.zeros((1, 1), dtype=torch.float32)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("lm_head lives on the final pipeline stage.")

    return _SafePPHeadStub(source)


def _close_frozen_table_stores_in(module: Any) -> int:
    """Close any Unsloth `FrozenTableStore` (`ple` / engram) attached inside `module`."""
    closed = 0
    if module is None:
        return 0
    for sub in module.modules():
        store = getattr(sub, "frozen_table_store", None)
        if store is not None:
            try:
                if callable(getattr(store, "close", None)):
                    store.close()
                closed += 1
            except Exception:
                pass
            try:
                sub.frozen_table_store = None
            except Exception:
                pass
            if hasattr(sub, "_memo"):
                try:
                    sub._memo = []
                except Exception:
                    pass
    return closed


def _infer_tuple_format(decoder: Any, layers_name: str) -> bool:
    try:
        from unsloth.models.pp_native import _layer_call_format  # type: ignore

        fmt = _layer_call_format(decoder, layers_name)
        return fmt == "tuple"
    except Exception:
        pass
    try:
        src = inspect.getsource(type(decoder).forward)
        if "[0]" in src and f"self.{layers_name}" in src:
            return True
    except Exception:
        pass
    return False


def _filter_forward_kwargs(fn: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _check_zoo_slot_lease() -> Optional[bool]:
    try:
        from unsloth.models.pp_native import _zoo_slot_lease_present  # type: ignore

        return _zoo_slot_lease_present()
    except Exception:
        return None


class PipelineStageWrapper:
    """Wraps a CausalLM / PeftModel to own ONLY `[layer_start, layer_end)` for 1F1B execution."""

    def __init__(
        self,
        model: Any,
        *,
        parts: Any,
        ctx: Any,
        stage_output_cls: type,
        stage_index: int,
        total_stages: int,
        layer_start: int,
        layer_end: int,
        total_layers: int,
        foreign_prefixes: Tuple[str, ...],
        activation_dtype: Any,
    ) -> None:
        self.model = model
        self.parts = parts
        self.ctx = ctx
        self._stage_output_cls = stage_output_cls
        self.stage_index = int(stage_index)
        self.total_stages = int(total_stages)
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.total_layers = int(total_layers)
        self.is_first = self.stage_index == 0
        self.is_last = self.stage_index == (self.total_stages - 1)
        self.owned_layers = set(range(self.layer_start, self.layer_end))
        self.foreign_prefixes: Tuple[str, ...] = tuple(foreign_prefixes)
        self.activation_dtype = activation_dtype
        self._decoder_accepts_extra: Optional[set[str]] = None

    @property
    def device(self) -> Any:
        import torch

        for p in self.model.parameters():
            if not p.is_meta:
                return p.device
        for b in self.model.buffers():
            if not b.is_meta:
                return b.device
        return torch.device("cpu")

    def trainable_parameters(self) -> List[Any]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def prepare_step_frozen_tables(self, in_flight: int = 2) -> None:
        tables = sys.modules.get("unsloth_zoo.frozen_table_store")
        if tables is None or not hasattr(tables, "set_frozen_table_memo_slots"):
            return
        try:
            if tables.set_frozen_table_memo_slots(self.model, max(2, int(in_flight))):
                tables.frozen_table_next_step()
        except Exception:
            pass

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        stage_index: int,
        total_stages: int,
        layer_start: int,
        layer_end: int,
        total_layers: int,
    ) -> "PipelineStageWrapper":
        import torch

        parts = _find_parts_unified(model)
        n_layers = len(parts.layers)
        eff_total = int(total_layers) if int(total_layers) > 0 else n_layers
        eff_start = max(0, int(layer_start))
        eff_end = min(n_layers, int(layer_end))
        is_first = int(stage_index) == 0
        is_last = int(stage_index) == (int(total_stages) - 1)
        owned = set(range(eff_start, eff_end))

        # Determine activation dtype before stubbing embed_tokens
        act_dtype = torch.float32
        embed_w = getattr(parts.embed, "weight", None) if parts.embed is not None else None
        if isinstance(embed_w, torch.Tensor) and embed_w.is_floating_point():
            act_dtype = embed_w.dtype
        else:
            for p in model.parameters():
                if not p.is_meta and p.is_floating_point():
                    act_dtype = p.dtype
                    break
        try:
            from unsloth.models.pp_native import _default_activation_dtype  # type: ignore

            if parts.embed is not None and isinstance(getattr(parts.embed, "weight", None), torch.Tensor):
                act_dtype = _default_activation_dtype(model, parts)
        except Exception:
            pass

        tuple_format = _infer_tuple_format(parts.decoder, parts.layers_name)
        stage_output_cls = _resolve_stage_output_exc()
        try:
            from unsloth.models.pp_native import _StageContext  # type: ignore

            ctx = _StageContext(eff_start, eff_end, is_first, is_last, tuple_format)
        except Exception:
            ctx = _LocalStageContext(eff_start, eff_end, is_first, is_last, tuple_format, stage_output_cls)

        # Record full prefix of the layer list BEFORE swapping
        mod_names_before = {id(m): name for name, m in model.named_modules(remove_duplicate=False)}
        layers_prefix = mod_names_before.get(id(parts.layers), "")

        # Drop & stub off-stage layers, closing any off-stage FrozenTableStore (ple)
        closed_stores = 0
        for i in range(n_layers):
            if i not in owned:
                old_layer = parts.layers[i]
                closed_stores += _close_frozen_table_stores_in(old_layer)
                parts.layers[i] = _make_passthrough_layer(i, ctx, old_layer)
                del old_layer

        # Drop & stub off-stage per-layer ModuleDict tables (e.g. engram_tables) if present
        try:
            from unsloth.models.pp_native import _PPTableStub, _layer_tables  # type: ignore

            for _, tables_md in _layer_tables(parts.decoder, parts.layers, parts.layers_name):
                for key in list(tables_md.keys()):
                    if int(key) not in owned:
                        closed_stores += _close_frozen_table_stores_in(tables_md[key])
                        tables_md[key] = _PPTableStub(int(key))
        except Exception:
            pass

        # Stub embed_tokens on non-first stages
        embed_mod = parts.embed
        if not is_first and parts.embed is not None:
            parent, attr = _owner_of(parts.decoder, parts.embed)
            if parent is not None and attr is not None:
                closed_stores += _close_frozen_table_stores_in(parts.embed)
                embed_stub = _make_embedding_stub(parts.embed)
                setattr(parent, attr, embed_stub)
                embed_mod = embed_stub

        # Stub lm_head on non-last stages
        lm_head_mod = parts.lm_head
        if not is_last and parts.lm_head is not None:
            parent, attr = _owner_of(parts.inner, parts.lm_head)
            if parent is not None and attr is not None:
                head_stub = _make_head_stub(parts.lm_head)
                setattr(parent, attr, head_stub)
                lm_head_mod = head_stub

        # Freeze foreign modules (norms, hyper_connection_mixer, etc.) and record their prefixes
        order = list(parts.decoder._modules)
        layers_pos = order.index(parts.layers_name) if parts.layers_name in order else 0
        foreign_modules: List[Any] = []
        seen_foreign_ids: set[int] = set()

        def _mark_foreign(mod: Any) -> None:
            if mod is None or id(mod) in seen_foreign_ids:
                return
            seen_foreign_ids.add(id(mod))
            for p in mod.parameters():
                p.requires_grad_(False)
            foreign_modules.append(mod)

        for name, norm_mod in getattr(parts, "norms", ()):
            input_side = (order.index(name) < layers_pos) if name in order else False
            mine = is_first if input_side else is_last
            if not mine:
                _mark_foreign(norm_mod)

        # Explicitly guard post-layer modules (e.g. Qwen4Exp `hyper_connection_mixer`)
        for post_name in _POST_LAYER_MODULES:
            post_mod = getattr(parts.decoder, post_name, None)
            if post_mod is not None and not is_last:
                _mark_foreign(post_mod)

        if not is_first and embed_mod is not None:
            _mark_foreign(embed_mod)
        if not is_last and lm_head_mod is not None:
            _mark_foreign(lm_head_mod)

        # Build foreign_prefixes covering frozen boundary modules AND all off-stage layer indices
        foreign_prefixes_list: List[str] = []
        for mname, mod in model.named_modules():
            if id(mod) in seen_foreign_ids and mname:
                foreign_prefixes_list.append(mname + ".")
        if layers_prefix:
            for i in range(n_layers):
                if i not in owned:
                    foreign_prefixes_list.append(f"{layers_prefix}.{i}.")
                    # PEFT get_peft_model_state_dict may strip or keep `base_model.model.`
                    if layers_prefix.startswith("base_model.model."):
                        short_lp = layers_prefix[len("base_model.model.") :]
                        foreign_prefixes_list.append(f"{short_lp}.{i}.")
        # Also include short form without `base_model.model.` for foreign boundary modules
        for pfx in list(foreign_prefixes_list):
            if pfx.startswith("base_model.model."):
                foreign_prefixes_list.append(pfx[len("base_model.model.") :])
        foreign_prefixes = tuple(dict.fromkeys(foreign_prefixes_list))

        # Update parts references so dropped embed / lm_head are not pinned alive
        if dataclasses.is_dataclass(parts):
            parts = dataclasses.replace(parts, embed=embed_mod, lm_head=lm_head_mod)
        else:
            parts.embed = embed_mod
            parts.lm_head = lm_head_mod

        # Release any Unsloth pp_load pre-split guards if present
        try:
            from unsloth.models.pp_load import _preload_info, release_preload_guards  # type: ignore

            holder, _ = _preload_info(model)
            if holder is not None:
                release_preload_guards(holder)
        except Exception:
            pass

        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        log(
            f"Wrapped PipelineStageWrapper stage={stage_index}/{total_stages} "
            f"layers=[{eff_start},{eff_end})/{eff_total} is_first={is_first} is_last={is_last} "
            f"closed_frozen_tables={closed_stores} foreign_prefixes={len(foreign_prefixes)} "
            f"act_dtype={act_dtype}"
        )
        return cls(
            model,
            parts=parts,
            ctx=ctx,
            stage_output_cls=stage_output_cls,
            stage_index=int(stage_index),
            total_stages=int(total_stages),
            layer_start=eff_start,
            layer_end=eff_end,
            total_layers=eff_total,
            foreign_prefixes=foreign_prefixes,
            activation_dtype=act_dtype,
        )

    def _run_decoder(
        self,
        *,
        input_ids: Any,
        attention_mask: Any = None,
        position_ids: Any = None,
    ) -> Any:
        raw_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": False,
            "output_attentions": False,
            "output_hidden_states": False,
            "output_router_logits": False,
        }
        if attention_mask is not None:
            raw_kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            raw_kwargs["position_ids"] = position_ids
        call_kwargs = _filter_forward_kwargs(self.parts.decoder.forward, raw_kwargs)
        return self.parts.decoder(**call_kwargs)

    def forward_stage0(
        self,
        input_ids: Any,
        attention_mask: Any = None,
        position_ids: Any = None,
    ) -> Any:
        """Run Stage 0 forward through `embed_tokens` + `layers[layer_start:layer_end]`, catching `_StageOutput`."""
        dev = self.device
        ids = input_ids.to(device=dev)
        mask = attention_mask.to(device=dev) if attention_mask is not None else None
        pos = position_ids.to(device=dev) if position_ids is not None else None

        self.ctx.stage_input = None
        self.ctx.active = True
        try:
            out = self._run_decoder(input_ids=ids, attention_mask=mask, position_ids=pos)
        except self._stage_output_cls as stop:
            return stop.args[0]
        finally:
            self.ctx.active = False
            self.ctx.stage_input = None

        if self.is_last:
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
        raise RuntimeError(
            f"Stage {self.stage_index} forward finished without hitting pass-through boundary at layer {self.layer_end}."
        )

    def _compute_last_stage_loss(
        self,
        hidden: Any,
        labels: Any,
        num_items_in_batch: Optional[int] = None,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        lbl = labels.to(device=hidden.device)
        # Prefer Unsloth's fused stage CE (supports packed `UnslothGGUFOutputHead` with ZERO [B, S, V] logits!)
        try:
            from unsloth.models.pp_native import _fused_stage_loss  # type: ignore

            fused = _fused_stage_loss(self.parts.inner, hidden, lbl, num_items_in_batch)
            if fused is not None:
                return fused
        except Exception:
            pass

        # Fallback: standard shifted causal LM cross-entropy (for dense / synthetic CPU models)
        logits = self.parts.lm_head(hidden)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = lbl[..., 1:].contiguous()
        valid_tokens = int((shift_labels != -100).sum().item())
        if valid_tokens <= 0:
            return shift_logits.sum() * 0.0
        if num_items_in_batch is not None and int(num_items_in_batch) > 0:
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1).long(),
                ignore_index=-100,
                reduction="sum",
            )
            return loss_sum / float(int(num_items_in_batch))
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1).long(),
            ignore_index=-100,
            reduction="mean",
        )

    def forward_downstream(
        self,
        stage_hidden: Any,
        input_ids: Any,
        attention_mask: Any = None,
        labels: Any = None,
        num_items_in_batch: Optional[int] = None,
        position_ids: Any = None,
    ) -> Any:
        """Run downstream stage forward injecting `stage_hidden` into `ctx.stage_input`.

        - Middle stage (`not is_last`): catches `_StageOutput` and returns hidden states for next stage.
        - Final stage (`is_last`): runs `hyper_connection_mixer`/`norm`, and computes loss via
          `_fused_stage_loss` (or standard shifted CE fallback) when `labels` is provided.
        """
        dev = self.device
        h_in = stage_hidden if stage_hidden.device == dev else stage_hidden.to(device=dev)
        ids = input_ids.to(device=dev)
        mask = attention_mask.to(device=dev) if attention_mask is not None else None
        pos = position_ids.to(device=dev) if position_ids is not None else None

        self.ctx.stage_input = h_in
        self.ctx.num_items_in_batch = num_items_in_batch
        self.ctx.active = True
        try:
            out = self._run_decoder(input_ids=ids, attention_mask=mask, position_ids=pos)
        except self._stage_output_cls as stop:
            return stop.args[0]
        finally:
            self.ctx.active = False
            self.ctx.stage_input = None
            self.ctx.num_items_in_batch = None

        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
        if not self.is_last:
            raise RuntimeError(
                f"Middle stage {self.stage_index} forward finished without hitting pass-through boundary."
            )
        if labels is None:
            if self.parts.lm_head is not None and not getattr(self.parts.lm_head, "_unsloth_packed_lm_head", False):
                return self.parts.lm_head(hidden)
            return hidden
        return self._compute_last_stage_loss(hidden, labels, num_items_in_batch=num_items_in_batch)

    def _key_is_foreign(self, key: str) -> bool:
        if self.foreign_prefixes and key.startswith(self.foreign_prefixes):
            return True
        # Belt-and-suspenders: also check `.layers.<idx>.` against owned_layers
        m = re.search(r"\.layers\.(\d+)\.", key)
        if m is not None and int(m.group(1)) not in self.owned_layers:
            return True
        return False

    def extract_owned_peft_state(self) -> Dict[str, Any]:
        """Return THIS stage's owned trainable PEFT/model state dict with exact 1-GPU key names (NO stage prefix)."""
        import torch

        has_peft = bool(getattr(self.model, "peft_config", None))
        if has_peft:
            try:
                from peft import get_peft_model_state_dict  # type: ignore

                with torch.no_grad():
                    raw = get_peft_model_state_dict(self.model)
                return {
                    str(k): v.detach().cpu().clone()
                    for k, v in raw.items()
                    if not self._key_is_foreign(str(k))
                }
            except Exception:
                pass

        out: Dict[str, Any] = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad and not self._key_is_foreign(name):
                    out[str(name)] = param.detach().cpu().clone()
        return out

    def load_owned_peft_state(self, state_dict: Mapping[str, Any]) -> int:
        """Load matching owned keys from a full 1-GPU PEFT/model state dict into this stage."""
        import torch

        if not state_dict:
            return 0
        has_peft = bool(getattr(self.model, "peft_config", None))
        if has_peft:
            try:
                from peft import get_peft_model_state_dict, set_peft_model_state_dict  # type: ignore

                owned_keys = {
                    str(k)
                    for k in get_peft_model_state_dict(self.model).keys()
                    if not self._key_is_foreign(str(k))
                }
                matching = {
                    str(k): (v if isinstance(v, torch.Tensor) else torch.as_tensor(v))
                    for k, v in state_dict.items()
                    if str(k) in owned_keys
                }
                if matching:
                    set_peft_model_state_dict(self.model, matching)
                return len(matching)
            except Exception:
                pass

        loaded = 0
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad or self._key_is_foreign(name):
                    continue
                if name in state_dict:
                    src = state_dict[name]
                    src_t = src if isinstance(src, torch.Tensor) else torch.as_tensor(src)
                    param.data.copy_(src_t.to(device=param.device, dtype=param.dtype))
                    loaded += 1
        return loaded


# ---------------------------------------------------------------------------
# Compact Binary Framing & Deadlock-Free Async TcpPipelineLink
# ---------------------------------------------------------------------------
def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = sock.recv_into(view[got:], nbytes - got)
        if chunk == 0:
            raise ConnectionError(f"TCP pipeline peer closed socket (got {got}/{nbytes} bytes)")
        got += chunk
    return bytes(buf)


def send_frame(sock: socket.socket, msg_type: int, payload: Union[bytes, bytearray, memoryview]) -> None:
    hdr = _FRAME_HEADER.pack(int(msg_type) & 0xFF, len(payload))
    sock.sendall(hdr)
    if payload:
        sock.sendall(payload)


def send_frame_parts(sock: socket.socket, msg_type: int, parts: Sequence[Union[bytes, bytearray, memoryview]]) -> None:
    total_len = sum(len(p) for p in parts)
    sock.sendall(_FRAME_HEADER.pack(int(msg_type) & 0xFF, total_len))
    for part in parts:
        if part:
            sock.sendall(part)


def recv_frame(sock: socket.socket) -> Tuple[int, bytes]:
    hdr = _recv_exact(sock, _FRAME_HEADER.size)
    msg_type, length = _FRAME_HEADER.unpack(hdr)
    payload = _recv_exact(sock, length) if length > 0 else b""
    return int(msg_type), payload


def _dtype_code(dtype: Any) -> int:
    import torch

    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    if dtype == torch.float64:
        return 3
    if dtype == torch.int64:
        return 4
    if dtype == torch.int32:
        return 5
    if dtype == torch.bool:
        return 6
    if dtype == torch.uint8:
        return 7
    return 0  # float32


def _code_to_dtype(code: int) -> Any:
    import torch

    return {
        0: torch.float32,
        1: torch.bfloat16,
        2: torch.float16,
        3: torch.float64,
        4: torch.int64,
        5: torch.int32,
        6: torch.bool,
        7: torch.uint8,
    }.get(int(code), torch.float32)


def _tensor_to_header_and_cpu(tensor: Any, *, wire_bf16: bool = False) -> Tuple[bytes, Any, memoryview]:
    """Detach & stage tensor to CPU memory and return `(header_26b, cpu_holder, raw_byte_view)`."""
    import torch

    t = tensor.detach()
    if wire_bf16 and t.is_floating_point() and t.dtype != torch.bfloat16:
        t = t.to(dtype=torch.bfloat16)
    if t.is_cuda:
        t = t.contiguous()
        try:
            cpu_t = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            cpu_t.copy_(t, non_blocking=False)
        except Exception:
            cpu_t = t.cpu()
    else:
        cpu_t = t.cpu().contiguous()

    shape = tuple(int(d) for d in cpu_t.shape)
    ndim = len(shape)
    if ndim > 6:
        raise ValueError(f"pack_tensor supports up to 6 dimensions, got shape={shape}")
    dims6 = shape + (0,) * (6 - ndim)
    dt_code = _dtype_code(cpu_t.dtype)
    hdr = _TENSOR_HEADER.pack(dt_code, ndim, *dims6)
    if cpu_t.dtype == torch.bfloat16:
        arr = cpu_t.view(torch.uint16).numpy()
    else:
        arr = cpu_t.numpy()
    raw_view = memoryview(arr).cast("B")
    return hdr, (cpu_t, arr), raw_view


def pack_tensor(tensor: Any, *, wire_bf16: bool = False) -> bytes:
    """Serialize a PyTorch tensor to compact `<BB6I` + raw binary bytes (optional bf16 wire compression)."""
    hdr, _, raw_view = _tensor_to_header_and_cpu(tensor, wire_bf16=wire_bf16)
    return hdr + raw_view.tobytes()


def unpack_tensor(payload: Union[bytes, bytearray, memoryview], *, device: Any = None, target_dtype: Any = None) -> Any:
    """Deserialize compact `<BB6I` + raw bytes back to a PyTorch tensor on `device`."""
    import numpy as np
    import torch

    mv = memoryview(payload)
    dt_code, ndim, d0, d1, d2, d3, d4, d5 = _TENSOR_HEADER.unpack_from(mv, 0)
    shape = (d0, d1, d2, d3, d4, d5)[:ndim]
    raw = mv[_TENSOR_HEADER.size :]

    if dt_code == 1:  # bfloat16
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        t = torch.from_numpy(arr).view(torch.bfloat16)
    else:
        np_dt = {
            0: np.float32,
            2: np.float16,
            3: np.float64,
            4: np.int64,
            5: np.int32,
            6: np.bool_,
            7: np.uint8,
        }[dt_code]
        arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
        t = torch.from_numpy(arr)

    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available() and t.numel() >= 4096:
            try:
                t = t.pin_memory().to(device=dev, non_blocking=False)
            except Exception:
                t = t.to(device=dev, non_blocking=False)
        else:
            t = t.to(device=dev, non_blocking=False)
    if target_dtype is not None and t.dtype != target_dtype:
        t = t.to(dtype=target_dtype)
    return t


def _pack_mb_tokens(mb: Mapping[str, Any]) -> bytes:
    """Pack a micro-batch token dict (`input_ids`, optional `attention_mask`, `labels`, `position_ids`)."""
    keys = [k for k in ("input_ids", "attention_mask", "labels", "position_ids") if mb.get(k) is not None]
    chunks: List[bytes] = [struct.pack("<B", len(keys))]
    for k in keys:
        kb = k.encode("ascii")
        tb = pack_tensor(mb[k], wire_bf16=False)
        chunks.append(struct.pack("<HI", len(kb), len(tb)))
        chunks.append(kb)
        chunks.append(tb)
    return b"".join(chunks)


def _unpack_mb_tokens(payload: bytes, *, device: Any = None) -> Dict[str, Any]:
    mv = memoryview(payload)
    n_keys = struct.unpack_from("<B", mv, 0)[0]
    pos = 1
    out: Dict[str, Any] = {}
    for _ in range(n_keys):
        klen, tlen = struct.unpack_from("<HI", mv, pos)
        pos += 6
        key = bytes(mv[pos : pos + klen]).decode("ascii")
        pos += klen
        out[key] = unpack_tensor(mv[pos : pos + tlen], device=device)
        pos += tlen
    return out


def pack_state_dict(state_dict: Mapping[str, Any]) -> bytes:
    """Serialize a dict of tensors (e.g. stage LoRA weights) over TCP."""
    import torch

    buf = io.BytesIO()
    clean = {str(k): v.detach().cpu().contiguous() for k, v in state_dict.items()}
    torch.save(clean, buf)
    return buf.getvalue()


def unpack_state_dict(payload: bytes) -> Dict[str, Any]:
    import torch

    return dict(torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True))


def _configure_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, _TCP_BUF_BYTES)
        except OSError:
            pass


class TcpPipelineLink:
    """Deadlock-free full-duplex async `TCP_NODELAY` socket pair between adjacent stages.

    Runs a dedicated daemon reader thread (routing frames into per-`msg_type` queues and
    propagating EOF / `MSG_ERROR` to wake all waiters immediately) and a dedicated daemon
    writer thread (`send_queue`) so large activation/gradient transfers (25 MB+) overlap
    with GPU compute and NEVER deadlock at `P=2, M>=2`.
    """

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        _configure_socket(self.sock)
        self._closed = False
        self._close_lock = threading.Lock()

        # Receive state guarded by one Condition for both per-type recv & multi-type recv_any
        self._rx_cond = threading.Condition()
        self._rx_by_type: Dict[int, collections.deque[Tuple[int, bytes]]] = collections.defaultdict(collections.deque)
        self._rx_seq = 0
        self._rx_eof = False
        self._rx_error: Optional[BaseException] = None
        self._remote_error: Optional[BaseException] = None

        # Async send state
        self._send_queue: "queue.Queue[Any]" = queue.Queue(maxsize=_SEND_QUEUE_MAX)
        self._tx_error: Optional[BaseException] = None

        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="tcp-pp-reader", daemon=True
        )
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="tcp-pp-writer", daemon=True
        )
        self._reader_thread.start()
        self._writer_thread.start()

    def _wake_receivers_with_error(
        self,
        exc: BaseException,
        *,
        is_eof: bool = False,
        is_remote_error: bool = False,
    ) -> None:
        with self._rx_cond:
            if is_remote_error and self._remote_error is None:
                self._remote_error = exc
            if self._rx_error is None:
                self._rx_error = exc
            if is_eof:
                self._rx_eof = True
            self._rx_cond.notify_all()

    def _reader_loop(self) -> None:
        try:
            while True:
                msg_type, payload = recv_frame(self.sock)
                if msg_type == MSG_ERROR:
                    try:
                        err_obj = json.loads(payload.decode("utf-8", errors="replace"))
                        err_msg = str(err_obj.get("error") or err_obj) if isinstance(err_obj, Mapping) else str(err_obj)
                    except Exception:
                        err_msg = payload.decode("utf-8", errors="replace")
                    self._wake_receivers_with_error(
                        RuntimeError(f"Remote pipeline peer error: {err_msg}"),
                        is_eof=True,
                        is_remote_error=True,
                    )
                    return
                with self._rx_cond:
                    self._rx_seq += 1
                    self._rx_by_type[msg_type].append((self._rx_seq, payload))
                    self._rx_cond.notify_all()
        except BaseException as exc:
            err = exc if isinstance(exc, ConnectionError) else ConnectionError(f"TCP pipeline reader closed: {exc}")
            self._wake_receivers_with_error(err, is_eof=True)

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._send_queue.get()
                if item is _WRITER_STOP:
                    self._send_queue.task_done()
                    return
                if isinstance(item, tuple) and len(item) == 2 and item[0] is _WRITER_FLUSH:
                    item[1].set()
                    self._send_queue.task_done()
                    continue
                msg_type, parts, _holder = item
                try:
                    send_frame_parts(self.sock, msg_type, parts)
                finally:
                    self._send_queue.task_done()
        except BaseException as exc:
            err = exc if isinstance(exc, ConnectionError) else ConnectionError(f"TCP pipeline writer failed: {exc}")
            self._tx_error = err
            self._wake_receivers_with_error(err, is_eof=True)
            # Drain any waiting flush events so flush()/close() never hangs
            while True:
                try:
                    pending = self._send_queue.get_nowait()
                    if isinstance(pending, tuple) and len(pending) == 2 and pending[0] is _WRITER_FLUSH:
                        pending[1].set()
                    self._send_queue.task_done()
                except queue.Empty:
                    break

    @classmethod
    def listen_and_accept(cls, host: str, port: int, *, timeout_sec: float = 60.0) -> Tuple["TcpPipelineLink", int]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, int(port)))
        actual_port = int(srv.getsockname()[1])
        srv.listen(1)
        srv.settimeout(float(timeout_sec))
        try:
            conn, _ = srv.accept()
            conn.settimeout(None)
            return cls(conn), actual_port
        finally:
            srv.close()

    @classmethod
    def listen_once(cls, host: str, port: int, *, timeout_sec: float = 180.0) -> "TcpPipelineLink":
        """Bind `(host, port)`, accept a single downstream stage connection, and close the listener."""
        link, _ = cls.listen_and_accept(host, port, timeout_sec=timeout_sec)
        return link

    @classmethod
    def connect_retry(
        cls,
        host: str,
        port: int,
        *,
        timeout_sec: float = 60.0,
        retry_interval_sec: float = 0.05,
    ) -> "TcpPipelineLink":
        deadline = time.monotonic() + float(timeout_sec)
        last_exc: Optional[BaseException] = None
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(5.0)
                sock.connect((host, int(port)))
                sock.settimeout(None)
                return cls(sock)
            except OSError as exc:
                last_exc = exc
                try:
                    sock.close()
                except OSError:
                    pass
                time.sleep(retry_interval_sec)
        raise ConnectionError(f"Failed to connect TCP pipeline link to {host}:{port}: {last_exc}")

    def _enqueue_send(
        self,
        msg_type: int,
        parts: Sequence[Union[bytes, bytearray, memoryview]],
        holder: Any = None,
    ) -> None:
        if self._tx_error is not None:
            raise self._tx_error
        if self._closed:
            raise ConnectionError("Cannot send on closed TcpPipelineLink")
        self._send_queue.put((int(msg_type), tuple(parts), holder))

    def flush(self, timeout: float = 10.0) -> None:
        if self._tx_error is not None:
            raise self._tx_error
        if self._closed:
            return
        ev = threading.Event()
        self._send_queue.put((_WRITER_FLUSH, ev))
        ev.wait(timeout=max(0.1, float(timeout)))
        if self._tx_error is not None:
            raise self._tx_error

    def _pop_type(self, expected_msg_type: int, *, timeout: Optional[float] = None) -> bytes:
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        with self._rx_cond:
            while True:
                if self._remote_error is not None:
                    raise self._remote_error
                q = self._rx_by_type.get(expected_msg_type)
                if q:
                    _, payload = q.popleft()
                    return payload
                if self._rx_error is not None:
                    raise self._rx_error
                if self._rx_eof:
                    raise ConnectionError(f"TCP pipeline closed while waiting for msg_type={expected_msg_type}")
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"Timed out waiting for msg_type={expected_msg_type}")
                    self._rx_cond.wait(timeout=rem)
                else:
                    self._rx_cond.wait(timeout=0.5)

    def recv_any(
        self,
        allowed_types: Sequence[int],
        *,
        timeout: Optional[float] = None,
    ) -> Optional[Tuple[int, bytes]]:
        """Wait for the oldest arrived frame whose `msg_type` is in `allowed_types`.

        Returns `None` on timeout; raises on EOF / `MSG_ERROR`.
        """
        type_list = tuple(int(t) for t in allowed_types)
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        with self._rx_cond:
            while True:
                if self._remote_error is not None:
                    raise self._remote_error
                best_type: Optional[int] = None
                best_seq: Optional[int] = None
                for t in type_list:
                    q = self._rx_by_type.get(t)
                    if q:
                        seq = q[0][0]
                        if best_seq is None or seq < best_seq:
                            best_seq = seq
                            best_type = t
                if best_type is not None:
                    _, payload = self._rx_by_type[best_type].popleft()
                    return best_type, payload
                if self._rx_error is not None:
                    raise self._rx_error
                if self._rx_eof:
                    raise ConnectionError(f"TCP pipeline closed while waiting for {type_list}")
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return None
                    self._rx_cond.wait(timeout=rem)
                else:
                    self._rx_cond.wait(timeout=0.5)

    def send_tensor(self, msg_type: int, tensor: Any, *, wire_bf16: bool = False) -> None:
        hdr, holder, raw_view = _tensor_to_header_and_cpu(tensor, wire_bf16=wire_bf16)
        self._enqueue_send(msg_type, (hdr, raw_view), holder=holder)

    def recv_tensor(
        self,
        expected_msg_type: int,
        *,
        device: Any = None,
        target_dtype: Any = None,
        timeout: Optional[float] = None,
    ) -> Any:
        payload = self._pop_type(expected_msg_type, timeout=timeout)
        return unpack_tensor(payload, device=device, target_dtype=target_dtype)

    def send_json(self, msg_type: int, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(dict(obj), separators=(",", ":")).encode("utf-8")
        self._enqueue_send(msg_type, (raw,))

    def recv_json(self, expected_msg_type: int, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        payload = self._pop_type(expected_msg_type, timeout=timeout)
        return dict(json.loads(payload.decode("utf-8")))

    def send_bytes(self, msg_type: int, data: Union[bytes, bytearray, memoryview]) -> None:
        self._enqueue_send(msg_type, (bytes(data),))

    def recv_bytes(self, expected_msg_type: int, *, timeout: Optional[float] = None) -> bytes:
        return self._pop_type(expected_msg_type, timeout=timeout)

    def send_error(self, message: str) -> None:
        try:
            self.send_json(MSG_ERROR, {"error": str(message)})
            self.flush(timeout=2.0)
        except Exception:
            pass

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            if self._tx_error is None:
                self._send_queue.put(_WRITER_STOP, timeout=1.0)
                self._writer_thread.join(timeout=3.0)
        except Exception:
            pass
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self._wake_receivers_with_error(ConnectionError("TcpPipelineLink closed"), is_eof=True)
        try:
            self._reader_thread.join(timeout=1.0)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Autograd Functions for Raw-TCP 1F1B Pipeline Boundaries
# ---------------------------------------------------------------------------
_TCP_SEND_FN_CACHE: Any = None
_TCP_RECV_FN_CACHE: Any = None


def _make_tcp_send_fn() -> Any:
    global _TCP_SEND_FN_CACHE
    if _TCP_SEND_FN_CACHE is not None:
        return _TCP_SEND_FN_CACHE
    import torch

    class TcpPipelineSend(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden: torch.Tensor, next_link: TcpPipelineLink, wire_bf16: bool) -> torch.Tensor:
            ctx.next_link = next_link
            ctx.in_dtype = hidden.dtype
            ctx.in_device = hidden.device
            # Copy detached hidden to CPU & enqueue async send; return 1-element dummy so GPU storage frees now!
            next_link.send_tensor(MSG_FWD_TENSOR, hidden.detach(), wire_bf16=wire_bf16)
            return hidden.new_empty((1,))

        @staticmethod
        def backward(ctx, _grad_unused: torch.Tensor):
            grad = ctx.next_link.recv_tensor(
                MSG_BWD_GRAD,
                device=ctx.in_device,
                target_dtype=ctx.in_dtype,
            )
            return grad, None, None

    _TCP_SEND_FN_CACHE = TcpPipelineSend
    return TcpPipelineSend


def _make_tcp_recv_fn() -> Any:
    global _TCP_RECV_FN_CACHE
    if _TCP_RECV_FN_CACHE is not None:
        return _TCP_RECV_FN_CACHE
    import torch

    class TcpPipelineRecv(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            dummy: torch.Tensor,
            prev_link: TcpPipelineLink,
            device: Any,
            dtype: Any,
            wire_bf16: bool,
        ) -> torch.Tensor:
            del dummy
            ctx.prev_link = prev_link
            ctx.wire_bf16 = wire_bf16
            h = prev_link.recv_tensor(MSG_FWD_TENSOR, device=device, target_dtype=dtype)
            h.requires_grad_(True)
            return h

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            ctx.prev_link.send_tensor(MSG_BWD_GRAD, grad_output.detach(), wire_bf16=ctx.wire_bf16)
            return None, None, None, None, None

    _TCP_RECV_FN_CACHE = TcpPipelineRecv
    return TcpPipelineRecv


# ---------------------------------------------------------------------------
# Generic 1F1B Stage Execution Engine (Backward-Compatible for Any P >= 2)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class StageRuntimeStats:
    stage_index: int
    total_stages: int
    layer_start: int
    layer_end: int
    backend: str
    microbatches: int
    loss_value: Optional[float] = None
    elapsed_sec: float = 0.0
    gathered_lora_keys: int = 0


def run_tcp_1f1b_stage_step(
    stage_module: Any,
    *,
    stage_index: int,
    total_stages: int,
    prev_link: Optional[TcpPipelineLink],
    next_link: Optional[TcpPipelineLink],
    microbatches_input: Optional[Sequence[Any]] = None,
    microbatches_target: Optional[Sequence[Any]] = None,
    n_microbatches: int = 1,
    loss_fn: Optional[Callable[[Any, Any], Any]] = None,
    wire_bf16: bool = False,
    device: Any = None,
    dtype: Any = None,
) -> Dict[str, Any]:
    """Execute one full 1F1B micro-batched forward+backward pass on a single pipeline stage."""
    import torch

    t0 = time.monotonic()
    is_first = stage_index == 0
    is_last = stage_index == (total_stages - 1)
    M = max(1, int(len(microbatches_input) if (is_first and microbatches_input is not None) else n_microbatches))
    eff_device = device if device is not None else torch.device("cpu")
    eff_dtype = dtype if dtype is not None else torch.float32
    tcp_send = _make_tcp_send_fn()
    tcp_recv = _make_tcp_recv_fn()

    if is_first and microbatches_input is None:
        raise ValueError("Stage 0 requires microbatches_input")
    if is_last and (microbatches_target is None or loss_fn is None):
        raise ValueError("Final stage requires microbatches_target and loss_fn")

    inflight: List[Tuple[Any, Any]] = []
    num_warmup = min(M, max(0, (total_stages - stage_index - 1))) if not is_last else 0
    fwd_done = 0
    bwd_done = 0
    total_loss = 0.0

    def _do_forward(mb_idx: int) -> None:
        nonlocal total_loss
        if is_first:
            x = microbatches_input[mb_idx].to(device=eff_device)  # type: ignore[index]
            out = stage_module(x)
        else:
            assert prev_link is not None
            dummy = torch.zeros(1, requires_grad=True)
            x = tcp_recv.apply(dummy, prev_link, eff_device, eff_dtype, wire_bf16)
            out = stage_module(x)

        if is_last:
            target = microbatches_target[mb_idx].to(device=eff_device)  # type: ignore[index]
            raw_loss = loss_fn(out, target) / float(M)  # type: ignore[misc]
            total_loss += float(raw_loss.detach().item())
            inflight.append((x, raw_loss))
        else:
            assert next_link is not None
            out_sent = tcp_send.apply(out, next_link, wire_bf16)
            inflight.append((x, out_sent))

    def _do_backward() -> None:
        _, out_node = inflight.pop(0)
        if is_last:
            out_node.backward()
        else:
            out_node.backward(torch.zeros_like(out_node))

    while fwd_done < num_warmup:
        _do_forward(fwd_done)
        fwd_done += 1

    while fwd_done < M:
        _do_forward(fwd_done)
        fwd_done += 1
        _do_backward()
        bwd_done += 1

    while bwd_done < M:
        _do_backward()
        bwd_done += 1

    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "stageIndex": stage_index,
        "microbatches": M,
        "loss": total_loss if is_last else None,
        "elapsedSec": round(elapsed, 4),
    }


def gather_lora_state_to_stage0(
    stage_module: Any,
    *,
    stage_index: int,
    total_stages: int,
    prev_link: Optional[TcpPipelineLink],
    next_link: Optional[TcpPipelineLink],
    stage_prefix: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Gather trainable/LoRA state dicts from stages `1..P-1` upstream onto Stage 0."""
    local_sd: Dict[str, Any] = {}
    prefix = f"{stage_prefix}." if stage_prefix else f"stage_{stage_index}."
    for name, param in stage_module.named_parameters():
        if param.requires_grad:
            local_sd[f"{prefix}{name}"] = param.detach().cpu().clone()

    if stage_index == total_stages - 1:
        merged = local_sd
    else:
        assert next_link is not None
        downstream = unpack_state_dict(next_link.recv_bytes(MSG_LORA_GATHER))
        merged = dict(downstream)
        merged.update(local_sd)

    if stage_index == 0:
        return merged

    assert prev_link is not None
    prev_link.send_bytes(MSG_LORA_GATHER, pack_state_dict(merged))
    return None


# ---------------------------------------------------------------------------
# Stage-0 / Stage-1 Persistent Warm 1F1B Coordinator & Worker Loop
# ---------------------------------------------------------------------------
def _normalize_microbatch(mb: Mapping[str, Any], *, require_labels: bool = True) -> Dict[str, Any]:
    import torch

    def _to_2d(val: Any) -> Any:
        if val is None:
            return None
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        return t.unsqueeze(0) if t.dim() == 1 else t

    input_ids = _to_2d(mb["input_ids"])
    attention_mask = _to_2d(mb.get("attention_mask"))
    position_ids = _to_2d(mb.get("position_ids"))
    labels = _to_2d(mb.get("labels"))
    if labels is None and require_labels:
        labels = input_ids.clone()
    out: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        out["attention_mask"] = attention_mask
    if labels is not None:
        out["labels"] = labels
    if position_ids is not None:
        out["position_ids"] = position_ids
    return out


def _local_grad_sq_norm(params: Sequence[Any]) -> Tuple[float, bool]:
    import torch

    grads = [g.detach() for p in params if (g := getattr(p, "grad", None)) is not None]
    if not grads:
        return 0.0, False

    if hasattr(torch, "_foreach_norm"):
        try:
            by_dev: Dict[Any, List[Any]] = {}
            for g in grads:
                by_dev.setdefault((g.device, g.dtype), []).append(g)
            sq = 0.0
            for group in by_dev.values():
                norms = torch._foreach_norm(group, 2.0)
                stacked = torch.stack([n.to(dtype=torch.float64) for n in norms])
                sq_t = stacked.pow(2).sum()
                val = float(sq_t.item())
                if not math.isfinite(val):
                    return 0.0, True
                sq += val
            return sq, False
        except Exception:
            pass

    sq = 0.0
    non_finite = False
    for g in grads:
        g_fp = g.float()
        if not bool(torch.isfinite(g_fp).all().item()):
            non_finite = True
            break
        sq += float(g_fp.pow(2).sum(dtype=torch.float64).item())
    return sq, non_finite


def _scale_local_grads_(params: Sequence[Any], clip_coef: float) -> None:
    if clip_coef >= 1.0:
        return
    import torch

    grads = [g for p in params if (g := getattr(p, "grad", None)) is not None]
    if not grads:
        return
    if hasattr(torch, "_foreach_mul_"):
        try:
            by_dev: Dict[Any, List[Any]] = {}
            for g in grads:
                by_dev.setdefault((g.device, g.dtype), []).append(g)
            for group in by_dev.values():
                torch._foreach_mul_(group, clip_coef)
            return
        except Exception:
            pass
    for g in grads:
        g.mul_(clip_coef)


def _set_optimizer_lr(optimizer: Any, lr: Optional[float]) -> None:
    if optimizer is None or lr is None:
        return
    val = float(lr)
    for pg in optimizer.param_groups:
        pg["lr"] = val


def _invoke_optimizer_factory(
    optimizer_factory: Callable[..., Any],
    stage_wrapper: PipelineStageWrapper,
    session_cfg: Mapping[str, Any],
) -> Any:
    params = stage_wrapper.trainable_parameters()
    try:
        sig = inspect.signature(optimizer_factory)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(pos_params) == 0 and not has_varargs:
            return optimizer_factory()
        if len(pos_params) == 1 and not has_varargs:
            return optimizer_factory(params)
        return optimizer_factory(params, session_cfg)
    except (TypeError, ValueError):
        try:
            return optimizer_factory(params, session_cfg)
        except TypeError:
            return optimizer_factory(params)


class PipelineStage0Coordinator:
    """Drives persistent warm multi-round 1F1B training & evaluation from Stage 0 over `TcpPipelineLink`."""

    def __init__(
        self,
        stage_wrapper: PipelineStageWrapper,
        link: TcpPipelineLink,
        optimizer: Any,
        *,
        max_grad_norm: float = 1.0,
        wire_bf16: bool = True,
    ) -> None:
        self.stage_wrapper = stage_wrapper
        self.link = link
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else 0.0
        self.wire_bf16 = bool(wire_bf16)
        self._shutdown_sent = False

    def init_remote_session(self, session_cfg: Mapping[str, Any]) -> Dict[str, Any]:
        payload = dict(session_cfg)
        payload.setdefault("maxGradNorm", self.max_grad_norm)
        payload.setdefault("wireBf16", self.wire_bf16)
        self.link.send_json(MSG_INIT_SESSION, payload)
        return self.link.recv_json(MSG_INIT_SESSION)

    def broadcast_lora_state(
        self,
        state_dict: Mapping[str, Any],
        *,
        reset_optimizer: bool = False,
    ) -> None:
        # Idempotently load Stage 0's own owned keys as well as broadcasting to Stage 1
        self.stage_wrapper.load_owned_peft_state(state_dict)
        if reset_optimizer and self.optimizer is not None:
            self.optimizer.state.clear()
        self.link.send_json(
            MSG_LOAD_LORA,
            {"resetOptimizer": bool(reset_optimizer), "numKeys": len(state_dict)},
        )
        self.link.send_bytes(MSG_LOAD_LORA, pack_state_dict(state_dict))
        ack = self.link.recv_json(MSG_LOAD_LORA)
        if not ack.get("ok", True):
            raise RuntimeError(f"Stage 1 failed to load broadcast LoRA state: {ack}")

    def run_train_step(
        self,
        microbatches: Sequence[Mapping[str, Any]],
        *,
        lr: float,
        step_id: int,
    ) -> Dict[str, Any]:
        import torch

        t0 = time.monotonic()
        norm_mbs = [_normalize_microbatch(mb, require_labels=True) for mb in microbatches]
        M = len(norm_mbs)
        if M == 0:
            raise ValueError("run_train_step requires at least 1 micro-batch.")

        total_tokens = 0
        total_valid_tokens = 0
        for mb in norm_mbs:
            mask = mb.get("attention_mask")
            total_tokens += int(mask.sum().item()) if mask is not None else int(mb["input_ids"].numel())
            total_valid_tokens += int((mb["labels"][..., 1:] != -100).sum().item())
        num_items_in_batch = max(1, total_valid_tokens)

        self.stage_wrapper.model.train()
        _set_optimizer_lr(self.optimizer, lr)
        self.optimizer.zero_grad(set_to_none=True)
        in_flight = min(M, max(1, self.stage_wrapper.total_stages))
        self.stage_wrapper.prepare_step_frozen_tables(in_flight=in_flight)

        # 1. Stream step metadata + all M microbatch token payloads asynchronously
        self.link.send_json(
            MSG_STEP_META,
            {
                "stepId": int(step_id),
                "numMicrobatches": M,
                "lr": float(lr) if lr is not None else 0.0,
                "evalOnly": False,
                "numItemsInBatch": int(num_items_in_batch),
                "maxGradNorm": float(self.max_grad_norm),
                "wireBf16": bool(self.wire_bf16),
            },
        )
        for mb in norm_mbs:
            self.link.send_bytes(MSG_MB_TOKENS, _pack_mb_tokens(mb))

        # 2. Deadlock-free 1F1B schedule on Stage 0
        tcp_send = _make_tcp_send_fn()
        inflight: List[Optional[Any]] = []
        num_warmup = min(M, max(1, self.stage_wrapper.total_stages - 1))
        fwd_done = 0
        bwd_done = 0

        def _do_forward(mb_idx: int) -> None:
            mb = norm_mbs[mb_idx]
            h_out = self.stage_wrapper.forward_stage0(
                mb["input_ids"],
                attention_mask=mb.get("attention_mask"),
                position_ids=mb.get("position_ids"),
            )
            if h_out.requires_grad:
                sent_dummy = tcp_send.apply(h_out, self.link, self.wire_bf16)
                inflight.append(sent_dummy)
            else:
                self.link.send_tensor(MSG_FWD_TENSOR, h_out.detach(), wire_bf16=self.wire_bf16)
                inflight.append(None)

        def _do_backward() -> None:
            node = inflight.pop(0)
            if node is not None:
                node.backward(torch.zeros_like(node))
            else:
                # Drain upstream grad frame to keep wire synchronized even if Stage 0 had 0 trainable params
                _ = self.link.recv_tensor(MSG_BWD_GRAD, device="cpu")

        while fwd_done < num_warmup:
            _do_forward(fwd_done)
            fwd_done += 1

        while fwd_done < M:
            _do_forward(fwd_done)
            fwd_done += 1
            _do_backward()
            bwd_done += 1

        while bwd_done < M:
            _do_backward()
            bwd_done += 1

        # 3. Exact global gradient norm clipping across Stage 0 + Stage 1
        local_params = self.stage_wrapper.trainable_parameters()
        sq0, nf0 = _local_grad_sq_norm(local_params)
        remote_gn = self.link.recv_json(MSG_GRAD_NORM)
        sq1 = float(remote_gn.get("sqNorm", 0.0))
        nf1 = bool(remote_gn.get("hasNonFinite", False))
        global_norm = math.sqrt(max(0.0, sq0 + sq1))
        skip_step = bool(nf0 or nf1 or not math.isfinite(global_norm))
        if not skip_step and self.max_grad_norm > 0.0:
            clip_coef = min(1.0, self.max_grad_norm / (global_norm + 1e-6))
        else:
            clip_coef = 1.0
        self.link.send_json(
            MSG_GRAD_NORM,
            {
                "globalNorm": float(global_norm) if math.isfinite(global_norm) else float("nan"),
                "clipCoef": float(clip_coef),
                "skipStep": bool(skip_step),
            },
        )

        if not skip_step:
            _scale_local_grads_(local_params, clip_coef)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # 4. Receive Stage 1 loss summary
        loss_meta = self.link.recv_json(MSG_LOSS_META)
        elapsed = max(1e-6, time.monotonic() - t0)
        return {
            "loss": float(loss_meta.get("loss", 0.0)),
            "gradNorm": float(global_norm) if math.isfinite(global_norm) else 0.0,
            "tokens": int(total_tokens),
            "validTokens": int(total_valid_tokens),
            "elapsedSec": round(elapsed, 4),
            "skipped": bool(skip_step),
        }

    def run_eval_batches(self, microbatches: Sequence[Mapping[str, Any]]) -> List[float]:
        """Run forward-only evaluation across Stage 0 -> Stage 1, returning per-batch mean CE losses."""
        import torch

        norm_mbs = [_normalize_microbatch(mb, require_labels=True) for mb in microbatches]
        M = len(norm_mbs)
        if M == 0:
            return []

        was_training = bool(self.stage_wrapper.model.training)
        self.stage_wrapper.model.eval()
        try:
            self.link.send_json(
                MSG_STEP_META,
                {
                    "stepId": -1,
                    "numMicrobatches": M,
                    "lr": 0.0,
                    "evalOnly": True,
                    "numItemsInBatch": 0,
                    "wireBf16": bool(self.wire_bf16),
                },
            )
            for mb in norm_mbs:
                self.link.send_bytes(MSG_MB_TOKENS, _pack_mb_tokens(mb))

            with torch.no_grad():
                for mb in norm_mbs:
                    h_out = self.stage_wrapper.forward_stage0(
                        mb["input_ids"],
                        attention_mask=mb.get("attention_mask"),
                        position_ids=mb.get("position_ids"),
                    )
                    self.link.send_tensor(MSG_FWD_TENSOR, h_out, wire_bf16=self.wire_bf16)

            meta = self.link.recv_json(MSG_LOSS_META)
            return [float(v) for v in meta.get("evalLosses", [])]
        finally:
            self.stage_wrapper.model.train(was_training)

    def gather_full_peft_state(self) -> Dict[str, Any]:
        """Gather Stage 1's owned PEFT weights and merge with Stage 0's into an exact 1-GPU PEFT dict."""
        self.link.send_json(MSG_LORA_GATHER, {"request": "peft_state"})
        remote_bytes = self.link.recv_bytes(MSG_LORA_GATHER)
        remote_sd = unpack_state_dict(remote_bytes)
        local_sd = self.stage_wrapper.extract_owned_peft_state()
        merged = dict(remote_sd)
        merged.update(local_sd)
        return merged

    def shutdown(self) -> None:
        if self._shutdown_sent:
            return
        self._shutdown_sent = True
        try:
            self.link.send_json(MSG_DONE, {"reason": "shutdown"})
            self.link.flush(timeout=5.0)
        except Exception:
            pass
        self.link.close()


def run_stage1_worker_loop(
    stage_wrapper: PipelineStageWrapper,
    link: TcpPipelineLink,
    optimizer_factory: Callable[..., Any],
    *,
    wire_bf16: bool = True,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Persistent Stage-1 worker loop serving init, LoRA load/rollback, 1F1B train, eval, gather, and shutdown."""
    import torch

    session_cfg: Dict[str, Any] = {}
    eff_wire_bf16 = bool(wire_bf16)
    optimizer: Any = None
    steps_served = 0
    eval_batches_served = 0
    gathers_served = 0
    tcp_recv = _make_tcp_recv_fn()

    def _ensure_optimizer() -> Any:
        nonlocal optimizer
        if optimizer is None:
            optimizer = _invoke_optimizer_factory(optimizer_factory, stage_wrapper, session_cfg)
        return optimizer

    control_types = (MSG_INIT_SESSION, MSG_LOAD_LORA, MSG_STEP_META, MSG_LORA_GATHER, MSG_DONE)
    try:
        while True:
            if stop_check is not None and stop_check():
                log("Stage 1 stop_check triggered; exiting worker loop cleanly.")
                break
            poll_timeout = 0.25 if stop_check is not None else 2.0
            got = link.recv_any(control_types, timeout=poll_timeout)
            if got is None:
                continue
            msg_type, payload = got

            if msg_type == MSG_DONE:
                log(
                    f"Stage 1 received MSG_DONE (steps={steps_served}, eval_batches={eval_batches_served}, "
                    f"gathers={gathers_served})."
                )
                break

            if msg_type == MSG_INIT_SESSION:
                session_cfg = dict(json.loads(payload.decode("utf-8")))
                if "wireBf16" in session_cfg:
                    eff_wire_bf16 = bool(session_cfg["wireBf16"])
                optimizer = _invoke_optimizer_factory(optimizer_factory, stage_wrapper, session_cfg)
                link.send_json(
                    MSG_INIT_SESSION,
                    {
                        "ok": True,
                        "stageIndex": stage_wrapper.stage_index,
                        "totalStages": stage_wrapper.total_stages,
                        "layerStart": stage_wrapper.layer_start,
                        "layerEnd": stage_wrapper.layer_end,
                        "trainableParams": sum(p.numel() for p in stage_wrapper.trainable_parameters()),
                    },
                )
                continue

            if msg_type == MSG_LOAD_LORA:
                hdr = dict(json.loads(payload.decode("utf-8")))
                sd_bytes = link.recv_bytes(MSG_LOAD_LORA)
                sd = unpack_state_dict(sd_bytes)
                loaded_keys = stage_wrapper.load_owned_peft_state(sd)
                if hdr.get("resetOptimizer"):
                    if optimizer is not None:
                        optimizer.state.clear()
                    else:
                        optimizer = _invoke_optimizer_factory(optimizer_factory, stage_wrapper, session_cfg)
                link.send_json(MSG_LOAD_LORA, {"ok": True, "loadedKeys": int(loaded_keys)})
                continue

            if msg_type == MSG_LORA_GATHER:
                owned_sd = stage_wrapper.extract_owned_peft_state()
                link.send_bytes(MSG_LORA_GATHER, pack_state_dict(owned_sd))
                gathers_served += 1
                continue

            if msg_type == MSG_STEP_META:
                meta = dict(json.loads(payload.decode("utf-8")))
                M = max(1, int(meta.get("numMicrobatches", 1)))
                eval_only = bool(meta.get("evalOnly", False))
                step_wire_bf16 = bool(meta.get("wireBf16", eff_wire_bf16))
                dev = stage_wrapper.device
                act_dtype = stage_wrapper.activation_dtype

                if eval_only:
                    was_training = bool(stage_wrapper.model.training)
                    stage_wrapper.model.eval()
                    eval_losses: List[float] = []
                    try:
                        with torch.no_grad():
                            for _ in range(M):
                                mb = _unpack_mb_tokens(link.recv_bytes(MSG_MB_TOKENS), device=dev)
                                h_in = link.recv_tensor(MSG_FWD_TENSOR, device=dev, target_dtype=act_dtype)
                                loss_t = stage_wrapper.forward_downstream(
                                    h_in,
                                    input_ids=mb["input_ids"],
                                    attention_mask=mb.get("attention_mask"),
                                    labels=mb.get("labels"),
                                    num_items_in_batch=None,
                                    position_ids=mb.get("position_ids"),
                                )
                                eval_losses.append(float(loss_t.detach().item()))
                    finally:
                        stage_wrapper.model.train(was_training)
                    eval_batches_served += len(eval_losses)
                    link.send_json(MSG_LOSS_META, {"evalLosses": eval_losses})
                    continue

                # Training 1F1B step on final stage
                opt = _ensure_optimizer()
                stage_wrapper.model.train()
                lr = meta.get("lr")
                _set_optimizer_lr(opt, float(lr) if lr is not None else None)
                opt.zero_grad(set_to_none=True)
                num_items_in_batch = max(1, int(meta.get("numItemsInBatch", 1)))
                stage_wrapper.prepare_step_frozen_tables(in_flight=min(M, max(1, stage_wrapper.total_stages)))

                total_loss = 0.0
                for _ in range(M):
                    mb = _unpack_mb_tokens(link.recv_bytes(MSG_MB_TOKENS), device=dev)
                    dummy = torch.zeros(1, requires_grad=True)
                    h_in = tcp_recv.apply(dummy, link, dev, act_dtype, step_wire_bf16)
                    loss_m = stage_wrapper.forward_downstream(
                        h_in,
                        input_ids=mb["input_ids"],
                        attention_mask=mb.get("attention_mask"),
                        labels=mb.get("labels"),
                        num_items_in_batch=num_items_in_batch,
                        position_ids=mb.get("position_ids"),
                    )
                    total_loss += float(loss_m.detach().item())
                    # Immediately backward & enqueue MSG_BWD_GRAD asynchronously so GPU overlaps transfer!
                    loss_m.backward()

                # Exact global gradient norm exchange
                local_params = stage_wrapper.trainable_parameters()
                sq1, nf1 = _local_grad_sq_norm(local_params)
                link.send_json(MSG_GRAD_NORM, {"sqNorm": float(sq1), "hasNonFinite": bool(nf1)})
                clip_msg = link.recv_json(MSG_GRAD_NORM)
                skip_step = bool(clip_msg.get("skipStep", False))
                clip_coef = float(clip_msg.get("clipCoef", 1.0))
                if not skip_step:
                    _scale_local_grads_(local_params, clip_coef)
                    opt.step()
                opt.zero_grad(set_to_none=True)

                steps_served += 1
                link.send_json(
                    MSG_LOSS_META,
                    {
                        "stepId": int(meta.get("stepId", steps_served)),
                        "loss": float(total_loss),
                        "microbatches": M,
                    },
                )
    except Exception as exc:
        if not isinstance(exc, ConnectionError):
            link.send_error(f"{type(exc).__name__}: {exc}")
            raise
        log(f"Stage 1 peer connection closed cleanly ({exc}).")
    return {
        "stepsServed": steps_served,
        "evalBatchesServed": eval_batches_served,
        "gathersServed": gathers_served,
    }


# ---------------------------------------------------------------------------
# Standard 1-GPU PEFT Adapter Saving (compatible with export_adapter.py & Rust)
# ---------------------------------------------------------------------------
def _json_safe_config_value(val: Any) -> Any:
    if isinstance(val, set):
        return sorted(_json_safe_config_value(v) for v in val)
    if isinstance(val, (list, tuple)):
        return [_json_safe_config_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_config_value(v) for k, v in val.items()}
    if hasattr(val, "value") and not isinstance(val, (int, float, str, bool)):
        return _json_safe_config_value(val.value)
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


def save_gathered_peft_adapter(
    model: Any,
    gathered_state: Mapping[str, Any],
    out_dir: Union[str, Path],
    adapter_config: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write standard 1-GPU `adapter_model.safetensors` + `adapter_config.json` from gathered PP state."""
    import torch
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors = {
        str(k): (v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else torch.as_tensor(v).cpu().contiguous())
        for k, v in gathered_state.items()
    }
    if not tensors:
        raise ValueError("save_gathered_peft_adapter received an empty gathered_state dict.")

    st_target = out_path / "adapter_model.safetensors"
    st_tmp = out_path / f".adapter_model.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        save_file(tensors, str(st_tmp), metadata={"format": "pt"})
        os.replace(str(st_tmp), str(st_target))
    except Exception:
        try:
            st_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    cfg_dict: Dict[str, Any] = {}
    peft_cfgs = getattr(model, "peft_config", None) if model is not None else None
    if isinstance(peft_cfgs, Mapping) and peft_cfgs:
        active = getattr(model, "active_adapter", None)
        if isinstance(active, (list, tuple)):
            active = active[0] if active else None
        chosen_cfg = peft_cfgs.get(active) if active in peft_cfgs else next(iter(peft_cfgs.values()))
        if hasattr(chosen_cfg, "to_dict") and callable(chosen_cfg.to_dict):
            cfg_dict = _json_safe_config_value(chosen_cfg.to_dict())
        elif isinstance(chosen_cfg, Mapping):
            cfg_dict = _json_safe_config_value(dict(chosen_cfg))

    if not cfg_dict:
        cfg_dict = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "bias": "none",
            "inference_mode": True,
        }

    if adapter_config:
        for k, v in adapter_config.items():
            if v is not None:
                cfg_dict[str(k)] = _json_safe_config_value(v)

    cfg_dict.setdefault("peft_type", "LORA")
    cfg_dict.setdefault("task_type", "CAUSAL_LM")
    cfg_dict.setdefault("inference_mode", True)

    cfg_target = out_path / "adapter_config.json"
    cfg_tmp = out_path / f".adapter_config.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        cfg_tmp.write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(str(cfg_tmp), str(cfg_target))
    except Exception:
        try:
            cfg_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return out_path


# ---------------------------------------------------------------------------
# Helpers & CLI Entrypoint (Persistent Warm Stage 1+ Worker)
# ---------------------------------------------------------------------------
def _run_round_hygiene() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
        except Exception:
            pass


def _infer_total_layers_from_gguf(gguf_path: Optional[Path]) -> Optional[int]:
    if gguf_path is None or not gguf_path.is_file():
        return None
    try:
        from unsloth_zoo.frozen_table_store import read_gguf_header  # type: ignore

        meta, _, _ = read_gguf_header(str(gguf_path))
        arch = str(meta.get("general.architecture") or "").strip()
        if arch:
            bc = meta.get(f"{arch}.block_count")
            if isinstance(bc, int) and bc > 0:
                nextn = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
                return max(1, bc - nextn)
    except Exception:
        pass
    return None


def _parse_target_modules_arg(raw: Optional[str], cfg: Mapping[str, Any]) -> Tuple[Any, bool]:
    """Return `(target_modules_for_peft, is_regex)`."""
    if raw is not None and str(raw).strip():
        s = str(raw).strip()
        if s.startswith(".*") or s.startswith("^"):
            return s, True
        parts = [tok.strip() for tok in s.split(",") if tok.strip()]
        if len(parts) == 1 and (parts[0].startswith(".*") or parts[0].startswith("^")):
            return parts[0], True
        return parts, False
    cfg_tm = cfg.get("target_modules")
    if isinstance(cfg_tm, str) and cfg_tm.strip():
        return cfg_tm.strip(), (cfg_tm.strip().startswith(".*") or cfg_tm.strip().startswith("^"))
    if isinstance(cfg_tm, (list, tuple)) and cfg_tm:
        return [str(x) for x in cfg_tm], False
    return ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"], False


def _build_stage_optimizer(params: Sequence[Any], session_cfg: Mapping[str, Any]) -> Any:
    import torch

    lr = float(session_cfg.get("lr", session_cfg.get("learning_rate", 2e-5)))
    wd = float(session_cfg.get("weightDecay", session_cfg.get("weight_decay", 0.01)))
    if torch.cuda.is_available():
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generalized Split-Layer 1F1B Pipeline Model Parallelism Runner")
    p.add_argument("--coordinator-url", default=None)
    p.add_argument("--token", default=None)
    p.add_argument("--local-agent-url", default=None)
    p.add_argument("--node-id", default=socket.gethostname())
    p.add_argument("--session-id", default=None)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--workspace", default=None)
    p.add_argument("--model-cache-dir", default=None)
    p.add_argument("--stage-index", type=int, required=False, default=0)
    p.add_argument("--total-stages", type=int, required=False, default=1)
    p.add_argument("--layer-start", type=int, default=0)
    p.add_argument("--layer-end", type=int, default=0)
    p.add_argument("--total-layers", type=int, default=None)
    p.add_argument("--master-addr", default="127.0.0.1")
    p.add_argument("--master-port", type=int, default=29500)
    p.add_argument("--peer-rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--backend", default="auto", choices=["auto", "pp_native", "tcp_1f1b"])
    p.add_argument("--schedule", default="1f1b", choices=["1f1b", "gpipe"])
    p.add_argument("--transport", default=None)
    p.add_argument("--base-model-tag", default=None)
    p.add_argument("--base-model-digest", default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--use-rslora", default=None)
    p.add_argument("--target-modules", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--base-checkpoint-round", type=int, default=None)
    p.add_argument("--base-checkpoint-sha256", default=None)
    p.add_argument("--gpu-device-index", type=int, default=None)
    p.add_argument("--connect-timeout", type=float, default=300.0)
    p.add_argument("--config", default=None)
    p.add_argument("--probe", action="store_true", help="Print backend availability probe JSON and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, unknown_args = build_parser().parse_known_args(argv)
    if unknown_args:
        log(f"Ignoring unrecognized extra CLI args: {unknown_args}")
    if args.probe:
        pp_ok, pp_reason = probe_pp_native_available()
        selected = select_pipeline_backend(args.backend)
        print(
            json.dumps(
                {
                    "ppNativeAvailable": pp_ok,
                    "ppNativeReason": pp_reason,
                    "selectedBackend": selected,
                    "platform": sys.platform,
                },
                indent=2,
            )
        )
        return 0

    if args.gpu_device_index is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu_device_index))

    backend = select_pipeline_backend(args.backend, is_gguf=True)
    log(
        f"Starting persistent warm pipeline stage {args.stage_index}/{args.total_stages} "
        f"layers=[{args.layer_start},{args.layer_end}) backend={backend} "
        f"schedule={args.schedule} master={args.master_addr}:{args.master_port}"
    )

    cli: Optional[cc.ClusterControlClient] = None
    if args.coordinator_url or args.local_agent_url:
        cli = cc.ClusterControlClient(
            coordinator_url=args.coordinator_url or args.local_agent_url,
            auth_token=args.token,
            local_worker_url=args.local_agent_url or cc.DEFAULT_LOCAL_WORKER_URL,
        )

    def _report_phase(phase: str, *, worker_error: Optional[str] = None) -> None:
        if cli is not None:
            cli.report_worker_phase(phase, worker_error=worker_error)

    if int(args.stage_index) < 1:
        # Stage 0 is driven in-process by continuous_trainer.py (PipelineStage0Coordinator)
        try:
            _report_phase("training")
            log("Stage 0 CLI stub invoked directly; Stage 0 orchestration runs inside continuous_trainer.py.")
            return 0
        finally:
            _run_round_hygiene()
            if cli is not None:
                cli.close()

    link: Optional[TcpPipelineLink] = None
    try:
        _report_phase("syncing_model")
        import cluster_worker_runner as cwr  # noqa: E402
        import train_lora  # noqa: E402

        work_dir = Path(args.workspace) if args.workspace else Path(tempfile.mkdtemp(prefix="oflo_pp_stage_"))
        work_dir.mkdir(parents=True, exist_ok=True)
        cfg: Dict[str, Any] = {}
        if args.config and Path(args.config).is_file():
            cfg = train_lora.load_config(Path(args.config))

        if args.max_seq_len is not None:
            cfg["max_seq_len"] = int(args.max_seq_len)
        cfg["gguf_packed"] = True
        cfg["forbid_disk_offload"] = True
        cfg.setdefault("hf_home", str(work_dir / "hf-cache"))
        hf_home = train_lora.configure_hf_env(cfg)
        status_path = train_lora.safe_status_path(
            cfg.get("status_file"),
            fallback=work_dir / f"pp-stage{args.stage_index}-status.json",
        )

        # Resolve cached GGUF shard from model-cache
        resolved_gguf = cwr.resolve_cached_gguf_path(
            args.model_cache_dir,
            args.base_model_digest,
            args.base_model_tag,
            work_dir,
        )
        if resolved_gguf is not None:
            cfg["local_gguf_shard1"] = str(resolved_gguf)
        elif not cfg.get("local_gguf_shard1"):
            raise FileNotFoundError(
                f"Could not locate cached GGUF in model_cache_dir={args.model_cache_dir!r} "
                f"(tag={args.base_model_tag!r}, digest={args.base_model_digest!r})"
            )

        is_first = int(args.stage_index) == 0
        is_last = int(args.stage_index) == (int(args.total_stages) - 1)
        total_layers = (
            int(args.total_layers)
            if args.total_layers is not None and int(args.total_layers) > 0
            else (
                int(args.layer_end)
                if (is_last and int(args.layer_end) > 0)
                else (_infer_total_layers_from_gguf(resolved_gguf) or max(int(args.layer_end), 40))
            )
        )
        stage_slice = (int(args.layer_start), int(args.layer_end), int(total_layers), is_first, is_last)
        log(
            f"Loading ONLY stage {args.stage_index} slice={stage_slice} from "
            f"{cfg.get('local_gguf_shard1')} (ZERO CPU offload)..."
        )
        t_load0 = time.monotonic()
        model, _tokenizer, base_label = train_lora.load_model_unsloth_gguf(
            cfg=cfg,
            hf_home=hf_home,
            status_path=status_path,
            run_start_ts=time.time(),
            offload_layers_override=0,
            offload_embedding_override=False,
            disable_hf_fallback=True,
            stage_slice=stage_slice,
        )
        log(f"Loaded stage {args.stage_index} base slice ({base_label}) in {time.monotonic() - t_load0:.1f}s")

        # Install placeholder-aware LoRA init before PEFT attachment
        try:
            from unsloth.models.pp_load import install_placeholder_aware_lora_init  # type: ignore

            install_placeholder_aware_lora_init()
        except ImportError:
            pass

        # Attach PEFT LoRA with 1F1B-safe gradient checkpointing check
        from unsloth import FastLanguageModel  # type: ignore

        slot_lease = _check_zoo_slot_lease()
        gc_mode: Any = True if (slot_lease is False) else "unsloth"
        eff_r = int(args.lora_r if args.lora_r is not None else cfg.get("lora_r", 16))
        eff_alpha = int(args.lora_alpha if args.lora_alpha is not None else cfg.get("lora_alpha", 16))
        if args.use_rslora is not None:
            eff_rslora = str(args.use_rslora).strip().lower() in ("1", "true", "yes", "on")
        else:
            eff_rslora = bool(cfg.get("use_rslora", True))
        eff_seq = int(args.max_seq_len if args.max_seq_len is not None else cfg.get("max_seq_len", 1536))
        tm_val, tm_is_regex = _parse_target_modules_arg(args.target_modules, cfg)
        gguf_arch = str(cfg.get("gguf_arch", "qwen4exp")).lower()

        # Resolve exact total_layers & model_type from loaded model config if available
        actual_total_layers = total_layers
        detected_model_type = ""
        m_cfg = getattr(_unwrap_model(model), "config", None)
        if m_cfg is not None:
            get_tc = getattr(m_cfg, "get_text_config", None)
            tc = get_tc() if callable(get_tc) else m_cfg
            nhl = getattr(tc, "num_hidden_layers", None)
            if isinstance(nhl, int) and nhl > 0:
                actual_total_layers = nhl
            detected_model_type = str(getattr(tc, "model_type", "") or "").lower()

        peft_kwargs: Dict[str, Any] = {
            "r": eff_r,
            "lora_alpha": eff_alpha,
            "lora_dropout": float(cfg.get("lora_dropout", 0.0)),
            "use_rslora": eff_rslora,
            "bias": "none",
            "use_gradient_checkpointing": gc_mode,
            "max_seq_length": eff_seq,
            "random_state": 3407,
            "target_modules": tm_val,
        }
        is_qwen4 = ("qwen4" in detected_model_type) or (
            not detected_model_type and str(cfg.get("gguf_arch", "")).lower() == "qwen4exp"
        )
        if tm_is_regex or (is_qwen4 and bool(cfg.get("skip_moe_routed_experts", True))):
            if not tm_is_regex and args.target_modules is None:
                peft_kwargs["target_modules"] = train_lora.QWEN4_TARGET_REGEX
            peft_kwargs["target_parameters"] = []

        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)

        stage_wrapper = PipelineStageWrapper.from_model(
            model,
            stage_index=int(args.stage_index),
            total_stages=int(args.total_stages),
            layer_start=int(args.layer_start),
            layer_end=int(args.layer_end),
            total_layers=actual_total_layers,
        )

        _report_phase("ready")
        log(
            f"Stage {args.stage_index} ready; connecting to Stage 0 at "
            f"{args.master_addr}:{args.master_port} (timeout={args.connect_timeout}s)..."
        )
        link = TcpPipelineLink.connect_retry(
            args.master_addr,
            int(args.master_port),
            timeout_sec=float(args.connect_timeout),
        )
        _report_phase("training")
        log(f"Stage {args.stage_index} connected to Stage 0; entering persistent 1F1B worker loop.")
        summary = run_stage1_worker_loop(
            stage_wrapper,
            link,
            _build_stage_optimizer,
            wire_bf16=True,
        )
        log(f"Stage {args.stage_index} worker loop finished cleanly: {summary}")
        _report_phase("idle")
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        log(f"ERROR in pipeline stage {args.stage_index}: {err_msg}")
        _report_phase("error", worker_error=err_msg)
        return 1
    finally:
        if link is not None:
            link.close()
        _run_round_hygiene()
        if cli is not None:
            cli.close()


if __name__ == "__main__":
    raise SystemExit(main())
