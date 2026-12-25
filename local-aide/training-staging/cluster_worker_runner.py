#!/usr/bin/env python3
"""
Persistent warm-model cluster worker runner invoked by Rust `worker_agent` (:11438).

Supports all 3 heterogeneous worker tiers with zero silent failures:
  - Tier 1 (`full_gpu`): Keeps base model warm in VRAM across rounds (`load_model_and_tokenizer`
    called once), pulls per-round shards from `:11438`, runs `run_lora_round_in_process`,
    and uploads SHA-256-verified deltas.
  - Tier 2 (`cpu_offload`): Keeps base model warm via native Unsloth `offload_layers`,
    `offload_embedding`, `unsloth_tiled_mlp`, and `UNSLOTH_OFFLOAD_DISK=0` (or HF
    `max_memory`/`device_map` fallback when Unsloth is absent), enforcing identical
    unified `lora_r`, `lora_alpha`, and `target_modules` (Invariant 2).
  - Tier 3 (`eval_offload`): Claims and executes parallel compute work units
    (`grpo_rollout`, `blind_audit_eval`, `dataset_scoring`) from `:11438`.

All phase transitions, throughput metrics, and explicit errors are reported live to
local `POST http://127.0.0.1:11438/oflo/cluster/worker/phase`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import gc
import importlib
import inspect
import json
import math
import os
import re
import shutil
import socket
import struct
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import eval_metrics  # noqa: E402
import method_runners  # noqa: E402
import train_lora  # noqa: E402

try:
    import grpo_rewards  # noqa: E402
except ImportError:
    grpo_rewards = None  # type: ignore

try:
    import wire_codec  # noqa: E402
except ImportError:
    wire_codec = None  # type: ignore

try:
    import background_uploader  # noqa: E402
except ImportError:
    background_uploader = None  # type: ignore

DEFAULT_EVAL_TASK_KINDS: Tuple[str, ...] = (
    "anchor_eval",
    "fresh_eval",
    "blind_audit_eval",
    "grpo_rollout",
    "dpo_scoring",
    "dataset_scoring",
)


def _get_wire_codec() -> Any:
    global wire_codec
    if wire_codec is None:
        try:
            wire_codec = importlib.import_module("wire_codec")
        except Exception:
            return None
    return wire_codec


def _get_background_uploader() -> Any:
    global background_uploader
    if background_uploader is None:
        try:
            background_uploader = importlib.import_module("background_uploader")
        except Exception:
            return None
    return background_uploader


def _get_grpo_rewards() -> Any:
    global grpo_rewards
    if grpo_rewards is None:
        try:
            grpo_rewards = importlib.import_module("grpo_rewards")
        except Exception:
            return None
    return grpo_rewards


def _normalize_sync_mode(raw: Any, default: str = "sync_barrier") -> str:
    val = str(raw or "").strip().lower().replace("-", "_")
    if val in ("async_bounded", "bounded_async_wifi", "boundedasyncwifi", "bounded_async", "async"):
        return "async_bounded"
    if val in ("sync_barrier", "synchronous_wired", "synchronouswired", "sync", "wired"):
        return "sync_barrier"
    if val in ("tier3_offload", "tier3offload", "eval_offload"):
        return "tier3_offload"
    return default


def _snapshot_weights_fp32_cpu(weights: Mapping[str, Any]) -> Dict[str, Any]:
    """Detach and pin LoRA weights onto CPU fp32 for catastrophic-cancellation-free delta subtraction."""
    torch_mod = sys.modules.get("torch")
    out: Dict[str, Any] = {}
    for k, v in weights.items():
        if torch_mod is not None and isinstance(v, torch_mod.Tensor):
            t = v.detach().to(device="cpu")
            if t.is_floating_point():
                t = t.to(dtype=torch_mod.float32)
            out[str(k)] = t.contiguous().clone()
        elif hasattr(v, "astype") and callable(v.astype):
            try:
                out[str(k)] = v.astype("float32", copy=True)
            except Exception:
                out[str(k)] = copy.deepcopy(v)
        else:
            out[str(k)] = copy.deepcopy(v)
    return out


def _compute_delta_tensors_safe(
    after_weights: Mapping[str, Any],
    anchor_weights_cpu: Mapping[str, Any],
    *,
    wire_dtype: str = "bf16",
) -> Dict[str, Any]:
    """Subtract `after_weights - anchor_weights_cpu` in fp32 before casting to `wire_dtype`."""
    wc = _get_wire_codec()
    if wc is not None and callable(getattr(wc, "compute_delta_tensors", None)):
        return dict(wc.compute_delta_tensors(after_weights, anchor_weights_cpu, wire_dtype=wire_dtype))

    torch_mod = sys.modules.get("torch")
    norm_dt = str(wire_dtype or "bf16").strip().lower()
    target_torch_dt = None
    if torch_mod is not None:
        if norm_dt in ("bf16", "bfloat16"):
            target_torch_dt = torch_mod.bfloat16
        elif norm_dt in ("fp16", "float16", "half"):
            target_torch_dt = torch_mod.float16
        else:
            target_torch_dt = torch_mod.float32

    def _sub_nested(a: Any, b: Any) -> Any:
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return [_sub_nested(x, y) for x, y in zip(a, b)]
        return float(a) - float(b)

    delta: Dict[str, Any] = {}
    for k, after_v in after_weights.items():
        base_v = anchor_weights_cpu[k]
        if torch_mod is not None and isinstance(after_v, torch_mod.Tensor):
            a32 = after_v.detach().to(device="cpu", dtype=torch_mod.float32)
            b32 = (
                base_v.detach().to(device="cpu", dtype=torch_mod.float32)
                if isinstance(base_v, torch_mod.Tensor)
                else torch_mod.as_tensor(base_v, dtype=torch_mod.float32, device="cpu")
            )
            diff = a32 - b32
            if target_torch_dt is not None and diff.dtype != target_torch_dt:
                diff = diff.to(dtype=target_torch_dt)
            delta[str(k)] = diff.contiguous()
        elif hasattr(after_v, "astype") and hasattr(base_v, "astype"):
            diff_np = after_v.astype("float32") - base_v.astype("float32")
            if norm_dt in ("fp16", "float16", "half"):
                diff_np = diff_np.astype("float16")
            delta[str(k)] = diff_np
        else:
            delta[str(k)] = _sub_nested(after_v, base_v)
    return delta


def _check_weights_finite_local(weights: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
    bu = _get_background_uploader()
    if bu is not None and callable(getattr(bu, "check_tensors_finite", None)):
        return bu.check_tensors_finite(weights)
    torch_mod = sys.modules.get("torch")

    def _all_finite_nested(x: Any) -> bool:
        if isinstance(x, (list, tuple)):
            return all(_all_finite_nested(i) for i in x)
        return math.isfinite(float(x))

    for k, v in weights.items():
        if torch_mod is not None and isinstance(v, torch_mod.Tensor):
            if not bool(torch_mod.isfinite(v.detach()).all().item()):
                return False, str(k)
        elif hasattr(v, "dtype") and hasattr(v, "shape"):
            try:
                import numpy as _np  # type: ignore

                if not bool(_np.isfinite(v).all()):
                    return False, str(k)
            except Exception:
                pass
        else:
            if not _all_finite_nested(v):
                return False, str(k)
    return True, None

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def set_windows_keep_awake(enabled: bool) -> bool:
    """Keep Windows awake during active training rounds (safe no-op off Windows)."""
    if os.name != "nt":
        return False
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if enabled else _ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return True
    except Exception:
        return False


def sweep_stale_worker_temp_dirs(max_age_sec: float = 3600.0) -> int:
    """Remove orphaned `%TEMP%\\oflo_worker_*` directories older than `max_age_sec`."""
    removed = 0
    tmp_root = Path(tempfile.gettempdir())
    cutoff = time.time() - max(60.0, float(max_age_sec))
    try:
        entries = list(tmp_root.glob("oflo_worker_*"))
    except OSError:
        return 0
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def cast_weights_for_wire(weights: Mapping[str, Any], *, wire_dtype: str = "bf16") -> Dict[str, Any]:
    """Cast floating-point LoRA tensors to `bf16`, `fp16`, or `fp32` for lossless wire transfer."""
    wc = _get_wire_codec()
    norm = str(wire_dtype or "bf16").strip().lower()
    if wc is not None and callable(getattr(wc, "cast_weights_for_wire", None)):
        try:
            return dict(wc.cast_weights_for_wire(weights, wire_dtype=norm))
        except Exception:
            pass
    if norm not in ("bf16", "bfloat16", "fp16", "float16", "half"):
        return dict(weights)
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return dict(weights)
    target_dt = torch_mod.bfloat16 if norm in ("bf16", "bfloat16") else torch_mod.float16
    out: Dict[str, Any] = {}
    for k, v in weights.items():
        if isinstance(v, torch_mod.Tensor) and v.is_floating_point() and v.dtype != target_dt:
            out[str(k)] = v.detach().cpu().to(dtype=target_dt)
        else:
            out[str(k)] = v
    return out


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [cluster_worker_runner] {msg}", flush=True)


def _tensor_shape(val: Any) -> Tuple[int, ...]:
    if hasattr(val, "shape"):
        return tuple(int(d) for d in val.shape)
    shape: List[int] = []
    cur = val
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return tuple(shape)


def assert_unified_lora_shape(
    adapter_config: Mapping[str, Any],
    *,
    expected_lora_r: Optional[int] = None,
    expected_lora_alpha: Optional[int] = None,
    expected_target_modules: Optional[Sequence[str]] = None,
    weights: Optional[Mapping[str, Any]] = None,
) -> None:
    """Enforce Invariant 2: identical LoRA rank, alpha, target modules, and tensor ranks."""
    if expected_lora_r is not None:
        actual_r = adapter_config.get("r", adapter_config.get("lora_r"))
        if actual_r is None or int(actual_r) != int(expected_lora_r):
            raise ValueError(
                f"Unified LoRA rank mismatch: expected lora_r={expected_lora_r}, got {actual_r!r}"
            )
    if expected_lora_alpha is not None:
        actual_alpha = adapter_config.get("lora_alpha", adapter_config.get("loraAlpha"))
        if actual_alpha is None or int(actual_alpha) != int(expected_lora_alpha):
            raise ValueError(
                f"Unified LoRA alpha mismatch: expected lora_alpha={expected_lora_alpha}, got {actual_alpha!r}"
            )
    if expected_target_modules:
        raw_targets = adapter_config.get("target_modules", adapter_config.get("targetModules"))
        exp_set = {str(m).strip() for m in expected_target_modules if str(m).strip()}
        if isinstance(raw_targets, str):
            act_set = {raw_targets.strip()} if raw_targets.strip() else set()
            if act_set != exp_set:
                raise ValueError(
                    f"Unified LoRA target_modules mismatch: expected {sorted(exp_set)}, got {sorted(act_set)}"
                )
        elif isinstance(raw_targets, (list, tuple, set)):
            act_set = {str(m).strip() for m in raw_targets if str(m).strip()}
            if act_set != exp_set:
                raise ValueError(
                    f"Unified LoRA target_modules mismatch: expected {sorted(exp_set)}, got {sorted(act_set)}"
                )
        elif raw_targets is None:
            raise ValueError(
                f"Unified LoRA target_modules missing in adapter_config (expected {sorted(exp_set)})"
            )

    if weights and expected_lora_r is not None:
        exp_r = int(expected_lora_r)
        for key, tensor in weights.items():
            shape = _tensor_shape(tensor)
            if len(shape) < 2:
                continue
            low = str(key).lower()
            if "lora_a" in low and shape[0] != exp_r:
                raise ValueError(
                    f"Unified LoRA tensor shape mismatch on {key}: expected dim0={exp_r}, got {shape}"
                )
            if "lora_b" in low and shape[1] != exp_r:
                raise ValueError(
                    f"Unified LoRA tensor shape mismatch on {key}: expected dim1={exp_r}, got {shape}"
                )


def _ollama_generate_text(ollama_url: str, model: str, prompt: str, timeout_sec: float = 60.0) -> str:
    url = ollama_url.rstrip("/") + "/api/generate"
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response") or "")


def _extract_eval_token_ids(raw: Any, max_seq_len: int) -> List[int]:
    val = raw
    if isinstance(val, dict):
        val = val.get("input_ids")
    elif hasattr(val, "input_ids"):
        val = getattr(val, "input_ids")
    if hasattr(val, "tolist") and callable(val.tolist):
        val = val.tolist()
    if isinstance(val, tuple):
        val = list(val)
    if isinstance(val, list) and val and isinstance(val[0], (list, tuple)):
        val = list(val[0])
    if not isinstance(val, list):
        return []
    out: List[int] = []
    for tok in val[:max_seq_len]:
        try:
            out.append(int(tok))
        except (TypeError, ValueError):
            return []
    return out


def _tokenize_eval_text(tokenizer: Any, text: str, max_seq_len: int) -> List[int]:
    try:
        enc = tokenizer(text, truncation=True, max_length=max_seq_len, add_special_tokens=False)
        ids = _extract_eval_token_ids(enc, max_seq_len)
        if ids:
            return ids
    except TypeError:
        try:
            enc = tokenizer(text)
            ids = _extract_eval_token_ids(enc, max_seq_len)
            if ids:
                return ids
        except Exception:
            pass
    except Exception:
        pass
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return _extract_eval_token_ids(encode_fn(text, add_special_tokens=False), max_seq_len)
        except TypeError:
            return _extract_eval_token_ids(encode_fn(text), max_seq_len)
        except Exception:
            return []
    return []


def _format_eval_fallback_chat(msgs: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    parts = [
        f"<|im_start|>{str(m.get('role', 'user'))}\n{str(m.get('content', ''))}<|im_end|>"
        for m in msgs
        if isinstance(m, dict)
    ]
    if add_generation_prompt:
        return "\n".join(parts) + "\n<|im_start|>assistant\n"
    return "\n".join(parts) + "\n"


def _prepare_tier3_eval_tensors(
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> List[Tuple[str, str, Any, Any]]:
    """Tokenize anchor/fresh eval items with exact assistant-only masking matching `continuous_trainer.prepare_frozen_test_tensors`."""
    import torch

    prepared: List[Tuple[str, str, Any, Any]] = []
    has_apply = callable(getattr(tokenizer, "apply_chat_template", None))
    has_template = has_apply and (
        bool(getattr(tokenizer, "chat_template", None)) or not hasattr(tokenizer, "chat_template")
    )
    native_mask_supported = False
    if has_template:
        try:
            sig = inspect.signature(tokenizer.apply_chat_template)
            params = sig.parameters
            native_mask_supported = ("return_assistant_tokens_mask" in params) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            native_mask_supported = False

    for idx, raw_item in enumerate(items):
        if not isinstance(raw_item, Mapping):
            continue
        raw_msgs = raw_item.get("messages")
        msgs: List[Dict[str, Any]] = []
        if isinstance(raw_msgs, list):
            msgs = [dict(m) for m in raw_msgs if isinstance(m, Mapping)]
        if len(msgs) < 2:
            prompt = str(raw_item.get("prompt") or "").strip()
            answer = str(
                raw_item.get("response")
                or raw_item.get("expected")
                or raw_item.get("reference")
                or raw_item.get("completion")
                or ""
            ).strip()
            if prompt and answer:
                msgs = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ]
        if len(msgs) < 2:
            continue

        task_id = str(raw_item.get("prompt_hash") or raw_item.get("id") or f"task_{idx}")
        category = str(raw_item.get("category") or "general").strip().lower()
        full_ids: Optional[List[int]] = None
        labels_list: Optional[List[int]] = None

        if native_mask_supported:
            try:
                encoded = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_assistant_tokens_mask=True,
                    return_dict=True,
                )
                ids = _extract_eval_token_ids(encoded, max_seq_len)
                asst_mask = (
                    encoded.get("assistant_masks")
                    if isinstance(encoded, dict)
                    else getattr(encoded, "assistant_masks", None)
                )
                if hasattr(asst_mask, "tolist") and callable(asst_mask.tolist):
                    asst_mask = asst_mask.tolist()
                if isinstance(asst_mask, list) and asst_mask and isinstance(asst_mask[0], list):
                    asst_mask = asst_mask[0]
                if isinstance(asst_mask, list):
                    mask_slice = [int(m) for m in asst_mask[:max_seq_len]]
                    if len(ids) == len(mask_slice) and len(ids) >= 6 and sum(1 for m in mask_slice if m == 1) >= 4:
                        full_ids = ids
                        labels_list = [tok if m == 1 else -100 for tok, m in zip(ids, mask_slice)]
            except TypeError:
                native_mask_supported = False
            except Exception:
                pass

        if full_ids is None or labels_list is None:
            f_ids: List[int] = []
            p_ids: List[int] = []
            if has_template:
                try:
                    full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                    prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
                    if isinstance(full_txt, str) and isinstance(prompt_txt, str):
                        f_ids = _tokenize_eval_text(tokenizer, full_txt, max_seq_len)
                        p_ids = _tokenize_eval_text(tokenizer, prompt_txt, max_seq_len)
                except Exception:
                    f_ids = []
                    p_ids = []
                if not f_ids or not p_ids:
                    try:
                        f_raw = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
                        p_raw = tokenizer.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
                        f_ids = _extract_eval_token_ids(f_raw, max_seq_len)
                        p_ids = _extract_eval_token_ids(p_raw, max_seq_len)
                    except Exception:
                        f_ids = []
                        p_ids = []

            if not f_ids or not p_ids:
                full_txt = _format_eval_fallback_chat(msgs, add_generation_prompt=False)
                prompt_txt = _format_eval_fallback_chat(msgs[:-1], add_generation_prompt=True)
                f_ids = _tokenize_eval_text(tokenizer, full_txt, max_seq_len)
                p_ids = _tokenize_eval_text(tokenizer, prompt_txt, max_seq_len)

            if len(f_ids) < 6 or len(p_ids) >= len(f_ids) - 3:
                continue
            p_len = 0
            while p_len < len(p_ids) and p_len < len(f_ids) and f_ids[p_len] == p_ids[p_len]:
                p_len += 1
            if p_len < max(1, len(p_ids) - 2) or (len(f_ids) - p_len) < 4:
                continue
            full_ids = [int(t) for t in f_ids]
            labels_list = [-100] * p_len + full_ids[p_len:]

        inp_t = torch.tensor([full_ids], dtype=torch.long)
        lbl_t = torch.tensor([labels_list], dtype=torch.long)
        prepared.append((task_id, category, inp_t, lbl_t))
    return prepared


def _evaluate_real_nll_items(
    model: Any,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    eval_batch_size: int = 1,
    eval_max_seq_len: int = 1024,
    category_weights: Optional[Dict[str, float]] = None,
) -> Tuple[eval_metrics.EvalSummary, List[eval_metrics.TaskEvalResult]]:
    """Compute real assistant-masked NLL matching `continuous_trainer.evaluate_testing_loss()`."""
    import torch

    test_tensors = _prepare_tier3_eval_tensors(items, tokenizer, max_seq_len=max(64, int(eval_max_seq_len)))
    if not test_tensors:
        return eval_metrics.summarize_eval([], category_weights=category_weights), []

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = int(pad_id if pad_id is not None else 0)

    sorted_tensors = sorted(test_tensors, key=lambda item: int(item[2].size(1)))
    was_training = bool(getattr(model, "training", False))
    cuda_avail = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    default_dev = torch.device("cuda:0") if cuda_avail else torch.device("cpu")
    try:
        first_param_dev = next((p.device for p in model.parameters()), None)
        cuda_param_dev = next((p.device for p in model.parameters() if getattr(p.device, "type", "") == "cuda"), None)
        device = cuda_param_dev if cuda_param_dev is not None else (first_param_dev if first_param_dev is not None else default_dev)
    except Exception:
        device = torch.device("cpu")
    amp_dtype = None
    if getattr(device, "type", "") == "cuda":
        try:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            amp_dtype = torch.float16
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    cur_bs = max(1, int(eval_batch_size))

    def _run_batched(bs: int) -> List[eval_metrics.TaskEvalResult]:
        results: List[eval_metrics.TaskEvalResult] = []
        with torch.inference_mode():
            for i in range(0, len(sorted_tensors), bs):
                chunk = sorted_tensors[i : i + bs]
                if len(chunk) == 1:
                    inp = chunk[0][2].to(device, non_blocking=True)
                    lbl = chunk[0][3].to(device, non_blocking=True)
                    attn = torch.ones_like(inp)
                else:
                    max_len = max(int(x[2].size(1)) for x in chunk)
                    b = len(chunk)
                    inp = torch.full((b, max_len), pad_token_id, dtype=torch.long)
                    lbl = torch.full((b, max_len), -100, dtype=torch.long)
                    attn = torch.zeros((b, max_len), dtype=torch.long)
                    for row_i, (_, _, t_in, t_lb) in enumerate(chunk):
                        L = int(t_in.size(1))
                        inp[row_i, :L] = t_in[0]
                        lbl[row_i, :L] = t_lb[0]
                        attn[row_i, :L] = 1
                    inp = inp.to(device, non_blocking=True)
                    lbl = lbl.to(device, non_blocking=True)
                    attn = attn.to(device, non_blocking=True)

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype)
                    if (getattr(device, "type", "") == "cuda" and amp_dtype is not None)
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    try:
                        out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                    except TypeError:
                        out = model(input_ids=inp, attention_mask=attn)
                    logits = getattr(out, "logits", None)
                    if logits is None and isinstance(out, (tuple, list)) and out:
                        logits = out[0]
                    if logits is None or getattr(logits, "ndim", 0) < 3 or int(logits.size(1)) < 2 or int(lbl.size(1)) < 2:
                        continue
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = lbl[:, 1:].contiguous()
                    if shift_logits.numel() == 0 or shift_labels.numel() == 0:
                        continue
                    tok_losses = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)).float(),
                        shift_labels.view(-1),
                    ).view(shift_labels.shape)
                    valid_mask = shift_labels != -100
                    row_nlls = (tok_losses * valid_mask).sum(dim=1).detach().cpu().tolist()
                    row_toks = valid_mask.sum(dim=1).detach().cpu().tolist()

                for (tid, cat, _, _), nll_val, tok_cnt in zip(chunk, row_nlls, row_toks):
                    tc = int(tok_cnt)
                    nv = float(nll_val)
                    if tc > 0 and math.isfinite(nv):
                        results.append(
                            eval_metrics.TaskEvalResult(
                                task_id=tid,
                                category=cat,
                                nll_sum=nv,
                                token_count=tc,
                            )
                        )
        return results

    task_results: List[eval_metrics.TaskEvalResult] = []
    try:
        while True:
            try:
                task_results = _run_batched(cur_bs)
                break
            except Exception as exc:
                if train_lora.is_cuda_oom_error(exc) and cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    train_lora.cleanup_cuda_memory()
                else:
                    raise
    finally:
        if was_training and hasattr(model, "train") and callable(model.train):
            try:
                model.train()
            except Exception:
                pass
        gc.collect()
        try:
            if cuda_avail:
                torch.cuda.empty_cache()
        except Exception:
            pass

    summary = eval_metrics.summarize_eval(task_results, category_weights=category_weights)
    return summary, task_results


def _generate_local_grpo_completions(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    num_generations: int = 2,
    max_new_tokens: int = 256,
) -> List[str]:
    """Generate candidate completions on a warm Tier-3 model when completions are not pre-supplied."""
    import torch

    if not hasattr(model, "generate") or not callable(model.generate):
        return []
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    try:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cpu")
        enc = tokenizer(prompt, return_tensors="pt")
        inp_ids = enc["input_ids"].to(device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0
        out_texts: List[str] = []
        with torch.inference_mode():
            gen = model.generate(
                input_ids=inp_ids,
                attention_mask=attn_mask,
                max_new_tokens=max(16, int(max_new_tokens)),
                do_sample=True,
                temperature=0.7,
                num_return_sequences=max(1, int(num_generations)),
                pad_token_id=int(pad_id),
            )
        prompt_len = int(inp_ids.size(1))
        for row_idx in range(int(gen.size(0))):
            new_toks = gen[row_idx, prompt_len:]
            txt = tokenizer.decode(new_toks, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
            out_texts.append(str(txt))
        return out_texts
    except Exception:
        return []
    finally:
        if was_training and hasattr(model, "train") and callable(model.train):
            try:
                model.train()
            except Exception:
                pass


def execute_eval_workunit(
    work_unit: Mapping[str, Any],
    *,
    local_ollama_url: Optional[str] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    eval_batch_size: int = 1,
    eval_max_seq_len: int = 1024,
) -> Dict[str, Any]:
    """Execute a Tier-3 (`eval_offload`) work unit cleanly without cloud APIs.

    Supports:
      - `anchor_eval` / `fresh_eval`: exact assistant-masked NLL parity matching `evaluate_testing_loss()`
      - `grpo_rollout`: `grpo_rewards`-backed verifiable code/math/format grading (plus optional local generation)
      - `dpo_scoring`: PEFT implicit-ref (`ref_model=None`) preference margin scoring via `method_runners.score_dpo_preference_batch`
      - `blind_audit_eval`: grade prompt/response audit items against reference expectations
      - `dataset_scoring`: score/rank JSONL dataset samples for training quality
    """
    t0 = time.monotonic()
    kind = str(work_unit.get("kind") or work_unit.get("taskKind") or "").strip().lower()
    payload = work_unit.get("payload") if isinstance(work_unit.get("payload"), Mapping) else {}
    items = list(payload.get("items") or payload.get("tasks") or payload.get("rows") or payload.get("pairs") or [])
    ollama_url = str(payload.get("ollamaUrl") or local_ollama_url or "").strip()
    model_tag = str(payload.get("modelTag") or payload.get("baseModelTag") or "").strip()
    ckpt_sha = str(work_unit.get("checkpointSha256") or payload.get("checkpointSha256") or "").strip()

    if kind == "grpo_rollout":
        gr = _get_grpo_rewards()
        num_gens = max(1, int(payload.get("numGenerations") or payload.get("num_generations") or 2))
        max_new_toks = max(16, int(payload.get("maxCompletionLength") or payload.get("max_completion_length") or 256))
        rollouts: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            prompt = str(item.get("prompt") or "")
            expected = str(item.get("expected") or item.get("expected_answer") or item.get("answer") or "").strip()
            tests_spec = item.get("tests") or item.get("unit_tests") or item.get("test_code")
            schema = str(item.get("schema") or ("code" if tests_spec else ("math" if expected else "reasoning_or_code")))
            completions = [str(c) for c in (item.get("completions") or [])]
            if not completions and model is not None and tokenizer is not None and prompt:
                completions = _generate_local_grpo_completions(
                    model, tokenizer, prompt, num_generations=num_gens, max_new_tokens=max_new_toks
                )
            if not completions and ollama_url and model_tag and prompt:
                completions = [_ollama_generate_text(ollama_url, model_tag, prompt) for _ in range(num_gens)]
            if not completions:
                completions = [str(item.get("completion") or item.get("response") or "")]

            fmt_scores: List[float] = (
                gr.format_compliance_reward(completions, schema=schema)
                if (gr is not None and callable(getattr(gr, "format_compliance_reward", None)))
                else [0.5 if c.strip() else 0.0 for c in completions]
            )
            code_scores: Optional[List[float]] = None
            math_scores: Optional[List[float]] = None
            if tests_spec and gr is not None and callable(getattr(gr, "code_execution_reward", None)):
                try:
                    code_scores = gr.code_execution_reward(completions, [tests_spec] * len(completions))
                except Exception:
                    code_scores = None
            elif expected and gr is not None and callable(getattr(gr, "math_exact_reward", None)):
                try:
                    math_scores = gr.math_exact_reward(completions, [expected] * len(completions))
                except Exception:
                    math_scores = None

            scored_group: List[Dict[str, Any]] = []
            for c_i, comp_s in enumerate(completions):
                f_r = float(fmt_scores[c_i]) if c_i < len(fmt_scores) else 0.0
                if code_scores is not None and c_i < len(code_scores):
                    c_r = float(code_scores[c_i])
                    reward = round(0.85 * c_r + 0.15 * f_r, 4)
                    reward_source = "grpo_rewards.code_execution"
                elif math_scores is not None and c_i < len(math_scores):
                    m_r = float(math_scores[c_i])
                    if m_r > 0.0:
                        reward = round(0.85 * m_r + 0.15 * f_r, 4)
                        reward_source = "grpo_rewards.math_exact"
                    else:
                        # Blend word-boundary / token recall for prose answers without \boxed{}
                        exp_low = expected.lower()
                        comp_low = comp_s.lower()
                        exact_hit = 1.0 if (
                            re.search(rf"(?<![a-z0-9_]){re.escape(exp_low)}(?![a-z0-9_])", comp_low)
                            or exp_low in comp_low
                        ) else 0.0
                        exp_toks = set(exp_low.split())
                        comp_toks = set(comp_low.split())
                        overlap = len(exp_toks & comp_toks) / max(1, len(exp_toks))
                        reward = round(0.70 * exact_hit + 0.15 * overlap + 0.15 * f_r, 4)
                        reward_source = "grpo_rewards.math_and_format"
                elif expected:
                    exact = 1.0 if expected.lower() in comp_s.lower() else 0.0
                    overlap = len(set(expected.lower().split()) & set(comp_s.lower().split())) / max(
                        1, len(set(expected.lower().split()))
                    )
                    reward = round(0.7 * exact + 0.3 * overlap, 4)
                    reward_source = "expected_fallback"
                else:
                    reward = round(f_r, 4)
                    reward_source = "grpo_rewards.format_compliance"
                scored_group.append(
                    {
                        "completion": comp_s,
                        "reward": reward,
                        "formatReward": round(f_r, 4),
                        "rewardSource": reward_source,
                    }
                )

            mean_reward = (
                round(sum(x["reward"] for x in scored_group) / len(scored_group), 4)
                if scored_group
                else 0.0
            )
            rollouts.append(
                {
                    "index": idx,
                    "id": item.get("id", f"rollout-{idx}"),
                    "prompt": prompt,
                    "meanReward": mean_reward,
                    "completions": scored_group,
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "grpo_rollout",
            "checkpointSha256": ckpt_sha,
            "rewardEngine": "grpo_rewards" if gr is not None else "fallback",
            "itemCount": len(rollouts),
            "rollouts": rollouts,
            "meanReward": round(
                sum(r["meanReward"] for r in rollouts) / max(1, len(rollouts)), 4
            ),
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(rollouts) / elapsed, 3),
        }

    if kind == "dpo_scoring":
        dpo_beta = float(payload.get("beta") or payload.get("dpoBeta") or 0.1)
        dpo_max_len = int(payload.get("maxLength") or payload.get("max_length") or eval_max_seq_len or 1536)
        min_margin = float(payload.get("minMargin") if payload.get("minMargin") is not None else -2.0)
        filter_inv = bool(payload.get("filterInverted", True))

        if (
            model is not None
            and tokenizer is not None
            and callable(getattr(method_runners, "score_dpo_preference_batch", None))
        ):
            scored_res = method_runners.score_dpo_preference_batch(
                model,
                tokenizer,
                [dict(it) for it in items if isinstance(it, Mapping)],
                beta=dpo_beta,
                max_length=dpo_max_len,
                min_margin=min_margin,
                filter_inverted=filter_inv,
            )
            elapsed = max(1e-4, time.monotonic() - t0)
            scored_items = list(scored_res.get("items") or [])
            return {
                "kind": "dpo_scoring",
                "checkpointSha256": ckpt_sha,
                "itemCount": int(scored_res.get("itemCount") or len(scored_items)),
                "keptCount": int(scored_res.get("keptCount") or 0),
                "filteredCount": int(scored_res.get("filteredCount") or 0),
                "meanMargin": float(scored_res.get("meanMargin") or 0.0),
                "winAccuracy": float(scored_res.get("winAccuracy") or 0.0),
                "implicitRefUsed": bool(scored_res.get("implicitRefUsed", False)),
                "items": scored_items,
                "scores": scored_items,
                "keptPairs": list(scored_res.get("keptPairs") or []),
                "elapsedSec": round(elapsed, 4),
                "itemsPerSec": round(len(scored_items) / elapsed, 3),
            }

        # Structural fallback when invoked without a loaded torch model (never fakes log-probs)
        scored_fb: List[Dict[str, Any]] = []
        kept_fb: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            item_id = item.get("id") or item.get("prompt_hash") or f"dpo-{idx}"
            chosen = str(item.get("chosen") or "").strip()
            rejected = str(item.get("rejected") or "").strip()
            keep = bool(chosen and rejected and chosen != rejected)
            scored_fb.append(
                {
                    "index": idx,
                    "id": item_id,
                    "margin": None,
                    "keep": keep,
                    "reason": "structural_ok" if keep else "degenerate_pair",
                }
            )
            if keep:
                kept_fb.append(dict(item))
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "dpo_scoring",
            "checkpointSha256": ckpt_sha,
            "itemCount": len(scored_fb),
            "keptCount": len(kept_fb),
            "filteredCount": len(scored_fb) - len(kept_fb),
            "meanMargin": 0.0,
            "winAccuracy": 0.0,
            "implicitRefUsed": False,
            "items": scored_fb,
            "scores": scored_fb,
            "keptPairs": kept_fb,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(scored_fb) / elapsed, 3),
        }

    if kind == "blind_audit_eval":
        graded: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            prompt = str(item.get("prompt") or "")
            response = str(item.get("response") or "")
            if not response and ollama_url and model_tag and prompt:
                response = _ollama_generate_text(ollama_url, model_tag, prompt)
            expected = str(item.get("expected") or item.get("reference") or "").strip()
            keywords = [str(k).strip().lower() for k in (item.get("keywords") or []) if str(k).strip()]
            score = 0.0
            reason = "no_reference"
            if expected:
                if expected.lower() in response.lower():
                    score = 1.0
                    reason = "exact_match"
                else:
                    exp_toks = set(re.findall(r"[a-z0-9_]+", expected.lower()))
                    resp_toks = set(re.findall(r"[a-z0-9_]+", response.lower()))
                    score = round(len(exp_toks & resp_toks) / max(1, len(exp_toks)), 4)
                    reason = "token_overlap"
            elif keywords:
                hits = sum(1 for kw in keywords if kw in response.lower())
                score = round(hits / len(keywords), 4)
                reason = "keyword_recall"
            elif response.strip():
                score = 1.0
                reason = "non_empty"
            graded.append(
                {
                    "index": idx,
                    "id": item.get("id", f"audit-{idx}"),
                    "score": score,
                    "reason": reason,
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        macro_score = round(sum(g["score"] for g in graded) / max(1, len(graded)), 4)
        return {
            "kind": "blind_audit_eval",
            "itemCount": len(graded),
            "macroScore": macro_score,
            "results": graded,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(graded) / elapsed, 3),
        }

    if kind == "dataset_scoring":
        scored: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if isinstance(item, Mapping):
                text = str(item.get("text") or "")
                if not text and isinstance(item.get("messages"), list):
                    text = "\n".join(str(m.get("content") or "") for m in item["messages"] if isinstance(m, Mapping))
                item_id = item.get("id", f"row-{idx}")
            else:
                text = str(item)
                item_id = f"row-{idx}"
            words = re.findall(r"\S+", text)
            uniq_ratio = len(set(w.lower() for w in words)) / max(1, len(words))
            len_score = min(1.0, len(words) / 40.0)
            quality = round(0.6 * len_score + 0.4 * uniq_ratio, 4) if words else 0.0
            scored.append(
                {
                    "index": idx,
                    "id": item_id,
                    "wordCount": len(words),
                    "qualityScore": quality,
                    "keep": quality >= float(payload.get("minQuality", 0.25)),
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "dataset_scoring",
            "itemCount": len(scored),
            "keptCount": sum(1 for s in scored if s["keep"]),
            "scores": scored,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(scored) / elapsed, 3),
        }

    if kind in ("anchor_eval", "fresh_eval"):
        eff_eval_seq = int(payload.get("evalMaxSeqLen") or payload.get("maxSeqLen") or eval_max_seq_len or 1024)
        eff_eval_bs = int(payload.get("evalBatchSize") or eval_batch_size or 1)
        cat_weights = payload.get("categoryWeights") if isinstance(payload.get("categoryWeights"), dict) else None

        if model is not None and tokenizer is not None:
            summary, task_results = _evaluate_real_nll_items(
                model,
                tokenizer,
                items,
                eval_batch_size=eff_eval_bs,
                eval_max_seq_len=eff_eval_seq,
                category_weights=cat_weights,
            )
            scores_out: List[Dict[str, Any]] = [
                {
                    "index": idx,
                    "id": tr.task_id,
                    "category": tr.category,
                    "loss": round(tr.mean_nll, 6),
                    "nllSum": round(tr.nll_sum, 6),
                    "tokenCount": int(tr.token_count),
                }
                for idx, tr in enumerate(task_results)
            ]
            elapsed = max(1e-4, time.monotonic() - t0)
            return {
                "kind": kind,
                "nllMode": "real_nll",
                "checkpointSha256": ckpt_sha,
                "itemCount": len(scores_out),
                "macroLoss": summary.macro_loss,
                "microLoss": summary.micro_loss,
                "ci95": summary.ci95,
                "categories": summary.to_status_categories(),
                "taskLosses": dict(summary.task_losses),
                "results": scores_out,
                "elapsedSec": round(elapsed, 4),
                "itemsPerSec": round(len(scores_out) / elapsed, 3),
            }

        # Pre-computed numeric NLL passthrough (no model loaded); never fabricate fake string-match losses
        precomputed_tasks: List[eval_metrics.TaskEvalResult] = []
        precomputed_rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            item_id = str(item.get("id") or item.get("prompt_hash") or f"{kind}-{idx}")
            cat = str(item.get("category") or "general").strip().lower()
            raw_nll = item.get("nllSum", item.get("nll_sum"))
            raw_toks = item.get("tokenCount", item.get("token_count"))
            raw_loss = item.get("loss")
            if raw_nll is not None and raw_toks is not None:
                try:
                    nv = float(raw_nll)
                    tc = int(raw_toks)
                    if tc > 0 and math.isfinite(nv):
                        tr = eval_metrics.TaskEvalResult(task_id=item_id, category=cat, nll_sum=nv, token_count=tc)
                        precomputed_tasks.append(tr)
                        precomputed_rows.append(
                            {"index": idx, "id": item_id, "category": cat, "loss": round(tr.mean_nll, 6), "nllSum": round(nv, 6), "tokenCount": tc}
                        )
                except (TypeError, ValueError):
                    pass
            elif raw_loss is not None:
                try:
                    lv = float(raw_loss)
                    tc = max(1, int(raw_toks or 1))
                    if math.isfinite(lv):
                        tr = eval_metrics.TaskEvalResult(task_id=item_id, category=cat, nll_sum=lv * tc, token_count=tc)
                        precomputed_tasks.append(tr)
                        precomputed_rows.append(
                            {"index": idx, "id": item_id, "category": cat, "loss": round(lv, 6), "nllSum": round(lv * tc, 6), "tokenCount": tc}
                        )
                except (TypeError, ValueError):
                    pass

        elapsed = max(1e-4, time.monotonic() - t0)
        if precomputed_tasks:
            summary_pre = eval_metrics.summarize_eval(precomputed_tasks, category_weights=cat_weights)
            return {
                "kind": kind,
                "nllMode": "real_nll",
                "checkpointSha256": ckpt_sha,
                "itemCount": len(precomputed_rows),
                "macroLoss": summary_pre.macro_loss,
                "microLoss": summary_pre.micro_loss,
                "ci95": summary_pre.ci95,
                "categories": summary_pre.to_status_categories(),
                "taskLosses": dict(summary_pre.task_losses),
                "results": precomputed_rows,
                "elapsedSec": round(elapsed, 4),
                "itemsPerSec": round(len(precomputed_rows) / elapsed, 3),
            }

        return {
            "kind": kind,
            "nllMode": "no_model",
            "checkpointSha256": ckpt_sha,
            "itemCount": 0,
            "macroLoss": None,
            "results": [],
            "error": "real_nll_requires_loaded_model_and_tokenizer",
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": 0.0,
        }

    raise ValueError(f"Unsupported Tier-3 eval_offload work unit kind: {kind!r}")


_SPLIT_GGUF_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _inspect_gguf_header(path: Path) -> Optional[Tuple[int, int]]:
    """Inspect a candidate file's GGUF header; return `(tensor_count, size_bytes)` or `None`."""
    try:
        if not path.is_file():
            return None
        size_bytes = path.stat().st_size
        if size_bytes < 16:
            return None
        with path.open("rb") as fh:
            hdr = fh.read(16)
        if len(hdr) < 16 or hdr[:4] != b"GGUF":
            return None
        tensor_count = struct.unpack("<Q", hdr[8:16])[0]
        return int(tensor_count), int(size_bytes)
    except OSError:
        return None


def _digest_match_tokens(digest: Optional[str]) -> List[str]:
    raw = str(digest or "").strip().lower()
    if not raw:
        return []
    tokens: List[str] = []
    alnum = re.sub(r"[^a-z0-9]", "", raw)
    dashed = re.sub(r"[^a-z0-9._-]", "-", raw)
    bare = raw.split(":", 1)[1] if ":" in raw else raw
    bare_alnum = re.sub(r"[^a-z0-9]", "", bare)
    for tok in (alnum, dashed, raw, bare, bare_alnum):
        if tok and tok not in tokens:
            tokens.append(tok)
    return tokens


def _sanitize_link_stem(tag: Optional[str], fallback: str) -> str:
    base = str(tag or "").strip() or fallback
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    if not stem:
        stem = "cached_model"
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    return stem[:96]


def _collect_files_in_dir(root: Path, *, max_depth: int = 2) -> List[Path]:
    found: List[Path] = []
    if not root.is_dir():
        return found
    skip_suffixes = {".json", ".tmp", ".part", ".lock", ".txt", ".md", ".log", ".sha256"}
    stack: List[Tuple[Path, int]] = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir():
                    if depth < max_depth and entry.name.lower() != "model_links":
                        stack.append((entry, depth + 1))
                elif entry.is_file():
                    if entry.suffix.lower() in skip_suffixes:
                        continue
                    found.append(entry)
            except OSError:
                continue
    return found


def _create_zero_copy_gguf_link(source_blob: Path, link_path: Path) -> Path:
    """Create or reuse a zero-copy `.gguf` hardlink (falling back to symlink/same-volume hardlink)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists():
        try:
            if os.path.samefile(link_path, source_blob):
                return link_path
        except OSError:
            pass
        try:
            link_path.unlink()
        except OSError:
            pass
    try:
        os.link(source_blob, link_path)
        return link_path
    except OSError:
        pass
    try:
        os.symlink(source_blob, link_path)
        return link_path
    except OSError:
        pass
    # Cross-drive fallback without Windows symlink privilege: hardlink inside source volume
    same_vol_link = source_blob.parent / link_path.name
    if same_vol_link.exists():
        try:
            if os.path.samefile(same_vol_link, source_blob):
                return same_vol_link
        except OSError:
            pass
    try:
        os.link(source_blob, same_vol_link)
        return same_vol_link
    except OSError:
        return source_blob


def _parse_ollama_tag_manifest_paths(ollama_root: Path, base_model_tag: Optional[str]) -> List[Path]:
    """Resolve candidate Ollama manifest file paths for a model tag (e.g. `qwen4-35b-a3b:iq4xs`)."""
    raw = str(base_model_tag or "").strip()
    if not raw:
        return []
    if ":" in raw.rsplit("/", 1)[-1]:
        repo_part, tag_part = raw.rsplit(":", 1)
    else:
        repo_part, tag_part = raw, "latest"
    tag_part = tag_part.strip() or "latest"
    segs = [s.strip() for s in repo_part.split("/") if s.strip()]
    if not segs:
        return []
    manifests_root = ollama_root / "manifests"
    candidates: List[Path] = []
    if len(segs) == 1:
        candidates.append(manifests_root / "registry.ollama.ai" / "library" / segs[0] / tag_part)
    elif len(segs) == 2:
        if "." in segs[0] or ":" in segs[0]:
            candidates.append(manifests_root / segs[0] / "library" / segs[1] / tag_part)
        else:
            candidates.append(manifests_root / "registry.ollama.ai" / segs[0] / segs[1] / tag_part)
    else:
        candidates.append(manifests_root.joinpath(*segs, tag_part))
    return candidates


def _resolve_local_ollama_blobs(
    base_model_digest: Optional[str],
    base_model_tag: Optional[str],
    *,
    ollama_models_dir: Optional[Union[str, Path]] = None,
) -> Tuple[List[Path], Optional[List[Path]]]:
    """Locate verified local Ollama GGUF blob(s) by digest or manifest tag.

    Returns `(candidate_blobs, scoped_manifest_blobs)` where `scoped_manifest_blobs`
    is set when matched via an Ollama manifest so split-GGUF sibling detection stays
    strictly within that model's layers (never mixing unrelated models in `blobs/`).
    """
    roots: List[Path] = []
    for raw_root in (
        ollama_models_dir,
        os.environ.get("OLLAMA_MODELS"),
        Path.home() / ".ollama" / "models",
    ):
        if not raw_root:
            continue
        p = Path(str(raw_root).strip())
        if p.is_dir() and p not in roots:
            roots.append(p)
    if not roots:
        return [], None

    raw_digest = str(base_model_digest or "").strip().lower()
    bare_hex = raw_digest.split(":", 1)[1] if ":" in raw_digest else raw_digest
    if bare_hex.startswith("sha256-"):
        bare_hex = bare_hex[len("sha256-") :]
    bare_hex = re.sub(r"[^a-f0-9]", "", bare_hex)

    for root in roots:
        blobs_dir = root / "blobs"
        if not blobs_dir.is_dir():
            continue

        # 1. Exact digest blob lookup (`blobs/sha256-<hex>`)
        if bare_hex:
            for fname in (f"sha256-{bare_hex}", bare_hex):
                cand = blobs_dir / fname
                if _inspect_gguf_header(cand) is not None:
                    return [cand], [cand]

        # 2. Ollama manifest tag lookup (`manifests/registry.ollama.ai/.../<tag>`)
        for mf_path in _parse_ollama_tag_manifest_paths(root, base_model_tag):
            if not mf_path.is_file():
                continue
            try:
                mf_data = json.loads(mf_path.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if not isinstance(mf_data, Mapping):
                continue
            layers = mf_data.get("layers")
            if not isinstance(layers, list):
                continue
            model_blobs: List[Path] = []
            for layer in layers:
                if not isinstance(layer, Mapping):
                    continue
                mtype = str(layer.get("mediaType") or "").strip().lower()
                ldigest = str(layer.get("digest") or "").strip().lower()
                if not ldigest:
                    continue
                lhex = ldigest.split(":", 1)[1] if ":" in ldigest else ldigest
                lhex = re.sub(r"[^a-f0-9]", "", lhex)
                if not lhex:
                    continue
                bpath = blobs_dir / f"sha256-{lhex}"
                if not bpath.is_file():
                    continue
                if mtype == "application/vnd.ollama.image.model" or _inspect_gguf_header(bpath) is not None:
                    if _inspect_gguf_header(bpath) is not None and bpath not in model_blobs:
                        model_blobs.append(bpath)
            if model_blobs:
                return model_blobs, list(model_blobs)

    return [], None


def resolve_cached_gguf_path(
    model_cache_dir: Optional[Union[str, Path]],
    base_model_digest: Optional[str],
    base_model_tag: Optional[str],
    work_dir: Union[str, Path],
    ollama_models_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Locate the main GGUF model inside `<model_cache_dir>` or local Ollama `blobs/` and ensure a `.gguf` path.

    Handles both `.gguf` files (preferring `*-00001-of-*.gguf`) and extensionless Ollama blobs
    (`sha256-...`) by reading the 16-byte GGUF header (`b"GGUF"` + uint64 `tensor_count`) and
    selecting the highest `tensor_count` (tie-breaking by largest size) so auxiliary 1-tensor
    blobs are deterministically ignored. Checks `<model_cache_dir>` first, then local Ollama
    stores (`ollama_models_dir`, `OLLAMA_MODELS`, `~/.ollama/models`). When the winning blob
    lacks a `.gguf` suffix, creates a zero-copy hardlink at `<work_dir>/model_links/<sanitized_tag>.gguf`.
    """
    work_root = Path(work_dir)
    cache_root = Path(model_cache_dir) if model_cache_dir else (work_root / "model-cache")

    digest_tokens = _digest_match_tokens(base_model_digest)
    tag_norm = str(base_model_tag or "").strip().lower()
    tag_alnum = re.sub(r"[^a-z0-9]", "", tag_norm)

    priority_a: List[Path] = []
    priority_b: List[Path] = []
    priority_c: List[Path] = []

    def _add_candidate(target: Path, bucket: List[Path]) -> None:
        if target.is_file():
            bucket.append(target)
        elif target.is_dir():
            bucket.extend(_collect_files_in_dir(target, max_depth=2))

    if cache_root.is_dir():
        # 1. Inspect cache-index.json if present
        idx_path = cache_root / "cache-index.json"
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                entries: List[Mapping[str, Any]] = []
                if isinstance(idx_data, list):
                    entries = [e for e in idx_data if isinstance(e, Mapping)]
                elif isinstance(idx_data, Mapping):
                    for key in ("entries", "models", "items"):
                        container = idx_data.get(key)
                        if isinstance(container, list):
                            entries.extend(e for e in container if isinstance(e, Mapping))
                        elif isinstance(container, Mapping):
                            entries.extend(v for v in container.values() if isinstance(v, Mapping))
                    if not entries:
                        entries = [v for v in idx_data.values() if isinstance(v, Mapping)]
                for ent in entries:
                    e_digest = _digest_match_tokens(
                        ent.get("digest") or ent.get("baseModelDigest") or ent.get("modelDigest")
                    )
                    e_tag = str(ent.get("modelTag") or ent.get("baseModelTag") or ent.get("tag") or ent.get("name") or "").strip().lower()
                    digest_hit = bool(digest_tokens and set(digest_tokens) & set(e_digest))
                    tag_hit = bool(tag_norm and e_tag and (e_tag == tag_norm or re.sub(r"[^a-z0-9]", "", e_tag) == tag_alnum))
                    if not (digest_hit or tag_hit):
                        continue
                    bucket = priority_a if digest_hit else priority_b
                    for k in ("localDir", "path", "filePath", "dir", "directory", "cacheDir"):
                        val = ent.get(k)
                        if isinstance(val, str) and val.strip():
                            p = Path(val.strip())
                            if not p.is_absolute():
                                p = cache_root / p
                            _add_candidate(p, bucket)
                    for k in ("files", "blobs", "paths"):
                        vals = ent.get(k)
                        if isinstance(vals, list):
                            for item in vals:
                                s = item.get("path") if isinstance(item, Mapping) else item
                                if isinstance(s, str) and s.strip():
                                    p = Path(s.strip())
                                    if not p.is_absolute():
                                        p = cache_root / p
                                    _add_candidate(p, bucket)
            except Exception as exc:
                log(f"WARN: Failed reading {idx_path} ({exc}); falling back to directory scan.")

        # 2. Match <cache_root>/<sanitized_digest>/ and tag subdirs
        try:
            subdirs = sorted([p for p in cache_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
        except OSError:
            subdirs = []
        for sub in subdirs:
            sub_low = sub.name.lower()
            sub_alnum = re.sub(r"[^a-z0-9]", "", sub_low)
            if digest_tokens and any(
                sub_low == t or sub_alnum == t or (len(t) >= 12 and (t in sub_alnum or sub_alnum in t))
                for t in digest_tokens
            ):
                _add_candidate(sub, priority_a)
            elif tag_alnum and (tag_alnum in sub_alnum or sub_alnum in tag_alnum):
                _add_candidate(sub, priority_b)

        # 3. Fallback scan of entire model-cache directory
        priority_c.extend(_collect_files_in_dir(cache_root, max_depth=2))

    def _pick_best(candidates: List[Path]) -> Optional[Tuple[Path, int, int]]:
        seen: set[str] = set()
        scored: List[Tuple[int, int, int, int, Path]] = []
        for cand in candidates:
            key = str(cand.resolve()) if cand.exists() else str(cand)
            if key in seen:
                continue
            seen.add(key)
            hdr = _inspect_gguf_header(cand)
            if hdr is None:
                continue
            tensor_count, size_bytes = hdr
            m_split = _SPLIT_GGUF_RE.search(cand.name)
            is_primary_shard = 1
            if m_split:
                is_primary_shard = 1 if int(m_split.group(1)) == 1 else 0
            has_gguf_ext = 1 if cand.suffix.lower() == ".gguf" else 0
            scored.append((is_primary_shard, tensor_count, size_bytes, has_gguf_ext, cand))
        if not scored:
            return None
        scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
        _, best_tensors, best_size, _, best_path = scored[0]
        return best_path, best_tensors, best_size

    chosen: Optional[Tuple[Path, int, int]] = None
    scoped_siblings: Optional[List[Path]] = None
    resolved_from_local_ollama = False
    for bucket in (priority_a, priority_b, priority_c):
        if bucket:
            chosen = _pick_best(bucket)
            if chosen is not None:
                break

    # 4. Tier-2 Local Ollama Store lookup (zero-copy NTFS hardlink before any Wi-Fi/HTTP transfer)
    if chosen is None and (base_model_digest or base_model_tag):
        ollama_cands, ollama_scoped = _resolve_local_ollama_blobs(
            base_model_digest,
            base_model_tag,
            ollama_models_dir=ollama_models_dir,
        )
        if ollama_cands:
            chosen = _pick_best(ollama_cands)
            if chosen is not None:
                scoped_siblings = ollama_scoped
                resolved_from_local_ollama = True

    if chosen is None:
        return None

    winner_path, tensor_count, size_bytes = chosen
    size_gb = size_bytes / (1024.0**3)
    if winner_path.suffix.lower() == ".gguf":
        log(
            f"Resolved cached GGUF directly: {winner_path} "
            f"(tensors={tensor_count}, size={size_gb:.2f} GiB)"
        )
        return winner_path

    stem = _sanitize_link_stem(base_model_tag, winner_path.name)
    # Detect split GGUF shards (e.g. Ollama Qwen4-35B-A3B has split.no=0 (911 tensors) + split.no=1 (per_layer_token_embd))
    # Unsloth requires ALL shards named `<stem>-00001-of-0000N.gguf` in the same directory.
    split_shards: Dict[int, Path] = {}
    split_count = 1
    try:
        import gguf as _gguf  # type: ignore

        def _read_split_meta(p: Path) -> Tuple[Optional[int], Optional[int]]:
            try:
                rdr = _gguf.GGUFReader(str(p), mode="r")
                f_no = rdr.get_field("split.no")
                f_cnt = rdr.get_field("split.count")
                if f_no is not None and f_cnt is not None:
                    s_no = int(f_no.contents())
                    s_cnt = int(f_cnt.contents())
                    if s_cnt > 1 and 0 <= s_no < s_cnt:
                        return s_no, s_cnt
            except Exception:
                pass
            return None, None

        w_no, w_cnt = _read_split_meta(winner_path)
        if w_no is not None and w_cnt is not None and w_cnt > 1:
            split_count = w_cnt
            split_shards[w_no] = winner_path
            sibling_pool = (
                list(scoped_siblings)
                if scoped_siblings is not None
                else sorted(winner_path.parent.iterdir(), key=lambda p: p.name.lower())
            )
            for sib in sibling_pool:
                if not sib.is_file() or sib == winner_path:
                    continue
                if _inspect_gguf_header(sib) is None:
                    continue
                s_no, s_cnt = _read_split_meta(sib)
                if s_no is not None and s_cnt == split_count and s_no not in split_shards:
                    split_shards[s_no] = sib
    except Exception:
        pass

    if split_count > 1 and len(split_shards) >= 2:
        link_dir = work_root / "model_links" / stem
        # Prefer same-volume directory so NTFS os.link works without admin privileges
        if (
            os.name == "nt"
            and link_dir.drive
            and winner_path.drive
            and link_dir.drive.lower() != winner_path.drive.lower()
        ):
            link_dir = winner_path.parent / "_oflo_gguf_links" / stem
        primary_link: Optional[Path] = None
        for idx in sorted(split_shards.keys()):
            shard_name = f"{stem}-{idx + 1:05d}-of-{split_count:05d}.gguf"
            lp = _create_zero_copy_gguf_link(split_shards[idx], link_dir / shard_name)
            if idx == 0:
                primary_link = lp
        if primary_link is not None:
            src_label = "local Ollama" if resolved_from_local_ollama else "cached"
            log(
                f"Resolved {len(split_shards)}/{split_count} split {src_label} GGUF blobs via zero-copy hardlinks: "
                f"{primary_link} (primary tensors={tensor_count}, size={size_gb:.2f} GiB)"
            )
            return primary_link

    link_path = work_root / "model_links" / f"{stem}.gguf"
    final_path = _create_zero_copy_gguf_link(winner_path, link_path)
    src_label = "local Ollama" if resolved_from_local_ollama else "cached Ollama"
    log(
        f"Resolved {src_label} GGUF blob via zero-copy link: {final_path} -> {winner_path.name} "
        f"(tensors={tensor_count}, size={size_gb:.2f} GiB)"
    )
    return final_path


def compute_worker_round_steps(
    sync_every_steps: int,
    *,
    shard_ratio: Optional[float] = None,
    shard_samples: Optional[int] = None,
    total_samples: Optional[int] = None,
    explicit_steps: Optional[int] = None,
) -> int:
    """Scale per-worker training steps proportionally to shard share so all GPUs finish in parallel."""
    base_steps = max(1, int(sync_every_steps))
    if explicit_steps is not None:
        try:
            exp = int(explicit_steps)
            if exp > 0:
                return exp
        except (TypeError, ValueError):
            pass

    ratio: Optional[float] = None
    if shard_ratio is not None:
        try:
            r = float(shard_ratio)
            if 0.0 < r < 0.99:
                ratio = max(0.05, min(1.0, r))
        except (TypeError, ValueError):
            ratio = None
    if ratio is None and shard_samples is not None and total_samples is not None:
        try:
            ss = int(shard_samples)
            ts = int(total_samples)
            if ts > 0 and 0 < ss < ts:
                r = float(ss) / float(ts)
                if r < 0.99:
                    ratio = max(0.05, min(1.0, r))
        except (TypeError, ValueError):
            ratio = None

    if ratio is not None:
        min_steps = 2 if base_steps >= 2 else 1
        return max(min_steps, min(base_steps, int(round(base_steps * ratio))))
    return base_steps


def _parse_loose_bool(value: Any) -> bool:
    """Parse CLI boolean strings ('true'/'false'/'1'/'0'/'yes'/'no') strictly for argparse."""
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false/1/0), got {value!r}")


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if not s:
        return None
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    return bool(value)


class PersistentClusterWorker:
    """Warm-model persistent cluster worker supporting Tier 1, Tier 2, and Tier 3."""

    def __init__(
        self,
        client: cc.ClusterControlClient,
        *,
        node_id: str,
        tier: str = cc.TRAINING_TIER_FULL_GPU,
        cfg: Optional[Mapping[str, Any]] = None,
        work_dir: Optional[Path] = None,
        model_cache_dir: Optional[Union[str, Path]] = None,
        base_model: Optional[str] = None,
        base_model_tag: Optional[str] = None,
        base_model_digest: Optional[str] = None,
        gguf_file: Optional[str] = None,
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        use_rslora: Optional[bool] = None,
        target_modules: Optional[Sequence[str]] = None,
        offload_layers: Any = None,
        offload_embedding: Optional[bool] = None,
        unsloth_tiled_mlp: Optional[bool] = None,
        batch_size: Optional[int] = None,
        grad_accum: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        packing: Optional[bool] = None,
        sync_every_steps: int = 8,
        allow_disk_offload: Optional[bool] = None,
        assigned_steps: Optional[int] = None,
        base_checkpoint_round: Optional[int] = None,
        base_checkpoint_sha256: Optional[str] = None,
        checkpoint_round: Optional[int] = None,
        checkpoint_sha256: Optional[str] = None,
        gpu_device_index: Optional[int] = None,
        train_method: Optional[str] = None,
        learning_rate: Optional[float] = None,
        learning_rate_end: Optional[float] = None,
        weight_decay: Optional[float] = None,
        max_grad_norm: Optional[float] = None,
        train_on_responses_only: Optional[bool] = None,
        grpo_beta: Optional[float] = None,
        dpo_beta: Optional[float] = None,
        sync_mode: Optional[str] = None,
        delta_format: Optional[str] = None,
        wire_dtype: Optional[str] = None,
        overlap_upload: Optional[bool] = None,
        ollama_models_dir: Optional[Union[str, Path]] = None,
        max_staleness: int = 2,
        task_kinds: Optional[Sequence[str]] = None,
        local_ollama_url: Optional[str] = None,
        model_loader: Optional[Callable[..., Dict[str, Any]]] = None,
        round_runner: Optional[Callable[..., Dict[str, Any]]] = None,
        eval_executor: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.client = client
        self.node_id = str(node_id or socket.gethostname()).strip()
        self.tier = cc.normalize_training_tier(tier)
        self.cfg: Dict[str, Any] = dict(cfg or {})
        self._owns_work_dir = work_dir is None
        self.work_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="oflo_worker_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        self.optimizer_slot = method_runners.WarmOptimizerSlot()
        self.loaded_checkpoint_sha256: str = ""
        if model_cache_dir is not None and str(model_cache_dir).strip():
            self.model_cache_dir: Optional[Path] = Path(model_cache_dir)
        elif (self.work_dir / "model-cache").is_dir():
            self.model_cache_dir = self.work_dir / "model-cache"
        else:
            self.model_cache_dir = None
        self.base_model = base_model
        self.base_model_tag = base_model_tag or self.cfg.get("base_model_tag")
        self.base_model_digest = base_model_digest or self.cfg.get("base_model_digest")
        self.gguf_file = gguf_file
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.use_rslora = use_rslora
        self.target_modules = list(target_modules) if target_modules else None
        self.offload_layers = offload_layers
        self.offload_embedding = offload_embedding
        self.unsloth_tiled_mlp = unsloth_tiled_mlp
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.max_seq_len = max_seq_len
        self._explicit_packing: Optional[bool] = _coerce_optional_bool(packing)
        self.packing = True if self._explicit_packing is None else bool(self._explicit_packing)
        self.sync_every_steps = max(1, int(sync_every_steps))
        self.allow_disk_offload: Optional[bool] = _coerce_optional_bool(allow_disk_offload)
        self.assigned_steps: Optional[int] = int(assigned_steps) if assigned_steps is not None else None
        self.base_checkpoint_round: Optional[int] = (
            int(base_checkpoint_round) if base_checkpoint_round is not None else None
        )
        self.base_checkpoint_sha256: Optional[str] = (
            str(base_checkpoint_sha256).strip() if base_checkpoint_sha256 else None
        )
        self.checkpoint_round: Optional[int] = int(checkpoint_round) if checkpoint_round is not None else None
        self.checkpoint_sha256: Optional[str] = str(checkpoint_sha256).strip() if checkpoint_sha256 else None
        self.gpu_device_index: Optional[int] = int(gpu_device_index) if gpu_device_index is not None else None
        self.train_method: Optional[str] = str(train_method).strip().lower() if train_method else None
        self.learning_rate: Optional[float] = float(learning_rate) if learning_rate is not None else None
        self.learning_rate_end: Optional[float] = float(learning_rate_end) if learning_rate_end is not None else None
        self.weight_decay: Optional[float] = float(weight_decay) if weight_decay is not None else None
        self.max_grad_norm: Optional[float] = float(max_grad_norm) if max_grad_norm is not None else None
        self.train_on_responses_only: Optional[bool] = _coerce_optional_bool(train_on_responses_only)
        self.grpo_beta: Optional[float] = float(grpo_beta) if grpo_beta is not None else None
        self.dpo_beta: Optional[float] = float(dpo_beta) if dpo_beta is not None else None
        self.sync_mode: Optional[str] = _normalize_sync_mode(sync_mode, default="") if sync_mode else None
        self.delta_format: Optional[str] = str(delta_format).strip().lower() if delta_format else None
        self.wire_dtype: Optional[str] = str(wire_dtype).strip().lower() if wire_dtype else None
        self.overlap_upload: Optional[bool] = _coerce_optional_bool(overlap_upload)
        self.ollama_models_dir: Optional[Path] = (
            Path(ollama_models_dir) if (ollama_models_dir is not None and str(ollama_models_dir).strip()) else None
        )
        self.max_staleness: int = max(0, int(max_staleness))
        self.task_kinds = list(task_kinds) if task_kinds else list(DEFAULT_EVAL_TASK_KINDS)
        self.local_ollama_url = local_ollama_url

        self._model_loader = model_loader or train_lora.load_model_and_tokenizer
        self._round_runner = round_runner or train_lora.run_lora_round_in_process
        self._custom_eval_executor = eval_executor is not None
        self._eval_executor = eval_executor or (
            lambda wu, **kw: execute_eval_workunit(wu, local_ollama_url=self.local_ollama_url, **kw)
        )

        self._loaded_bundle: Optional[Dict[str, Any]] = None
        self._loaded_signature: Optional[Tuple[Any, ...]] = None
        self.model_load_count: int = 0
        self.last_synced_checkpoint_round: int = 0
        # Bounded-async Wi-Fi CPU anchor pinning + overlapped uploader state
        self._anchor_weights_cpu: Optional[Dict[str, Any]] = None
        self._anchor_checkpoint_round: int = 0
        self._anchor_checkpoint_sha256: str = ""
        self._uploader: Any = None

    def _report_phase(
        self,
        phase: str,
        *,
        worker_error: Optional[str] = None,
        throughput_metric: Optional[float] = None,
    ) -> None:
        self.client.report_worker_phase(
            phase,
            worker_error=worker_error,
            throughput_metric=throughput_metric,
        )

    def _resolve_round_hyperparams(
        self,
        round_spec: Optional[Mapping[str, Any]],
        *,
        round_num: Optional[int] = None,
    ) -> Dict[str, Any]:
        raw_spec = dict(round_spec or {})
        spec: Dict[str, Any] = {}
        # Unwrap Rust PlannedRoundParticipant nested dicts (`fit`, `workUnit`, `workUnit.recipe`) before top-level overrides.
        for nested_key in ("fit", "workUnit", "work_unit"):
            sub = raw_spec.get(nested_key)
            if isinstance(sub, Mapping):
                rec = sub.get("recipe")
                if isinstance(rec, Mapping):
                    for rk, rv in rec.items():
                        if rv is not None:
                            spec[rk] = rv
                for sk, sv in sub.items():
                    if sk != "recipe" and sv is not None:
                        spec[sk] = sv
        for k, v in raw_spec.items():
            if k not in ("fit", "workUnit", "work_unit") and v is not None:
                spec[k] = v

        eff_tier = cc.normalize_training_tier(spec.get("tier", self.tier), default=self.tier)
        eff_lora_r = int(spec.get("loraR", spec.get("lora_r", self.lora_r or self.cfg.get("lora_r", 16))))
        eff_lora_alpha = int(
            spec.get("loraAlpha", spec.get("lora_alpha", self.lora_alpha or self.cfg.get("lora_alpha", 16)))
        )
        raw_use_rslora = spec.get("useRslora", spec.get("use_rslora"))
        if raw_use_rslora is not None:
            eff_use_rslora = bool(raw_use_rslora)
        elif self.use_rslora is not None:
            eff_use_rslora = bool(self.use_rslora)
        else:
            eff_use_rslora = bool(self.cfg.get("use_rslora", True))

        raw_targets = spec.get("targetModules", spec.get("target_modules"))
        if isinstance(raw_targets, str) and raw_targets.strip():
            eff_targets = [raw_targets.strip()]
        elif isinstance(raw_targets, (list, tuple)) and raw_targets:
            eff_targets = [str(m) for m in raw_targets]
        elif self.target_modules:
            eff_targets = list(self.target_modules)
        else:
            eff_targets = list(self.cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]))

        eff_offload_layers = spec.get("offloadLayers", spec.get("offload_layers", self.offload_layers))
        if eff_tier == cc.TRAINING_TIER_CPU_OFFLOAD and eff_offload_layers in (None, "", 0):
            eff_offload_layers = self.cfg.get("offload_layers", "auto")

        raw_offload_emb = spec.get("offloadEmbedding", spec.get("offload_embedding", self.offload_embedding))
        if raw_offload_emb is None and eff_tier == cc.TRAINING_TIER_CPU_OFFLOAD:
            eff_offload_emb: Optional[bool] = True
        else:
            eff_offload_emb = None if raw_offload_emb is None else bool(raw_offload_emb)

        raw_tiled_mlp = spec.get("unslothTiledMlp", spec.get("unsloth_tiled_mlp", self.unsloth_tiled_mlp))
        if raw_tiled_mlp is None and eff_tier == cc.TRAINING_TIER_CPU_OFFLOAD:
            eff_tiled_mlp: Optional[bool] = True
        else:
            eff_tiled_mlp = None if raw_tiled_mlp is None else bool(raw_tiled_mlp)

        eff_bs = int(spec.get("batchSize", spec.get("batch_size", self.batch_size or self.cfg.get("batch_size", 1))))
        eff_ga = int(
            spec.get(
                "gradAccumSteps",
                spec.get("grad_accum_steps", self.grad_accum or self.cfg.get("gradient_accumulation_steps", 4)),
            )
        )
        eff_seq = int(spec.get("maxSeqLen", spec.get("max_seq_len", self.max_seq_len or self.cfg.get("max_seq_len", 1024))))
        eff_steps = int(spec.get("syncEverySteps", spec.get("sync_every_steps", self.sync_every_steps)))
        raw_shard_ratio = spec.get("shardRatio", spec.get("shard_ratio"))
        eff_shard_ratio: Optional[float] = None
        if raw_shard_ratio is not None:
            try:
                eff_shard_ratio = float(raw_shard_ratio)
            except (TypeError, ValueError):
                eff_shard_ratio = None
        raw_total_samples = spec.get("totalSamples", spec.get("total_samples"))
        eff_total_samples: Optional[int] = None
        if raw_total_samples is not None:
            try:
                eff_total_samples = int(raw_total_samples)
            except (TypeError, ValueError):
                eff_total_samples = None
        raw_explicit_steps = spec.get(
            "stepsThisRound",
            spec.get("steps_this_round", spec.get("nodeSteps", spec.get("node_steps"))),
        )
        eff_explicit_steps: Optional[int] = None
        if raw_explicit_steps is not None:
            try:
                eff_explicit_steps = int(raw_explicit_steps)
            except (TypeError, ValueError):
                eff_explicit_steps = None
        eff_base = spec.get("baseModel", self.base_model)
        eff_base_tag = spec.get("baseModelTag", spec.get("base_model_tag", self.base_model_tag))
        eff_base_digest = spec.get("baseModelDigest", spec.get("base_model_digest", self.base_model_digest))
        eff_gguf = spec.get("ggufFile", self.gguf_file)
        eff_packing_raw = spec.get("packing")
        if eff_packing_raw is not None:
            eff_packing = bool(_coerce_optional_bool(eff_packing_raw))
        elif self._explicit_packing is not None:
            eff_packing = bool(self._explicit_packing)
        else:
            eff_packing = bool(self.cfg.get("packing", self.packing))
        raw_method = str(
            spec.get("trainMethod")
            or spec.get("method")
            or self.train_method
            or self.cfg.get("method")
            or self.cfg.get("training_method")
            or "sft"
        ).strip().lower()
        eff_method = raw_method if raw_method in method_runners.VALID_METHODS else "sft"
        raw_lr = spec.get("learningRate", spec.get("learning_rate"))
        if raw_lr is None:
            raw_lr = self.learning_rate if self.learning_rate is not None else self.cfg.get("learning_rate", 2e-5)
        raw_lr_end = spec.get("learningRateEnd", spec.get("learning_rate_end"))
        if raw_lr_end is None:
            raw_lr_end = self.learning_rate_end if self.learning_rate_end is not None else self.cfg.get("learning_rate_end")
        raw_wd = spec.get("weightDecay", spec.get("weight_decay"))
        if raw_wd is None:
            raw_wd = self.weight_decay if self.weight_decay is not None else self.cfg.get("weight_decay", 0.01)
        raw_max_grad_norm = spec.get("maxGradNorm", spec.get("max_grad_norm"))
        if raw_max_grad_norm is None:
            raw_max_grad_norm = (
                self.max_grad_norm if self.max_grad_norm is not None else self.cfg.get("max_grad_norm", 1.0)
            )
        raw_assigned = spec.get("assignedSteps", spec.get("assigned_steps"))
        if raw_assigned is None:
            raw_assigned = self.assigned_steps
        if raw_assigned is not None and eff_explicit_steps is None:
            try:
                eff_explicit_steps = int(raw_assigned)
            except (TypeError, ValueError):
                pass
        raw_mask = spec.get("trainOnResponsesOnly", spec.get("train_on_responses_only"))
        if raw_mask is None:
            raw_mask = (
                self.train_on_responses_only
                if self.train_on_responses_only is not None
                else self.cfg.get("train_on_responses_only", True)
            )
        eff_mask = _coerce_optional_bool(raw_mask)
        raw_grpo_beta = spec.get("grpoBeta", spec.get("grpo_beta"))
        if raw_grpo_beta is None:
            raw_grpo_beta = self.grpo_beta if self.grpo_beta is not None else self.cfg.get("grpo_beta")
        raw_dpo_beta = spec.get("dpoBeta", spec.get("dpo_beta"))
        if raw_dpo_beta is None:
            raw_dpo_beta = self.dpo_beta if self.dpo_beta is not None else self.cfg.get("dpo_beta")
        allow_cli_base_ckpt = (
            round_num is None
            or int(round_num) <= 1
            or (
                self.base_checkpoint_round is not None
                and int(round_num) == int(self.base_checkpoint_round) + 1
            )
        )
        raw_base_ckpt_round = spec.get("baseCheckpointRound", spec.get("base_checkpoint_round"))
        if raw_base_ckpt_round is None and allow_cli_base_ckpt:
            raw_base_ckpt_round = self.base_checkpoint_round
        raw_base_ckpt_sha = str(
            spec.get("baseCheckpointSha256")
            or spec.get("base_checkpoint_sha256")
            or (self.base_checkpoint_sha256 if allow_cli_base_ckpt else "")
            or ""
        ).strip()
        raw_ckpt_round = spec.get("checkpointRound", spec.get("checkpoint_round"))
        if raw_ckpt_round is None:
            raw_ckpt_round = self.checkpoint_round
        raw_ckpt_sha = str(
            spec.get("checkpointSha256")
            or spec.get("checkpoint_sha256")
            or self.checkpoint_sha256
            or ""
        ).strip()
        raw_allow_disk = spec.get("allowDiskOffload", spec.get("allow_disk_offload"))
        eff_allow_disk = (
            _coerce_optional_bool(raw_allow_disk)
            if raw_allow_disk is not None
            else self.allow_disk_offload
        )
        raw_gpu_idx = spec.get("gpuDeviceIndex", spec.get("gpu_device_index"))
        eff_gpu_idx: Optional[int] = None
        if raw_gpu_idx is not None:
            try:
                eff_gpu_idx = int(raw_gpu_idx)
            except (TypeError, ValueError):
                eff_gpu_idx = self.gpu_device_index
        else:
            eff_gpu_idx = self.gpu_device_index

        raw_async_flag = _coerce_optional_bool(spec.get("asyncReplica", spec.get("async_replica")))
        raw_sync_mode = (
            spec.get("syncMode")
            or spec.get("sync_mode")
            or spec.get("syncCoupling")
            or spec.get("sync_coupling")
            or self.sync_mode
            or self.cfg.get("sync_mode")
        )
        eff_sync_mode = (
            "async_bounded"
            if raw_async_flag is True
            else _normalize_sync_mode(raw_sync_mode, default="sync_barrier")
        )
        raw_max_stale = spec.get("maxStaleness", spec.get("max_staleness"))
        try:
            eff_max_staleness = max(0, int(raw_max_stale)) if raw_max_stale is not None else self.max_staleness
        except (TypeError, ValueError):
            eff_max_staleness = self.max_staleness

        raw_delta_fmt = (
            spec.get("preferredDeltaFormat")
            or spec.get("preferred_delta_format")
            or spec.get("deltaFormat")
            or spec.get("delta_format")
            or self.delta_format
            or self.cfg.get("delta_format")
        )
        eff_delta_fmt = str(raw_delta_fmt).strip().lower() if raw_delta_fmt else None

        raw_wire_dtype = (
            spec.get("wireDtype")
            or spec.get("wire_dtype")
            or self.wire_dtype
            or self.cfg.get("delta_wire_dtype")
            or "bf16"
        )
        eff_wire_dtype = str(raw_wire_dtype).strip().lower()

        raw_overlap = _coerce_optional_bool(spec.get("overlapUpload", spec.get("overlap_upload")))
        if raw_overlap is not None:
            eff_overlap_upload = bool(raw_overlap)
        elif self.overlap_upload is not None:
            eff_overlap_upload = bool(self.overlap_upload)
        else:
            eff_overlap_upload = eff_sync_mode == "async_bounded"

        return {
            "tier": eff_tier,
            "sync_mode": eff_sync_mode,
            "async_replica": eff_sync_mode == "async_bounded",
            "max_staleness": eff_max_staleness,
            "delta_format": eff_delta_fmt,
            "wire_dtype": eff_wire_dtype,
            "overlap_upload": eff_overlap_upload,
            "method": eff_method,
            "learning_rate": float(raw_lr) if raw_lr is not None else 2e-5,
            "learning_rate_end": float(raw_lr_end) if raw_lr_end is not None else None,
            "weight_decay": float(raw_wd) if raw_wd is not None else 0.01,
            "max_grad_norm": float(raw_max_grad_norm) if raw_max_grad_norm is not None else 1.0,
            "train_on_responses_only": True if eff_mask is None else bool(eff_mask),
            "grpo_beta": float(raw_grpo_beta) if raw_grpo_beta is not None else None,
            "dpo_beta": float(raw_dpo_beta) if raw_dpo_beta is not None else None,
            "global_step_start": int(spec.get("globalStepStart", spec.get("global_step_start", 0)) or 0),
            "warmup_steps_remaining": int(spec.get("warmupStepsRemaining", spec.get("warmup_steps_remaining", 0)) or 0),
            "total_horizon_steps": int(spec.get("totalHorizonSteps", spec.get("total_horizon_steps", 0)) or 0),
            "session_seed": spec.get("sessionSeed", spec.get("session_seed")),
            "base_checkpoint_round": raw_base_ckpt_round,
            "base_checkpoint_sha256": raw_base_ckpt_sha,
            "checkpoint_round": raw_ckpt_round,
            "checkpoint_sha256": raw_ckpt_sha,
            "allow_disk_offload": eff_allow_disk,
            "gpu_device_index": eff_gpu_idx,
            "lora_r": eff_lora_r,
            "lora_alpha": eff_lora_alpha,
            "use_rslora": eff_use_rslora,
            "target_modules": eff_targets,
            "offload_layers": eff_offload_layers,
            "offload_embedding": eff_offload_emb,
            "unsloth_tiled_mlp": eff_tiled_mlp,
            "batch_size": eff_bs,
            "grad_accum": eff_ga,
            "max_seq_len": eff_seq,
            "packing": eff_packing,
            "sync_every_steps": max(1, eff_steps),
            "shard_ratio": eff_shard_ratio,
            "total_samples": eff_total_samples,
            "explicit_steps": eff_explicit_steps,
            "base_model": eff_base,
            "base_model_tag": eff_base_tag,
            "base_model_digest": eff_base_digest,
            "gguf_file": eff_gguf,
        }

    def _resolve_model_for_load(self, hp: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
        """Prepare config copy with resolved cached `.gguf` path and Tier-2 Unsloth offload params."""
        load_cfg = dict(self.cfg)
        load_cfg["use_rslora"] = bool(hp.get("use_rslora", True))
        load_cfg["packing"] = bool(hp.get("packing", True))
        load_cfg["tier"] = str(hp["tier"])
        load_cfg["bf16"] = True
        load_cfg["tf32"] = True
        if not load_cfg.get("hf_home"):
            load_cfg["hf_home"] = str(self.work_dir / "hf-cache")
        else:
            load_cfg["hf_home"] = str(
                train_lora.safe_status_path(load_cfg["hf_home"], fallback=self.work_dir / "hf-cache")
            )
        if not load_cfg.get("base_dir"):
            load_cfg["base_dir"] = str(self.work_dir)
        if not load_cfg.get("output_dir"):
            load_cfg["output_dir"] = str(self.work_dir / "outputs")
        worker_status_fb = self.work_dir / "worker-status.json"
        load_cfg["status_file"] = str(
            train_lora.safe_status_path(load_cfg.get("status_file") or load_cfg.get("status_path"), fallback=worker_status_fb)
        )
        load_cfg["status_path"] = load_cfg["status_file"]
        if load_cfg.get("local_gguf_shard1"):
            load_cfg["local_gguf_shard1"] = train_lora.expand_config_path(load_cfg["local_gguf_shard1"])
        if isinstance(load_cfg.get("base_gguf_shards"), (list, tuple)):
            load_cfg["base_gguf_shards"] = [train_lora.expand_config_path(p) for p in load_cfg["base_gguf_shards"]]
        if hp["tier"] == cc.TRAINING_TIER_CPU_OFFLOAD:
            total_ram_gb = 64.0
            try:
                import psutil as _psutil

                total_ram_gb = _psutil.virtual_memory().total / (1024.0**3)
            except Exception:
                pass
            # Derive Tier-2 disk offload dynamically from local RAM + free disk; never blocked by ServerPC config
            allow_disk = bool(total_ram_gb <= 40.0)
            if hp.get("allow_disk_offload") is not None:
                allow_disk = bool(hp["allow_disk_offload"])
            if load_cfg.get("forbid_disk_offload") is False:
                allow_disk = True
            elif load_cfg.get("force_disable_disk_offload") is True:
                allow_disk = False
            if allow_disk:
                try:
                    disk_free_gb = shutil.disk_usage(str(self.work_dir)).free / (1024.0**3)
                    if disk_free_gb < 12.0:
                        allow_disk = False
                except Exception:
                    pass
            load_cfg["allow_disk_offload"] = allow_disk
            if allow_disk:
                load_cfg["forbid_disk_offload"] = False
                load_cfg["offload_layers"] = "auto"
                os.environ["UNSLOTH_OFFLOAD_DISK"] = "1"
            else:
                load_cfg["forbid_disk_offload"] = True
                os.environ["UNSLOTH_OFFLOAD_DISK"] = "0"

        override_base = hp.get("base_model")
        existing_local_shard = str(load_cfg.get("local_gguf_shard1") or "").strip()
        override_is_local_gguf = bool(
            override_base and Path(str(override_base)).is_file() and str(override_base).lower().endswith(".gguf")
        )
        if not override_is_local_gguf and not (existing_local_shard and Path(existing_local_shard).is_file()):
            cache_dir = self.model_cache_dir or (
                (self.work_dir / "model-cache") if (self.work_dir / "model-cache").is_dir() else None
            )
            resolved_gguf = resolve_cached_gguf_path(
                cache_dir,
                hp.get("base_model_digest"),
                hp.get("base_model_tag"),
                self.work_dir,
                ollama_models_dir=self.ollama_models_dir,
            )
            if resolved_gguf is not None:
                load_cfg["local_gguf_shard1"] = str(resolved_gguf)
                load_cfg["gguf_packed"] = True
                # Avoid treating a non-file Ollama tag as an HF repo override when local GGUF is ready
                if override_base and not Path(str(override_base)).is_file():
                    override_base = None
        if load_cfg.get("local_gguf_shard1"):
            load_cfg["gguf_packed"] = True
        return load_cfg, (str(override_base) if override_base else None)

    def _ensure_warm_model(self, hp: Mapping[str, Any]) -> Dict[str, Any]:
        load_cfg, eff_override_base = self._resolve_model_for_load(hp)
        eff_offload_sig = (
            "auto"
            if (
                hp["tier"] == cc.TRAINING_TIER_CPU_OFFLOAD
                and load_cfg.get("offload_layers") == "auto"
                and os.environ.get("UNSLOTH_OFFLOAD_DISK") == "1"
            )
            else hp.get("offload_layers")
        )
        sig = (
            str(eff_override_base or load_cfg.get("local_gguf_shard1") or load_cfg.get("base_model") or ""),
            str(hp.get("gguf_file") or ""),
            str(hp["tier"]),
            int(hp["lora_r"]),
            int(hp["lora_alpha"]),
            bool(hp.get("use_rslora", True)),
            tuple(sorted(str(m) for m in hp["target_modules"])),
            str(eff_offload_sig),
        )
        if self._loaded_bundle is not None and self._loaded_signature == sig:
            log(f"Reusing warm model in VRAM (0.0s reload, node={self.node_id}, tier={hp['tier']})")
            return self._loaded_bundle

        if self._loaded_bundle is not None:
            log("Warm model signature changed; releasing previous base model before reload.")
            self.release_model()

        self._report_phase("syncing_model")
        t_load0 = time.monotonic()
        log(
            f"Loading warm model... (node={self.node_id} tier={hp['tier']} "
            f"lora_r={hp['lora_r']} lora_alpha={hp['lora_alpha']} use_rslora={hp.get('use_rslora', True)} "
            f"offload_layers={hp['offload_layers']!r} local_gguf={load_cfg.get('local_gguf_shard1') or eff_override_base!r})"
        )
        resolved_offload_layers = load_cfg.get("offload_layers", hp.get("offload_layers"))
        bundle = self._model_loader(
            load_cfg,
            override_base_model=eff_override_base,
            override_gguf_file=hp.get("gguf_file"),
            tier=hp["tier"],
            offload_layers=resolved_offload_layers,
            offload_embedding=hp.get("offload_embedding"),
            unsloth_tiled_mlp=hp.get("unsloth_tiled_mlp"),
            lora_r=int(hp["lora_r"]),
            lora_alpha=int(hp["lora_alpha"]),
            target_modules=list(hp["target_modules"]),
            max_seq_len=int(hp["max_seq_len"]),
            batch_size=int(hp["batch_size"]),
            grad_accum=int(hp["grad_accum"]),
            attach_peft=True,
        )
        self._loaded_bundle = bundle
        self._loaded_signature = sig
        self.model_load_count += 1
        load_sec = time.monotonic() - t_load0
        log(
            f"Warm model loaded in {load_sec:.1f}s "
            f"(node={self.node_id}, tier={hp['tier']}, load_count={self.model_load_count})"
        )
        self._report_phase("ready")
        return bundle

    def release_model(self) -> None:
        self._loaded_bundle = None
        self._loaded_signature = None
        gc.collect()
        try:
            train_lora.cleanup_cuda_memory()
        except Exception:
            pass

    def _sync_previous_checkpoint(
        self,
        prev_round: int,
        *,
        expected_sha256: str = "",
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if prev_round < 0:
            return None
        if not force and prev_round > 0 and prev_round <= self.last_synced_checkpoint_round and not expected_sha256:
            return None
        if not force and expected_sha256 and expected_sha256 == self.loaded_checkpoint_sha256:
            # 0-byte content-addressed skip!
            return None
        try:
            ckpt = self.client.download_checkpoint(
                prev_round,
                expected_sha256=expected_sha256 or None,
                if_none_match=(None if force else (self.loaded_checkpoint_sha256 or None)),
            )
            if ckpt.get("notModified"):
                self.last_synced_checkpoint_round = max(self.last_synced_checkpoint_round, prev_round)
                return None
            ckpt_sha = str(ckpt.get("rawSha256") or ckpt.get("sha256") or "")
            weights, _ = ct.deserialize_weights_payload(
                ckpt["bytes"],
                expected_sha256=ckpt_sha or None,
                fmt=ckpt.get("format") or "safetensors",
            )
            self.last_synced_checkpoint_round = max(self.last_synced_checkpoint_round, prev_round)
            self.loaded_checkpoint_sha256 = ckpt_sha
            # Reset warm optimizer moments when jumping to a different base checkpoint (e.g. rollback/resync)
            self.optimizer_slot.reset(reason=f"checkpoint_sync_r{prev_round}")
            return weights
        except cc.ClusterHttpError as exc:
            if exc.status == 404:
                return None
            raise

    def _pin_anchor_weights(
        self,
        weights: Optional[Mapping[str, Any]],
        *,
        checkpoint_round: int,
        checkpoint_sha256: str,
    ) -> None:
        if weights:
            self._anchor_weights_cpu = _snapshot_weights_fp32_cpu(weights)
            self._anchor_checkpoint_round = max(0, int(checkpoint_round))
            self._anchor_checkpoint_sha256 = str(checkpoint_sha256 or "").strip()

    def _send_delta_to_coordinator(
        self,
        *,
        round_num: int,
        wire_bytes: bytes,
        wire_sha256: str,
        raw_sha256: Optional[str],
        raw_bytes: int,
        fmt: str,
        payload_kind: str,
        wire_dtype: str,
        sync_mode: str,
        sample_count: int,
        actual_trained_samples: int,
        steps_completed: int,
        samples_per_sec: Optional[float],
        steps_per_sec: float,
        tokens_per_sec: Optional[float],
        base_checkpoint_round: Optional[int],
        base_checkpoint_sha256: Optional[str],
        shard_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        upload_fn = self.client.upload_delta
        kwargs: Dict[str, Any] = {
            "node_id": self.node_id,
            "payload_bytes": wire_bytes,
            "sample_count": int(sample_count),
            "actual_trained_samples": int(actual_trained_samples),
            "steps_completed": int(steps_completed),
            "samples_per_sec": samples_per_sec,
            "steps_per_sec": float(steps_per_sec),
            "tokens_per_sec": tokens_per_sec,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "fmt": fmt,
            "sha256_hex": wire_sha256,
        }
        try:
            sig = inspect.signature(upload_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = False

        v28_optional: Dict[str, Any] = {
            "base_checkpoint_round": base_checkpoint_round,
            "payload_kind": payload_kind,
            "wire_dtype": wire_dtype,
            "raw_sha256": raw_sha256,
            "raw_bytes": int(raw_bytes),
            "sync_mode": sync_mode,
            "shard_sha256": shard_sha256,
        }
        for k, v in v28_optional.items():
            if v is not None and (k in params or has_var_kw):
                kwargs[k] = v

        return upload_fn(int(round_num), **kwargs)

    def _ensure_uploader(self) -> Any:
        if self._uploader is not None:
            return self._uploader
        bu = _get_background_uploader()
        if bu is None or not hasattr(bu, "OverlappedDeltaUploader"):
            return None

        def _do_upload(ticket: Any, encoded: Any) -> Dict[str, Any]:
            return self._send_delta_to_coordinator(
                round_num=int(ticket.worker_round),
                wire_bytes=encoded.wire_bytes,
                wire_sha256=encoded.wire_sha256,
                raw_sha256=encoded.raw_sha256,
                raw_bytes=len(encoded.raw_bytes),
                fmt=encoded.fmt,
                payload_kind=encoded.payload_kind,
                wire_dtype=encoded.wire_dtype,
                sync_mode=ticket.sync_mode,
                sample_count=int(ticket.sample_count),
                actual_trained_samples=int(ticket.actual_trained_samples or ticket.sample_count),
                steps_completed=int(ticket.steps_completed),
                samples_per_sec=ticket.samples_per_sec,
                steps_per_sec=float(ticket.steps_per_sec),
                tokens_per_sec=ticket.tokens_per_sec,
                base_checkpoint_round=int(ticket.base_checkpoint_round),
                base_checkpoint_sha256=str(ticket.base_checkpoint_sha256 or "") or None,
                shard_sha256=ticket.shard_sha256,
            )

        self._uploader = bu.OverlappedDeltaUploader(
            _do_upload,
            maxsize=2,
            max_retries=3,
            retry_delays=(0.5, 1.5, 3.0),
            log_fn=log,
        )
        return self._uploader

    def flush_uploads(self, timeout_sec: float = 15.0, *, close: bool = False) -> bool:
        """Drain any in-flight overlapped background delta uploads cleanly."""
        if self._uploader is None:
            return True
        if close:
            ok = bool(self._uploader.close(timeout_sec=timeout_sec))
            self._uploader = None
            return ok
        return bool(self._uploader.flush(timeout_sec=timeout_sec))

    def _handle_pending_resync(
        self,
        round_num: int,
        *,
        fallback_ckpt_round: int,
    ) -> Optional[Dict[str, Any]]:
        """Handle `OverlappedDeltaUploader.resync_event` (HTTP 409 / stale tau) cleanly at round boundaries."""
        if self._uploader is None:
            return None
        resync_req = self._uploader.consume_resync_request()
        if resync_req is None:
            return None
        target_rd = resync_req.get("latestCheckpointRound")
        target_sha = str(resync_req.get("latestCheckpointSha256") or "").strip()
        if target_rd is None:
            if hasattr(self.client, "get_train_status"):
                try:
                    st = self.client.get_train_status()
                    if isinstance(st, Mapping):
                        st_rd = st.get("latestCheckpointRound", st.get("currentRound"))
                        if st_rd is not None:
                            target_rd = max(0, int(st_rd))
                        if not target_sha:
                            target_sha = str(st.get("latestCheckpointSha256") or "").strip()
                except Exception:
                    pass
        if target_rd is None:
            target_rd = max(0, int(fallback_ckpt_round))
        log(
            f"Async uploader resync_event triggered before round {round_num} "
            f"(reason={resync_req.get('reason')}, target_round={target_rd}, target_sha={target_sha[:12]}); "
            f"resyncing fresh checkpoint cleanly."
        )
        self.loaded_checkpoint_sha256 = ""
        self.last_synced_checkpoint_round = 0
        self._anchor_weights_cpu = None
        self.base_checkpoint_round = None
        self.base_checkpoint_sha256 = None
        synced_w = self._sync_previous_checkpoint(
            int(target_rd),
            expected_sha256=target_sha,
            force=True,
        )
        if synced_w is not None:
            self._pin_anchor_weights(
                synced_w,
                checkpoint_round=int(target_rd),
                checkpoint_sha256=self.loaded_checkpoint_sha256 or target_sha,
            )
        return synced_w

    def run_train_round(
        self,
        round_num: int,
        *,
        round_spec: Optional[Mapping[str, Any]] = None,
        sync_prev_checkpoint: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
    ) -> Dict[str, Any]:
        """Run a single DiLoCo (sync wired or bounded-async Wi-Fi) training round on the warm model."""
        fetched_spec: Optional[Dict[str, Any]] = None
        if hasattr(self.client, "get_shard_spec"):
            try:
                fetched_spec = self.client.get_shard_spec(int(round_num), self.node_id)
            except Exception as exc:
                log(f"WARN: get_shard_spec(round={round_num}) note ({exc}); using CLI/config hyperparams.")
        merged_spec: Dict[str, Any] = dict(fetched_spec or {})
        if round_spec:
            merged_spec.update(dict(round_spec))
        hp = self._resolve_round_hyperparams(merged_spec, round_num=int(round_num))
        if hp["tier"] in (cc.TRAINING_TIER_EVAL_OFFLOAD, cc.TRAINING_TIER_SOLO_EXCLUDED):
            raise ValueError(f"run_train_round called on non-training tier={hp['tier']!r}")

        is_async_mode = bool(hp.get("async_replica", False)) or hp.get("sync_mode") == "async_bounded"
        overlap_upload = bool(hp.get("overlap_upload", False)) and is_async_mode
        eff_wire_dtype = str(hp.get("wire_dtype") or self.wire_dtype or self.cfg.get("delta_wire_dtype", "bf16")).strip().lower()
        req_fmt = str(hp.get("delta_format") or delta_format or "safetensors").strip().lower()
        if req_fmt == "auto":
            wc_mod = _get_wire_codec()
            if wc_mod is not None and callable(getattr(wc_mod, "negotiate_wire_format", None)):
                req_fmt = wc_mod.negotiate_wire_format("safetensors+zstd" if is_async_mode else "safetensors")
            else:
                req_fmt = "safetensors"
        elif is_async_mode and req_fmt == "safetensors" and self.delta_format is None and hp.get("delta_format") is None:
            wc_mod = _get_wire_codec()
            if wc_mod is not None and callable(getattr(wc_mod, "supports_zstd", None)) and wc_mod.supports_zstd():
                req_fmt = "safetensors+zstd"

        try:
            self._report_phase("pulling_shard")
            shard_file = self.work_dir / f"round_{int(round_num)}_{self.node_id}.jsonl"
            shard_info = self.client.download_shard(int(round_num), self.node_id, dest_path=shard_file)

            bundle = self._ensure_warm_model(hp)

            base_ckpt_round = hp.get("base_checkpoint_round")
            target_ckpt_round = (
                int(base_ckpt_round)
                if base_ckpt_round is not None
                else max(0, int(round_num) - 1)
            )
            expected_base_sha = str(hp.get("base_checkpoint_sha256") or "")

            # Handle round-boundary resync triggered by background HTTP 409 / resyncRequired
            initial_weights: Optional[Dict[str, Any]] = self._handle_pending_resync(
                int(round_num),
                fallback_ckpt_round=target_ckpt_round,
            )

            if initial_weights is None and sync_prev_checkpoint:
                # For bounded-async replicas, pull checkpoint when stale drift approaches max_staleness,
                # or on first round, or when coordinator advertised a new base checkpoint SHA.
                must_sync_ckpt = (
                    (not is_async_mode)
                    or (self._anchor_weights_cpu is None)
                    or ((target_ckpt_round - self._anchor_checkpoint_round) >= max(1, int(hp.get("max_staleness", 2))))
                    or (bool(expected_base_sha) and expected_base_sha != self.loaded_checkpoint_sha256)
                )
                if must_sync_ckpt:
                    initial_weights = self._sync_previous_checkpoint(
                        target_ckpt_round,
                        expected_sha256=expected_base_sha,
                    )
                    if initial_weights is not None:
                        self._pin_anchor_weights(
                            initial_weights,
                            checkpoint_round=target_ckpt_round,
                            checkpoint_sha256=self.loaded_checkpoint_sha256 or expected_base_sha,
                        )

            # Pin CPU anchor weights at round start for bounded-async fp32 delta subtraction
            if is_async_mode and self._anchor_weights_cpu is None:
                try:
                    cur_model_w = train_lora.extract_peft_state_from_model(bundle["model"])
                    if isinstance(cur_model_w, Mapping) and cur_model_w:
                        self._pin_anchor_weights(
                            cur_model_w,
                            checkpoint_round=self.last_synced_checkpoint_round,
                            checkpoint_sha256=self.loaded_checkpoint_sha256 or expected_base_sha,
                        )
                except Exception:
                    pass

            self._report_phase("training")
            steps_this_round = compute_worker_round_steps(
                int(hp["sync_every_steps"]),
                shard_ratio=hp.get("shard_ratio"),
                shard_samples=shard_info.get("sampleCount"),
                total_samples=hp.get("total_samples"),
                explicit_steps=hp.get("explicit_steps"),
            )
            log(
                f"Round {round_num} starting {hp['method'].upper()} training (node={self.node_id}, "
                f"sync_mode={hp['sync_mode']}, fmt={req_fmt}, dtype={eff_wire_dtype}, "
                f"overlap={overlap_upload}, shard_samples={shard_info.get('sampleCount')}, "
                f"steps={steps_this_round}/{hp['sync_every_steps']}, "
                f"lr={hp['learning_rate']:.2e}, wd={hp['weight_decay']}, "
                f"shard_ratio={hp.get('shard_ratio')})"
            )
            round_cfg = dict(self.cfg)
            round_cfg["use_rslora"] = bool(hp["use_rslora"])
            round_cfg["packing"] = bool(hp["packing"])
            round_cfg["tier"] = str(hp["tier"])
            round_cfg["method"] = str(hp["method"])
            round_cfg["weight_decay"] = float(hp["weight_decay"])
            round_cfg["max_grad_norm"] = float(hp["max_grad_norm"])
            round_cfg.setdefault(
                "optim",
                "paged_adamw_8bit" if hp["tier"] == cc.TRAINING_TIER_CPU_OFFLOAD else "adamw_8bit",
            )
            sched_slice = None
            if hp.get("learning_rate_end") is not None and int(hp.get("total_horizon_steps") or 0) > 0:
                sched_slice = method_runners.RoundScheduleSlice(
                    round_num=int(round_num),
                    global_step_start=int(hp.get("global_step_start") or 0),
                    steps_this_round=int(steps_this_round),
                    total_horizon_steps=int(hp["total_horizon_steps"]),
                    warmup_steps_total=int(hp.get("warmup_steps_remaining") or 0) + int(hp.get("global_step_start") or 0),
                    lr_peak=float(hp["learning_rate"]),
                    lr_end=float(hp["learning_rate_end"]),
                    weight_decay=float(hp["weight_decay"]),
                    max_grad_norm=float(hp["max_grad_norm"]),
                    train_on_responses_only=bool(hp["train_on_responses_only"]),
                    packing=bool(hp["packing"]),
                    grpo_beta=float(hp["grpo_beta"] or round_cfg.get("grpo_beta", 0.04)),
                    dpo_beta=float(hp["dpo_beta"] or round_cfg.get("dpo_beta", 0.1)),
                )
            round_seed = int(hp["session_seed"]) if hp.get("session_seed") is not None else (3407 + int(round_num))
            runner_kwargs: Dict[str, Any] = {
                "model": bundle["model"],
                "tokenizer": bundle["tokenizer"],
                "cfg": round_cfg,
                "dataset_path": shard_file,
                "max_steps": int(steps_this_round),
                "batch_size": int(hp["batch_size"]),
                "grad_accum": int(hp["grad_accum"]),
                "max_seq_len": int(hp["max_seq_len"]),
                "learning_rate": float(hp["learning_rate"]),
                "lora_r": int(hp["lora_r"]),
                "lora_alpha": int(hp["lora_alpha"]),
                "target_modules": list(hp["target_modules"]),
                "version": f"r{int(round_num)}_{self.node_id}",
                "base_label": str(bundle.get("base_label") or ""),
                "has_unsloth": bool(bundle.get("has_unsloth", False)),
                "initial_weights": initial_weights,
                "stop_check": stop_check,
                "seed": round_seed,
                "update_dashboard_status": False,
                "method": str(hp["method"]),
                "weight_decay": float(hp["weight_decay"]),
                "train_on_responses_only": bool(hp["train_on_responses_only"]),
                "schedule_slice": sched_slice,
                "warm_optimizer_slot": self.optimizer_slot,
            }
            # Allow lightweight mock round_runners in existing unit tests that accept **kwargs or fixed signatures
            try:
                round_res = self._round_runner(**runner_kwargs)
            except TypeError:
                for opt_k in ("method", "weight_decay", "train_on_responses_only", "schedule_slice", "warm_optimizer_slot", "learning_rate"):
                    runner_kwargs.pop(opt_k, None)
                round_res = self._round_runner(**runner_kwargs)

            weights = round_res.get("weights") or {}
            adapter_cfg = dict(round_res.get("adapterConfig") or {})
            assert_unified_lora_shape(
                adapter_cfg,
                expected_lora_r=int(hp["lora_r"]),
                expected_lora_alpha=int(hp["lora_alpha"]),
                expected_target_modules=hp["target_modules"],
                weights=weights,
            )

            steps_done = int(round_res.get("stepsCompleted") or steps_this_round)
            eff_bs_done = int(round_res.get("batchSize") or hp["batch_size"])
            eff_ga_done = int(round_res.get("gradAccum") or hp["grad_accum"])
            actual_trained_samples = int(
                round_res.get("actualTrainedSamples")
                or max(1, steps_done * max(1, eff_bs_done * eff_ga_done))
            )
            sample_count = int(round_res.get("sampleCount") or shard_info.get("sampleCount") or actual_trained_samples)
            steps_per_sec = float(round_res.get("stepsPerSec") or 0.0)
            samples_per_sec = float(
                round_res.get("samplesPerSec")
                or (actual_trained_samples / max(1e-3, float(round_res.get("elapsedSec") or 1.0)))
            )
            tokens_per_sec = round_res.get("trainTokensPerSec")
            loss_val = round_res.get("trainingLoss")
            peak_vram = round_res.get("peakVramGb")
            log(
                f"Round {round_num} step {steps_done}/{steps_this_round} "
                f"tok/s={f'{float(tokens_per_sec):.1f}' if tokens_per_sec is not None else 'n/a'} "
                f"loss={f'{float(loss_val):.4f}' if loss_val is not None else 'n/a'} "
                f"peak_vram_gb={f'{float(peak_vram):.2f}' if peak_vram is not None else 'n/a'} "
                f"samples={actual_trained_samples}/{sample_count} (node={self.node_id})"
            )

            # Determine payload_kind ("delta" via fp32 subtraction for bounded-async when anchor is pinned)
            payload_kind = "weights"
            outbound_tensors: Dict[str, Any]
            anchor_round_used = int(self._anchor_checkpoint_round if is_async_mode else target_ckpt_round)
            anchor_sha_used = str(
                (self._anchor_checkpoint_sha256 if is_async_mode else "")
                or self.loaded_checkpoint_sha256
                or hp.get("base_checkpoint_sha256")
                or ""
            )

            if is_async_mode:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
                    try:
                        if torch_mod.cuda.is_available():
                            torch_mod.cuda.synchronize()
                    except Exception:
                        pass
                if (
                    self._anchor_weights_cpu is not None
                    and set(self._anchor_weights_cpu.keys()) == set(weights.keys())
                ):
                    outbound_tensors = _compute_delta_tensors_safe(
                        weights,
                        self._anchor_weights_cpu,
                        wire_dtype=eff_wire_dtype,
                    )
                    payload_kind = "delta"
                else:
                    outbound_tensors = cast_weights_for_wire(weights, wire_dtype=eff_wire_dtype)
                    payload_kind = "weights"
                # Advance pinned CPU anchor to post-round weights so consecutive overlapped async
                # rounds emit strictly incremental deltas (zero double-counting).
                self._anchor_weights_cpu = _snapshot_weights_fp32_cpu(weights)
            else:
                outbound_tensors = cast_weights_for_wire(weights, wire_dtype=eff_wire_dtype)

            meta_dict = {
                "node_id": self.node_id,
                "round": str(int(round_num)),
                "tier": hp["tier"],
                "method": hp["method"],
                "sync_mode": str(hp["sync_mode"]),
                "payload_kind": payload_kind,
            }

            if overlap_upload:
                uploader = self._ensure_uploader()
                bu_mod = _get_background_uploader()
                if uploader is not None and bu_mod is not None and hasattr(bu_mod, "UploadTicket"):
                    ticket = bu_mod.UploadTicket(
                        worker_round=int(round_num),
                        node_id=self.node_id,
                        base_checkpoint_round=anchor_round_used,
                        base_checkpoint_sha256=anchor_sha_used,
                        tensors=outbound_tensors,
                        payload_kind=payload_kind,
                        wire_dtype=eff_wire_dtype,
                        fmt=req_fmt,
                        adapter_config=adapter_cfg,
                        sample_count=actual_trained_samples,
                        actual_trained_samples=actual_trained_samples,
                        steps_completed=steps_done,
                        samples_per_sec=samples_per_sec,
                        steps_per_sec=steps_per_sec,
                        tokens_per_sec=float(tokens_per_sec) if tokens_per_sec is not None else None,
                        sync_mode="async_bounded",
                        shard_sha256=str(shard_info.get("sha256") or "") or None,
                        metadata=meta_dict,
                    )
                    queued = uploader.enqueue(ticket)
                    if not queued:
                        # Local pre-upload isfinite gate quarantined corrupted tensors -> force clean resync next round
                        self._anchor_weights_cpu = None
                        self.loaded_checkpoint_sha256 = ""
                        self.last_synced_checkpoint_round = 0
                    self.base_checkpoint_round = None
                    self.base_checkpoint_sha256 = None
                    self._report_phase("ready", throughput_metric=steps_per_sec)
                    try:
                        shard_file.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return {
                        "ok": True,
                        "overlappedUpload": True,
                        "uploadQueued": bool(queued),
                        "quarantinedLocal": not bool(queued),
                        "round": int(round_num),
                        "nodeId": self.node_id,
                        "tier": hp["tier"],
                        "syncMode": "async_bounded",
                        "payloadKind": payload_kind,
                        "wireDtype": eff_wire_dtype,
                        "baseCheckpointRound": anchor_round_used,
                        "baseCheckpointSha256": anchor_sha_used,
                        "method": hp["method"],
                        "sampleCount": actual_trained_samples,
                        "shardSampleCount": sample_count,
                        "stepsPlanned": int(steps_this_round),
                        "stepsCompleted": steps_done,
                        "stepsPerSec": steps_per_sec,
                        "samplesPerSec": samples_per_sec,
                        "trainTokensPerSec": float(tokens_per_sec) if tokens_per_sec is not None else None,
                        "peakVramGb": float(peak_vram) if peak_vram is not None else None,
                        "format": req_fmt,
                        "modelLoadCount": self.model_load_count,
                        "adapterConfig": adapter_cfg,
                    }

            # Synchronous upload path (wired sync_barrier OR non-overlapped async_bounded)
            if is_async_mode:
                finite_ok, bad_k = _check_weights_finite_local(outbound_tensors)
                if not finite_ok:
                    log(
                        f"WARN: pre-upload isfinite gate quarantined round={round_num} node={self.node_id} "
                        f"(non-finite tensor {bad_k!r}); skipping upload and resetting anchor."
                    )
                    self._anchor_weights_cpu = None
                    self.loaded_checkpoint_sha256 = ""
                    self.last_synced_checkpoint_round = 0
                    self._report_phase("ready", throughput_metric=steps_per_sec)
                    try:
                        shard_file.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return {
                        "ok": True,
                        "quarantinedLocal": True,
                        "round": int(round_num),
                        "nodeId": self.node_id,
                        "tier": hp["tier"],
                        "syncMode": str(hp["sync_mode"]),
                        "payloadKind": payload_kind,
                        "modelLoadCount": self.model_load_count,
                    }

            self._report_phase("uploading_delta")
            wc = _get_wire_codec()
            raw_sha_hex: Optional[str] = None
            raw_byte_len = 0
            if (
                wc is not None
                and req_fmt in ("safetensors+zstd", "safetensors")
                and (is_async_mode or req_fmt == "safetensors+zstd")
                and callable(getattr(wc, "encode_lora_wire_payload", None))
            ):
                encoded_p = wc.encode_lora_wire_payload(
                    outbound_tensors,
                    adapter_config=adapter_cfg,
                    metadata=meta_dict,
                    fmt=req_fmt,
                    wire_dtype=eff_wire_dtype,
                    payload_kind=payload_kind,
                )
                raw_bytes = encoded_p.wire_bytes
                digest_hex = encoded_p.wire_sha256
                raw_sha_hex = encoded_p.raw_sha256
                raw_byte_len = len(encoded_p.raw_bytes)
                norm_fmt = encoded_p.fmt
            else:
                raw_bytes, digest_hex, norm_fmt = ct.serialize_weights_payload(
                    outbound_tensors,
                    adapter_config=adapter_cfg,
                    fmt=req_fmt,
                    metadata=meta_dict,
                )
                raw_sha_hex = digest_hex if norm_fmt == "safetensors" else None
                raw_byte_len = len(raw_bytes)

            upload_resp = self._send_delta_to_coordinator(
                round_num=int(round_num),
                wire_bytes=raw_bytes,
                wire_sha256=digest_hex,
                raw_sha256=raw_sha_hex,
                raw_bytes=raw_byte_len,
                fmt=norm_fmt,
                payload_kind=payload_kind,
                wire_dtype=eff_wire_dtype,
                sync_mode=str(hp["sync_mode"]),
                sample_count=actual_trained_samples,
                actual_trained_samples=actual_trained_samples,
                steps_completed=steps_done,
                samples_per_sec=samples_per_sec,
                steps_per_sec=steps_per_sec,
                tokens_per_sec=float(tokens_per_sec) if tokens_per_sec is not None else None,
                base_checkpoint_round=anchor_round_used if is_async_mode else None,
                base_checkpoint_sha256=anchor_sha_used or None,
                shard_sha256=str(shard_info.get("sha256") or "") or None,
            )
            if isinstance(upload_resp, Mapping) and (
                upload_resp.get("resyncRequired") or upload_resp.get("resync_required")
            ):
                log(
                    f"Coordinator requested resync after round {round_num} upload "
                    f"(reason={upload_resp.get('rejectReason')}); invalidating local anchor for next round."
                )
                self.loaded_checkpoint_sha256 = ""
                self.last_synced_checkpoint_round = 0
                self._anchor_weights_cpu = None
            # Clear launch-time base checkpoint defaults once a round succeeds so subsequent
            # warm rounds always resolve base checkpoint from per-round spec or (round_num - 1).
            self.base_checkpoint_round = None
            self.base_checkpoint_sha256 = None
            self._report_phase("ready", throughput_metric=steps_per_sec)
            try:
                shard_file.unlink(missing_ok=True)
            except Exception:
                pass
            return {
                "ok": True,
                "round": int(round_num),
                "nodeId": self.node_id,
                "tier": hp["tier"],
                "syncMode": str(hp["sync_mode"]),
                "payloadKind": payload_kind,
                "wireDtype": eff_wire_dtype,
                "method": hp["method"],
                "sampleCount": actual_trained_samples,
                "shardSampleCount": sample_count,
                "stepsPlanned": int(steps_this_round),
                "stepsCompleted": steps_done,
                "stepsPerSec": steps_per_sec,
                "samplesPerSec": samples_per_sec,
                "trainTokensPerSec": float(tokens_per_sec) if tokens_per_sec is not None else None,
                "peakVramGb": float(peak_vram) if peak_vram is not None else None,
                "sha256": digest_hex,
                "rawSha256": raw_sha_hex,
                "format": norm_fmt,
                "modelLoadCount": self.model_load_count,
                "uploadResponse": upload_resp,
                "adapterConfig": adapter_cfg,
            }
        except cc.ClusterHttpError as exc:
            if exc.status == 409:
                log(
                    f"WARN: Round {round_num} HTTP 409 Conflict (node={self.node_id}): {exc} "
                    f"— invalidating cached checkpoint SHA and CPU anchor for fresh re-sync"
                )
                self.loaded_checkpoint_sha256 = ""
                self.last_synced_checkpoint_round = 0
                self._anchor_weights_cpu = None
                self.base_checkpoint_round = None
                self.base_checkpoint_sha256 = None
                raise
            if exc.status == 404:
                raise
            err_msg = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in train round {round_num} (node={self.node_id}, tier={hp['tier']}): {err_msg}")
            self._report_phase("error", worker_error=err_msg)
            raise
        except Exception as exc:
            if train_lora.is_cuda_oom_error(exc):
                next_tier = (
                    cc.TRAINING_TIER_CPU_OFFLOAD
                    if hp["tier"] == cc.TRAINING_TIER_FULL_GPU
                    else cc.TRAINING_TIER_EVAL_OFFLOAD
                )
                log(f"OOM step-down on node={self.node_id}: reporting demotion {hp['tier']} -> {next_tier}")
                if hasattr(self.client, "report_worker_demotion"):
                    self.client.report_worker_demotion(
                        int(round_num),
                        node_id=self.node_id,
                        model_digest=str(hp.get("base_model_digest") or ""),
                        from_tier=hp["tier"],
                        to_tier=next_tier,
                        max_seq_len_cap=max(512, int(hp["max_seq_len"]) // 2),
                        reason=f"cuda_oom:{type(exc).__name__}",
                    )
                self.tier = next_tier
                self.release_model()
                return {
                    "ok": False,
                    "demoted": True,
                    "fromTier": hp["tier"],
                    "toTier": next_tier,
                    "round": int(round_num),
                    "nodeId": self.node_id,
                }
            err_msg = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in train round {round_num} (node={self.node_id}, tier={hp['tier']}): {err_msg}")
            self._report_phase("error", worker_error=err_msg)
            raise

    def _has_configured_local_model(self, wu: Mapping[str, Any]) -> bool:
        if self._loaded_bundle is not None:
            return True
        if self.base_model or self.model_cache_dir or self.ollama_models_dir or self.gguf_file:
            return True
        if self.cfg.get("local_gguf_shard1") or self.cfg.get("base_model"):
            return True
        if wu.get("baseModelDigest") or wu.get("baseModelTag"):
            return bool(self.base_model_digest or self.base_model_tag)
        return False

    def run_eval_workunit_once(self) -> Optional[Dict[str, Any]]:
        """Claim, execute (with synced LoRA weights on warm model when available), and complete a Tier-3 work unit."""
        self._report_phase("eval_offload")
        wu = self.client.claim_workunit(
            self.node_id,
            task_kinds=self.task_kinds,
            capabilities={"tier": cc.TRAINING_TIER_EVAL_OFFLOAD, "taskKinds": self.task_kinds},
        )
        if not wu:
            return None
        wu_id = str(wu.get("id") or wu.get("workUnitId") or "").strip()
        if not wu_id:
            raise ValueError(f"Claimed work unit missing id: {wu!r}")
        wu_kind = str(wu.get("kind") or wu.get("taskKind") or "").strip().lower()
        wu_ckpt_sha = str(wu.get("checkpointSha256") or "").strip()
        wu_ckpt_round = wu.get("checkpointRound")

        eval_model: Any = None
        eval_tokenizer: Any = None
        if (
            wu_kind in ("anchor_eval", "fresh_eval", "dpo_scoring", "grpo_rollout")
            and not self._custom_eval_executor
            and self._has_configured_local_model(wu)
        ):
            try:
                eval_hp = self._resolve_round_hyperparams(wu)
                bundle = self._ensure_warm_model(eval_hp)
                eval_model = bundle.get("model")
                eval_tokenizer = bundle.get("tokenizer")
            except Exception as load_exc:
                log(f"WARN: Tier-3 warm model load skipped for {wu_id} ({wu_kind}): {load_exc}")

        if wu_ckpt_sha and wu_ckpt_round is not None:
            try:
                synced_w = self._sync_previous_checkpoint(int(wu_ckpt_round), expected_sha256=wu_ckpt_sha)
                if synced_w is not None and eval_model is not None:
                    train_lora.load_peft_state_into_model(eval_model, synced_w)
            except Exception as sync_exc:
                log(f"WARN: Tier-3 checkpoint SHA sync failed for {wu_id}: {sync_exc}")
        try:
            if self._custom_eval_executor:
                res = self._eval_executor(wu)
            else:
                res = self._eval_executor(
                    wu,
                    model=eval_model,
                    tokenizer=eval_tokenizer,
                    eval_batch_size=int(self.cfg.get("eval_batch_size", 1)),
                    eval_max_seq_len=int(self.cfg.get("eval_max_seq_len", self.max_seq_len or 1024)),
                )
            throughput = float(res.get("itemsPerSec") or 0.0)
            self._report_phase("eval_offload", throughput_metric=throughput)
            try:
                comp = self.client.complete_workunit(
                    wu_id,
                    node_id=self.node_id,
                    ok=True,
                    result=res,
                    metrics={
                        "itemsPerSec": throughput,
                        "elapsedSec": float(res.get("elapsedSec") or 0.0),
                        "itemCount": int(res.get("itemCount") or 0),
                    },
                    checkpoint_sha256=wu_ckpt_sha or None,
                )
            except TypeError:
                comp = self.client.complete_workunit(
                    wu_id,
                    node_id=self.node_id,
                    ok=True,
                    result=res,
                    metrics={
                        "itemsPerSec": throughput,
                        "elapsedSec": float(res.get("elapsedSec") or 0.0),
                        "itemCount": int(res.get("itemCount") or 0),
                    },
                )
            return {
                "ok": bool(comp.get("ok", True)) if isinstance(comp, Mapping) else True,
                "stale": bool(comp.get("stale", False)) if isinstance(comp, Mapping) else False,
                "workUnitId": wu_id,
                "kind": wu.get("kind") or wu.get("taskKind"),
                "result": res,
                "completeResponse": comp,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in eval_offload work unit {wu_id}: {err_msg}")
            self._report_phase("error", worker_error=err_msg)
            try:
                self.client.complete_workunit(
                    wu_id,
                    node_id=self.node_id,
                    ok=False,
                    error=err_msg,
                )
            except Exception:
                pass
            raise

    def _extract_status_hyperparams(self, status: Mapping[str, Any]) -> Dict[str, Any]:
        """Extract non-empty training hyperparams from GET /oflo/cluster/train/status without clobbering CLI defaults."""
        extracted: Dict[str, Any] = {}
        tag = str(status.get("baseModelTag") or status.get("base_model_tag") or status.get("baseModel") or "").strip()
        if tag:
            extracted["baseModelTag"] = tag
        digest = str(status.get("baseModelDigest") or status.get("base_model_digest") or "").strip()
        if digest:
            extracted["baseModelDigest"] = digest
        for src_k, dst_k in (
            ("loraR", "loraR"),
            ("lora_r", "loraR"),
            ("loraAlpha", "loraAlpha"),
            ("lora_alpha", "loraAlpha"),
            ("maxSeqLen", "maxSeqLen"),
            ("max_seq_len", "maxSeqLen"),
            ("syncEverySteps", "syncEverySteps"),
            ("sync_every_steps", "syncEverySteps"),
            ("batchSize", "batchSize"),
            ("batch_size", "batchSize"),
            ("gradAccumSteps", "gradAccumSteps"),
            ("grad_accum_steps", "gradAccumSteps"),
        ):
            val = status.get(src_k)
            if val is not None:
                try:
                    ival = int(val)
                    if ival > 0:
                        extracted[dst_k] = ival
                except (TypeError, ValueError):
                    pass
        raw_rslora = status.get("useRslora", status.get("use_rslora"))
        if raw_rslora is not None:
            extracted["useRslora"] = bool(raw_rslora)
        raw_targets = status.get("targetModules", status.get("target_modules"))
        if isinstance(raw_targets, str) and raw_targets.strip():
            extracted["targetModules"] = [raw_targets.strip()]
        elif isinstance(raw_targets, (list, tuple)):
            cleaned = [str(m).strip() for m in raw_targets if str(m).strip()]
            if cleaned:
                extracted["targetModules"] = cleaned

        for p in status.get("participants") or []:
            if not isinstance(p, Mapping):
                continue
            pid = str(p.get("nodeId") or p.get("node_id") or "").strip()
            if pid.lower() != self.node_id.lower():
                continue
            for nested_k in ("fit", "workUnit", "work_unit"):
                if isinstance(p.get(nested_k), Mapping):
                    extracted[nested_k] = dict(p[nested_k])
            for pk in (
                "offloadLayers",
                "offload_layers",
                "offloadEmbedding",
                "offload_embedding",
                "unslothTiledMlp",
                "unsloth_tiled_mlp",
                "loraR",
                "loraAlpha",
                "targetModules",
                "maxSeqLen",
                "batchSize",
                "gradAccumSteps",
                "syncEverySteps",
            ):
                pv = p.get(pk)
                if pv is not None and pv != "" and pv != 0 and pv != []:
                    extracted[pk] = pv
            break
        return extracted

    def _discover_active_round(
        self,
        *,
        cur_round: int,
        last_completed_round: int,
    ) -> Optional[Tuple[int, Dict[str, Any]]]:
        """Query GET /oflo/cluster/train/status to discover an active round > last_completed_round."""
        if not hasattr(self.client, "get_train_status"):
            return None
        try:
            st = self.client.get_train_status()
        except Exception:
            return None
        if not isinstance(st, Mapping) or not bool(st.get("active", False)):
            return None
        raw_round = st.get("currentRound", st.get("current_round", 0))
        try:
            active_round = int(raw_round or 0)
        except (TypeError, ValueError):
            return None
        if active_round >= 1 and active_round > last_completed_round:
            return active_round, dict(st)
        return None

    def _build_initial_prewarm_spec(self, cur_round: int) -> Tuple[Dict[str, Any], Optional[int]]:
        """Resolve initial prewarm hyperparams from optional get_train_status() and get_shard_spec()."""
        spec: Dict[str, Any] = {}
        discovered_round: Optional[int] = None
        if hasattr(self.client, "get_train_status"):
            try:
                st = self.client.get_train_status()
            except Exception:
                st = None
            if isinstance(st, Mapping):
                spec.update(self._extract_status_hyperparams(st))
                if bool(st.get("active", False)):
                    try:
                        r_val = int(st.get("currentRound", st.get("current_round", 0)) or 0)
                    except (TypeError, ValueError):
                        r_val = 0
                    if r_val >= 1:
                        discovered_round = r_val

        probe_round = discovered_round if discovered_round is not None else cur_round
        if probe_round >= 1 and hasattr(self.client, "get_shard_spec"):
            try:
                shard_spec = self.client.get_shard_spec(int(probe_round), self.node_id)
                if isinstance(shard_spec, Mapping):
                    spec.update(dict(shard_spec))
            except Exception:
                pass
        return spec, discovered_round

    def run_loop(
        self,
        *,
        start_round: int = 1,
        max_rounds: int = 0,
        poll_interval_sec: float = 1.0,
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
    ) -> List[Dict[str, Any]]:
        """Persistent loop for Tier 1/2 warm training or Tier 3 eval_offload."""
        results: List[Dict[str, Any]] = []
        completed = 0
        last_completed_round = 0
        cur_round = max(0, int(start_round))
        sweep_stale_worker_temp_dirs(max_age_sec=3600.0)
        set_windows_keep_awake(True)
        self._report_phase("probing")
        try:
            # Pre-warm Tier 1/2 model into VRAM IMMEDIATELY at t=0s BEFORE waiting for round shards,
            # so Host PC loads in parallel with ServerPC's model load and step-0 baseline evaluation.
            if self.tier not in (cc.TRAINING_TIER_EVAL_OFFLOAD, cc.TRAINING_TIER_SOLO_EXCLUDED):
                if stop_check is None or not stop_check():
                    prewarm_spec, discovered_round = self._build_initial_prewarm_spec(cur_round)
                    if (
                        discovered_round is not None
                        and discovered_round > last_completed_round
                        and (cur_round == 0 or discovered_round > cur_round)
                    ):
                        log(
                            f"Initial round sync via /oflo/cluster/train/status: "
                            f"round {cur_round} -> {discovered_round} (node={self.node_id})"
                        )
                        cur_round = discovered_round
                    prewarm_hp = self._resolve_round_hyperparams(prewarm_spec)
                    try:
                        self._ensure_warm_model(prewarm_hp)
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        log(
                            f"ERROR during prewarm model load (node={self.node_id}, "
                            f"tier={prewarm_hp['tier']}): {err_msg}"
                        )
                        self._report_phase("error", worker_error=err_msg)
                        raise

            while True:
                if stop_check is not None and stop_check():
                    break
                if max_rounds > 0 and completed >= max_rounds:
                    break

                if self.tier == cc.TRAINING_TIER_EVAL_OFFLOAD:
                    wu_res = self.run_eval_workunit_once()
                    if wu_res is None:
                        time.sleep(max(0.05, float(poll_interval_sec)))
                        continue
                    results.append(wu_res)
                    completed += 1
                    continue

                if cur_round == 0:
                    discovered = self._discover_active_round(
                        cur_round=cur_round,
                        last_completed_round=last_completed_round,
                    )
                    if discovered is not None:
                        new_round, _ = discovered
                        log(
                            f"Synced active coordinator round 0 -> {new_round} "
                            f"via /oflo/cluster/train/status (node={self.node_id})"
                        )
                        cur_round = new_round
                    else:
                        self._report_phase("ready")
                        time.sleep(max(0.1, float(poll_interval_sec)))
                        continue

                try:
                    r_res = self.run_train_round(
                        cur_round,
                        stop_check=stop_check,
                        delta_format=delta_format,
                    )
                    results.append(r_res)
                    completed += 1
                    last_completed_round = cur_round
                    cur_round += 1
                except cc.ClusterHttpError as exc:
                    if exc.status in (404, 409):
                        discovered = self._discover_active_round(
                            cur_round=cur_round,
                            last_completed_round=last_completed_round,
                        )
                        if discovered is not None:
                            new_round, _ = discovered
                            if new_round != cur_round:
                                log(
                                    f"Round {cur_round} shard HTTP {exc.status}; jumping to active "
                                    f"coordinator round {new_round} via /oflo/cluster/train/status "
                                    f"(node={self.node_id})"
                                )
                                cur_round = new_round
                                continue
                        # Next round shard not published yet — stay warm and poll gently.
                        self._report_phase("ready")
                        time.sleep(max(0.1, float(poll_interval_sec)))
                        continue
                    raise
        finally:
            self._report_phase("draining")
            try:
                self.flush_uploads(timeout_sec=15.0, close=True)
            except Exception as flush_exc:
                log(f"WARN: background uploader drain note ({flush_exc})")
            self.release_model()
            set_windows_keep_awake(False)
            if self._owns_work_dir:
                shutil.rmtree(self.work_dir, ignore_errors=True)
            self._report_phase("idle")
        return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Persistent warm-model Oflo Cluster Worker Runner (Tier 1 FullGpu / Tier 2 Unsloth CpuOffload / Tier 3 EvalOffload)."
    )
    p.add_argument("--coordinator-url", default=None, help="Coordinator :11438 URL (env OFLO_CLUSTER_COORDINATOR_URL)")
    p.add_argument("--token", default=None, help="Bearer token (env OFLO_CLUSTER_TOKEN)")
    p.add_argument("--local-agent-url", default=None, help="Local worker :11438 URL for phase reports")
    p.add_argument("--node-id", default=socket.gethostname(), help="Stable cluster nodeId")
    p.add_argument("--session-id", default=None, help="Cluster training sessionId (passed by Rust worker_agent)")
    p.add_argument("--tier", default="full_gpu", choices=list(cc.TRAINING_TIERS), help="Assigned training tier")
    p.add_argument("--eval-offload", action="store_true", help="Shorthand for --tier eval_offload (used by Rust worker_agent)")
    p.add_argument("--config", default=None, help="Optional path to training config.json")
    p.add_argument("--work-dir", "--workspace", dest="work_dir", default=None, help="Scratch/workspace directory for shards/checkpoints")
    p.add_argument("--model-cache-dir", default=None, help="Directory holding cached GGUF blobs (default: <work_dir>/model-cache)")
    p.add_argument("--base-model", default=None, help="Base model path (.gguf or HF id)")
    p.add_argument("--base-model-tag", default=None, help="Base model tag (e.g. qwen4-35b-a3b:iq4xs) for cache lookup")
    p.add_argument("--base-model-digest", default=None, help="Base model digest (e.g. sha256:...) for cache lookup")
    p.add_argument("--gguf-file", default=None, help="Optional GGUF filename inside HF repo")
    p.add_argument("--lora-r", type=int, default=None, help="Unified LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=None, help="Unified LoRA alpha")
    p.add_argument("--use-rslora", dest="use_rslora", action="store_true", default=None)
    p.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    p.add_argument("--target-modules", default=None, help="Comma-separated unified target modules")
    p.add_argument("--offload-layers", default=None, help="Tier-2 Unsloth offload_layers (int or 'auto')")
    p.add_argument("--offload-embedding", dest="offload_embedding", action="store_true", default=None)
    p.add_argument("--no-offload-embedding", dest="offload_embedding", action="store_false")
    p.add_argument("--unsloth-tiled-mlp", dest="unsloth_tiled_mlp", action="store_true", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--sync-every-steps", type=int, default=8)
    p.add_argument("--allow-disk-offload", action="store_true", default=False, help="Allow Tier-2 disk offload fallback")
    p.add_argument("--assigned-steps", type=int, default=None, help="Explicit Hamilton-apportioned steps assigned by coordinator")
    p.add_argument("--base-checkpoint-round", type=int, default=None, help="Round index of base checkpoint to sync before training")
    p.add_argument("--base-checkpoint-sha256", default=None, help="Expected SHA-256 of base checkpoint")
    p.add_argument("--checkpoint-round", type=int, default=None, help="Round index of checkpoint for eval_offload work units")
    p.add_argument("--checkpoint-sha256", default=None, help="Expected SHA-256 of checkpoint for eval_offload work units")
    p.add_argument("--gpu-device-index", type=int, default=None, help="Explicit GPU device index assigned by coordinator")
    p.add_argument("--train-method", default=None, help="Training method fallback (sft/dpo/grpo)")
    p.add_argument("--learning-rate", type=float, default=None, help="Peak learning rate fallback")
    p.add_argument("--learning-rate-end", type=float, default=None, help="End learning rate fallback for cosine decay")
    p.add_argument("--weight-decay", type=float, default=None, help="Weight decay fallback")
    p.add_argument("--max-grad-norm", type=float, default=None, help="Gradient clipping norm fallback")
    p.add_argument("--train-on-responses-only", type=_parse_loose_bool, default=None, help="Assistant-only loss masking fallback (true/false/1/0)")
    p.add_argument("--packing", type=_parse_loose_bool, default=None, help="Sequence packing fallback (true/false/1/0)")
    p.add_argument("--grpo-beta", type=float, default=None, help="GRPO KL beta fallback")
    p.add_argument("--dpo-beta", type=float, default=None, help="DPO beta fallback")
    p.add_argument(
        "--sync-mode",
        default=None,
        help="Cluster sync coupling mode (sync_barrier|async_bounded|synchronous_wired|bounded_async_wifi)",
    )
    p.add_argument(
        "--delta-format",
        default=None,
        help="Delta wire format (safetensors|safetensors+zstd|json|auto)",
    )
    p.add_argument(
        "--wire-dtype",
        default=None,
        choices=["bf16", "fp16", "fp32"],
        help="Lossless wire tensor dtype (bf16|fp16|fp32)",
    )
    p.add_argument(
        "--overlap-upload",
        dest="overlap_upload",
        nargs="?",
        const=True,
        type=_parse_loose_bool,
        default=None,
        help="Overlap delta compression & HTTP upload in background thread (true/false or bare flag)",
    )
    p.add_argument("--no-overlap-upload", dest="overlap_upload", action="store_false")
    p.add_argument(
        "--ollama-models-dir",
        default=None,
        help="Local Ollama models directory for zero-copy GGUF blob resolution (default OLLAMA_MODELS or ~/.ollama/models)",
    )
    p.add_argument("--start-round", "--round", dest="start_round", type=int, default=1)
    p.add_argument("--prewarm", action="store_true", default=False, help="Pre-warm model in VRAM before first shard")
    p.add_argument("--max-rounds", type=int, default=0, help="0 = persistent until stopped")
    p.add_argument("--task-kinds", default=None, help="Comma-separated Tier-3 work unit kinds")
    p.add_argument("--ollama-url", default=None, help="Optional local Ollama URL for Tier-3 eval_offload")
    p.add_argument("--poll-interval-sec", type=float, default=1.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, unknown_args = build_parser().parse_known_args(argv)
    if unknown_args:
        log(f"Ignoring unrecognized extra CLI args: {unknown_args}")
    cfg: Dict[str, Any] = {}
    if args.config and Path(args.config).is_file():
        cfg = train_lora.load_config(Path(args.config))

    offload_layers: Any = args.offload_layers
    if isinstance(offload_layers, str) and offload_layers.strip().isdigit():
        offload_layers = int(offload_layers.strip())

    target_modules = (
        [m.strip() for m in args.target_modules.split(",") if m.strip()]
        if args.target_modules
        else None
    )
    task_kinds = (
        [k.strip() for k in args.task_kinds.split(",") if k.strip()]
        if args.task_kinds
        else None
    )

    client = cc.ClusterControlClient(
        coordinator_url=args.coordinator_url,
        auth_token=args.token,
        local_worker_url=args.local_agent_url,
    )
    effective_tier = cc.TRAINING_TIER_EVAL_OFFLOAD if getattr(args, "eval_offload", False) else args.tier
    worker = PersistentClusterWorker(
        client,
        node_id=args.node_id,
        tier=effective_tier,
        cfg=cfg,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        model_cache_dir=Path(args.model_cache_dir) if args.model_cache_dir else None,
        base_model=args.base_model,
        base_model_tag=args.base_model_tag,
        base_model_digest=args.base_model_digest,
        gguf_file=args.gguf_file,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_rslora=args.use_rslora,
        target_modules=target_modules,
        offload_layers=offload_layers,
        offload_embedding=args.offload_embedding,
        unsloth_tiled_mlp=args.unsloth_tiled_mlp,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        packing=args.packing,
        sync_every_steps=args.sync_every_steps,
        allow_disk_offload=(True if args.allow_disk_offload else None),
        assigned_steps=args.assigned_steps,
        base_checkpoint_round=args.base_checkpoint_round,
        base_checkpoint_sha256=args.base_checkpoint_sha256,
        checkpoint_round=args.checkpoint_round,
        checkpoint_sha256=args.checkpoint_sha256,
        gpu_device_index=args.gpu_device_index,
        train_method=args.train_method,
        learning_rate=args.learning_rate,
        learning_rate_end=args.learning_rate_end,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        train_on_responses_only=args.train_on_responses_only,
        grpo_beta=args.grpo_beta,
        dpo_beta=args.dpo_beta,
        sync_mode=args.sync_mode,
        delta_format=args.delta_format,
        wire_dtype=args.wire_dtype,
        overlap_upload=args.overlap_upload,
        ollama_models_dir=args.ollama_models_dir,
        task_kinds=task_kinds,
        local_ollama_url=args.ollama_url,
    )
    worker.run_loop(
        start_round=args.start_round,
        max_rounds=args.max_rounds,
        poll_interval_sec=args.poll_interval_sec,
        delta_format=args.delta_format or "safetensors",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

