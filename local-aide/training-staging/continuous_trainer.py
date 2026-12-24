#!/usr/bin/env python3
"""
Persistent In-VRAM Continuous Multi-Method Trainer (SFT rsLoRA, GRPO, DPO).

Features:
- Loads local GGUF/HF base model ONCE into VRAM, then trains across streaming or
  pack-mixed rounds until Stop Training.
- Supports SFT (rsLoRA), GRPO (verifiable code/math RL rewards via grpo_rewards.py),
  and DPO (PEFT implicit reference ref_model=None) via method_runners.py.
- Dynamically discovers LoRA target_modules across Qwen4 shared_expert and arbitrary
  dense/hybrid architectures.
- Scopes checkpoints, loss history, active-model state, and exported adapters by
  baseModelDigest so switching Ollama models never mixes incompatible LoRA weights.
- Evaluates frozen anchor & rotating fresh eval sets, rolls back on regression,
  and cleans temporary round chunks immediately after each turn.
- Exits cleanly with code 42 (promote & continue) or 43 (promote & stop) to release
  Windows CUDA VRAM before Ollama GGUF merge/eval/promotion.
"""
from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace as dc_replace
import faulthandler
import gc
import inspect
import json
import math
import os
import re
import shutil
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    faulthandler.enable(all_threads=False)
except Exception:
    pass

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:64,garbage_collection_threshold:0.7" if os.name == "nt" else "expandable_segments:True",
)
os.environ.setdefault("UNSLOTH_GC_PINNED_MAX_GB", "4")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if len(os.environ.get("TQDM_ASCII", "")) < 2:
    os.environ["TQDM_ASCII"] = " 123456789#"
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "25")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import adapter_state
import cluster_client
import cluster_trainer
import dataset_packs
import dataset_stream
import eval_metrics
import export_adapter
import fit_control
import grpo_rewards
import method_runners
from status_writer import normalize_dataset_ids, read_status, update_status
from train_lora import (
    EXIT_OOM_STEPDOWN,
    _is_finite,
    build_text_dataset,
    cleanup_cuda_memory,
    configure_hf_env,
    estimate_avg_tokens,
    extract_peft_state_from_model,
    is_cuda_oom_error,
    load_config,
    load_jsonl_rows,
    load_model_unsloth_gguf,
    load_peft_state_into_model,
)

EXIT_CLEAN_STOP = 0
EXIT_PROMOTE_AND_CONTINUE = 42
EXIT_PROMOTE_AND_STOP = 43
TARGET_REGEX = method_runners.QWEN4_TARGET_REGEX


def _default_training_dir() -> Path:
    env = (os.environ.get("OFLO_TRAINING_DIR") or os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    return Path(env) if env else (Path.home() / "oflo" / "training")


def resolve_run_context(cfg: Dict[str, Any], training_root: Optional[Path] = None) -> Dict[str, Any]:
    """Read Wave 5/V2 config fields (method, datasets/auto, schedule, baseModelTag, baseModelDigest) & digest-scoped paths."""
    if not isinstance(cfg, dict):
        cfg = {}
    root = Path(training_root) if training_root is not None else _default_training_dir()
    raw_method = str(cfg.get("method") or cfg.get("training_method") or "sft").strip().lower()
    method = raw_method if raw_method in method_runners.VALID_METHODS else "sft"
    auto_packs = bool(
        cfg.get("auto_dataset_packs")
        or cfg.get("autoDatasetPacks")
        or (isinstance(cfg.get("training"), dict) and (cfg["training"].get("auto_dataset_packs") or cfg["training"].get("autoDatasetPacks")))
    )
    auto_rationale = ""
    if auto_packs:
        auto_res = dataset_packs.resolve_auto_packs(cfg)
        datasets = dataset_packs.resolve_pack_selections({"datasets": auto_res["datasets"]})
        auto_rationale = str(auto_res.get("rationale") or "")
    else:
        datasets = dataset_packs.resolve_pack_selections(cfg)
    schedule = normalize_schedule_config(cfg)
    base_model_cfg = method_runners.resolve_base_model_config(cfg)
    base_model_tag = base_model_cfg["base_model_tag"]
    base_model_digest = base_model_cfg["base_model_digest"]
    scoped = method_runners.resolve_digest_scoped_paths(cfg, root)
    return {
        "training_root": root,
        "method": method,
        "datasets": datasets,
        "auto_dataset_packs": auto_packs,
        "auto_pack_rationale": auto_rationale,
        "schedule": schedule,
        "base_model_tag": base_model_tag,
        "base_model_gguf_paths": base_model_cfg["base_model_gguf_paths"],
        "base_model_hf_repo": base_model_cfg["base_model_hf_repo"],
        "ollama_live_tag": base_model_cfg["ollama_live_tag"],
        "baseModelTag": base_model_tag,
        "baseModelDigest": base_model_digest,
        "adapters_dir": scoped["adapters_dir"],
        "checkpoints_dir": scoped["checkpoints_dir"],
        "metrics_path": scoped["metrics_file"],
        "active_model_path": scoped["active_model_file"],
        "pending_path": scoped["pending_promotion_file"],
    }


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [continuous_trainer] {msg}", flush=True)


def _atomic_write_json(path: Path, data: Any) -> None:
    adapter_state.atomic_write_json(path, data)


_DAY_NAME_TO_INDEX: Dict[str, int] = {
    "mon": 0, "monday": 0,
    "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}
_INDEX_TO_DAY_NAME: Tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def parse_hhmm_minutes(value: Any) -> Optional[int]:
    """Parse 'HH:MM' local clock string into minutes since midnight (0..1439), or None if invalid."""
    if not isinstance(value, str):
        return None
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", value)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return (hh * 60) + mm
    return None


def _normalize_window_days(raw_days: Any) -> List[str]:
    if raw_days is None:
        return list(_INDEX_TO_DAY_NAME)
    if not isinstance(raw_days, (list, tuple, set)):
        return list(_INDEX_TO_DAY_NAME)
    out: List[str] = []
    seen: set[int] = set()
    for item in raw_days:
        idx: Optional[int] = None
        if isinstance(item, int) and 0 <= item <= 6:
            idx = item
        elif isinstance(item, str):
            idx = _DAY_NAME_TO_INDEX.get(item.strip().lower())
        if idx is not None and idx not in seen:
            seen.add(idx)
            out.append(_INDEX_TO_DAY_NAME[idx])
    return out


def normalize_schedule_config(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract configurable local training schedule fields from flat config.json keys or nested schedule dict."""
    conf = cfg if isinstance(cfg, dict) else {}
    sched_obj = conf.get("schedule") if isinstance(conf.get("schedule"), dict) else {}
    if not sched_obj and isinstance(conf.get("training"), dict) and isinstance(conf["training"].get("schedule"), dict):
        sched_obj = conf["training"]["schedule"]

    def _pick(flat_keys: Tuple[str, ...], nested_keys: Tuple[str, ...], default: Any) -> Any:
        for k in flat_keys:
            if k in conf and conf[k] is not None:
                return conf[k]
        for k in nested_keys:
            if k in sched_obj and sched_obj[k] is not None:
                return sched_obj[k]
        return default

    enabled = bool(_pick(("schedule_enabled", "scheduleEnabled"), ("enabled", "schedule_enabled"), False))
    start_raw = str(_pick(("window_start_local", "windowStartLocal"), ("startTimeLocal", "start_time_local", "window_start_local"), "08:00")).strip()
    end_raw = str(_pick(("window_end_local", "windowEndLocal"), ("endTimeLocal", "end_time_local", "window_end_local"), "12:00")).strip()
    days_raw = _pick(("window_days", "windowDays"), ("daysOfWeek", "days_of_week", "window_days"), None)
    pause_on_query = bool(_pick(("pause_on_active_query", "pauseOnActiveQuery"), ("pauseOnActiveQuery", "pause_on_active_query"), True))

    return {
        "schedule_enabled": enabled,
        "window_start_local": start_raw if parse_hhmm_minutes(start_raw) is not None else "08:00",
        "window_end_local": end_raw if parse_hhmm_minutes(end_raw) is not None else "12:00",
        "window_days": _normalize_window_days(days_raw),
        "pause_on_active_query": pause_on_query,
    }


def is_within_training_window(
    cfg: Optional[Dict[str, Any]],
    now: Optional[datetime] = None,
) -> Tuple[bool, str]:
    """Check whether local time ``now`` falls inside the configured training schedule window.

    Supports both same-day windows (e.g. 08:00-12:00) and midnight-wrapping overnight windows
    (e.g. 22:00-06:00), plus day-of-week filtering (where overnight early-morning hours belong
    to the day on which the window started).
    """
    sched = normalize_schedule_config(cfg)
    if not sched["schedule_enabled"]:
        return True, "schedule_disabled"

    cur = now if now is not None else datetime.now()
    start_min = parse_hhmm_minutes(sched["window_start_local"])
    end_min = parse_hhmm_minutes(sched["window_end_local"])
    if start_min is None or end_min is None:
        return True, "invalid_window_fallback"

    allowed_indices = {_DAY_NAME_TO_INDEX[d.lower()] for d in sched["window_days"] if d.lower() in _DAY_NAME_TO_INDEX}
    if not allowed_indices:
        return False, "no_window_days_enabled"

    now_min = (cur.hour * 60) + cur.minute
    today_idx = cur.weekday()
    yesterday_idx = (today_idx - 1) % 7
    window_label = f"{sched['window_start_local']}-{sched['window_end_local']}"

    if start_min == end_min:
        if today_idx in allowed_indices:
            return True, f"within_24h_window:{window_label}"
        return False, f"day_not_scheduled:{_INDEX_TO_DAY_NAME[today_idx]}"

    if start_min < end_min:
        # Same-day window (e.g. 08:00 -> 12:00): [start, end)
        if today_idx not in allowed_indices:
            return False, f"day_not_scheduled:{_INDEX_TO_DAY_NAME[today_idx]}"
        if start_min <= now_min < end_min:
            return True, f"within_window:{window_label}"
        return False, f"outside_window:{cur.strftime('%H:%M')} not in {window_label}"

    # Midnight-wrapping overnight window (e.g. 22:00 -> 06:00):
    # Evening segment [start, 24:00) belongs to today; morning segment [00:00, end) belongs to yesterday.
    if now_min >= start_min:
        if today_idx in allowed_indices:
            return True, f"within_overnight_window:{window_label}"
        return False, f"day_not_scheduled:{_INDEX_TO_DAY_NAME[today_idx]}"
    if now_min < end_min:
        if yesterday_idx in allowed_indices:
            return True, f"within_overnight_wrap:{window_label}"
        return False, f"day_not_scheduled:{_INDEX_TO_DAY_NAME[yesterday_idx]}"
    return False, f"outside_overnight_window:{cur.strftime('%H:%M')} not in {window_label}"


def is_schedule_window_closed(cfg: Optional[Dict[str, Any]], now: Optional[datetime] = None) -> bool:
    in_win, _ = is_within_training_window(cfg, now=now)
    return not in_win


def is_pause_for_query_requested(cfg: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(cfg, dict):
        cfg = {}
    sched = normalize_schedule_config(cfg)
    if not sched["pause_on_active_query"]:
        return False
    p = Path(cfg.get("pause_for_query_file", str(_default_training_dir() / "state" / "pause-for-query.json")))
    return p.is_file()


def is_continuous_armed(cfg: Dict[str, Any]) -> bool:
    if not isinstance(cfg, dict):
        cfg = {}
    p = Path(cfg.get("continuous_state_file", str(_default_training_dir() / "state" / "continuous-mode.json")))
    if not p.is_file():
        return True
    try:
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(obj, dict):
            return True
        return bool(obj.get("continuousEnabled", True))
    except Exception:
        return True


def resolve_num_hidden_layers(model: Any, default: int = 40) -> int:
    """Dynamically resolve model.config.num_hidden_layers instead of hardcoding 40."""
    return method_runners.resolve_num_hidden_layers(model, default=default)


def format_gpu_layers_tag(num_layers: int, offload_layers: Any) -> str:
    if isinstance(offload_layers, int) and not isinstance(offload_layers, bool):
        gpu_l = max(0, int(num_layers) - int(offload_layers))
        return f"{gpu_l}/{int(num_layers)}L"
    return f"auto/{int(num_layers)}L"


def is_window_end_epoch_reached(window_end_epoch: float, now_epoch: Optional[float] = None) -> bool:
    """Return True when a positive --window-end-epoch deadline has been reached."""
    try:
        target = float(window_end_epoch or 0.0)
    except (TypeError, ValueError):
        return False
    if target <= 0.0:
        return False
    cur = time.time() if now_epoch is None else float(now_epoch)
    return cur >= target


def checkpoint_meta_path(state_dir: Path) -> Path:
    return Path(state_dir) / "checkpoint_meta.json"


def save_checkpoint_meta(state_dir: Path, meta: Dict[str, Any]) -> Path:
    """Atomically write ``state/checkpoint_meta.json`` for pause-for-query / restart auto-resume."""
    p = checkpoint_meta_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["updatedUtc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(p, payload)
    return p


def load_checkpoint_meta(state_dir: Path, expected_digest: str = "") -> Optional[Dict[str, Any]]:
    """Load ``state/checkpoint_meta.json`` if valid and matching expected baseModelDigest."""
    p = checkpoint_meta_path(state_dir)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    saved_digest = str(obj.get("baseModelDigest") or "").strip()
    if expected_digest and saved_digest and saved_digest != expected_digest.strip():
        return None
    return obj


def is_stop_requested(cfg: Dict[str, Any], now: Optional[datetime] = None, window_end_epoch: float = 0.0) -> bool:
    if not isinstance(cfg, dict):
        cfg = {}
    flag = Path(cfg.get("stop_flag_file", str(_default_training_dir() / "state" / "stop-requested.flag")))
    if flag.is_file():
        return True
    if not is_continuous_armed(cfg):
        return True
    if is_pause_for_query_requested(cfg):
        return True
    if is_window_end_epoch_reached(window_end_epoch or float(cfg.get("_window_end_epoch") or 0.0)):
        return True
    if is_schedule_window_closed(cfg, now=now):
        return True
    return False


def resolve_amp_dtype(torch_mod: Optional[Any] = None) -> Optional[Any]:
    """Return torch.bfloat16 when CUDA supports BF16, torch.float16 on older CUDA GPUs, or None on CPU."""
    if torch_mod is None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                import torch as _torch
                torch_mod = _torch
            except Exception:
                return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None
    try:
        if not cuda.is_available():
            return None
    except Exception:
        return None
    try:
        bf16_fn = getattr(cuda, "is_bf16_supported", None)
        if callable(bf16_fn) and bool(bf16_fn()):
            return getattr(torch_mod, "bfloat16", None)
    except Exception:
        pass
    return getattr(torch_mod, "float16", None)


def is_oom_error(exc: BaseException) -> bool:
    """Return True if exc (or chained cause/context) is torch.cuda.OutOfMemoryError or CUDA OOM RuntimeError."""
    if is_cuda_oom_error(exc):
        return True
    torch_mod = sys.modules.get("torch")
    cuda_oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None) if torch_mod is not None else None
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cuda_oom_cls, type) and issubclass(cuda_oom_cls, BaseException) and isinstance(cur, cuda_oom_cls):
            return True
        if isinstance(cur, RuntimeError) and "out of memory" in str(cur).lower():
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _handle_cuda_oom(stage: str, detail: str, status_path: Optional[Path] = None) -> int:
    """Reclaim Python + CUDA memory, write a clean status update, and return EXIT_OOM_STEPDOWN (44)."""
    log(f"CUDA OOM during {stage}: {detail} -> releasing memory and exiting code {EXIT_OOM_STEPDOWN}.")
    gc.collect()
    try:
        cleanup_cuda_memory()
    except Exception:
        pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.empty_cache()
        except Exception:
            pass
    if status_path is not None:
        try:
            update_status(
                status_path,
                stage=stage,
                stageDetail=detail,
            )
        except Exception:
            pass
    return EXIT_OOM_STEPDOWN


def next_candidate_version(
    adapters_dir: Path,
    metrics: Optional[Dict[str, Any]] = None,
    active_version: str = "base",
) -> str:
    return adapter_state.next_candidate_version(adapters_dir, metrics=metrics, active_version=active_version)


def resolve_compatible_promoted_peft(
    adapters_dir: Path,
    lora_r: int,
    lora_alpha: int,
    use_rslora: bool,
    active_model_path: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    am_path = active_model_path or (adapters_dir.parent / "state" / "active-model.json")
    return adapter_state.resolve_promoted_adapter(
        adapters_dir, am_path, lora_r, lora_alpha, use_rslora, log_fn=log
    )


def validate_peft_keys_and_coverage(model: Any, require_shexp: bool = False) -> Tuple[int, int]:
    total_lora = 0
    shexp_lora = 0
    unmapped: List[str] = []
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        total_lora += 1
        if require_shexp:
            parsed = export_adapter.parse_peft_layer_key(name)
            if parsed is None:
                unmapped.append(name)
                continue
            _, mod_path, _ = parsed
            gg = export_adapter.HF_TO_GGUF_MAP.get(mod_path)
            if not gg:
                unmapped.append(name)
                continue
            if "shexp" in gg:
                shexp_lora += 1
    if require_shexp and unmapped:
        raise RuntimeError(f"Unmapped PEFT LoRA keys detected ({len(unmapped)}): {unmapped[:6]}")
    if total_lora == 0 or (require_shexp and shexp_lora == 0):
        raise RuntimeError(f"Expected LoRA params (require_shexp={require_shexp}), got total={total_lora}, shexp={shexp_lora}")
    return total_lora, shexp_lora


def _extract_token_ids(raw: Any, max_seq_len: int) -> List[int]:
    """Normalize tokenizer outputs (list, nested list, dict/BatchEncoding, tensor) into a flat List[int]."""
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


def _tokenize_text_ids(tokenizer: Any, text: str, max_seq_len: int) -> List[int]:
    """Tokenize rendered chat text deterministically across HF and lightweight custom tokenizers."""
    try:
        enc = tokenizer(text, truncation=True, max_length=max_seq_len, add_special_tokens=False)
        ids = _extract_token_ids(enc, max_seq_len)
        if ids:
            return ids
    except TypeError:
        try:
            enc = tokenizer(text)
            ids = _extract_token_ids(enc, max_seq_len)
            if ids:
                return ids
        except Exception:
            pass
    except Exception:
        pass
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return _extract_token_ids(encode_fn(text, add_special_tokens=False), max_seq_len)
        except TypeError:
            return _extract_token_ids(encode_fn(text), max_seq_len)
        except Exception:
            return []
    return []


def _format_fallback_chat(msgs: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    parts = [
        f"<|im_start|>{str(m.get('role', 'user'))}\n{str(m.get('content', ''))}<|im_end|>"
        for m in msgs
        if isinstance(m, dict)
    ]
    if add_generation_prompt:
        return "\n".join(parts) + "\n<|im_start|>assistant\n"
    return "\n".join(parts) + "\n"


def supports_assistant_tokens_mask(tokenizer: Any) -> bool:
    """Feature-detect whether tokenizer.apply_chat_template accepts return_assistant_tokens_mask."""
    fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(fn):
        return False
    has_tpl = bool(getattr(tokenizer, "chat_template", None)) or not hasattr(tokenizer, "chat_template")
    if not has_tpl:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "return_assistant_tokens_mask" in params:
        return True
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        tpl = getattr(tokenizer, "chat_template", None)
        if isinstance(tpl, str) and "generation" in tpl:
            return True
        # Allow probing **kwargs templates once via try/except TypeError in caller
        return True
    return False


def prepare_frozen_test_tensors(
    test_rows: List[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> List[Tuple[str, str, Any, Any]]:
    """
    Tokenize evaluation rows with exact assistant-only masking.
    Feature-detects `return_assistant_tokens_mask=True`, falling back gracefully when
    unsupported (non-Qwen4 templates like Llama, Qwen2.5, Qwen3, Mistral, DeepSeek, Gemma, Phi)
    to deterministic prefix-verified prompt/response token-offset masking.
    Returns list of (task_id, category, input_tensor, labels_tensor).
    """
    import torch

    prepared: List[Tuple[str, str, Any, Any]] = []
    has_apply = callable(getattr(tokenizer, "apply_chat_template", None))
    has_template = has_apply and (
        bool(getattr(tokenizer, "chat_template", None)) or not hasattr(tokenizer, "chat_template")
    )
    native_mask_supported = supports_assistant_tokens_mask(tokenizer)
    native_mask_ok = 0
    prefix_fallback_ok = 0
    skipped = 0

    for idx, row in enumerate(test_rows):
        if not isinstance(row, dict):
            skipped += 1
            continue
        raw_msgs = row.get("messages") or []
        msgs = [m for m in raw_msgs if isinstance(m, dict)]
        if len(msgs) < 2:
            skipped += 1
            continue

        task_id = str(row.get("prompt_hash") or f"task_{idx}")
        category = str(row.get("category") or "general").strip().lower()
        full_ids: Optional[List[int]] = None
        labels_list: Optional[List[int]] = None

        # 1. Preferred: exact chat_template assistant token mask
        if native_mask_supported:
            try:
                encoded = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_assistant_tokens_mask=True,
                    return_dict=True,
                )
                ids = _extract_token_ids(encoded, max_seq_len)
                asst_mask = encoded.get("assistant_masks") if isinstance(encoded, dict) else getattr(encoded, "assistant_masks", None)
                if hasattr(asst_mask, "tolist") and callable(asst_mask.tolist):
                    asst_mask = asst_mask.tolist()
                if isinstance(asst_mask, list) and asst_mask and isinstance(asst_mask[0], list):
                    asst_mask = asst_mask[0]
                if isinstance(asst_mask, list):
                    mask_slice = [int(m) for m in asst_mask[:max_seq_len]]
                    if len(ids) == len(mask_slice) and len(ids) >= 6 and sum(1 for m in mask_slice if m == 1) >= 4:
                        full_ids = ids
                        labels_list = [tok if m == 1 else -100 for tok, m in zip(ids, mask_slice)]
                        native_mask_ok += 1
            except TypeError as exc:
                # Non-Qwen4 / legacy tokenizer does not accept return_assistant_tokens_mask or return_dict
                native_mask_supported = False
                log(f"Tokenizer does not support return_assistant_tokens_mask ({exc}); using deterministic prefix masking.")
            except Exception:
                pass

        # 2. Prefix-verified fallback without return_assistant_tokens_mask (no len // 2 corruption)
        if full_ids is None or labels_list is None:
            f_ids: List[int] = []
            p_ids: List[int] = []
            if has_template:
                try:
                    full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                    prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
                    if isinstance(full_txt, str) and isinstance(prompt_txt, str):
                        f_ids = _tokenize_text_ids(tokenizer, full_txt, max_seq_len)
                        p_ids = _tokenize_text_ids(tokenizer, prompt_txt, max_seq_len)
                except Exception:
                    f_ids = []
                    p_ids = []
                if not f_ids or not p_ids:
                    try:
                        f_raw = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
                        p_raw = tokenizer.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
                        f_ids = _extract_token_ids(f_raw, max_seq_len)
                        p_ids = _extract_token_ids(p_raw, max_seq_len)
                    except Exception:
                        f_ids = []
                        p_ids = []

            if not f_ids or not p_ids:
                full_txt = _format_fallback_chat(msgs, add_generation_prompt=False)
                prompt_txt = _format_fallback_chat(msgs[:-1], add_generation_prompt=True)
                f_ids = _tokenize_text_ids(tokenizer, full_txt, max_seq_len)
                p_ids = _tokenize_text_ids(tokenizer, prompt_txt, max_seq_len)

            if len(f_ids) < 6 or len(p_ids) >= len(f_ids) - 3:
                skipped += 1
                continue
            # Verify prompt prefix aligns with full sequence before masking
            p_len = 0
            while p_len < len(p_ids) and p_len < len(f_ids) and f_ids[p_len] == p_ids[p_len]:
                p_len += 1
            if p_len < max(1, len(p_ids) - 2) or (len(f_ids) - p_len) < 4:
                skipped += 1
                continue
            full_ids = [int(t) for t in f_ids]
            labels_list = [-100] * p_len + full_ids[p_len:]
            prefix_fallback_ok += 1

        input_tensor = torch.tensor([full_ids], dtype=torch.long)
        labels_tensor = torch.tensor([labels_list], dtype=torch.long)
        prepared.append((task_id, category, input_tensor, labels_tensor))

    if skipped > 0 or prefix_fallback_ok > 0:
        log(
            f"Prepared {len(prepared)}/{len(test_rows)} eval tensors "
            f"(native_mask={native_mask_ok}, prefix_fallback={prefix_fallback_ok}, skipped={skipped}, max_seq_len={max_seq_len})"
        )
    return prepared


def evaluate_testing_loss(
    model: Any,
    test_tensors: List[Tuple[str, str, Any, Any]],
    pad_token_id: int = 0,
    eval_batch_size: int = 1,
    category_weights: Optional[Dict[str, float]] = None,
    ref_task_losses: Optional[Dict[str, float]] = None,
) -> Tuple[eval_metrics.EvalSummary, float]:
    import torch

    if not test_tensors:
        return (
            eval_metrics.summarize_eval([], category_weights=category_weights, ref_task_losses=ref_task_losses),
            0.0,
        )

    t0 = time.time()
    was_training = bool(getattr(model, "training", False))
    cuda_avail = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    default_dev = torch.device("cuda:0") if cuda_avail else torch.device("cpu")
    device = next((p.device for p in model.parameters() if getattr(p.device, "type", "") == "cuda"), default_dev)
    amp_dtype = resolve_amp_dtype(torch) if getattr(device, "type", "") == "cuda" else None
    model.eval()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    sorted_tensors = sorted(test_tensors, key=lambda item: int(item[2].size(1)))
    cur_bs = max(1, int(eval_batch_size))

    def _run_batched(bs: int) -> List[eval_metrics.TaskEvalResult]:
        task_results: List[eval_metrics.TaskEvalResult] = []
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
                    inp = torch.full((b, max_len), int(pad_token_id), dtype=torch.long)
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
                    out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                    logits = getattr(out, "logits", None)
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
                        task_results.append(
                            eval_metrics.TaskEvalResult(
                                task_id=tid,
                                category=cat,
                                nll_sum=nv,
                                token_count=tc,
                            )
                        )
        return task_results

    task_results: List[eval_metrics.TaskEvalResult] = []
    try:
        while True:
            try:
                task_results = _run_batched(cur_bs)
                break
            except Exception as exc:
                if is_oom_error(exc) and cur_bs > 1:
                    next_bs = max(1, cur_bs // 2)
                    log(f"Testing Loss eval OOM ({type(exc).__name__}) at eval_batch_size={cur_bs}; retrying with eval_batch_size={next_bs}")
                    cur_bs = next_bs
                    if not cleanup_cuda_memory():
                        raise
                else:
                    raise
    finally:
        if was_training:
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

    summary = eval_metrics.summarize_eval(
        task_results,
        category_weights=category_weights,
        ref_task_losses=ref_task_losses,
    )
    return summary, round(time.time() - t0, 1)


def _load_metrics_state(
    metrics_path: Path,
    active_model_path: Path,
    expected_schema_version: int = 2,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "round": 0,
        "globalStep": 0,
        "evalSchemaVersion": 1,
        "baseTestingLoss": None,
        "liveTestingLoss": None,
        "bestTestingLoss": None,
        "microTestingLoss": None,
        "freshTestingLoss": None,
        "testingLossCi95": None,
        "testingLossPairedSe": None,
        "testingLossPairedZ": None,
        "testingLossCategories": {},
        "anchorFreshDrift": None,
        "anchorFreshDriftEma": None,
        "liveTaskLosses": {},
        "bestTaskLosses": {},
        "liveAuditTestingLoss": None,
        "auditTestingLoss": None,
        "auditPairedSe": None,
        "auditPairedZ": None,
        "liveAuditTaskLosses": {},
        "improvedSincePromote": 0,
        "worseStreak": 0,
        "currentLr": None,
        "effectiveBatchSize": None,
        "lossHistory": [],
        "lossStepIndices": [],
        "lossHistoryStartStep": 0,
        "testingLossHistory": [],
        "testingLossStepIndices": [],
        "promotedCount": 0,
        "highestVersionNum": 0,
        "consecutiveRejections": 0,
        "diskFreedGb": 0.0,
        "startLoss": None,
        "bestTrainLoss": None,
    }
    if metrics_path.is_file():
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    if active_model_path.is_file():
        try:
            am = json.loads(active_model_path.read_text(encoding="utf-8-sig"))
            if isinstance(am, dict):
                am_schema = int(am.get("evalSchemaVersion", 1) or 1)
                if (
                    am_schema == int(expected_schema_version)
                    and am.get("testingLoss") is not None
                    and state.get("liveTestingLoss") is None
                ):
                    state["liveTestingLoss"] = float(am["testingLoss"])
        except Exception:
            pass
    return state


def _get_live_status_extras(cfg: Dict[str, Any], active_model_path: Optional[Path] = None) -> Tuple[int, str, float]:
    if not isinstance(cfg, dict):
        cfg = {}
    status_path = Path(cfg.get("status_file", str(_default_training_dir() / "state" / "training-status.json")))
    st: Dict[str, Any] = {}
    if status_path.is_file():
        try:
            loaded_st = read_status(str(status_path))
            if isinstance(loaded_st, dict):
                st = loaded_st
        except Exception:
            st = {}
    am_path = active_model_path or Path(cfg.get("active_model_file", str(_default_training_dir() / "state" / "active-model.json")))
    digest = str(cfg.get("baseModelDigest") or cfg.get("base_model_digest") or st.get("activeModelDigest") or "")
    if am_path.is_file():
        try:
            am = json.loads(am_path.read_text(encoding="utf-8-sig"))
            if isinstance(am, dict) and am.get("digest"):
                digest = str(am["digest"])
        except Exception:
            pass
    qtags = int(st.get("ollamaQwenTags", 1) or 1)
    freed = float(st.get("diskFreedGb", 0.0) or 0.0)
    return qtags, digest, freed


def _build_method_dataset(method: str, rows: List[Dict[str, Any]], tokenizer: Any) -> Any:
    """Build HF Dataset matching SFT, GRPO, or DPO trainer schemas."""
    if method == "sft":
        return build_text_dataset(rows, tokenizer)
    from datasets import Dataset

    if method == "grpo":
        records: List[Dict[str, Any]] = []
        for r in rows:
            prompt = str(r.get("prompt") or "").strip()
            if not prompt and isinstance(r.get("messages"), list):
                users = [str(m.get("content") or "") for m in r["messages"] if isinstance(m, dict) and m.get("role") == "user"]
                prompt = users[0].strip() if users else ""
            if not prompt:
                continue
            records.append(
                {
                    "prompt": prompt,
                    "tests": list(r.get("tests") or []),
                    "expected_answer": str(r.get("expected_answer") or ""),
                }
            )
        return Dataset.from_list(records) if records else Dataset.from_dict({"prompt": [], "tests": [], "expected_answer": []})

    if method == "dpo":
        records = []
        for r in rows:
            p = str(r.get("prompt") or "").strip()
            ch = str(r.get("chosen") or "").strip()
            rj = str(r.get("rejected") or "").strip()
            if p and ch and rj and ch != rj:
                records.append({"prompt": p, "chosen": ch, "rejected": rj})
        return Dataset.from_list(records) if records else Dataset.from_dict({"prompt": [], "chosen": [], "rejected": []})

    return build_text_dataset(rows, tokenizer)


class DynamicClusterRoundSession:
    """Dynamic per-round cluster coordinator bridge talking to Rust `:11438`.

    Per round:
      1. `begin_round()` queries live `:11438` leases -> immediate full-utilization solo
         when `isSolo` is True, or dynamic multi-node DiLoCo when `isSolo` is False.
      2. After the server node trains its local shard, `finish_round_and_merge()` uploads its
         delta, long-polls `/barrier?waitSec=5` (unblocking in <=15s if any worker lease drops),
         executes DiLoCo Nesterov outer-momentum merge via `cluster_trainer.aggregate_lora_deltas`,
         and publishes the merged checkpoint to `/rounds/{r}/checkpoint` for active & hot-rejoining workers.
    """

    def __init__(
        self,
        coordinator_url: str,
        *,
        auth_token: Optional[str] = None,
        server_node_id: Optional[str] = None,
        outer_lr: float = cluster_trainer.DEFAULT_OUTER_LR,
        outer_momentum: float = cluster_trainer.DEFAULT_OUTER_MOMENTUM,
        barrier_wait_sec: int = 5,
        barrier_max_wait_sec: float = 300.0,
        session_id: Optional[str] = None,
    ) -> None:
        self.client = cluster_client.ClusterControlClient(
            coordinator_url=coordinator_url,
            auth_token=auth_token,
        )
        self.server_node_id = str(server_node_id or os.environ.get("OFLO_CLUSTER_NODE_ID") or socket.gethostname()).strip()
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.barrier_wait_sec = max(1, int(barrier_wait_sec))
        self.barrier_max_wait_sec = max(5.0, float(barrier_max_wait_sec))
        self.session_id = str(session_id or f"cont-{int(time.time())}")
        self.outer_momentum_state: Optional[Dict[str, Any]] = None
        self.round_history: List[Dict[str, Any]] = []

    def begin_round(
        self,
        round_num: int,
        *,
        base_model_tag: str = "",
        base_model_digest: str = "",
        dataset_path: Optional[Path] = None,
        sample_count: Optional[int] = None,
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        try:
            info = self.client.begin_round(
                round_num,
                session_id=self.session_id,
                base_model_tag=base_model_tag,
                base_model_digest=base_model_digest,
                dataset_path=dataset_path,
                sample_count=sample_count,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
            )
            log(
                f"Cluster :11438 round {round_num} begin: isSolo={info['isSolo']}, "
                f"participants={len(info['participants'])}, tier3={len(info['tier3Nodes'])}"
            )
            return info
        except Exception as exc:
            log(
                f"WARN: Cluster :11438 begin_round({round_num}) unreachable ({type(exc).__name__}: {exc}); "
                f"falling back immediately to full solo server mode."
            )
            return {
                "round": int(round_num),
                "isSolo": True,
                "serverProfile": {},
                "participants": [{"nodeId": self.server_node_id, "nodeMode": "server"}],
                "tier3Nodes": [],
                "loraR": lora_r,
                "loraAlpha": lora_alpha,
                "targetModules": list(target_modules or []),
                "fallbackSoloReason": str(exc),
            }

    def maybe_pull_server_shard(self, round_num: int, dest_path: Path) -> Optional[Path]:
        try:
            res = self.client.download_shard(round_num, self.server_node_id, dest_path=dest_path)
            if int(res.get("sampleCount") or 0) > 0:
                return Path(res["shardPath"])
            return None
        except cluster_client.ClusterHttpError as exc:
            if exc.status == 404:
                return None
            log(f"WARN: server shard pull for round {round_num} failed (HTTP {exc.status}); using local round rows.")
            return None
        except Exception as exc:
            log(f"WARN: server shard pull for round {round_num} failed ({exc}); using local round rows.")
            return None

    def finish_round_and_merge(
        self,
        round_num: int,
        *,
        base_weights: Mapping[str, Any],
        local_weights: Mapping[str, Any],
        local_sample_count: int,
        steps_completed: int,
        steps_per_sec: float,
        adapter_config: Mapping[str, Any],
        round_info: Mapping[str, Any],
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
        status_path: Optional[Path] = None,
        base_model: str = "",
    ) -> Dict[str, Any]:
        if bool(round_info.get("isSolo", True)):
            rec = {
                "round": int(round_num),
                "isSolo": True,
                "merged": False,
                "weights": dict(local_weights),
                "momentum": self.outer_momentum_state,
                "completedNodes": [self.server_node_id],
                "droppedNodes": [],
                "participatingNodes": 1,
                "checkpointSha256": None,
            }
            self.round_history.append(
                {"round": int(round_num), "isSolo": True, "completedNodes": [self.server_node_id], "droppedNodes": []}
            )
            return rec

        local_bytes, local_sha, norm_fmt = cluster_trainer.serialize_weights_payload(
            local_weights,
            adapter_config=adapter_config,
            fmt=delta_format,
            metadata={"node_id": self.server_node_id, "round": str(int(round_num))},
        )
        self.client.upload_delta(
            round_num,
            node_id=self.server_node_id,
            payload_bytes=local_bytes,
            sample_count=max(1, int(local_sample_count)),
            steps_completed=max(1, int(steps_completed)),
            steps_per_sec=float(steps_per_sec),
            fmt=norm_fmt,
            sha256_hex=local_sha,
        )

        barrier = self.client.wait_for_barrier(
            round_num,
            wait_sec=self.barrier_wait_sec,
            max_wait_sec=self.barrier_max_wait_sec,
            stop_check=stop_check,
        )
        barrier_dropped = [
            str(d.get("nodeId") if isinstance(d, Mapping) else d)
            for d in (barrier.get("droppedNodes") or [])
            if (d.get("nodeId") if isinstance(d, Mapping) else d)
        ]
        if barrier_dropped:
            log(
                f"Cluster round {round_num} barrier unblocked with dropped worker(s): {barrier_dropped}; "
                f"merging surviving GPU(s) without stalling."
            )

        updates: List[Dict[str, Any]] = [
            {
                "nodeId": self.server_node_id,
                "nodeMode": "server",
                "sampleCount": max(1, int(local_sample_count)),
                "weights": dict(local_weights),
            }
        ]
        seen_ids = {self.server_node_id.lower()}

        for d_entry in barrier.get("deltas") or []:
            if not isinstance(d_entry, Mapping):
                continue
            nid = str(d_entry.get("nodeId") or "").strip()
            if not nid or nid.lower() in seen_ids:
                continue
            seen_ids.add(nid.lower())
            try:
                raw_b, verified_sha, d_fmt = self.client.resolve_delta_payload_bytes(d_entry)
                remote_w, _ = cluster_trainer.deserialize_weights_payload(
                    raw_b,
                    expected_sha256=verified_sha,
                    fmt=d_fmt,
                )
                updates.append(
                    {
                        "nodeId": nid,
                        "nodeMode": str(d_entry.get("nodeMode") or "worker"),
                        "sampleCount": max(1, int(d_entry.get("sampleCount") or 1)),
                        "vramTotalMb": float(d_entry.get("vramTotalMb") or 0.0),
                        "weights": remote_w,
                    }
                )
            except Exception as exc:
                log(f"WARN: remote delta from node={nid} round {round_num} invalid ({exc}); treating as elastic drop.")
                updates.append(
                    {
                        "nodeId": nid,
                        "nodeMode": str(d_entry.get("nodeMode") or "worker"),
                        "dropped": True,
                        "dropReason": str(exc),
                    }
                )

        for drop_id in barrier_dropped:
            if drop_id.lower() not in seen_ids:
                seen_ids.add(drop_id.lower())
                updates.append(
                    {
                        "nodeId": drop_id,
                        "nodeMode": "worker",
                        "dropped": True,
                        "dropReason": "lease_expired_or_dropped_at_barrier",
                    }
                )

        expected_nodes: List[Dict[str, Any]] = []
        for p in round_info.get("participants") or []:
            if isinstance(p, Mapping):
                expected_nodes.append(dict(p))
            elif isinstance(p, str) and p.strip():
                expected_nodes.append({"nodeId": p.strip(), "nodeMode": "worker"})

        agg = cluster_trainer.aggregate_lora_deltas(
            base_weights,
            updates,
            prev_momentum=self.outer_momentum_state,
            outer_lr=self.outer_lr,
            outer_momentum=self.outer_momentum,
            round_num=round_num,
            adapter_config=adapter_config,
            status_path=status_path,
            expected_nodes=expected_nodes or None,
            sync_strategy=cluster_trainer.SYNC_STRATEGY_DILOCO,
            base_model=base_model,
            output_format=norm_fmt,
        )
        self.outer_momentum_state = agg["momentum"]
        merged_weights = agg["newWeights"]

        ckpt_bytes, ckpt_sha, ckpt_fmt = cluster_trainer.serialize_weights_payload(
            merged_weights,
            adapter_config=agg.get("adapterConfig") or adapter_config,
            fmt=norm_fmt,
            metadata={"round": str(int(round_num)), "merged": "true"},
        )
        self.client.upload_checkpoint(
            round_num,
            ckpt_bytes,
            sha256_hex=ckpt_sha,
            fmt=ckpt_fmt,
            adapter_version=f"cluster-r{int(round_num)}",
        )
        completed_ids = [c["nodeId"] for c in agg["completedNodes"]]
        dropped_ids = sorted(
            set(barrier_dropped)
            | {str(d.get("nodeId")) for d in agg.get("droppedNodes", []) if isinstance(d, Mapping) and d.get("nodeId")}
        )
        log(
            f"Cluster round {round_num} DiLoCo merge complete: completed={completed_ids}, "
            f"dropped={dropped_ids}, deltaL2={agg['deltaL2Norm']}, ckpt_sha={ckpt_sha[:12]}"
        )
        self.round_history.append(
            {
                "round": int(round_num),
                "isSolo": False,
                "completedNodes": completed_ids,
                "droppedNodes": dropped_ids,
                "checkpointSha256": ckpt_sha,
            }
        )
        return {
            "round": int(round_num),
            "isSolo": False,
            "merged": True,
            "weights": merged_weights,
            "momentum": agg["momentum"],
            "completedNodes": completed_ids,
            "droppedNodes": dropped_ids,
            "participatingNodes": int(agg["participatingNodes"]),
            "checkpointSha256": ckpt_sha,
            "deltaL2Norm": agg["deltaL2Norm"],
        }


def run_continuous(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401 - must import before transformers/peft/trl for Blackwell patches
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import TrainerCallback
    from unsloth import FastLanguageModel

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Training config at {cfg_path} must be a JSON object")
    hf_home = configure_hf_env(cfg)

    ctx = resolve_run_context(cfg, training_root=cfg_path.parent)
    if not cfg.get("local_gguf_shard1") and ctx.get("base_model_gguf_paths"):
        cfg["local_gguf_shard1"] = ctx["base_model_gguf_paths"][0]
    if not cfg.get("fallback_gguf_repo") and ctx.get("base_model_hf_repo"):
        cfg["fallback_gguf_repo"] = ctx["base_model_hf_repo"]
    training_method: str = ctx["method"]
    selected_datasets: List[Dict[str, Any]] = ctx["datasets"]
    selected_dataset_ids: List[str] = normalize_dataset_ids(selected_datasets)
    auto_packs_enabled: bool = bool(ctx.get("auto_dataset_packs", False))
    auto_pack_rationale: str = str(ctx.get("auto_pack_rationale") or "")
    schedule_cfg: Dict[str, Any] = ctx["schedule"]
    base_model_tag: str = ctx["baseModelTag"]
    base_model_digest: str = ctx["baseModelDigest"]
    if auto_packs_enabled:
        log(f"AUTO dataset packs active: {auto_pack_rationale}")
    if schedule_cfg["schedule_enabled"]:
        log(
            f"Training schedule window enabled: {schedule_cfg['window_start_local']}-{schedule_cfg['window_end_local']} "
            f"local ({','.join(schedule_cfg['window_days'])}, pause_on_active_query={schedule_cfg['pause_on_active_query']})"
        )

    status_path = Path(cfg.get("status_file", str(ctx["training_root"] / "state" / "training-status.json")))
    window_end_epoch = float(getattr(args, "window_end_epoch", 0.0) or 0.0)
    if window_end_epoch > 0.0:
        cfg["_window_end_epoch"] = window_end_epoch
        log(f"Scheduled window deadline armed: --window-end-epoch={window_end_epoch:.0f}")
    state_dir = status_path.parent
    adapters_dir: Path = ctx["adapters_dir"]
    checkpoints_dir: Path = ctx["checkpoints_dir"]
    metrics_path: Path = ctx["metrics_path"]
    pending_path: Path = ctx["pending_path"]
    active_model_path: Path = ctx["active_model_path"]
    adapters_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    resumed_ckpt_meta = load_checkpoint_meta(state_dir, expected_digest=base_model_digest)

    run_start_ts = time.time()
    eval_schema_version = int(cfg.get("eval_schema_version", 2))
    prev_status: Dict[str, Any] = {}
    if status_path.is_file():
        try:
            loaded_prev = read_status(str(status_path))
            if isinstance(loaded_prev, dict):
                prev_status = loaded_prev
        except Exception:
            prev_status = {}
    metrics = _load_metrics_state(metrics_path, active_model_path, expected_schema_version=eval_schema_version)
    if base_model_digest and metrics.get("baseModelDigest") and metrics.get("baseModelDigest") != base_model_digest:
        log(
            f"Base model digest changed ({metrics.get('baseModelDigest')} -> {base_model_digest}); "
            f"resetting digest-scoped baselines and loss history."
        )
        metrics["baseTestingLoss"] = None
        metrics["liveTestingLoss"] = None
        metrics["bestTestingLoss"] = None
        metrics["lossHistory"] = []
        metrics["lossStepIndices"] = []
        metrics["testingLossHistory"] = []
        metrics["testingLossStepIndices"] = []
        metrics["improvedSincePromote"] = 0
        metrics["worseStreak"] = 0
        metrics.pop("fit", None)
    if base_model_digest:
        metrics["baseModelDigest"] = base_model_digest
    if base_model_tag:
        metrics["baseModelTag"] = base_model_tag
    metrics["method"] = training_method

    qwen_tags, active_digest, prev_freed_gb = _get_live_status_extras(cfg, active_model_path=active_model_path)
    if metrics.get("diskFreedGb", 0.0) < prev_freed_gb:
        metrics["diskFreedGb"] = prev_freed_gb
    if base_model_digest and not active_digest:
        active_digest = base_model_digest

    eval_max_seq_len = int(cfg.get("eval_max_seq_len", 1024))
    fresh_eval_size = int(cfg.get("fresh_eval_size", 32))
    eval_cat_weights = cfg.get("eval_category_weights") or eval_metrics.DEFAULT_CATEGORY_WEIGHTS
    max_consec_rej = int(cfg.get("max_consecutive_rejections", 3))
    _c_free_gb, c_disk_warn = adapter_state.check_disk_warning(warn_free_gb=float(cfg.get("c_drive_warn_free_gb", 40.0)))
    disk_warnings = [c_disk_warn] if c_disk_warn else []
    for dw in disk_warnings:
        log(f"DISK_WARN {dw}")

    # One-time clean baseline migration when upgrading to eval_schema_version >= 2
    if int(metrics.get("evalSchemaVersion") or 1) < eval_schema_version:
        old_v = int(metrics.get("evalSchemaVersion") or 1)
        log(
            f"Migrating metrics evalSchemaVersion {old_v} -> {eval_schema_version}: "
            f"resetting Testing Loss baselines, task caches, and FitController window so v1/v2 scales never mix."
        )
        metrics["evalSchemaVersion"] = eval_schema_version
        metrics["baseTestingLoss"] = None
        metrics["liveTestingLoss"] = None
        metrics["bestTestingLoss"] = None
        metrics["microTestingLoss"] = None
        metrics["freshTestingLoss"] = None
        metrics["testingLossCi95"] = None
        metrics["testingLossPairedSe"] = None
        metrics["testingLossPairedZ"] = None
        metrics["testingLossCategories"] = {}
        metrics["anchorFreshDrift"] = None
        metrics["anchorFreshDriftEma"] = None
        metrics["liveTaskLosses"] = {}
        metrics["bestTaskLosses"] = {}
        metrics["liveAuditTestingLoss"] = None
        metrics["auditTestingLoss"] = None
        metrics["auditPairedSe"] = None
        metrics["auditPairedZ"] = None
        metrics["liveAuditTaskLosses"] = {}
        metrics["testingLossHistory"] = []
        metrics["testingLossStepIndices"] = []
        metrics["improvedSincePromote"] = 0
        metrics["worseStreak"] = 0
        metrics.pop("fit", None)
        _atomic_write_json(metrics_path, metrics)

    lora_r = int(cfg.get("lora_r", 32))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    use_rslora = bool(cfg.get("use_rslora", True))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    fit_cfg = fit_control.FitConfig.from_dict(cfg)
    fit_env = fit_control.load_fit_envelope(metrics, cfg, fit_cfg)
    fit_hp = fit_control.hyperparams_from_state(fit_env["controller"], fit_cfg)
    weight_decay = float(fit_hp["wd"])
    max_seq_len = int(cfg.get("max_seq_len", 2048))
    packing = bool(cfg.get("packing", True))
    base_lr = float(fit_hp["lr"])
    min_lr = float(cfg.get("min_learning_rate", 5e-6))
    lr_decay = float(cfg.get("lr_decay_factor", 0.5))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    batch_size = int(metrics.get("effectiveBatchSize") or cfg.get("batch_size", 2))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 4))
    round_steps = int(fit_hp["round_steps"])
    gold_reuse_fraction = float(fit_hp["reuse"])
    promo_delta = float(cfg.get("promotion_testing_loss_delta", 0.06))
    promo_max_rounds = int(cfg.get("promotion_max_improved_rounds", 5))
    min_rounds_before_promote = int(cfg.get("min_rounds_before_promote", 2))
    max_worse_streak = int(cfg.get("max_worse_rounds_before_rollback", 2))
    log(
        f"Fit controller ready (mode={fit_cfg.mode}, phase={fit_env['controller'].phase}): "
        f"lr={base_lr:.2e}, wd={weight_decay}, steps={round_steps}, reuse={gold_reuse_fraction:.2f}"
    )

    # 1. Clean any leftover temp round files / _checkpoints before loading
    freed_init = dataset_stream.cleanup_round_data(None, cfg)
    if freed_init > 0:
        metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_init / (1024**3)), 3)

    # 2. Clear stale pending promotion file (v2 eval sets are built/verified with tokenizer right after load)
    pending_path.unlink(missing_ok=True)

    lora_summary = f"{training_method.upper()} rsLoRA r={lora_r} a={lora_alpha} pack={max_seq_len}"
    model_disp = base_model_tag or str(cfg.get("base_model") or "local model")
    update_status(
        status_path,
        state="running",
        stage="train_lora",
        stageIndex=2,
        stageTotal=5,
        stageDetail=f"Loading {model_disp} into GPU VRAM ({training_method.upper()} persistent session)...",
        method=training_method,
        datasets=selected_dataset_ids,
        baseModelTag=base_model_tag,
        baseModelDigest=base_model_digest,
        grpoMeanReward=metrics.get("grpoMeanReward"),
        grpoPassRate=metrics.get("grpoPassRate"),
        grpoKlDivergence=metrics.get("grpoKlDivergence"),
        dpoRewardMargin=metrics.get("dpoRewardMargin"),
        dpoWinAccuracy=metrics.get("dpoWinAccuracy"),
        continuousEnabled=is_continuous_armed(cfg),
        stopRequested=is_stop_requested(cfg),
        round=int(metrics["round"]),
        promotedCount=int(metrics["promotedCount"]),
        improvedSincePromote=int(metrics["improvedSincePromote"]),
        testRows=int(cfg.get("test_size", 64)),
        evalSchemaVersion=eval_schema_version,
        loraConfigSummary=lora_summary,
        testingLoss=metrics.get("liveTestingLoss"),
        baseTestingLoss=metrics.get("baseTestingLoss"),
        bestTestingLoss=metrics.get("bestTestingLoss"),
        liveTestingLoss=metrics.get("liveTestingLoss"),
        microTestingLoss=metrics.get("microTestingLoss"),
        freshTestingLoss=metrics.get("freshTestingLoss"),
        testingLossCi95=metrics.get("testingLossCi95"),
        testingLossPairedSe=metrics.get("testingLossPairedSe"),
        testingLossPairedZ=metrics.get("testingLossPairedZ"),
        testingLossCategories=metrics.get("testingLossCategories") or {},
        auditTestingLoss=metrics.get("auditTestingLoss"),
        liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
        auditPairedSe=metrics.get("auditPairedSe"),
        auditPairedZ=metrics.get("auditPairedZ"),
        anchorFreshDrift=metrics.get("anchorFreshDrift"),
        anchorFreshDriftEma=metrics.get("anchorFreshDriftEma"),
        testingLossHistory=list(metrics.get("testingLossHistory", [])),
        testingLossStepIndices=list(metrics.get("testingLossStepIndices", [])),
        lossHistory=list(metrics.get("lossHistory", [])),
        lossStepIndices=list(metrics.get("lossStepIndices", [])),
        lossHistoryStartStep=int(metrics.get("lossHistoryStartStep", 0) or 0),
        evalLossHistory=list(metrics.get("testingLossHistory", [])),
        activeVersion=adapter_state.read_active_model(active_model_path)[0],
        consecutiveRejections=int(metrics.get("consecutiveRejections", 0) or 0),
        maxConsecutiveRejections=max_consec_rej,
        loopHealth=("paused_rejections" if int(metrics.get("consecutiveRejections", 0) or 0) >= max_consec_rej else ("rejection_streak" if int(metrics.get("consecutiveRejections", 0) or 0) > 0 else "healthy")),
        globalStep=int(metrics.get("globalStep", 0) or 0),
        completedRounds=int(metrics.get("round", 0) or 0),
        diskWarnings=disk_warnings,
        ollamaQwenTags=qwen_tags,
        activeModelDigest=active_digest,
        diskFreedGb=round(float(metrics["diskFreedGb"]), 2),
        holdoutRows=int(cfg.get("test_size", 64)),
    )

    if is_stop_requested(cfg):
        log("Stop requested before model load; exiting cleanly.")
        return EXIT_CLEAN_STOP

    # Enable Blackwell TF32 matmul fast paths
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # 4. Load Qwen4-35B-A3B ONCE into VRAM via GPU-Saturation Ladder (zero disk offload!)
    profiles = cfg.get("gpu_saturation_profiles") or [
        {
            "name": "configured",
            "offload_layers": cfg.get("offload_layers", 0),
            "offload_embedding": cfg.get("offload_embedding", True),
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_seq_len": max_seq_len,
        }
    ]
    start_profile_idx = max(0, min(int(getattr(args, "profile_index", 0) or 0), len(profiles) - 1))
    model = None
    tokenizer = None
    base_label = ""
    active_profile_idx = start_profile_idx
    active_profile: Dict[str, Any] = profiles[start_profile_idx]
    last_load_exc: Optional[Exception] = None
    for idx_p in range(start_profile_idx, len(profiles)):
        prof = profiles[idx_p]
        p_name = str(prof.get("name", f"profile-{idx_p}"))
        p_offload = prof.get("offload_layers", 0)
        p_offload_emb = prof.get("offload_embedding", None)
        log(f"Trying GPU saturation profile [{idx_p+1}/{len(profiles)}]: {p_name} (offload_layers={p_offload}, offload_embedding={p_offload_emb})")
        try:
            model, tokenizer, base_label = load_model_unsloth_gguf(
                cfg=cfg,
                hf_home=hf_home,
                status_path=status_path,
                run_start_ts=run_start_ts,
                offload_layers_override=p_offload,
                offload_embedding_override=p_offload_emb,
                disable_hf_fallback=True,
            )
            active_profile_idx = idx_p
            active_profile = prof
            batch_size = int(prof.get("batch_size", batch_size))
            grad_accum = int(prof.get("grad_accum", grad_accum))
            max_seq_len = int(prof.get("max_seq_len", max_seq_len))
            loaded_num_layers = resolve_num_hidden_layers(model, default=40)
            loaded_layers_tag = format_gpu_layers_tag(loaded_num_layers, p_offload)
            log(f"Activated GPU saturation profile '{p_name}': gpu_layers={loaded_layers_tag}, bs={batch_size}x{grad_accum}, pack={max_seq_len}")
            break
        except Exception as exc:
            last_load_exc = exc
            log(f"Profile '{p_name}' failed ({type(exc).__name__}: {exc}); stepping down VRAM ladder...")
            try:
                if model is not None:
                    del model
            except Exception:
                pass
            model = None
            cuda_ok = cleanup_cuda_memory()
            if not cuda_ok and idx_p + 1 < len(profiles):
                return EXIT_OOM_STEPDOWN

    if model is None or tokenizer is None:
        raise RuntimeError(f"All GPU saturation profiles failed to load base model '{model_disp}' (last error: {last_load_exc})")

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    eval_pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eval_batch_size = int(cfg.get("eval_batch_size", 1))
    prefetch_enabled = bool(cfg.get("prefetch_next_round", True))
    active_offload = active_profile.get("offload_layers", 0)
    num_layers = resolve_num_hidden_layers(model, default=40)
    gpu_layers_tag = format_gpu_layers_tag(num_layers, active_offload)

    if is_stop_requested(cfg):
        log("Stop requested right after model load; releasing VRAM and exiting cleanly.")
        del model
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return EXIT_CLEAN_STOP

    # 5. Attach rsLoRA adapters using dynamic target_modules discovery (Qwen4 shared_expert or general dense/hybrid)
    target_plan = method_runners.discover_target_modules(
        model,
        arch=cfg.get("gguf_arch"),
        configured_modules=cfg.get("target_modules"),
    )
    peft_kwargs: Dict[str, Any] = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "use_rslora": use_rslora,
        "bias": "none",
        "use_gradient_checkpointing": "unsloth",
        "target_modules": target_plan.target_modules,
        "max_seq_length": max_seq_len,
        "random_state": 3407,
    }
    if target_plan.architecture_mode == "qwen4_shared_expert":
        peft_kwargs["target_parameters"] = []
    try:
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as peft_exc:
        if is_oom_error(peft_exc):
            return _handle_cuda_oom(
                "train_lora",
                f"CUDA OOM attaching LoRA adapters ({type(peft_exc).__name__}); requesting VRAM profile step-down...",
                status_path=status_path,
            )
        raise
    require_shexp = target_plan.architecture_mode == "qwen4_shared_expert"
    total_lora, shexp_lora = validate_peft_keys_and_coverage(model, require_shexp=require_shexp)
    log(
        f"Verified PEFT tensors ({target_plan.architecture_mode}): {total_lora} total LoRA params "
        f"({shexp_lora} shared_expert params), targets={target_plan.target_modules}."
    )

    resume_peft, active_ver = resolve_compatible_promoted_peft(
        adapters_dir, lora_r, lora_alpha, use_rslora, active_model_path=active_model_path
    )
    if resume_peft is not None:
        from safetensors.torch import load_file

        try:
            sd = load_file(str(resume_peft / "adapter_model.safetensors"))
            set_peft_model_state_dict(model, sd)
            log(f"Resumed compatible rsLoRA weights from {resume_peft} (activeVersion={active_ver})")
        except (torch.cuda.OutOfMemoryError, RuntimeError) as resume_exc:
            if is_oom_error(resume_exc):
                return _handle_cuda_oom(
                    "train_lora",
                    f"CUDA OOM loading promoted adapter weights ({type(resume_exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                )
            raise
    if resumed_ckpt_meta is not None:
        ckpt_dir_str = str(resumed_ckpt_meta.get("checkpointDir") or "").strip()
        ckpt_weights = Path(ckpt_dir_str) / "adapter_model.safetensors" if ckpt_dir_str else None
        if resume_peft is None and ckpt_weights is not None and ckpt_weights.is_file():
            from safetensors.torch import load_file

            try:
                sd = load_file(str(ckpt_weights))
                set_peft_model_state_dict(model, sd)
                log(f"Auto-resumed adapter weights from checkpoint_meta.json ({ckpt_weights})")
            except Exception as ck_exc:
                log(f"WARN: failed to auto-resume checkpoint weights ({ck_exc}); starting cleanly.")
        if isinstance(resumed_ckpt_meta.get("batchSize"), int) and resumed_ckpt_meta["batchSize"] >= 1:
            batch_size = min(batch_size, int(resumed_ckpt_meta["batchSize"]))
        if isinstance(resumed_ckpt_meta.get("maxSeqLen"), int) and resumed_ckpt_meta["maxSeqLen"] >= 512:
            max_seq_len = min(max_seq_len, int(resumed_ckpt_meta["maxSeqLen"]))

    # 6. Build/verify frozen v2 anchor (64) + sealed blind audit (128) sets with exact tokenizer length cap
    test_path, test_count, audit_path, audit_count = dataset_stream.build_frozen_eval_sets(cfg, tokenizer=tokenizer)
    test_rows = load_jsonl_rows(test_path)
    audit_rows = load_jsonl_rows(audit_path)
    log(f"Loaded frozen v2 eval sets: anchor={len(test_rows)} ({test_path}), sealed_audit={len(audit_rows)} ({audit_path})")

    test_tensors = prepare_frozen_test_tensors(test_rows, tokenizer, eval_max_seq_len)
    audit_tensors = prepare_frozen_test_tensors(audit_rows, tokenizer, eval_max_seq_len)

    need_v2_baseline = (
        metrics.get("baseTestingLoss") is None
        or metrics.get("liveTestingLoss") is None
        or not metrics.get("liveTaskLosses")
    )
    if need_v2_baseline:
        update_status(
            status_path,
            stage="evaluating",
            stageIndex=4,
            stageDetail=f"Measuring v2 balanced baseline Testing Loss ({len(test_tensors)} anchor tasks)...",
            testRows=len(test_tensors),
            holdoutRows=len(test_tensors),
        )
        try:
            base_summary, t_sec = evaluate_testing_loss(
                model,
                test_tensors,
                pad_token_id=eval_pad_id,
                eval_batch_size=eval_batch_size,
                category_weights=eval_cat_weights,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if is_oom_error(exc):
                return _handle_cuda_oom(
                    "evaluating",
                    f"CUDA OOM during baseline anchor evaluation ({type(exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                )
            raise
        t_loss = base_summary.macro_loss
        log(
            f"Baseline v2 anchor Testing Loss = {t_loss:.4f} (±{base_summary.ci95:.4f}, micro={base_summary.micro_loss:.4f}, "
            f"{t_sec}s across {base_summary.task_count} tasks) [{base_summary.category_compact_str()}]"
        )
        if metrics.get("baseTestingLoss") is None:
            metrics["baseTestingLoss"] = t_loss
        # Always anchor live & best to the measured v2 loss of the currently loaded live weights
        metrics["liveTestingLoss"] = t_loss
        metrics["bestTestingLoss"] = t_loss
        metrics["microTestingLoss"] = base_summary.micro_loss
        metrics["testingLossCi95"] = base_summary.ci95
        metrics["testingLossCategories"] = base_summary.to_status_categories()
        metrics["liveTaskLosses"] = dict(base_summary.task_losses)
        metrics["bestTaskLosses"] = dict(base_summary.task_losses)
        if not metrics["testingLossHistory"]:
            metrics["testingLossHistory"] = [t_loss]
            metrics["testingLossStepIndices"] = [max(0, len(metrics["lossHistory"]) - 1)]
        _atomic_write_json(metrics_path, metrics)
    elif (
        metrics.get("liveTestingLoss") is not None
        and (
            metrics.get("bestTestingLoss") is None
            or float(metrics["bestTestingLoss"]) < float(metrics["liveTestingLoss"]) - 1e-6
        )
    ):
        # Process starts from live weights (best_cpu_sd == live); bestTestingLoss cannot start below liveTestingLoss
        log(
            f"Re-anchoring stale bestTestingLoss ({metrics.get('bestTestingLoss')}) to loaded liveTestingLoss "
            f"({float(metrics['liveTestingLoss']):.4f}) at session start."
        )
        metrics["bestTestingLoss"] = float(metrics["liveTestingLoss"])
        metrics["bestTaskLosses"] = dict(metrics.get("liveTaskLosses") or {})
        _atomic_write_json(metrics_path, metrics)

    if (
        audit_tensors
        and (metrics.get("liveAuditTestingLoss") is None or not metrics.get("liveAuditTaskLosses"))
    ):
        update_status(
            status_path,
            stage="evaluating",
            stageIndex=4,
            stageDetail=f"Sealing 128-task Blind Audit baseline ({len(audit_tensors)} tasks)...",
        )
        try:
            audit_base, a_sec = evaluate_testing_loss(
                model,
                audit_tensors,
                pad_token_id=eval_pad_id,
                eval_batch_size=eval_batch_size,
                category_weights=eval_cat_weights,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if is_oom_error(exc):
                return _handle_cuda_oom(
                    "evaluating",
                    f"CUDA OOM during baseline blind audit evaluation ({type(exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                )
            raise
        log(
            f"Baseline 128-task Sealed Blind Audit = {audit_base.macro_loss:.4f} (±{audit_base.ci95:.4f}, "
            f"{a_sec}s across {audit_base.task_count} tasks) [{audit_base.category_compact_str()}]"
        )
        metrics["liveAuditTestingLoss"] = audit_base.macro_loss
        metrics["auditTestingLoss"] = audit_base.macro_loss
        metrics["liveAuditTaskLosses"] = dict(audit_base.task_losses)
        _atomic_write_json(metrics_path, metrics)
        update_status(
            status_path,
            testingLoss=metrics.get("liveTestingLoss"),
            baseTestingLoss=metrics.get("baseTestingLoss"),
            bestTestingLoss=metrics.get("bestTestingLoss"),
            liveTestingLoss=metrics.get("liveTestingLoss"),
            microTestingLoss=metrics.get("microTestingLoss"),
            testingLossCi95=metrics.get("testingLossCi95"),
            testingLossCategories=metrics.get("testingLossCategories") or {},
            auditTestingLoss=metrics.get("auditTestingLoss"),
            liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
            evalSchemaVersion=eval_schema_version,
            testRows=len(test_tensors),
            holdoutRows=len(test_tensors),
        )

    best_cpu_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    best_candidate_dir: Optional[Path] = None
    best_candidate_version: Optional[str] = None
    has_unpromoted_best = False

    def save_best_peft(cand_ver: str) -> Path:
        nonlocal best_candidate_dir, best_candidate_version
        # Delete previous unpromoted candidate folder if we superseded it in-memory
        if best_candidate_dir is not None and best_candidate_dir.is_dir():
            if not (best_candidate_dir / "promoted.ok").is_file():
                sz = sum(f.stat().st_size for f in best_candidate_dir.rglob("*") if f.is_file())
                shutil.rmtree(best_candidate_dir, ignore_errors=True)
                metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (sz / (1024**3)), 3)
        vdir = adapters_dir / cand_ver
        peft_dir = vdir / "peft"
        peft_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(peft_dir))
        tokenizer.save_pretrained(str(peft_dir))
        best_candidate_dir = vdir
        best_candidate_version = cand_ver
        return vdir

    round_num = int(metrics["round"])
    global_step = int(metrics["globalStep"])
    loss_history: List[float] = list(metrics.get("lossHistory", []))
    loss_step_indices: List[int] = list(metrics.get("lossStepIndices", []))
    test_loss_history: List[float] = list(metrics.get("testingLossHistory", []))
    test_step_indices: List[int] = list(metrics.get("testingLossStepIndices", []))
    if len(loss_step_indices) != len(loss_history):
        start_g = max(0, global_step - len(loss_history))
        loss_step_indices = [start_g + i for i in range(len(loss_history))]
    round_counter_session = 0
    prev_round_restored = bool(metrics.pop("pendingReloadRestored", False))
    coord_url = (
        str(getattr(args, "coordinator_url", None) or "").strip()
        or os.environ.get("OFLO_CLUSTER_COORDINATOR_URL", "").strip()
    )
    cluster_session: Optional[DynamicClusterRoundSession] = None
    if coord_url:
        cluster_cfg_obj = cluster_trainer.ClusterTrainingConfig.from_dict(cfg)
        cluster_session = DynamicClusterRoundSession(
            coordinator_url=coord_url,
            auth_token=getattr(args, "cluster_token", None),
            server_node_id=getattr(args, "node_id", None),
            outer_lr=cluster_cfg_obj.outer_lr,
            outer_momentum=cluster_cfg_obj.outer_momentum,
        )
        log(
            f"Unified dynamic cluster training enabled via :11438 coordinator={coord_url} "
            f"(server_node_id={cluster_session.server_node_id}, outer_lr={cluster_session.outer_lr}, "
            f"outer_momentum={cluster_session.outer_momentum})"
        )
    prefetch_pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1) if prefetch_enabled else None
    prefetch_future: Optional[Future] = None
    prefetched_round_num: Optional[int] = None
    try:
        while not is_stop_requested(cfg):
            if args.max_rounds > 0 and round_counter_session >= args.max_rounds:
                log(f"Reached --max-rounds={args.max_rounds}; exiting cleanly.")
                break

            round_num += 1
            round_counter_session += 1
            metrics["round"] = round_num

            use_pack_feeder = (
                auto_packs_enabled
                or bool(cfg.get("datasets") or cfg.get("dataset_packs"))
                or training_method in ("grpo", "dpo")
            )

            def _fetch_round_data(r_num: int) -> Tuple[Path, int, Dict[str, int], Optional[Path], int]:
                if use_pack_feeder:
                    excl = dataset_stream.load_test_hashes(cfg)
                    return dataset_packs.fetch_pack_round_files(
                        cfg,
                        r_num,
                        method=training_method,
                        exclude_hashes=excl,
                    )
                return dataset_stream.fetch_round_bundle(
                    cfg, r_num, mark_inbox_consumed=True, gold_reuse_fraction=gold_reuse_fraction
                )

            fresh_path: Optional[Path] = None
            fresh_count = 0
            if prefetch_future is not None and prefetched_round_num == round_num:
                t_wait0 = time.time()
                try:
                    round_path, row_count, src_breakdown, fresh_path, fresh_count = prefetch_future.result(timeout=180)
                    log(
                        f"Consumed prefetched round {round_num} bundle ({training_method.upper()}) "
                        f"(train={row_count} rows, fresh_eval={fresh_count} rows, wait={time.time() - t_wait0:.2f}s)"
                    )
                except Exception as pf_exc:
                    log(f"WARN: prefetch round {round_num} failed/timed out ({type(pf_exc).__name__}: {pf_exc}); fetching inline.")
                    prefetch_future.cancel()
                    if prefetch_pool is not None and isinstance(pf_exc, TimeoutError):
                        prefetch_pool.shutdown(wait=False, cancel_futures=True)
                        prefetch_pool = ThreadPoolExecutor(max_workers=1) if prefetch_enabled else None
                    round_path, row_count, src_breakdown, fresh_path, fresh_count = _fetch_round_data(round_num)
                prefetch_future = None
                prefetched_round_num = None
            else:
                update_status(
                    status_path,
                    state="running",
                    stage="prepare_dataset",
                    stageIndex=2,
                    stageTotal=5,
                    round=round_num,
                    method=training_method,
                    datasets=selected_dataset_ids,
                    baseModelTag=base_model_tag,
                    baseModelDigest=base_model_digest,
                    stageDetail=f"Round {round_num} ({training_method.upper()}): Streaming fresh train chunk + {fresh_eval_size} unseen eval tasks...",
                    continuousEnabled=is_continuous_armed(cfg),
                    stopRequested=is_stop_requested(cfg),
                )
                round_path, row_count, src_breakdown, fresh_path, fresh_count = _fetch_round_data(round_num)

            hf_rows_fetched = sum(
                int(v) for k, v in (src_breakdown or {}).items()
                if k not in ("local_inbox", "gold_distilled", "gold_fallback")
            )
            if hf_rows_fetched == 0 and row_count <= 32 and not dataset_stream._hf_reachable(3.0):
                log(f"WARN: Round {round_num} offline (0 HF rows, {row_count} local fallback); pausing 60s before retry.")
                dataset_stream.cleanup_round_data(round_path, cfg)
                dataset_stream.cleanup_fresh_eval_data(fresh_path)
                round_num -= 1
                round_counter_session -= 1
                metrics["round"] = round_num
                update_status(
                    status_path,
                    state="running",
                    stage="prepare_dataset",
                    stageIndex=2,
                    stageTotal=5,
                    round=round_num,
                    stageDetail="HuggingFace unreachable (DNS/network outage); waiting 60s before retrying...",
                    continuousEnabled=is_continuous_armed(cfg),
                    stopRequested=is_stop_requested(cfg),
                )
                for _ in range(30):
                    if is_stop_requested(cfg):
                        break
                    time.sleep(2.0)
                continue

            # Kick off async prefetch for round_num + 1 (train chunk + rotating fresh eval slice) while GPU trains!
            should_prefetch_next = (
                prefetch_pool is not None
                and not is_stop_requested(cfg)
                and (args.max_rounds <= 0 or round_counter_session < args.max_rounds)
            )
            if should_prefetch_next:
                prefetched_round_num = round_num + 1
                prefetch_future = prefetch_pool.submit(_fetch_round_data, prefetched_round_num)

            round_step_start = global_step
            round_losses: List[float] = []
            ran_steps = 0
            chunk_epochs: Optional[float] = None
            steps_this_round = round_steps
            round_cluster_info: Optional[Dict[str, Any]] = None
            theta_before_round: Optional[Dict[str, Any]] = None
            round_train_t0 = time.time()
            try:
                rows = load_jsonl_rows(round_path)
                if training_method == "sft":
                    rows = fit_control.subsample_gold_rows(rows, gold_reuse_fraction, round_num)
                if not rows:
                    log(f"WARN: Round {round_num} produced 0 rows after filtering; skipping round cleanly.")
                    continue
                if cluster_session is not None:
                    raw_targets_list = (
                        list(target_plan.target_modules)
                        if isinstance(target_plan.target_modules, (list, tuple))
                        else list(cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]))
                    )
                    round_cluster_info = cluster_session.begin_round(
                        round_num,
                        base_model_tag=base_model_tag,
                        base_model_digest=base_model_digest,
                        dataset_path=round_path,
                        sample_count=len(rows),
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=raw_targets_list,
                    )
                    srv_prof = round_cluster_info.get("serverProfile") or {}
                    if srv_prof.get("syncEverySteps") or srv_prof.get("steps"):
                        steps_this_round = max(1, int(srv_prof.get("syncEverySteps") or srv_prof.get("steps")))
                    if not round_cluster_info.get("isSolo", True):
                        theta_before_round = extract_peft_state_from_model(model)
                        srv_shard_tmp = state_dir / f"server_shard_r{round_num}.jsonl"
                        pulled_shard = cluster_session.maybe_pull_server_shard(round_num, srv_shard_tmp)
                        if pulled_shard is not None and pulled_shard.is_file():
                            shard_rows = load_jsonl_rows(pulled_shard)
                            if shard_rows:
                                rows = shard_rows
                            try:
                                pulled_shard.unlink(missing_ok=True)
                            except Exception:
                                pass
                        participant_ids = [
                            str(p.get("nodeId") if isinstance(p, Mapping) else p)
                            for p in (round_cluster_info.get("participants") or [])
                        ]
                        update_status(
                            status_path,
                            clusterTrainingActive=True,
                            cluster_training_active=True,
                            participatingNodes=participant_ids,
                            tier3Nodes=list(round_cluster_info.get("tier3Nodes") or []),
                        )
                    else:
                        update_status(
                            status_path,
                            clusterTrainingActive=False,
                            cluster_training_active=False,
                            participatingNodes=[cluster_session.server_node_id],
                        )
                train_dataset = _build_method_dataset(training_method, rows, tokenizer)
                if len(train_dataset) == 0:
                    log(f"WARN: Round {round_num} produced empty {training_method} dataset; skipping round cleanly.")
                    continue
                avg_seq_tokens = (
                    estimate_avg_tokens(train_dataset, tokenizer, max_seq_len)
                    if training_method == "sft"
                    else float(min(max_seq_len, 512))
                )

                effective_bs = batch_size
                if round_cluster_info and isinstance(round_cluster_info.get("serverProfile"), Mapping):
                    sp_bs = round_cluster_info["serverProfile"].get("batchSize") or round_cluster_info["serverProfile"].get("batch_size")
                    if sp_bs:
                        effective_bs = max(1, int(sp_bs))
                effective_ga = max(1, (8 // effective_bs))
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(0)
                ckpt_tmp_dir = checkpoints_dir
                ckpt_tmp_dir.mkdir(parents=True, exist_ok=True)

                round_train_t0 = time.time()

                class ContinuousCallback(TrainerCallback):
                    def __init__(self, r_begin_step: int, r_steps: int, eff_bs: int, eff_ga: int) -> None:
                        self.r_begin_step = r_begin_step
                        self.r_steps = max(1, r_steps)
                        self.t0 = time.time()
                        self.samples_per_step = max(1, eff_bs * eff_ga)

                    def _check_stop(self, control: Any) -> bool:
                        if is_stop_requested(cfg):
                            control.should_training_stop = True
                            return True
                        return False

                    def on_step_end(self, cb_args, state, control, **kwargs):
                        stopped = self._check_stop(control)
                        window_closed = is_schedule_window_closed(cfg)
                        step_in_round = int(state.global_step)
                        cur_global = self.r_begin_step + step_in_round
                        elapsed_round = max(1e-3, time.time() - self.t0)
                        eta_round = round(max(0.0, (self.r_steps - step_in_round) * (elapsed_round / max(1, step_in_round))), 1)
                        tps = round((step_in_round * self.samples_per_step * max(256.0, avg_seq_tokens)) / elapsed_round, 1)
                        pct = min(99, int(round((step_in_round / self.r_steps) * 100.0)))
                        stop_detail = (
                            f"Schedule window ended ({schedule_cfg['window_start_local']}-{schedule_cfg['window_end_local']}); saving checkpoint after step {step_in_round}/{self.r_steps}..."
                            if window_closed
                            else f"Stopping at step end ({step_in_round}/{self.r_steps})..."
                        )
                        update_status(
                            status_path,
                            state="running",
                            stage="train_lora",
                            stageIndex=3,
                            stageTotal=5,
                            round=round_num,
                            step=step_in_round,
                            totalSteps=self.r_steps,
                            progressPct=pct,
                            etaSec=eta_round,
                            trainTokensPerSec=tps,
                            samplesPerSec=round((step_in_round * self.samples_per_step) / elapsed_round, 3),
                            continuousEnabled=is_continuous_armed(cfg),
                            stopRequested=stopped or is_stop_requested(cfg),
                            stageDetail=(
                                stop_detail
                                if stopped
                                else f"Round {round_num} • Step {step_in_round}/{self.r_steps} (rsLoRA r={lora_r} packed {max_seq_len})"
                            ),
                        )

                    def on_log(self, cb_args, state, control, logs=None, **kwargs):
                        if not isinstance(logs, dict):
                            return
                        self._check_stop(control)
                        lv = logs.get("loss")
                        lr_v = logs.get("learning_rate")
                        gn_v = logs.get("grad_norm")
                        patch: Dict[str, Any] = {
                            "state": "running",
                            "stage": "train_lora",
                            "stageIndex": 3,
                            "round": round_num,
                            "step": int(state.global_step),
                            "totalSteps": self.r_steps,
                            "method": training_method,
                            "datasets": selected_dataset_ids,
                            "baseModelTag": base_model_tag,
                            "baseModelDigest": base_model_digest,
                            "continuousEnabled": is_continuous_armed(cfg),
                            "stopRequested": is_stop_requested(cfg),
                        }
                        method_telemetry = method_runners.extract_method_log_metrics(training_method, logs)
                        if method_telemetry:
                            patch.update(method_telemetry)
                            metrics.update(method_telemetry)
                        if _is_finite(lr_v):
                            patch["learningRate"] = float(f"{float(lr_v):.8g}")
                        if _is_finite(gn_v):
                            patch["gradNorm"] = round(float(gn_v), 4)
                        if _is_finite(lv):
                            fval = round(float(lv), 4)
                            round_losses.append(fval)
                            loss_history.append(fval)
                            loss_step_indices.append(int(global_step + int(state.global_step) - 1))
                            if len(loss_history) > 120:
                                del loss_history[:-120]
                            if len(loss_step_indices) > 120:
                                del loss_step_indices[:-120]
                            if metrics.get("startLoss") is None:
                                metrics["startLoss"] = fval
                            if metrics.get("bestTrainLoss") is None or fval < float(metrics["bestTrainLoss"]):
                                metrics["bestTrainLoss"] = fval
                            patch["loss"] = fval
                            patch["startLoss"] = metrics["startLoss"]
                            patch["bestLoss"] = metrics["bestTrainLoss"]
                            patch["lossHistory"] = list(loss_history)
                            patch["lossStepIndices"] = list(loss_step_indices)
                            patch["lossHistoryStartStep"] = loss_step_indices[0] if loss_step_indices else 0
                            patch["stageDetail"] = f"Round {round_num} ({training_method.upper()}) • Step {int(state.global_step)}/{self.r_steps} • loss={fval:.4f}"
                        update_status(status_path, **patch)

                def _save_atomic_checkpoint(reason: str, eff_bs_val: int, eff_seq_val: int) -> Path:
                    ckpt_save_dir = checkpoints_dir / "latest_checkpoint"
                    ckpt_save_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ckpt_save_dir))
                    tokenizer.save_pretrained(str(ckpt_save_dir))
                    save_checkpoint_meta(
                        state_dir,
                        {
                            "round": round_num,
                            "globalStep": global_step,
                            "method": training_method,
                            "baseModelTag": base_model_tag,
                            "baseModelDigest": base_model_digest,
                            "batchSize": int(eff_bs_val),
                            "maxSeqLen": int(eff_seq_val),
                            "gradAccum": int(max(1, 8 // max(1, eff_bs_val))),
                            "learningRate": float(base_lr),
                            "checkpointDir": str(ckpt_save_dir),
                            "reason": reason,
                        },
                    )
                    return ckpt_save_dir

                def _run_method_round(eff_bs: int, eff_seq: int) -> Tuple[int, int, int]:
                    eff_ga_local = max(1, (8 // max(1, eff_bs)))
                    cb = ContinuousCallback(global_step, steps_this_round, eff_bs, eff_ga_local)
                    vram_gb_est: Optional[float] = None
                    if torch.cuda.is_available():
                        try:
                            vram_gb_est = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
                        except Exception:
                            vram_gb_est = None
                    trainer = method_runners.create_trainer(
                        training_method,
                        cfg=cfg,
                        output_dir=ckpt_tmp_dir,
                        model=model,
                        tokenizer=tokenizer,
                        train_dataset=train_dataset,
                        callbacks=[cb],
                        batch_size=eff_bs,
                        grad_accum=eff_ga_local,
                        learning_rate=base_lr,
                        max_steps=steps_this_round,
                        max_seq_len=eff_seq,
                        weight_decay=weight_decay,
                        packing=packing,
                        seed=3407 + round_num,
                        vram_gb=vram_gb_est,
                    )
                    packed_len = max(1, len(getattr(trainer, "train_dataset", train_dataset)))
                    result = trainer.train()
                    ran = int(getattr(result, "global_step", 0) or 0)
                    del trainer
                    return ran, packed_len, eff_ga_local

                update_status(
                    status_path,
                    state="running",
                    stage="train_lora",
                    stageIndex=3,
                    stageTotal=5,
                    method=training_method,
                    datasets=selected_dataset_ids,
                    baseModelTag=base_model_tag,
                    baseModelDigest=base_model_digest,
                    datasetRows=len(rows),
                    loraConfigSummary=f"{training_method.upper()} rsLoRA r={lora_r} {gpu_layers_tag} pack={max_seq_len} bs={effective_bs}x{effective_ga} lr={base_lr:.1e}",
                    stageDetail=f"Round {round_num} ({training_method.upper()}): Training {steps_this_round} steps ({gpu_layers_tag} GPU)...",
                )

                def _on_oom_stepdown(next_bs: int, next_seq: int, oom_exc: BaseException) -> None:
                    nonlocal batch_size, max_seq_len, effective_bs, effective_ga
                    next_ga = max(1, 8 // max(1, next_bs))
                    log(
                        f"CUDA OOM caught in round {round_num} ({type(oom_exc).__name__}: {oom_exc}); "
                        f"gradient checkpointing ON, stepping down to bs={next_bs}, grad_accum={next_ga}, max_seq_len={next_seq}"
                    )
                    batch_size = next_bs
                    max_seq_len = next_seq
                    effective_bs = next_bs
                    effective_ga = next_ga
                    metrics["effectiveBatchSize"] = next_bs
                    metrics["effectiveMaxSeqLen"] = next_seq
                    update_status(
                        status_path,
                        loraConfigSummary=f"{training_method.upper()} rsLoRA r={lora_r} {gpu_layers_tag} pack={max_seq_len} bs={effective_bs}x{effective_ga} lr={base_lr:.1e}",
                        stageDetail=f"CUDA OOM recovery: continuing round {round_num} at bs={effective_bs}, seq={max_seq_len}...",
                    )

                def _on_oom_checkpoint(next_bs: int, next_seq: int) -> None:
                    try:
                        _save_atomic_checkpoint("oom_stepdown", next_bs, next_seq)
                    except Exception as ck_exc:
                        log(f"WARN: checkpoint save on OOM step-down failed ({ck_exc})")

                try:
                    (ran_steps, packed_len, effective_ga), effective_bs, max_seq_len, _oom_retries = method_runners.run_with_oom_backoff(
                        _run_method_round,
                        batch_size=effective_bs,
                        max_seq_len=max_seq_len,
                        model=model,
                        on_stepdown=_on_oom_stepdown,
                        on_checkpoint=_on_oom_checkpoint,
                        cleanup_fn=cleanup_cuda_memory,
                    )
                    batch_size = effective_bs
                    chunk_epochs = round((ran_steps * effective_bs * effective_ga) / max(1, packed_len), 3)
                except (torch.cuda.OutOfMemoryError, Exception) as oom_exc:
                    if not is_oom_error(oom_exc):
                        raise
                    if active_profile_idx + 1 < len(profiles):
                        next_name = str(profiles[active_profile_idx + 1].get("name", f"profile-{active_profile_idx + 1}"))
                        return _handle_cuda_oom(
                            "train_lora",
                            f"CUDA OOM in round {round_num}; stepping down to '{next_name}'...",
                            status_path=status_path,
                        )
                    return _handle_cuda_oom(
                        "train_lora",
                        f"CUDA OOM in round {round_num} on lowest VRAM profile ({type(oom_exc).__name__}); exiting for recovery.",
                        status_path=status_path,
                    )
                if torch.cuda.is_available():
                    peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**3)
                    peak_res = torch.cuda.max_memory_reserved(0) / (1024**3)
                    log(f"Round {round_num} GPU peak VRAM: alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB ({gpu_layers_tag}, bs={effective_bs}x{effective_ga})")
                if (
                    cluster_session is not None
                    and round_cluster_info is not None
                    and not round_cluster_info.get("isSolo", True)
                    and theta_before_round is not None
                    and ran_steps > 0
                ):
                    round_elapsed_s = max(1e-3, time.time() - round_train_t0)
                    local_after_w = extract_peft_state_from_model(model)
                    merge_res = cluster_session.finish_round_and_merge(
                        round_num,
                        base_weights=theta_before_round,
                        local_weights=local_after_w,
                        local_sample_count=len(rows),
                        steps_completed=ran_steps,
                        steps_per_sec=ran_steps / round_elapsed_s,
                        adapter_config={
                            "peft_type": "LORA",
                            "r": lora_r,
                            "lora_alpha": lora_alpha,
                            "lora_dropout": lora_dropout,
                            "use_rslora": use_rslora,
                            "target_modules": (
                                list(target_plan.target_modules)
                                if isinstance(target_plan.target_modules, (list, tuple))
                                else list(cfg.get("target_modules", []))
                            ),
                            "task_type": "CAUSAL_LM",
                        },
                        round_info=round_cluster_info,
                        stop_check=lambda: is_stop_requested(cfg),
                        status_path=status_path,
                        base_model=base_model_tag,
                    )
                    if merge_res.get("merged") and merge_res.get("weights"):
                        load_peft_state_into_model(model, merge_res["weights"])
                        update_status(
                            status_path,
                            participatingNodes=list(merge_res.get("completedNodes") or []),
                            droppedNodes=list(merge_res.get("droppedNodes") or []),
                        )
                global_step += ran_steps
                metrics["globalStep"] = global_step
                del train_dataset, rows
            finally:
                # Auto-delete consumed round JSONL chunk & temp trainer checkpoints immediately after turn!
                freed_round = dataset_stream.cleanup_round_data(round_path, cfg)
                metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_round / (1024**3)), 3)
                gc.collect()
                try:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                except Exception:
                    pass

            if ran_steps <= 0:
                dataset_stream.cleanup_fresh_eval_data(fresh_path)
                log(f"Round {round_num} stopped before step 1 (0 steps ran); skipping eval & fit update.")
                continue

            # Compute fast in-VRAM balanced Testing Loss (64 anchor + 32 brand-new rotating unseen tasks)
            update_status(
                status_path,
                state="evaluating",
                stage="evaluating_test",
                stageIndex=4,
                stageTotal=5,
                stageDetail=(
                    f"Round {round_num}: Evaluating {len(test_tensors)} balanced anchor + "
                    f"{fresh_count} brand-new unseen tasks (bs={eval_batch_size})..."
                ),
            )
            best_task_ref = metrics.get("bestTaskLosses") or metrics.get("liveTaskLosses") or {}
            try:
                anchor_summary, anchor_sec = evaluate_testing_loss(
                    model, test_tensors, pad_token_id=eval_pad_id, eval_batch_size=eval_batch_size,
                    category_weights=eval_cat_weights, ref_task_losses=best_task_ref,
                )
            except (torch.cuda.OutOfMemoryError, Exception) as eval_exc:
                if is_oom_error(eval_exc):
                    return _handle_cuda_oom(
                        "evaluating_test",
                        f"CUDA OOM during round {round_num} anchor eval ({type(eval_exc).__name__}); requesting VRAM profile step-down...",
                        status_path=status_path,
                    )
                raise

            fresh_summary: Optional[eval_metrics.EvalSummary] = None
            fresh_sec = 0.0
            try:
                if fresh_path is not None and fresh_path.is_file():
                    fresh_rows = load_jsonl_rows(fresh_path)
                    fresh_tensors = prepare_frozen_test_tensors(fresh_rows, tokenizer, eval_max_seq_len)
                    if fresh_tensors:
                        try:
                            fresh_summary, fresh_sec = evaluate_testing_loss(
                                model, fresh_tensors, pad_token_id=eval_pad_id,
                                eval_batch_size=eval_batch_size, category_weights=eval_cat_weights,
                            )
                        except (torch.cuda.OutOfMemoryError, Exception) as fresh_exc:
                            if is_oom_error(fresh_exc):
                                return _handle_cuda_oom(
                                    "evaluating_test",
                                    f"CUDA OOM during round {round_num} fresh eval ({type(fresh_exc).__name__}); requesting VRAM profile step-down...",
                                    status_path=status_path,
                                )
                            raise
            finally:
                freed_fresh = dataset_stream.cleanup_fresh_eval_data(fresh_path)
                if freed_fresh > 0:
                    metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_fresh / (1024**3)), 3)

            test_loss = anchor_summary.macro_loss
            test_sec = round(anchor_sec + fresh_sec, 1)
            fresh_loss_val = fresh_summary.macro_loss if fresh_summary is not None else None
            anchor_fresh_drift: Optional[float] = None
            if fresh_loss_val is not None:
                anchor_fresh_drift, drift_ema = eval_metrics.compute_anchor_fresh_drift(
                    test_loss,
                    fresh_loss_val,
                    prev_drift_ema=metrics.get("anchorFreshDriftEma"),
                )
                metrics["anchorFreshDrift"] = anchor_fresh_drift
                metrics["anchorFreshDriftEma"] = drift_ema
                metrics["freshTestingLoss"] = fresh_loss_val

            metrics["microTestingLoss"] = anchor_summary.micro_loss
            metrics["testingLossCi95"] = anchor_summary.paired_ci95 if anchor_summary.paired_ci95 is not None else anchor_summary.ci95
            metrics["testingLossPairedSe"] = anchor_summary.paired_se
            metrics["testingLossPairedZ"] = anchor_summary.paired_z
            metrics["testingLossCategories"] = anchor_summary.to_status_categories()

            test_loss_history.append(test_loss)
            if len(test_loss_history) > 120:
                del test_loss_history[:-120]
            test_step_indices.append(max(0, int(global_step) - 1))
            if len(test_step_indices) > 120:
                del test_step_indices[:-120]

            prev_best = float(metrics.get("bestTestingLoss") or 999.0)
            live_test = float(metrics.get("liveTestingLoss") or prev_best)
            worse_streak_fired = False
            restored_this_round = False

            fresh_str = f"{fresh_loss_val:.4f} (drift={anchor_fresh_drift:+.4f})" if (fresh_loss_val is not None and anchor_fresh_drift is not None) else "n/a"
            ci_disp = metrics["testingLossCi95"] or anchor_summary.ci95
            log(
                f"Round {round_num} eval ({test_sec:.1f}s = anchor {anchor_sec:.1f}s + fresh {fresh_sec:.1f}s): "
                f"macro={test_loss:.4f} (±{ci_disp:.4f}, micro={anchor_summary.micro_loss:.4f}, fresh={fresh_str}) "
                f"[{anchor_summary.category_compact_str()}]"
            )

            is_better, better_reason = eval_metrics.is_statistically_better(anchor_summary, prev_best)
            if is_better:
                cand_ver = best_candidate_version or next_candidate_version(adapters_dir, metrics=metrics, active_version=active_ver)
                save_best_peft(cand_ver)
                best_cpu_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                metrics["bestTestingLoss"] = test_loss
                metrics["bestTaskLosses"] = dict(anchor_summary.task_losses)
                metrics["improvedSincePromote"] = int(metrics.get("improvedSincePromote", 0)) + 1
                metrics["worseStreak"] = 0
                has_unpromoted_best = True
                log(
                    f"Round {round_num} IMPROVED Testing Loss: {prev_best:.4f} -> {test_loss:.4f} ({better_reason}, "
                    f"live={live_test:.4f}, improved_rounds={metrics['improvedSincePromote']}, freed={metrics['diskFreedGb']:.2f} GB)"
                )
            else:
                metrics["worseStreak"] = int(metrics.get("worseStreak", 0)) + 1
                log(
                    f"Round {round_num} Testing Loss did not beat best ({test_loss:.4f} vs best={prev_best:.4f}, "
                    f"{better_reason}, worse_streak={metrics['worseStreak']}/{max_worse_streak})"
                )
                if int(metrics["worseStreak"]) >= max_worse_streak:
                    worse_streak_fired = True
                    metrics["worseStreak"] = 0

            # Pure-Python fit detection & bounded auto-controller (sigma_floor respects measured paired SE)
            t_fit0 = time.perf_counter()
            tr_late, tr_mean = fit_control.compute_train_stats(round_losses)
            obs = fit_control.RoundObs(
                round=round_num,
                step_start=round_step_start,
                step_end=max(round_step_start, global_step - 1),
                steps_ran=ran_steps,
                steps_planned=steps_this_round,
                train_late=tr_late,
                train_mean=tr_mean,
                test_loss=test_loss,
                lr=base_lr,
                wd=weight_decay,
                round_steps=steps_this_round,
                reuse=gold_reuse_fraction,
                chunk_epochs=chunk_epochs,
                restored=prev_round_restored,
                is_baseline=False,
            )
            eff_sigma_floor = max(fit_cfg.sigma_floor, float(anchor_summary.paired_se or 0.0))
            round_fit_cfg = dc_replace(fit_cfg, sigma_floor=eff_sigma_floor) if eff_sigma_floor > fit_cfg.sigma_floor else fit_cfg
            fit_env, fit_verdict, fit_decision = fit_control.step_fit_envelope(
                fit_env, obs, worse_streak_fired, round_fit_cfg
            )
            fit_ms = (time.perf_counter() - t_fit0) * 1000.0

            if fit_cfg.mode == "act":
                if fit_decision.restore_best:
                    set_peft_model_state_dict(model, best_cpu_sd)
                    restored_this_round = True
                base_lr = float(fit_decision.levers["lr"])
                weight_decay = float(fit_decision.levers["wd"])
                round_steps = int(fit_decision.levers["round_steps"])
                gold_reuse_fraction = float(fit_decision.levers["reuse"])
            elif worse_streak_fired:
                set_peft_model_state_dict(model, best_cpu_sd)
                restored_this_round = True
                base_lr = max(min_lr, base_lr * lr_decay)
                log(f"Observe-mode overfit guard: restored best PEFT weights & decayed LR -> {base_lr:.2e}")
            prev_round_restored = restored_this_round

            gd_str = f"{fit_verdict.signals.gap_delta:+.3f}" if fit_verdict.signals.gap_delta is not None else "n/a"
            log(
                f"[fit] R{round_num} state={fit_verdict.state}"
                f"{'/' + fit_verdict.subtype if fit_verdict.subtype else ''} "
                f"conf={fit_verdict.confidence:.2f} gap_delta={gd_str} sigma={fit_verdict.signals.sigma:.4f} "
                f"phase={fit_env['controller'].phase} ({fit_ms:.1f}ms)"
            )
            if fit_decision.event is not None:
                log(f"[fit-control] {fit_decision.event.label()}")

            metrics["currentLr"] = base_lr
            metrics["currentWeightDecay"] = weight_decay
            metrics["currentRoundSteps"] = round_steps
            metrics["currentReuseFraction"] = gold_reuse_fraction
            metrics["lossHistory"] = list(loss_history)
            metrics["lossStepIndices"] = list(loss_step_indices)
            metrics["lossHistoryStartStep"] = loss_step_indices[0] if loss_step_indices else 0
            metrics["testingLossHistory"] = list(test_loss_history)
            metrics["testingLossStepIndices"] = list(test_step_indices)
            metrics["fit"] = fit_control.serialize_fit_envelope(fit_env)
            _atomic_write_json(metrics_path, metrics)
            try:
                _save_atomic_checkpoint(f"round_{round_num}_complete", batch_size, max_seq_len)
            except Exception as ck_exc:
                log(f"WARN: round {round_num} checkpoint save note: {ck_exc}")

            fit_status_payload = fit_control.build_status_payload(fit_env, fit_verdict, fit_cfg)
            update_status(
                status_path,
                method=training_method,
                datasets=selected_datasets,
                baseModelTag=base_model_tag,
                baseModelDigest=base_model_digest,
                grpoMeanReward=metrics.get("grpoMeanReward"),
                grpoPassRate=metrics.get("grpoPassRate"),
                grpoKlDivergence=metrics.get("grpoKlDivergence"),
                dpoRewardMargin=metrics.get("dpoRewardMargin"),
                dpoWinAccuracy=metrics.get("dpoWinAccuracy"),
                testingLoss=test_loss,
                evalLoss=test_loss,
                baseTestingLoss=metrics.get("baseTestingLoss"),
                bestTestingLoss=metrics.get("bestTestingLoss"),
                liveTestingLoss=metrics.get("liveTestingLoss"),
                microTestingLoss=metrics.get("microTestingLoss"),
                freshTestingLoss=metrics.get("freshTestingLoss"),
                testingLossCi95=metrics.get("testingLossCi95"),
                testingLossPairedSe=metrics.get("testingLossPairedSe"),
                testingLossPairedZ=metrics.get("testingLossPairedZ"),
                testingLossCategories=metrics.get("testingLossCategories") or {},
                auditTestingLoss=metrics.get("auditTestingLoss"),
                liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
                auditPairedSe=metrics.get("auditPairedSe"),
                auditPairedZ=metrics.get("auditPairedZ"),
                anchorFreshDrift=metrics.get("anchorFreshDrift"),
                anchorFreshDriftEma=metrics.get("anchorFreshDriftEma"),
                evalSchemaVersion=eval_schema_version,
                testingLossHistory=list(test_loss_history),
                testingLossStepIndices=list(test_step_indices),
                lossStepIndices=list(loss_step_indices),
                lossHistoryStartStep=loss_step_indices[0] if loss_step_indices else 0,
                consecutiveRejections=int(metrics.get("consecutiveRejections", 0) or 0),
                maxConsecutiveRejections=int(cfg.get("max_consecutive_rejections", 3)),
                loopHealth=("paused_rejections" if int(metrics.get("consecutiveRejections", 0) or 0) >= int(cfg.get("max_consecutive_rejections", 3)) else ("rejection_streak" if int(metrics.get("consecutiveRejections", 0) or 0) > 0 else "healthy")),
                globalStep=int(global_step),
                completedRounds=int(round_num),
                highestVersionNum=int(metrics.get("highestVersionNum", 0) or 0),
                candidateVersion=best_candidate_version or "",
                evalLossHistory=list(test_loss_history),
                improvedSincePromote=int(metrics.get("improvedSincePromote", 0)),
                diskFreedGb=round(float(metrics["diskFreedGb"]), 2),
                adapterVersion=best_candidate_version or active_ver,
                continuousEnabled=is_continuous_armed(cfg),
                stopRequested=is_stop_requested(cfg),
                learningRate=base_lr,
                weightDecay=weight_decay,
                roundSteps=round_steps,
                reuseFraction=gold_reuse_fraction,
                fit=fit_status_payload,
                fitTimeline=list(fit_env["timeline"]),
            )

            def _run_sealed_blind_audit_and_stage(trigger_label: str) -> bool:
                """Restore best_cpu_sd, run the 128-task sealed blind audit, and write pending-promotion.json only if it passes."""
                nonlocal has_unpromoted_best, best_candidate_dir, best_candidate_version
                if best_candidate_dir is None or best_candidate_version is None:
                    return False
                set_peft_model_state_dict(model, best_cpu_sd)
                audit_summary: Optional[eval_metrics.EvalSummary] = None
                if audit_tensors:
                    update_status(
                        status_path,
                        state="evaluating",
                        stage="evaluating_test",
                        stageIndex=4,
                        stageTotal=5,
                        stageDetail=f"Running 128-task Sealed Blind Audit before promotion ({best_candidate_version})...",
                    )
                    audit_summary, a_sec = evaluate_testing_loss(
                        model,
                        audit_tensors,
                        pad_token_id=eval_pad_id,
                        eval_batch_size=eval_batch_size,
                        category_weights=eval_cat_weights,
                        ref_task_losses=metrics.get("liveAuditTaskLosses") or {},
                    )
                    live_audit_val = metrics.get("liveAuditTestingLoss")
                    if audit_summary.task_count <= 0 or not _is_finite(audit_summary.macro_loss):
                        regressed = True
                        audit_reason = f"audit_eval_invalid (task_count={audit_summary.task_count}, loss={audit_summary.macro_loss})"
                    else:
                        regressed, audit_reason = eval_metrics.is_audit_regressed(audit_summary, live_audit_val)
                    metrics["auditTestingLoss"] = audit_summary.macro_loss if _is_finite(audit_summary.macro_loss) else None
                    metrics["auditPairedSe"] = audit_summary.paired_se
                    metrics["auditPairedZ"] = audit_summary.paired_z
                    _atomic_write_json(metrics_path, metrics)
                    update_status(
                        status_path,
                        auditTestingLoss=metrics["auditTestingLoss"],
                        liveAuditTestingLoss=live_audit_val,
                        auditPairedSe=audit_summary.paired_se,
                        auditPairedZ=audit_summary.paired_z,
                    )
                    if regressed:
                        log(
                            f"[audit-guard] BLOCKED {trigger_label} promotion of {best_candidate_version}: {audit_reason} "
                            f"(audit={audit_summary.macro_loss:.4f} vs live_audit={live_audit_val}) "
                            f"[{audit_summary.category_compact_str()}]"
                        )
                        if best_candidate_dir.is_dir() and not (best_candidate_dir / "promoted.ok").is_file():
                            _, q_freed = adapter_state.quarantine_rejected_adapter(
                                adapters_dir,
                                str(best_candidate_version),
                                {
                                    "stage": "sealed_blind_audit",
                                    "reason": audit_reason,
                                    "auditLoss": audit_summary.macro_loss,
                                    "liveAuditLoss": live_audit_val,
                                    "auditPairedZ": audit_summary.paired_z,
                                },
                                keep_rejected_count=int(cfg.get("keep_rejected_count", 2)),
                            )
                            metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + q_freed, 3)
                        best_candidate_dir = None
                        best_candidate_version = None
                        has_unpromoted_best = False
                        metrics["improvedSincePromote"] = 0
                        _atomic_write_json(metrics_path, metrics)
                        return False
                    log(
                        f"[audit-guard] PASSED 128-task Blind Audit ({a_sec:.1f}s): "
                        f"audit={audit_summary.macro_loss:.4f} vs live_audit={live_audit_val} ({audit_reason}) "
                        f"[{audit_summary.category_compact_str()}]"
                    )

                _atomic_write_json(
                    pending_path,
                    {
                        "version": best_candidate_version,
                        "testingLoss": float(metrics.get("bestTestingLoss") or 0.0),
                        "round": round_num,
                        "peftDir": str(best_candidate_dir / "peft"),
                        "auditLoss": audit_summary.macro_loss if audit_summary is not None else None,
                        "liveAuditLoss": metrics.get("liveAuditTestingLoss"),
                        "auditPairedSe": audit_summary.paired_se if audit_summary is not None else None,
                        "auditPairedZ": audit_summary.paired_z if audit_summary is not None else None,
                        "valTaskLosses": metrics.get("bestTaskLosses") or {},
                        "auditTaskLosses": audit_summary.task_losses if audit_summary is not None else {},
                    },
                )
                return True

            # Decide smart-batched promotion or stop finalization
            best_test = float(metrics["bestTestingLoss"]) if metrics.get("bestTestingLoss") is not None else live_test
            improved_cnt = int(metrics.get("improvedSincePromote", 0))
            should_promote_batch = (
                has_unpromoted_best
                and (round_counter_session >= min_rounds_before_promote)
                and (((live_test - best_test) >= promo_delta) or (improved_cnt >= promo_max_rounds))
            )

            if is_stop_requested(cfg):
                if is_schedule_window_closed(cfg) or is_window_end_epoch_reached(window_end_epoch) or is_pause_for_query_requested(cfg):
                    ckpt_save_dir = checkpoints_dir / "latest_schedule_checkpoint"
                    try:
                        ckpt_save_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(ckpt_save_dir))
                        tokenizer.save_pretrained(str(ckpt_save_dir))
                        save_checkpoint_meta(
                            state_dir,
                            {
                                "round": round_num,
                                "globalStep": global_step,
                                "method": training_method,
                                "baseModelTag": base_model_tag,
                                "baseModelDigest": base_model_digest,
                                "batchSize": int(batch_size),
                                "maxSeqLen": int(max_seq_len),
                                "gradAccum": int(max(1, 8 // max(1, batch_size))),
                                "learningRate": float(base_lr),
                                "checkpointDir": str(ckpt_save_dir),
                                "reason": "window_closed_or_pause",
                            },
                        )
                        _atomic_write_json(metrics_path, metrics)
                        log(
                            f"Schedule window ended / pause requested; "
                            f"saved checkpoint to {ckpt_save_dir} and releasing VRAM to restore inference engine."
                        )
                    except Exception as ckpt_exc:
                        log(f"WARN: failed to save schedule checkpoint ({ckpt_exc}); continuing graceful stop.")
                if has_unpromoted_best and best_candidate_dir is not None:
                    log(
                        f"Stop requested with unpromoted best improvement ({best_candidate_version}: "
                        f"testingLoss {live_test:.4f} -> {best_test:.4f}); running Sealed Blind Audit before promotion."
                    )
                    if _run_sealed_blind_audit_and_stage("stop"):
                        return EXIT_PROMOTE_AND_STOP
                    return EXIT_CLEAN_STOP
                log("Stop requested cleanly; no pending unpromoted improvement.")
                return EXIT_CLEAN_STOP

            if should_promote_batch and best_candidate_dir is not None:
                log(
                    f"Smart promotion threshold reached ({best_candidate_version}: "
                    f"live={live_test:.4f} -> best={best_test:.4f}, improved_rounds={improved_cnt}); "
                    f"running 128-task Sealed Blind Audit..."
                )
                if _run_sealed_blind_audit_and_stage("batch"):
                    log("Blind Audit passed; exiting code 42 to free 100% VRAM and promote to Ollama.")
                    return EXIT_PROMOTE_AND_CONTINUE
                # Blind Audit blocked promotion (exam overfitting guard): keep training cleanly!

        if has_unpromoted_best and best_candidate_dir is not None and (args.max_rounds <= 0 or is_stop_requested(cfg) or getattr(args, "stage_on_exit", False)):
            if _run_sealed_blind_audit_and_stage("exit"):
                return EXIT_PROMOTE_AND_STOP if (is_stop_requested(cfg) or getattr(args, "stage_on_exit", False)) else EXIT_PROMOTE_AND_CONTINUE
        return EXIT_CLEAN_STOP
    except (torch.cuda.OutOfMemoryError, RuntimeError) as loop_exc:
        if is_oom_error(loop_exc):
            return _handle_cuda_oom(
                "train_lora",
                f"CUDA OOM in training/evaluation loop ({type(loop_exc).__name__}); requesting VRAM profile step-down...",
                status_path=status_path,
            )
        raise
    finally:
        # Clean up any unused prefetched round bundle & thread pool
        if prefetch_future is not None:
            try:
                if prefetch_future.done():
                    pf_path, _, _, pf_fresh_path, _ = prefetch_future.result(timeout=1.0)
                    dataset_stream.cleanup_round_data(pf_path, cfg)
                    dataset_stream.cleanup_fresh_eval_data(pf_fresh_path)
                else:
                    prefetch_future.cancel()
            except Exception:
                pass
        if prefetch_pool is not None:
            try:
                prefetch_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        # Ensure clean memory & GPU release before returning to supervisor
        try:
            dataset_stream.cleanup_round_data(None, cfg)
        except Exception:
            pass
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Persistent in-VRAM continuous multi-method trainer (SFT/GRPO/DPO)")
    p.add_argument("--config", default=str(_default_training_dir() / "config.json"))
    p.add_argument("--max-rounds", type=int, default=0, help="Optional cap for bounded testing (0 = infinite)")
    p.add_argument("--profile-index", type=int, default=0, help="Starting index into gpu_saturation_profiles")
    p.add_argument("--stage-on-exit", action="store_true", help="Stage unpromoted best candidate for export/eval when --max-rounds exits")
    p.add_argument("--window-end-epoch", type=float, default=0.0, help="Unix epoch seconds when the scheduled training window closes")
    p.add_argument("--coordinator-url", default=None, help="Rust :11438 cluster coordinator URL (default env OFLO_CLUSTER_COORDINATOR_URL)")
    p.add_argument("--cluster-token", default=None, help="Cluster Bearer token (default env OFLO_CLUSTER_TOKEN)")
    p.add_argument("--node-id", default=None, help="Server nodeId for cluster rounds")
    return p


def main() -> int:
    args = build_parser().parse_args()
    return run_continuous(args)


if __name__ == "__main__":
    raise SystemExit(main())
