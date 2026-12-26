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
import ctypes
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace as dc_replace
import faulthandler
import gc
import importlib
import inspect
import ipaddress
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import time
import urllib.parse
import uuid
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
import dataset_cursor
import dataset_packs
import dataset_stream
import eval_metrics
import export_adapter
import fit_control
import grpo_rewards
import method_runners
import pipeline_parallel_runner
from status_writer import normalize_dataset_ids, read_status, update_status

try:
    import wire_codec  # type: ignore
except ImportError:
    wire_codec = None  # type: ignore

try:
    import async_diloco_merge  # type: ignore
except ImportError:
    async_diloco_merge = None  # type: ignore


def _get_wire_codec() -> Any:
    """Resolve `wire_codec` defensively (supports parallel module creation during staging)."""
    global wire_codec
    if wire_codec is None:
        try:
            wire_codec = importlib.import_module("wire_codec")
        except Exception:
            return None
    return wire_codec


def _get_async_diloco_merge() -> Any:
    """Resolve `async_diloco_merge` defensively (supports parallel module creation during staging)."""
    global async_diloco_merge
    if async_diloco_merge is None:
        try:
            async_diloco_merge = importlib.import_module("async_diloco_merge")
        except Exception:
            return None
    return async_diloco_merge


def _clone_weights_cpu_light(weights: Mapping[str, Any]) -> Dict[str, Any]:
    """Detach and copy tensor state onto CPU without retaining autograd graphs."""
    out: Dict[str, Any] = {}
    torch_mod = sys.modules.get("torch")
    for k, v in weights.items():
        if torch_mod is not None and isinstance(v, torch_mod.Tensor):
            t = v.detach().cpu()
            if t.is_floating_point() and t.dtype not in (torch_mod.bfloat16, torch_mod.float16, torch_mod.float32):
                t = t.to(dtype=torch_mod.float32)
            out[str(k)] = t.clone()
        elif hasattr(v, "copy") and callable(v.copy):
            out[str(k)] = v.copy()
        elif isinstance(v, list):
            out[str(k)] = json.loads(json.dumps(v))
        else:
            out[str(k)] = v
    return out


class _FallbackAnchorCheckpointRing:
    """Minimal LRU anchor ring used only if `async_diloco_merge` is not yet importable."""

    def __init__(self, max_entries: int = 4) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: Dict[int, Dict[str, Any]] = {}
        self._order: List[int] = []

    def put(
        self,
        round_num: int,
        raw_sha256: str,
        weights: Mapping[str, Any],
        *,
        disk_path: Optional[Path] = None,
    ) -> None:
        r = int(round_num)
        self._entries[r] = {
            "round_num": r,
            "raw_sha256": str(raw_sha256 or "").strip().lower(),
            "weights": _clone_weights_cpu_light(weights),
            "disk_path": Path(disk_path) if disk_path is not None else None,
        }
        if r in self._order:
            self._order.remove(r)
        self._order.append(r)
        while len(self._order) > self.max_entries:
            evicted = self._order.pop(0)
            self._entries.pop(evicted, None)

    def get(self, round_num: int) -> Optional[Dict[str, Any]]:
        return self._entries.get(int(round_num))

    def get_weights(self, round_num: int) -> Optional[Dict[str, Any]]:
        ent = self._entries.get(int(round_num))
        return dict(ent["weights"]) if ent is not None else None

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()

    def record_rollback(self, round_num: int, raw_sha256: str = "", weights: Optional[Mapping[str, Any]] = None) -> None:
        self.clear()
        if weights is not None:
            self.put(round_num, raw_sha256, weights)

    def __len__(self) -> int:
        return len(self._entries)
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


def resolve_active_model_from_oflo_config(
    cfg: Optional[Mapping[str, Any]] = None,
    training_root: Optional[Path] = None,
    *,
    include_user_defaults: bool = True,
) -> Tuple[str, str]:
    """Read activeModel.(tag, digest) from oflo-config.json when missing in training config.json."""
    conf = cfg if isinstance(cfg, Mapping) else {}
    candidates: List[Path] = []
    for explicit_key in ("oflo_config_path", "ofloConfigPath"):
        raw = str(conf.get(explicit_key) or "").strip()
        if raw:
            candidates.append(Path(raw))
    env_cfg = str(os.environ.get("OFLO_CONFIG_PATH") or "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg))
    for env_dir_key in ("OFLO_STATE_DIR", "LOCAL_AIDE_STATE_DIR"):
        raw_dir = str(os.environ.get(env_dir_key) or "").strip()
        if raw_dir:
            candidates.append(Path(raw_dir) / "oflo-config.json")
    if training_root is not None:
        tr = Path(training_root)
        candidates.append(tr / "state" / "oflo-config.json")
        candidates.append(tr.parent / "state" / "oflo-config.json")
    if include_user_defaults:
        candidates.append(Path.home() / "local-aide" / "state" / "oflo-config.json")
        candidates.append(Path.home() / "oflo" / "state" / "oflo-config.json")
        local_app = str(os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            candidates.append(Path(local_app) / "Oflo" / "state" / "oflo-config.json")

    seen: set[str] = set()
    for p in candidates:
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, Mapping):
            continue
        active_obj = data.get("activeModel") or data.get("active_model")
        tag = ""
        digest = ""
        if isinstance(active_obj, Mapping):
            tag = str(active_obj.get("tag") or active_obj.get("baseModelTag") or "").strip()
            digest = str(active_obj.get("digest") or active_obj.get("baseModelDigest") or "").strip()
        if not tag:
            tag = str(data.get("baseModelTag") or data.get("activeModelTag") or "").strip()
        if not digest:
            digest = str(data.get("baseModelDigest") or data.get("activeModelDigest") or "").strip()
        if tag or digest:
            return tag, digest
    return "", ""


def ensure_holdout_rows(
    train_rows: Sequence[Dict[str, Any]],
    holdout_rows: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    ratio: float = 0.10,
    min_rows: int = 4,
    max_rows: int = 32,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Guarantee a non-empty holdout slice (10%, min 4, max 32 rows) when holdout_rows is empty."""
    t_list = list(train_rows)
    h_list = list(holdout_rows) if holdout_rows else []
    if h_list or not t_list:
        return t_list, h_list
    n = len(t_list)
    if n == 1:
        return [t_list[0]], [t_list[0]]
    desired = max(int(min_rows), min(int(max_rows), int(round(n * float(ratio)))))
    n_holdout = min(desired, n - 1) if n > int(min_rows) else max(1, n - 1)
    step = float(n) / float(n_holdout)
    holdout_idx = {min(n - 1, int(i * step)) for i in range(n_holdout)}
    while len(holdout_idx) < n_holdout:
        for cand in range(n - 1, -1, -1):
            if cand not in holdout_idx:
                holdout_idx.add(cand)
                break
    out_holdout = [t_list[i] for i in range(n) if i in holdout_idx]
    out_train = [t_list[i] for i in range(n) if i not in holdout_idx]
    return out_train, out_holdout


def build_session_status_fields(
    fields: Mapping[str, Any],
    *,
    candidate_version: str,
    active_version: str,
    highest_version_num: int = 0,
    latest_eval_loss: Optional[float] = None,
    eval_loss_history: Optional[Sequence[float]] = None,
    testing_loss_step_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Enforce monotonic adapterVersion & non-null lockstep evalLoss/testingLossHistory on every status write."""
    out: Dict[str, Any] = dict(fields)
    cand = str(candidate_version or "").strip()
    act = str(active_version or "").strip()
    if cand:
        out["adapterVersion"] = cand
        out["candidateVersion"] = cand
    elif not str(out.get("adapterVersion") or "").strip() and act:
        out["adapterVersion"] = act
    if act:
        out["activeVersion"] = act
    if int(highest_version_num or 0) > 0:
        out["highestVersionNum"] = max(int(highest_version_num), int(out.get("highestVersionNum", 0) or 0))

    raw_hist = out.get("testingLossHistory")
    if not isinstance(raw_hist, (list, tuple)) or not raw_hist:
        raw_hist = out.get("evalLossHistory")
    if not isinstance(raw_hist, (list, tuple)) or not raw_hist:
        raw_hist = list(eval_loss_history or [])
    canon_hist = [float(x) for x in raw_hist if _is_finite(x)]

    raw_steps = out.get("testingLossStepIndices")
    if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
        raw_steps = list(testing_loss_step_indices or [])
    canon_steps = [int(x) for x in raw_steps if x is not None and not isinstance(x, bool)]

    if canon_hist:
        out["testingLossHistory"] = list(canon_hist)
        out["evalLossHistory"] = list(canon_hist)
        if len(canon_steps) == len(canon_hist):
            out["testingLossStepIndices"] = list(canon_steps)
        elif not canon_steps:
            out["testingLossStepIndices"] = list(range(len(canon_hist)))
    else:
        # Never overwrite an existing non-empty history on disk with [] when we don't have one yet.
        for empty_key in ("testingLossHistory", "evalLossHistory", "testingLossStepIndices"):
            if empty_key in out and not out[empty_key]:
                out.pop(empty_key, None)

    eff_eval: Optional[float] = None
    if _is_finite(out.get("evalLoss")):
        eff_eval = float(out["evalLoss"])
    elif _is_finite(out.get("testingLoss")):
        eff_eval = float(out["testingLoss"])
    elif _is_finite(latest_eval_loss):
        eff_eval = float(latest_eval_loss)  # type: ignore[arg-type]
    elif canon_hist:
        eff_eval = float(canon_hist[-1])

    if eff_eval is not None:
        out["evalLoss"] = eff_eval
        out["testingLoss"] = eff_eval
    else:
        # Never overwrite an existing non-null evalLoss on disk with None.
        if "evalLoss" in out and not _is_finite(out["evalLoss"]):
            out.pop("evalLoss", None)
        if "testingLoss" in out and not _is_finite(out["testingLoss"]):
            out.pop("testingLoss", None)
    return out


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
    if not base_model_digest or not base_model_tag:
        oflo_tag, oflo_digest = resolve_active_model_from_oflo_config(cfg, training_root=root)
        if not base_model_tag and oflo_tag:
            base_model_tag = oflo_tag
        if not base_model_digest and oflo_digest:
            base_model_digest = oflo_digest
    scoped_cfg = dict(cfg)
    if base_model_digest and not scoped_cfg.get("baseModelDigest") and not scoped_cfg.get("base_model_digest"):
        scoped_cfg["baseModelDigest"] = base_model_digest
    scoped = method_runners.resolve_digest_scoped_paths(scoped_cfg, root)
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


def apply_fresh_session_reset_if_needed(
    metrics: Dict[str, Any],
    *,
    state_dir: Path,
    metrics_path: Path,
    is_fresh_session: bool,
    requested_session_id: str,
) -> bool:
    """Reset session-scoped state and unlink checkpoint_meta.json when starting a fresh session."""
    prev_sid = str(metrics.get("trainingSessionId") or "").strip()
    should_reset = bool(is_fresh_session) and (
        not requested_session_id
        or prev_sid != requested_session_id
        or int(metrics.get("round") or 0) == 0
    )
    if not should_reset:
        return False
    checkpoint_meta_path(state_dir).unlink(missing_ok=True)
    metrics["round"] = 0
    metrics["globalStep"] = 0
    metrics["lossHistory"] = []
    metrics["lossStepIndices"] = []
    metrics["lossHistoryStartStep"] = 0
    metrics["testingLossHistory"] = []
    metrics["testingLossStepIndices"] = []
    metrics["improvedSincePromote"] = 0
    metrics["worseStreak"] = 0
    metrics["startLoss"] = None
    metrics["bestTrainLoss"] = None
    metrics["liveTestingLoss"] = None
    metrics["bestTestingLoss"] = None
    metrics["trainingSessionId"] = requested_session_id or str(uuid.uuid4())
    metrics["runOrigin"] = "new"
    _atomic_write_json(metrics_path, metrics)
    return True


def append_eval_point(
    test_loss_history: List[float],
    test_step_indices: List[int],
    loss_val: float,
    step_idx: int,
    *,
    replace_if_same_step: bool = True,
    max_points: int = 120,
) -> None:
    """Append an eval loss point, replacing tail duplicates at the same step or baseline value."""
    if not _is_finite(loss_val):
        return
    fval = float(loss_val)
    sidx = max(0, int(step_idx))
    if replace_if_same_step and test_loss_history:
        same_step = bool(test_step_indices and test_step_indices[-1] == sidx)
        same_baseline_dup = bool(
            (sidx == 0 or not test_step_indices)
            and abs(float(test_loss_history[-1]) - fval) < 1e-6
        )
        if same_step or same_baseline_dup:
            test_loss_history[-1] = fval
            if test_step_indices:
                test_step_indices[-1] = sidx
            else:
                test_step_indices.append(sidx)
            return
    test_loss_history.append(fval)
    test_step_indices.append(sidx)
    if len(test_loss_history) > max_points:
        del test_loss_history[:-max_points]
    if len(test_step_indices) > max_points:
        del test_step_indices[:-max_points]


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


def _handle_cuda_oom(
    stage: str,
    detail: str,
    status_path: Optional[Path] = None,
    *,
    adapter_version: Optional[str] = None,
    active_version: Optional[str] = None,
) -> int:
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
            oom_fields: Dict[str, Any] = {
                "stage": stage,
                "stageDetail": detail,
            }
            if adapter_version:
                oom_fields["adapterVersion"] = str(adapter_version)
                oom_fields["candidateVersion"] = str(adapter_version)
            if active_version:
                oom_fields["activeVersion"] = str(active_version)
            update_status(status_path, **oom_fields)
        except Exception:
            pass
    return EXIT_OOM_STEPDOWN


def next_candidate_version(
    adapters_dir: Path,
    metrics: Optional[Dict[str, Any]] = None,
    active_version: str = "base",
) -> str:
    """Allocate a strictly monotonic candidate version compatible with adapter_state.next_candidate_version."""
    fn = adapter_state.next_candidate_version
    prev_hi = int(metrics.get("highestVersionNum", 0) or 0) if metrics is not None else 0
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kw: Dict[str, Any] = {}
        if has_var_kw or "metrics" in params:
            kw["metrics"] = metrics
        if has_var_kw or "active_version" in params:
            kw["active_version"] = active_version
        cand = fn(adapters_dir, **kw)
    except TypeError:
        cand = fn(adapters_dir, active_version=active_version)
    vnum = adapter_state.parse_version_num(str(cand))
    if metrics is not None:
        if vnum <= prev_hi:
            vnum = prev_hi + 1
            cand = f"v{vnum}"
        metrics["highestVersionNum"] = max(vnum, int(metrics.get("highestVersionNum", 0) or 0))
    return str(cand)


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
    pp_coord: Optional[Any] = None,
) -> Tuple[eval_metrics.EvalSummary, float]:
    import torch

    if not test_tensors:
        return (
            eval_metrics.summarize_eval([], category_weights=category_weights, ref_task_losses=ref_task_losses),
            0.0,
        )

    t0 = time.time()
    sorted_tensors = sorted(test_tensors, key=lambda item: int(item[2].size(1)))

    # Pipeline Stage-0 mode: route forward-only eval across all stages via PipelineStage0Coordinator.
    if pp_coord is not None:
        was_training = bool(getattr(model, "training", False))
        try:
            if hasattr(model, "eval"):
                model.eval()
        except Exception:
            pass
        task_results_pp: List[eval_metrics.TaskEvalResult] = []
        chunk_mbs: List[Dict[str, Any]] = []
        chunk_meta: List[Tuple[str, str, int]] = []
        eval_chunk_size = max(1, min(16, int(eval_batch_size) * 4 if int(eval_batch_size) > 0 else 8))

        def _flush_pp_chunk() -> None:
            if not chunk_mbs:
                return
            losses_out = pp_coord.run_eval_batches(chunk_mbs)
            for (tid_c, cat_c, v_toks), mean_l in zip(chunk_meta, losses_out or []):
                if v_toks > 0 and _is_finite(mean_l):
                    task_results_pp.append(
                        eval_metrics.TaskEvalResult(
                            task_id=tid_c,
                            category=cat_c,
                            nll_sum=float(mean_l) * float(v_toks),
                            token_count=v_toks,
                        )
                    )
            chunk_mbs.clear()
            chunk_meta.clear()

        try:
            for tid, cat, inp, lbl in sorted_tensors:
                if int(inp.size(1)) < 2 or int(lbl.size(1)) < 2:
                    continue
                valid_toks = int((lbl[:, 1:] != -100).sum().item())
                if valid_toks <= 0:
                    continue
                chunk_mbs.append(
                    {
                        "input_ids": inp,
                        "attention_mask": torch.ones_like(inp),
                        "labels": lbl,
                    }
                )
                chunk_meta.append((tid, cat, valid_toks))
                if len(chunk_mbs) >= eval_chunk_size:
                    _flush_pp_chunk()
            _flush_pp_chunk()
        finally:
            if was_training:
                try:
                    model.train()
                except Exception:
                    pass
            gc.collect()
            try:
                if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        summary_pp = eval_metrics.summarize_eval(
            task_results_pp,
            category_weights=category_weights,
            ref_task_losses=ref_task_losses,
        )
        return summary_pp, round(time.time() - t0, 1)

    was_training = bool(getattr(model, "training", False))
    cuda_avail = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    default_dev = torch.device("cuda:0") if cuda_avail else torch.device("cpu")
    first_param_dev = next((p.device for p in model.parameters()), None)
    cuda_param_dev = next((p.device for p in model.parameters() if getattr(p.device, "type", "") == "cuda"), None)
    device = cuda_param_dev if cuda_param_dev is not None else (first_param_dev if first_param_dev is not None else default_dev)
    amp_dtype = resolve_amp_dtype(torch) if getattr(device, "type", "") == "cuda" else None
    model.eval()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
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
                    valid_mask = shift_labels != -100
                    flat_mask = valid_mask.view(-1)
                    row_toks = valid_mask.sum(dim=1).detach().cpu().tolist()
                    if any(int(tc) > 0 for tc in row_toks):
                        active_logits = shift_logits.view(-1, shift_logits.size(-1))[flat_mask].float()
                        active_labels = shift_labels.view(-1)[flat_mask]
                        active_losses = loss_fct(active_logits, active_labels)
                        tok_losses = torch.zeros(
                            flat_mask.shape,
                            dtype=active_losses.dtype,
                            device=active_losses.device,
                        )
                        tok_losses[flat_mask] = active_losses
                        row_nlls = tok_losses.view(shift_labels.shape).sum(dim=1).detach().cpu().tolist()
                    else:
                        row_nlls = [0.0] * int(shift_labels.size(0))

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


def compute_proportional_node_steps(
    total_round_steps: int,
    node_shard_rows: int,
    total_round_rows: int,
    *,
    batch_size: int = 1,
    grad_accum: int = 8,
    server_profile: Optional[Mapping[str, Any]] = None,
    is_solo: bool = False,
) -> int:
    """Scale per-node training steps proportionally to shard share when 2+ GPUs train in parallel.

    Ensures both GPUs finish their shard of the round in parallel (cutting wall-clock time
    roughly in half on 2 GPUs) while keeping full solo steps unchanged when `is_solo=True`.
    """
    base_steps = max(1, int(total_round_steps))
    if is_solo:
        return base_steps

    sp = dict(server_profile or {})
    raw_assigned = sp.get("assignedSteps")
    if raw_assigned is None:
        raw_assigned = sp.get("assigned_steps")
    if raw_assigned is not None:
        try:
            assigned_val = int(raw_assigned)
            if assigned_val > 0:
                return assigned_val
        except (TypeError, ValueError):
            pass

    total_rows = max(1, int(total_round_rows))
    shard_rows = max(1, int(node_shard_rows))
    shard_ratio = max(0.05, min(1.0, float(shard_rows) / float(total_rows)))

    explicit_sp_steps = sp.get("syncEverySteps") or sp.get("steps")

    if shard_ratio < 0.99:
        scaled = max(2, int(round(base_steps * shard_ratio)))
        # Also respect explicit smaller server_profile step cap if coordinator assigned one
        if explicit_sp_steps is not None and int(explicit_sp_steps) > 0:
            sp_val = int(explicit_sp_steps)
            if sp_val < base_steps:
                return max(2, min(scaled, sp_val))
        return scaled

    if explicit_sp_steps is not None and int(explicit_sp_steps) > 0:
        return max(1, int(explicit_sp_steps))
    # Fallback when shard was not split locally: estimate from effective batch size
    eff_step_rows = max(1, int(batch_size) * int(grad_accum))
    est_steps = max(2, int(round(shard_rows / eff_step_rows)))
    return min(base_steps, est_steps)


def compute_cluster_round_metrics(
    *,
    total_samples: int,
    round_wall_sec: float,
    local_samples: int,
    local_train_sec: float,
    avg_seq_tokens: float,
    node_metrics: Optional[Sequence[Mapping[str, Any]]] = None,
    solo_baseline_samples_per_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute real measured cluster throughput (samples/sec, tokens/sec, speedup vs solo baseline)."""
    wall_s = max(1e-3, float(round_wall_sec))
    tot_samples = max(1, int(total_samples))
    cluster_sps = round(float(tot_samples) / wall_s, 4)

    eff_avg_tok = max(256.0, float(avg_seq_tokens or 0.0))
    total_tokens = 0.0
    if node_metrics:
        for nm in node_metrics:
            n_samples = max(0, int(nm.get("sampleCount") or 0))
            n_tps = nm.get("tokensPerSec")
            n_steps = float(nm.get("stepsCompleted") or 0.0)
            n_sps_steps = float(nm.get("stepsPerSec") or 0.0)
            if n_tps is not None and float(n_tps) > 0.0 and n_steps > 0.0 and n_sps_steps > 0.0:
                node_elapsed = n_steps / n_sps_steps
                total_tokens += float(n_tps) * node_elapsed
            else:
                total_tokens += float(n_samples) * eff_avg_tok
    if total_tokens <= 0.0:
        total_tokens = float(tot_samples) * eff_avg_tok
    cluster_tps = round(total_tokens / wall_s, 1)

    if solo_baseline_samples_per_sec is not None and float(solo_baseline_samples_per_sec) > 0.0:
        solo_base = float(solo_baseline_samples_per_sec)
    else:
        solo_base = float(max(1, int(local_samples))) / max(1e-3, float(local_train_sec))
    speedup = round(cluster_sps / max(1e-6, solo_base), 3) if solo_base > 0.0 else 1.0

    return {
        "clusterSamplesPerSec": cluster_sps,
        "clusterTokensPerSec": cluster_tps,
        "soloBaselineSamplesPerSec": round(solo_base, 4),
        "clusterSpeedupRatio": speedup,
        "totalSamplesAcrossNodes": tot_samples,
        "roundWallSec": round(wall_s, 3),
    }


def compute_monotonic_speedup_telemetry(
    *,
    baseline_stack_sps: Optional[float],
    current_stack_sps: Optional[float],
    solo_baseline_sps: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute Invariant #0 monotonic speedup fields (`baselineStackSps`, `currentStackSps`, `monotonicSpeedupPct`)."""
    base_val: Optional[float] = None
    for cand in (baseline_stack_sps, solo_baseline_sps):
        if _is_finite(cand) and float(cand) > 0.0:  # type: ignore[arg-type]
            base_val = round(float(cand), 4)  # type: ignore[arg-type]
            break
    cur_val: Optional[float] = None
    if _is_finite(current_stack_sps) and float(current_stack_sps) > 0.0:  # type: ignore[arg-type]
        cur_val = round(float(current_stack_sps), 4)  # type: ignore[arg-type]
    pct_val: Optional[float] = None
    if base_val is not None and base_val > 0.0 and cur_val is not None and cur_val > 0.0:
        pct_val = round(((cur_val - base_val) / base_val) * 100.0, 2)
    return {
        "baselineStackSps": base_val,
        "currentStackSps": cur_val,
        "monotonicSpeedupPct": pct_val,
    }


HEALTHY_BARRIER_WORKER_PHASES = frozenset(
    {
        "probing",
        "syncing_scripts",
        "provisioning_venv",
        "syncing_model",
        "ready",
        "pulling_shard",
        "training",
        "uploading_delta",
    }
)
UNHEALTHY_BARRIER_WORKER_PHASES = frozenset(
    {
        "error",
        "idle",
        "draining",
        "offline_solo",
    }
)
ROUND1_COLD_BARRIER_MAX_WAIT_SEC = 660.0
DEFAULT_BARRIER_MAX_WAIT_SEC = 180.0
DEFAULT_UNHEALTHY_DROP_SEC = 10.0
COLD_BOOT_PHASE_GRACE_SEC = 45.0
MAX_ROUND_HISTORY = 50
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def _set_windows_keep_awake(enabled: bool) -> bool:
    if os.name != "nt":
        return False
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if enabled else _ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return True
    except Exception:
        return False


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


DEFAULT_PIPELINE_MASTER_PORT = 29500


def clamp_batch_size_for_vram_headroom(
    batch_size: int,
    grad_accum: int,
    free_mb: float,
    total_mb: float,
    *,
    target_eff_batch: int = 8,
    min_free_mb_for_bs2: float = 4096.0,
    max_used_ratio_for_bs2: float = 0.80,
) -> Tuple[int, int, Optional[str]]:
    """Hardware-agnostic guard preventing Windows WDDM silent VRAM paging to Shared System Memory.

    When `batch_size >= 2` and post-load free VRAM is below `min_free_mb_for_bs2` (4 GiB) or
    utilization exceeds `max_used_ratio_for_bs2` (80%), clamps `batch_size` to 1 and scales
    `grad_accum` in-place to preserve `target_eff_batch` with zero model reload.
    """
    bs = max(1, int(batch_size))
    ga = max(1, int(grad_accum))
    eff_target = max(1, int(target_eff_batch))
    free = max(0.0, float(free_mb))
    total = max(0.0, float(total_mb))
    used = max(0.0, total - free) if total > 0.0 else 0.0
    used_ratio = (used / total) if total > 0.0 else 0.0

    if bs >= 2 and (free < float(min_free_mb_for_bs2) or (total > 0.0 and used_ratio > float(max_used_ratio_for_bs2))):
        new_bs = 1
        new_ga = max(ga, eff_target)
        reason = (
            f"Avoiding Windows WDDM silent VRAM paging: measured free={free:.0f} MiB / "
            f"total={total:.0f} MiB (used={used:.0f} MiB, {used_ratio * 100.0:.1f}%); "
            f"clamping batch_size {bs}x{ga} -> {new_bs}x{new_ga} in-place (zero model reload)."
        )
        return new_bs, new_ga, reason
    return bs, ga, None


def _is_non_loopback_ip(ip: Any) -> bool:
    raw = str(ip or "").strip()
    if not raw:
        return False
    low = raw.lower()
    if low in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
        return False
    try:
        addr = ipaddress.ip_address(raw)
        return not (addr.is_loopback or addr.is_unspecified)
    except ValueError:
        return True


def _is_direct_ethernet_ip(ip: Any) -> bool:
    raw = str(ip or "").strip()
    return raw.startswith("192.168.137.") or raw.startswith("169.254.")


def _resolve_pipeline_master_port(cfg: Optional[Mapping[str, Any]] = None) -> int:
    env_raw = str(os.environ.get("OFLO_PIPELINE_MASTER_PORT") or "").strip()
    if env_raw:
        try:
            port = int(env_raw)
            if 1024 <= port <= 65535:
                return port
        except ValueError:
            pass
    conf = cfg if isinstance(cfg, Mapping) else {}
    ct_block = conf.get("clusterTraining") if isinstance(conf.get("clusterTraining"), Mapping) else {}
    for candidate in (
        ct_block.get("pipelineMasterPort"),
        ct_block.get("masterPort"),
        conf.get("pipeline_master_port"),
        conf.get("pipelineMasterPort"),
    ):
        if candidate is not None:
            try:
                port = int(candidate)
                if 1024 <= port <= 65535:
                    return port
            except (TypeError, ValueError):
                pass
    return DEFAULT_PIPELINE_MASTER_PORT


def _resolve_pipeline_master_addr(coord_url: str, client: Any = None) -> str:
    """Resolve the coordinator's non-loopback LAN / Direct-Ethernet IP for Stage-0 TCP bind/advertise."""
    env_addr = str(os.environ.get("OFLO_PIPELINE_MASTER_ADDR") or "").strip()
    if env_addr:
        return env_addr

    direct_candidates: List[str] = []
    lan_candidates: List[str] = []

    def _add_candidate(raw_ip: Any) -> None:
        s = str(raw_ip or "").strip()
        if not _is_non_loopback_ip(s):
            return
        if _is_direct_ethernet_ip(s):
            if s not in direct_candidates:
                direct_candidates.append(s)
        elif s not in lan_candidates:
            lan_candidates.append(s)

    # 1. Inspect coordinator /oflo/cluster/status for preferredIp / coordinatorIp / server lease
    if client is not None and hasattr(client, "_request_json"):
        try:
            st = client._request_json("GET", "/oflo/cluster/status", timeout_sec=3.0, retries=1)
            if isinstance(st, Mapping):
                for key in ("preferredIp", "coordinatorIp", "lanIp", "masterAddr"):
                    _add_candidate(st.get(key))
                for nested_key in ("localNode", "localProfile", "coordinator", "status"):
                    sub = st.get(nested_key)
                    if isinstance(sub, Mapping):
                        for k in ("preferredIp", "coordinatorIp", "lanIp", "ip"):
                            _add_candidate(sub.get(k))
                        for list_k in ("allClusterIps", "ips", "lanIps"):
                            vals = sub.get(list_k)
                            if isinstance(vals, (list, tuple)):
                                for item in vals:
                                    _add_candidate(item)
                leases = st.get("leases")
                if not isinstance(leases, list) and isinstance(st.get("status"), Mapping):
                    leases = st["status"].get("leases")
                if isinstance(leases, list):
                    for rec in leases:
                        if not isinstance(rec, Mapping):
                            continue
                        cap = rec.get("capability") if isinstance(rec.get("capability"), Mapping) else {}
                        role = str(rec.get("role") or cap.get("role") or rec.get("nodeMode") or "").strip().lower()
                        if role in ("server", "coordinator"):
                            _add_candidate(rec.get("preferredIp") or cap.get("preferredIp"))
                            for item in (cap.get("allClusterIps") or []):
                                _add_candidate(item)
        except Exception:
            pass

    # 2. Check coord_url hostname if non-loopback
    try:
        parsed_host = urllib.parse.urlparse(str(coord_url or "")).hostname
        if parsed_host:
            _add_candidate(parsed_host)
    except Exception:
        pass

    # 3. Inspect local IPv4 addresses (preferring Direct Ethernet 192.168.137.*)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info and len(info) >= 5 and info[4]:
                _add_candidate(info[4][0])
    except Exception:
        pass
    try:
        _, _, ip_list = socket.gethostbyname_ex(socket.gethostname())
        for ip in ip_list:
            _add_candidate(ip)
    except Exception:
        pass

    if direct_candidates:
        return direct_candidates[0]
    if lan_candidates:
        return lan_candidates[0]

    # 4. Routing-table UDP fallback (no packets sent on wire)
    for probe_target in ("192.168.137.2", "192.168.1.1", "10.0.0.1"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((probe_target, 11438))
            local_ip = s.getsockname()[0]
            if _is_non_loopback_ip(local_ip):
                return str(local_ip)
        except OSError:
            pass
        finally:
            try:
                s.close()
            except OSError:
                pass

    return "127.0.0.1"


def is_pipeline_stage0_enabled(
    training_method: str,
    parallelism_mode: str,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Return True when Stage-0 Pipeline Model Parallelism is eligible and not disabled via env."""
    if str(training_method or "").strip().lower() != "sft":
        return False
    pm = str(parallelism_mode or "auto").strip().lower()
    if pm not in ("pipeline_model_parallel", "hybrid", "auto"):
        return False
    env_map = env if env is not None else os.environ
    disable_auto = str(env_map.get("OFLO_DISABLE_AUTO_PIPELINE") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if disable_auto and pm == "auto":
        return False
    return True


def _canonical_node_slug(node_id: Any) -> str:
    raw = str(node_id or "").strip().lower()
    if raw.startswith("node-"):
        raw = raw[len("node-") :]
    elif raw.startswith("host-"):
        raw = raw[len("host-") :]
    return re.sub(r"[^a-z0-9]+", "", raw)


def extract_stage0_pipeline_plan(
    prewarm_resp: Optional[Mapping[str, Any]],
    *,
    server_node_id: Optional[str] = None,
    default_total_layers: int = 40,
) -> Optional[Dict[str, Any]]:
    """Inspect a prewarm response and return Stage-0 pipeline plan details if active, else None."""
    if not isinstance(prewarm_resp, Mapping):
        return None
    plan = prewarm_resp.get("plan") if isinstance(prewarm_resp.get("plan"), Mapping) else prewarm_resp
    pmode = str(
        plan.get("parallelismMode")
        or prewarm_resp.get("parallelismMode")
        or ""
    ).strip().lower()
    if pmode not in ("pipeline_model_parallel", "hybrid"):
        return None
    stages = plan.get("pipelineStages") or prewarm_resp.get("pipelineStages") or []
    if not isinstance(stages, list) or len(stages) < 2:
        return None

    stage0: Optional[Mapping[str, Any]] = None
    for st in stages:
        if isinstance(st, Mapping) and int(st.get("stageIndex", -1)) == 0:
            stage0 = st
            break
    if stage0 is None and isinstance(stages[0], Mapping):
        stage0 = stages[0]
    if stage0 is None:
        return None

    stage0_nid = str(stage0.get("nodeId") or stage0.get("node_id") or "").strip()
    if server_node_id and stage0_nid:
        if _canonical_node_slug(stage0_nid) != _canonical_node_slug(server_node_id):
            return None

    total_layers = max(
        [int(s.get("layerEnd", 0)) for s in stages if isinstance(s, Mapping)] or [int(default_total_layers)]
    )
    if total_layers <= 0:
        total_layers = max(1, int(default_total_layers))
    layer_start = int(stage0.get("layerStart", 0))
    layer_end = int(stage0.get("layerEnd", 0))
    if layer_start < 0 or layer_end <= layer_start or layer_end >= total_layers:
        return None

    return {
        "parallelismMode": pmode,
        "stageIndex": 0,
        "totalStages": len(stages),
        "layerStart": layer_start,
        "layerEnd": layer_end,
        "totalLayers": total_layers,
        "stageSlice": (layer_start, layer_end, total_layers, True, False),
        "masterAddr": str(stage0.get("masterAddr") or "").strip(),
        "masterPort": int(stage0.get("masterPort") or DEFAULT_PIPELINE_MASTER_PORT),
        "stage0NodeId": stage0_nid,
        "stages": [dict(s) for s in stages if isinstance(s, Mapping)],
        "stageNodeIds": [
            str(s.get("nodeId") or s.get("node_id") or "").strip()
            for s in stages
            if isinstance(s, Mapping) and str(s.get("nodeId") or s.get("node_id") or "").strip()
        ],
    }


def _accept_pipeline_stage1_link(
    bind_host: str,
    master_port: int,
    *,
    timeout_sec: float = 180.0,
    link_cls: Any = None,
) -> Any:
    cls = link_cls if link_cls is not None else pipeline_parallel_runner.TcpPipelineLink
    if hasattr(cls, "listen_once"):
        res = cls.listen_once(bind_host, int(master_port), timeout_sec=float(timeout_sec))
        return res[0] if isinstance(res, tuple) else res
    res = cls.listen_and_accept(bind_host, int(master_port), timeout_sec=float(timeout_sec))
    return res[0] if isinstance(res, tuple) else res


def try_connect_pipeline_stage0(
    stage0_plan: Mapping[str, Any],
    *,
    require_cluster: bool = False,
    timeout_sec: float = 180.0,
    accept_fn: Optional[Callable[[str, int, float], Any]] = None,
    on_fallback_cleanup: Optional[Callable[[], None]] = None,
) -> Tuple[Optional[Any], Optional[str]]:
    """Wait for Stage-1 worker TCP connection; fall back cleanly to Data Parallel if unreached."""
    port = int(stage0_plan.get("masterPort") or DEFAULT_PIPELINE_MASTER_PORT)
    acceptor = accept_fn if accept_fn is not None else (
        lambda h, p, t: _accept_pipeline_stage1_link(h, p, timeout_sec=t)
    )
    try:
        link = acceptor("0.0.0.0", port, float(timeout_sec))
        return link, None
    except Exception as exc:
        err_msg = f"pipeline_stage1_connect_failed(port={port}): {type(exc).__name__}: {exc}"
        if require_cluster:
            log(f"ERROR: requireCluster=True and {err_msg}; refusing Data Parallel fallback.")
            raise
        log(
            f"WARN: Stage 1 failed to connect on TCP :{port} within {timeout_sec:.0f}s "
            f"({type(exc).__name__}: {exc}); releasing partial Stage-0 model and falling back cleanly to Data Parallel."
        )
        if on_fallback_cleanup is not None:
            try:
                on_fallback_cleanup()
            except Exception as cln_exc:
                log(f"WARN: Stage-0 fallback cleanup note ({cln_exc})")
        return None, err_msg


def build_pipeline_sft_microbatches(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    train_on_responses_only: bool = True,
    packing: bool = True,
    seed: int = 3407,
) -> List[Dict[str, Any]]:
    """Tokenize SFT rows into size-1 micro-batches with unified assistant-only masking and optional packing."""
    import torch

    seq_cap = max(64, int(max_seq_len))
    raw_pairs: List[Tuple[List[int], List[int]]] = []

    if train_on_responses_only:
        prepared = prepare_frozen_test_tensors([dict(r) for r in rows], tokenizer, seq_cap)
        for _, _, inp_t, lbl_t in prepared:
            ids_l = inp_t[0].tolist()
            lbl_l = lbl_t[0].tolist()
            if len(ids_l) >= 6 and any(int(x) != -100 for x in lbl_l[1:]):
                raw_pairs.append((ids_l, lbl_l))

    if not raw_pairs:
        # Full-sequence fallback when train_on_responses_only is False or rows lack assistant boundaries
        has_apply = callable(getattr(tokenizer, "apply_chat_template", None))
        has_tpl = has_apply and (bool(getattr(tokenizer, "chat_template", None)) or not hasattr(tokenizer, "chat_template"))
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
                if not msgs:
                    continue
                if has_tpl:
                    try:
                        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                        if isinstance(rendered, str) and rendered.strip():
                            text = rendered
                    except Exception:
                        text = ""
                if not text:
                    text = _format_fallback_chat(msgs, add_generation_prompt=False)
            ids = _tokenize_text_ids(tokenizer, text, seq_cap)
            if len(ids) >= 6:
                raw_pairs.append((ids, list(ids)))

    if not raw_pairs:
        return []

    rng = random.Random(int(seed))
    rng.shuffle(raw_pairs)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    final_pairs: List[Tuple[List[int], List[int]]] = []
    if packing and len(raw_pairs) > 1:
        cur_ids: List[int] = []
        cur_lbls: List[int] = []
        for ids, lbls in raw_pairs:
            sep_len = 1 if (cur_ids and eos_id is not None and cur_ids[-1] != int(eos_id)) else 0
            if cur_ids and (len(cur_ids) + sep_len + len(ids)) > seq_cap:
                if len(cur_ids) >= 6 and any(int(x) != -100 for x in cur_lbls[1:]):
                    final_pairs.append((cur_ids, cur_lbls))
                cur_ids = []
                cur_lbls = []
                sep_len = 0
            if sep_len == 1 and eos_id is not None:
                cur_ids.append(int(eos_id))
                cur_lbls.append(-100)
            take = min(len(ids), seq_cap - len(cur_ids))
            if take > 0:
                cur_ids.extend(ids[:take])
                cur_lbls.extend(lbls[:take])
        if len(cur_ids) >= 6 and any(int(x) != -100 for x in cur_lbls[1:]):
            final_pairs.append((cur_ids, cur_lbls))
    else:
        final_pairs = raw_pairs

    microbatches: List[Dict[str, Any]] = []
    for ids, lbls in final_pairs:
        inp_t = torch.tensor([ids], dtype=torch.long)
        lbl_t = torch.tensor([lbls], dtype=torch.long)
        microbatches.append(
            {
                "input_ids": inp_t,
                "attention_mask": torch.ones_like(inp_t),
                "labels": lbl_t,
            }
        )
    return microbatches


def _build_pipeline_stage0_optimizer(model: Any, *, lr: float, weight_decay: float) -> Any:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb  # type: ignore

        return bnb.optim.AdamW8bit(params, lr=float(lr), weight_decay=float(weight_decay))
    except Exception:
        return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))


class DynamicClusterRoundSession:
    """Dynamic per-round cluster coordinator bridge talking to Rust `:11438`.

    Per round:
      1. `begin_round()` queries live `:11438` leases -> immediate full-utilization solo
         when `isSolo` is True, or dynamic multi-node DiLoCo when `isSolo` is False.
      2. After the server node trains its local shard, `finish_round_and_merge()` uploads its
         delta, long-polls `/barrier?waitSec=5` with Round-1 cold-load lease patience
         (up to `max(barrier_max_wait_sec, 660s)` ONLY while pending worker leases on `:11438`
         are alive and in a healthy active phase, while failing fast in `<= 15s` if a worker
         lease expires, disconnects, or enters `error` or `idle`), executes DiLoCo Nesterov
         outer-momentum merge via `cluster_trainer.aggregate_lora_deltas`, and publishes the
         merged checkpoint to `/rounds/{r}/checkpoint` for active & hot-rejoining workers.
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
        barrier_max_wait_sec: float = DEFAULT_BARRIER_MAX_WAIT_SEC,
        round1_cold_barrier_max_wait_sec: float = ROUND1_COLD_BARRIER_MAX_WAIT_SEC,
        unhealthy_drop_sec: float = DEFAULT_UNHEALTHY_DROP_SEC,
        cold_boot_grace_sec: Optional[float] = None,
        barrier_poll_interval_sec: float = 0.2,
        session_id: Optional[str] = None,
        require_cluster: bool = False,
        parallelism_mode: str = "auto",
        pipeline_stage0_supported: bool = False,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        max_async_staleness: int = 2,
        anchor_ring_max_entries: int = 4,
    ) -> None:
        self.client = cluster_client.ClusterControlClient(
            coordinator_url=coordinator_url,
            auth_token=auth_token,
        )
        self.server_node_id = str(server_node_id or os.environ.get("OFLO_CLUSTER_NODE_ID") or socket.gethostname()).strip()
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.barrier_wait_sec = max(1, int(barrier_wait_sec))
        self.barrier_max_wait_sec = max(0.3, float(barrier_max_wait_sec))
        self.round1_cold_barrier_max_wait_sec = max(self.barrier_max_wait_sec, float(round1_cold_barrier_max_wait_sec))
        self.unhealthy_drop_sec = max(0.15, min(15.0, float(unhealthy_drop_sec)))
        if cold_boot_grace_sec is None:
            self.cold_boot_grace_sec = (
                max(self.unhealthy_drop_sec, COLD_BOOT_PHASE_GRACE_SEC)
                if self.unhealthy_drop_sec >= 1.0
                else self.unhealthy_drop_sec
            )
        else:
            self.cold_boot_grace_sec = max(self.unhealthy_drop_sec, float(cold_boot_grace_sec))
        self.barrier_poll_interval_sec = max(0.05, float(barrier_poll_interval_sec))
        self.session_id = str(session_id or uuid.uuid4())
        self.require_cluster = bool(require_cluster)
        self.parallelism_mode = str(parallelism_mode or "auto").strip().lower()
        self.pipeline_stage0_supported = bool(pipeline_stage0_supported)
        self.master_addr: Optional[str] = str(master_addr).strip() if master_addr else None
        self.master_port: Optional[int] = int(master_port) if master_port is not None else None
        self.max_async_staleness: int = max(0, int(max_async_staleness))
        self.anchor_ring_max_entries: int = max(4, int(anchor_ring_max_entries))
        self.anchor_ring: Any = self._create_anchor_ring(self.anchor_ring_max_entries)
        self.outer_momentum_state: Optional[Dict[str, Any]] = None
        self.round_history: List[Dict[str, Any]] = []
        self._warm_remote_nodes: set[str] = set()
        self.last_cluster_error: Optional[str] = None
        self.last_degraded_solo_reason: Optional[str] = None
        self.last_checkpoint_round: int = 0
        self.last_checkpoint_sha256: str = ""
        # Bounded-async & Invariant #0 monotonic speedup runtime telemetry
        self.active_async_node_ids: List[str] = []
        self.async_accepted_count: int = 0
        self.async_rejected_stale_count: int = 0
        self.async_rejected_cosine_count: int = 0
        self.async_quarantined_count: int = 0
        self.async_pending_count: int = 0
        self.last_staleness_tau: Optional[int] = None
        self.last_delta_compression_ratio: Optional[float] = None
        self.last_async_telemetry: Dict[str, Any] = {}
        self.baseline_stack_sps: Optional[float] = None
        self.current_stack_sps: Optional[float] = None
        self.monotonic_speedup_pct: Optional[float] = None
        self.auto_rerouted_reason: Optional[str] = None
        self._pending_tier3_grpo_round: Optional[int] = None
        self._pending_tier3_dpo_round: Optional[int] = None

    @staticmethod
    def _create_anchor_ring(max_entries: int) -> Any:
        adm = _get_async_diloco_merge()
        if adm is not None and hasattr(adm, "AnchorCheckpointRing"):
            try:
                return adm.AnchorCheckpointRing(max_entries=max(1, int(max_entries)))
            except TypeError:
                return adm.AnchorCheckpointRing(max(1, int(max_entries)))
        return _FallbackAnchorCheckpointRing(max_entries=max(1, int(max_entries)))

    def _ensure_native_anchor_ring(self) -> Any:
        """Upgrade fallback anchor ring to `async_diloco_merge.AnchorCheckpointRing` if loaded later."""
        adm = _get_async_diloco_merge()
        if (
            adm is not None
            and hasattr(adm, "AnchorCheckpointRing")
            and isinstance(self.anchor_ring, _FallbackAnchorCheckpointRing)
        ):
            new_ring = self._create_anchor_ring(self.anchor_ring_max_entries)
            for r in list(self.anchor_ring._order):
                ent = self.anchor_ring._entries.get(r)
                if ent is not None:
                    self._ring_put(new_ring, r, ent["raw_sha256"], ent["weights"], disk_path=ent.get("disk_path"))
            self.anchor_ring = new_ring
        return self.anchor_ring

    @staticmethod
    def _ring_put(
        ring: Any,
        round_num: int,
        raw_sha256: str,
        weights: Mapping[str, Any],
        *,
        disk_path: Optional[Path] = None,
    ) -> None:
        for method_name in ("put", "record", "add", "push", "store"):
            fn = getattr(ring, method_name, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
                params = sig.parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs: Dict[str, Any] = {}
                for k, v in (
                    ("round_num", int(round_num)),
                    ("round", int(round_num)),
                    ("raw_sha256", str(raw_sha256 or "")),
                    ("sha256", str(raw_sha256 or "")),
                    ("weights", weights),
                    ("weights_bf16_cpu", weights),
                    ("state_dict", weights),
                    ("disk_path", disk_path),
                ):
                    if k in params and k not in kwargs:
                        kwargs[k] = v
                if kwargs:
                    fn(**kwargs)
                    return
                if has_var_kw:
                    fn(round_num=int(round_num), raw_sha256=str(raw_sha256 or ""), weights=weights, disk_path=disk_path)
                    return
                fn(int(round_num), str(raw_sha256 or ""), weights)
                return
            except TypeError:
                try:
                    fn(int(round_num), str(raw_sha256 or ""), weights)
                    return
                except Exception:
                    continue
            except Exception:
                continue

    def _record_anchor_checkpoint(
        self,
        round_num: int,
        raw_sha256: str,
        weights: Mapping[str, Any],
        *,
        disk_path: Optional[Path] = None,
    ) -> None:
        ring = self._ensure_native_anchor_ring()
        self._ring_put(ring, int(round_num), str(raw_sha256 or ""), weights, disk_path=disk_path)

    def _get_anchor_weights(self, round_num: int) -> Optional[Dict[str, Any]]:
        ring = self._ensure_native_anchor_ring()
        for attr in ("get_weights", "load_weights"):
            fn = getattr(ring, attr, None)
            if callable(fn):
                try:
                    w = fn(int(round_num))
                    if isinstance(w, Mapping) and w:
                        return dict(w)
                except Exception:
                    pass
        fn_get = getattr(ring, "get", None)
        if callable(fn_get):
            try:
                ent = fn_get(int(round_num))
                if ent is None:
                    return None
                if isinstance(ent, Mapping):
                    w = ent.get("weights") or ent.get("weights_bf16_cpu")
                    return dict(w) if isinstance(w, Mapping) else None
                for field_name in ("weights", "weights_bf16_cpu"):
                    w = getattr(ent, field_name, None)
                    if isinstance(w, Mapping):
                        return dict(w)
            except Exception:
                return None
        return None

    def _encode_checkpoint_and_sidecar(
        self,
        weights: Mapping[str, Any],
        *,
        adapter_config: Mapping[str, Any],
        fmt: str = "safetensors",
        metadata: Optional[Dict[str, str]] = None,
    ) -> Tuple[bytes, str, str, Optional[bytes], Optional[float]]:
        """Encode canonical uncompressed `.bin` checkpoint + optional lossless `.bin.zst` sidecar."""
        norm_in = str(fmt or "safetensors").strip().lower()
        canonical_req = "safetensors" if norm_in in ("safetensors", "safetensors+zstd", "auto", "") else norm_in
        ckpt_bytes, ckpt_sha, ckpt_fmt = cluster_trainer.serialize_weights_payload(
            weights,
            adapter_config=adapter_config,
            fmt=canonical_req,
            metadata=metadata,
        )
        sidecar_bytes: Optional[bytes] = None
        comp_ratio: Optional[float] = None
        if ckpt_fmt == "safetensors" and ckpt_bytes:
            wc = _get_wire_codec()
            if wc is not None and callable(getattr(wc, "supports_zstd", None)):
                try:
                    if wc.supports_zstd():
                        # Compress exact canonical safetensors bytes so raw_sha256 matches 100% byte-for-byte
                        compress_fn = getattr(wc, "compress_zstd", None) or getattr(wc, "compress_zstd_bytes", None)
                        if callable(compress_fn):
                            cand = bytes(compress_fn(ckpt_bytes))
                            if cand and cand.startswith(b"\x28\xb5\x2f\xfd"):
                                sidecar_bytes = cand
                        else:
                            try:
                                import compression.zstd as _py_zstd  # type: ignore

                                cand = bytes(_py_zstd.compress(ckpt_bytes, level=3))
                                if cand.startswith(b"\x28\xb5\x2f\xfd"):
                                    sidecar_bytes = cand
                            except Exception:
                                try:
                                    import zstandard as _zstd  # type: ignore

                                    cand = bytes(_zstd.ZstdCompressor(level=3).compress(ckpt_bytes))
                                    if cand.startswith(b"\x28\xb5\x2f\xfd"):
                                        sidecar_bytes = cand
                                except Exception:
                                    sidecar_bytes = None
                        if sidecar_bytes and len(sidecar_bytes) > 0:
                            comp_ratio = round(float(len(ckpt_bytes)) / float(len(sidecar_bytes)), 3)
                except Exception:
                    sidecar_bytes = None
        return ckpt_bytes, ckpt_sha, ckpt_fmt, sidecar_bytes, comp_ratio

    def _upload_checkpoint_with_async_meta(
        self,
        round_num: int,
        ckpt_bytes: bytes,
        *,
        sha256_hex: str,
        fmt: str,
        adapter_version: str,
        consumed_async_keys: Optional[Sequence[str]] = None,
        async_telemetry: Optional[Mapping[str, Any]] = None,
        sidecar_zstd_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Publish canonical checkpoint + optional `.bin.zst` sidecar + crash-safe async drain metadata."""
        upload_fn = self.client.upload_checkpoint
        kwargs: Dict[str, Any] = {
            "sha256_hex": sha256_hex,
            "fmt": fmt,
            "adapter_version": adapter_version,
        }
        extra_hdrs: Dict[str, str] = {}
        keys_clean = [str(k).strip() for k in (consumed_async_keys or []) if str(k).strip()]
        telem_clean = dict(async_telemetry) if async_telemetry else None

        try:
            sig = inspect.signature(upload_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = False

        if keys_clean:
            if "consumed_async_keys" in params or has_var_kw:
                kwargs["consumed_async_keys"] = keys_clean
            else:
                extra_hdrs["X-Oflo-Consumed-Async-Keys"] = ",".join(keys_clean)
        if telem_clean:
            if "async_telemetry" in params or has_var_kw:
                kwargs["async_telemetry"] = telem_clean
            else:
                extra_hdrs["X-Oflo-Async-Telemetry"] = json.dumps(telem_clean, separators=(",", ":"))
        if sidecar_zstd_bytes and ("sidecar_zstd_bytes" in params or has_var_kw):
            kwargs["sidecar_zstd_bytes"] = sidecar_zstd_bytes
        if extra_hdrs:
            kwargs["extra_headers"] = extra_hdrs

        return upload_fn(int(round_num), ckpt_bytes, **kwargs)

    def _decode_delta_entry(
        self,
        d_entry: Mapping[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str, int, int]:
        """Resolve & decode a sync or async delta entry (supports lossless `safetensors+zstd`).

        Returns `(weights, adapter_cfg, fmt, wire_bytes, raw_bytes)`.
        """
        raw_b, verified_sha, d_fmt = self.client.resolve_delta_payload_bytes(d_entry)
        wire_bytes = len(raw_b)
        norm_fmt = str(d_fmt or d_entry.get("format") or d_entry.get("deltaFormat") or "safetensors").strip().lower()
        is_zstd = norm_fmt == "safetensors+zstd" or raw_b[:4] == b"\x28\xb5\x2f\xfd"
        raw_sha_expected = str(d_entry.get("rawSha256") or d_entry.get("raw_sha256") or "").strip() or None
        raw_bytes = int(d_entry.get("rawBytes") or d_entry.get("raw_bytes") or wire_bytes)

        wc = _get_wire_codec()
        if wc is not None and (is_zstd or norm_fmt == "safetensors") and callable(getattr(wc, "decode_lora_wire_payload", None)):
            try:
                dec_fn = wc.decode_lora_wire_payload
                sig = inspect.signature(dec_fn)
                params = sig.parameters
                dec_kwargs: Dict[str, Any] = {}
                if "expected_wire_sha256" in params:
                    dec_kwargs["expected_wire_sha256"] = verified_sha
                elif "expected_sha256" in params:
                    dec_kwargs["expected_sha256"] = verified_sha
                if raw_sha_expected and "expected_raw_sha256" in params:
                    dec_kwargs["expected_raw_sha256"] = raw_sha_expected
                if "fmt" in params:
                    dec_kwargs["fmt"] = "safetensors+zstd" if is_zstd else norm_fmt
                decoded = dec_fn(raw_b, **dec_kwargs)
                if isinstance(decoded, tuple):
                    weights = decoded[0]
                    meta = decoded[1] if len(decoded) > 1 else None
                    acfg: Optional[Dict[str, Any]] = None
                    if isinstance(meta, Mapping):
                        if "oflo_adapter_config_json" in meta:
                            try:
                                acfg = json.loads(str(meta["oflo_adapter_config_json"]))
                            except Exception:
                                acfg = None
                        elif "r" in meta or "lora_alpha" in meta:
                            acfg = dict(meta)
                    return dict(weights), acfg, ("safetensors+zstd" if is_zstd else norm_fmt), wire_bytes, raw_bytes
                if isinstance(decoded, Mapping):
                    w_map = decoded.get("weights") or decoded.get("tensors") or decoded
                    acfg_map = decoded.get("adapter_config") or decoded.get("adapterConfig")
                    rb = int(decoded.get("raw_bytes") or raw_bytes)
                    return dict(w_map), (dict(acfg_map) if isinstance(acfg_map, Mapping) else None), ("safetensors+zstd" if is_zstd else norm_fmt), wire_bytes, rb
            except Exception as wc_exc:
                if is_zstd:
                    raise ValueError(f"Failed decoding safetensors+zstd delta via wire_codec: {wc_exc}") from wc_exc

        remote_w, remote_acfg = cluster_trainer.deserialize_weights_payload(
            raw_b,
            expected_sha256=verified_sha,
            fmt="safetensors+zstd" if is_zstd else norm_fmt,
        )
        return dict(remote_w), remote_acfg, ("safetensors+zstd" if is_zstd else norm_fmt), wire_bytes, raw_bytes

    @staticmethod
    def _extract_async_deltas_from_barrier(barrier: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        raw_obj = barrier.get("raw") if isinstance(barrier.get("raw"), Mapping) else {}
        entries = (
            barrier.get("asyncDeltas")
            or barrier.get("async_deltas")
            or raw_obj.get("asyncDeltas")
            or raw_obj.get("async_deltas")
            or []
        )
        return [e for e in entries if isinstance(e, Mapping)]

    @staticmethod
    def _extract_async_node_ids(
        round_info: Optional[Mapping[str, Any]] = None,
        barrier: Optional[Mapping[str, Any]] = None,
    ) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()

        def _add(val: Any) -> None:
            s = str(val or "").strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)

        for container in (round_info, barrier):
            if not isinstance(container, Mapping):
                continue
            raw_obj = container.get("raw") if isinstance(container.get("raw"), Mapping) else {}
            plan_obj = raw_obj.get("plan") if isinstance(raw_obj.get("plan"), Mapping) else {}
            for src in (container, raw_obj, plan_obj):
                for key in ("asyncNodeIds", "async_node_ids", "asyncNodes", "async_nodes", "asyncTrainerNodeIds"):
                    vals = src.get(key)
                    if isinstance(vals, (list, tuple)):
                        for item in vals:
                            if isinstance(item, Mapping):
                                _add(item.get("nodeId") or item.get("node_id"))
                            else:
                                _add(item)
                for p in src.get("participants") or []:
                    if not isinstance(p, Mapping):
                        continue
                    wu = p.get("workUnit") if isinstance(p.get("workUnit"), Mapping) else {}
                    coupling = str(
                        p.get("syncCoupling")
                        or p.get("sync_coupling")
                        or wu.get("syncCoupling")
                        or wu.get("sync_coupling")
                        or ""
                    ).strip().lower()
                    is_async = bool(
                        p.get("asyncReplica")
                        or p.get("async_replica")
                        or wu.get("asyncReplica")
                        or wu.get("async_replica")
                        or coupling in ("bounded_async_wifi", "boundedasyncwifi", "async_bounded", "bounded_async")
                    )
                    if is_async:
                        _add(p.get("nodeId") or p.get("node_id"))
        return out

    @staticmethod
    def _async_delta_key(entry: Mapping[str, Any], default_round: int) -> str:
        for k in ("asyncKey", "async_key", "key", "submissionId", "submission_id"):
            val = str(entry.get(k) or "").strip()
            if val:
                return val
        nid = str(entry.get("nodeId") or entry.get("node_id") or "").strip()
        src_r = entry.get("sourceRound", entry.get("workerRound", entry.get("worker_round", entry.get("round", default_round))))
        try:
            r_int = int(src_r)
        except (TypeError, ValueError):
            r_int = int(default_round)
        return f"{nid}:{r_int}"

    def _build_async_candidates(
        self,
        async_deltas_raw: Sequence[Mapping[str, Any]],
        round_num: int,
    ) -> Tuple[List[Any], Dict[Tuple[str, int], str], List[str], List[float]]:
        """Decode eligible barrier `asyncDeltas` into `AsyncDeltaCandidate` objects."""
        adm = _get_async_diloco_merge()
        cand_cls = getattr(adm, "AsyncDeltaCandidate", None) if adm is not None else None
        candidates: List[Any] = []
        key_map: Dict[Tuple[str, int], str] = {}
        corrupt_consumed_keys: List[str] = []
        comp_ratios: List[float] = []

        for ad in async_deltas_raw:
            nid = str(ad.get("nodeId") or ad.get("node_id") or "").strip()
            if not nid:
                continue
            akey = self._async_delta_key(ad, round_num)
            raw_w_round = ad.get("workerRound", ad.get("sourceRound", ad.get("worker_round", ad.get("round", round_num))))
            try:
                worker_round = int(raw_w_round)
            except (TypeError, ValueError):
                worker_round = int(round_num)
            raw_b_round = ad.get("baseCheckpointRound", ad.get("base_checkpoint_round", max(0, int(round_num) - 1)))
            try:
                base_ckpt_round = int(raw_b_round)
            except (TypeError, ValueError):
                base_ckpt_round = max(0, int(round_num) - 1)
            base_ckpt_sha = str(ad.get("baseCheckpointSha256") or ad.get("base_checkpoint_sha256") or "").strip()
            payload_kind = str(ad.get("payloadKind") or ad.get("payload_kind") or "weights").strip().lower()
            if payload_kind not in ("delta", "weights"):
                payload_kind = "weights"
            wire_dtype = str(ad.get("wireDtype") or ad.get("wire_dtype") or "bf16").strip().lower()
            if wire_dtype not in ("bf16", "fp16", "fp32"):
                wire_dtype = "bf16"
            sample_cnt = max(1, int(ad.get("actualTrainedSamples") or ad.get("sampleCount") or ad.get("sample_count") or 1))
            steps_done = max(0, int(ad.get("stepsCompleted") or ad.get("steps_completed") or 0))
            link_cls = str(ad.get("linkClass") or ad.get("wireLinkClass") or ad.get("link_class") or "lanWifi").strip()

            try:
                tensors, _, _, w_bytes, r_bytes = self._decode_delta_entry(ad)
            except Exception as exc:
                log(f"WARN: Dropping undecodable async delta {akey} (node={nid}, r={worker_round}): {exc}")
                corrupt_consumed_keys.append(akey)
                self.async_quarantined_count += 1
                continue

            if w_bytes > 0 and r_bytes > 0:
                comp_ratios.append(float(r_bytes) / float(w_bytes))

            key_map[(nid, worker_round)] = akey
            if cand_cls is not None:
                try:
                    candidates.append(
                        cand_cls(
                            node_id=nid,
                            worker_round=worker_round,
                            base_checkpoint_round=base_ckpt_round,
                            base_checkpoint_sha256=base_ckpt_sha,
                            payload_kind=payload_kind,
                            wire_dtype=wire_dtype,
                            sample_count=sample_cnt,
                            steps_completed=steps_done,
                            tensors=tensors,
                            link_class=link_cls,
                            wire_bytes=w_bytes,
                            raw_bytes=r_bytes,
                            submission_key=akey,
                        )
                    )
                    continue
                except TypeError:
                    try:
                        candidates.append(
                            cand_cls(
                                node_id=nid,
                                worker_round=worker_round,
                                base_checkpoint_round=base_ckpt_round,
                                base_checkpoint_sha256=base_ckpt_sha,
                                payload_kind=payload_kind,
                                wire_dtype=wire_dtype,
                                sample_count=sample_cnt,
                                steps_completed=steps_done,
                                tensors=tensors,
                                link_class=link_cls,
                                wire_bytes=w_bytes,
                                raw_bytes=r_bytes,
                            )
                        )
                        continue
                    except TypeError:
                        pass
            candidates.append(
                {
                    "node_id": nid,
                    "worker_round": worker_round,
                    "base_checkpoint_round": base_ckpt_round,
                    "base_checkpoint_sha256": base_ckpt_sha,
                    "payload_kind": payload_kind,
                    "wire_dtype": wire_dtype,
                    "sample_count": sample_cnt,
                    "steps_completed": steps_done,
                    "tensors": tensors,
                    "link_class": link_cls,
                    "wire_bytes": w_bytes,
                    "raw_bytes": r_bytes,
                }
            )
        return candidates, key_map, corrupt_consumed_keys, comp_ratios

    def _run_bounded_async_merge(
        self,
        round_num: int,
        *,
        base_weights: Mapping[str, Any],
        wired_updates: Sequence[Mapping[str, Any]],
        async_candidates: Sequence[Any],
        key_map: Mapping[Tuple[str, int], str],
        corrupt_consumed_keys: Sequence[str],
        comp_ratios: Sequence[float],
        train_method: str = "sft",
        has_active_async_cohort: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Execute `async_diloco_merge.aggregate_bounded_async_diloco` cleanly and collect telemetry."""
        adm = _get_async_diloco_merge()
        if adm is None or not callable(getattr(adm, "aggregate_bounded_async_diloco", None)):
            return None
        ring = self._ensure_native_anchor_ring()
        if self._get_anchor_weights(max(0, int(round_num) - 1)) is None and base_weights:
            self._record_anchor_checkpoint(
                max(0, int(round_num) - 1),
                self.last_checkpoint_sha256,
                base_weights,
            )
        fn = adm.aggregate_bounded_async_diloco
        method_norm = str(train_method or "sft").strip().lower()
        cos_min = -0.05 if method_norm in ("grpo", "dpo") else 0.0
        desired: Dict[str, Any] = {
            "round_num": int(round_num),
            "base_weights": base_weights,
            "wired_updates": list(wired_updates),
            "sync_updates": list(wired_updates),
            "async_candidates": list(async_candidates),
            "anchor_ring": ring,
            "prev_momentum": self.outer_momentum_state,
            "outer_lr": float(self.outer_lr),
            "outer_momentum": float(self.outer_momentum),
            "max_staleness": int(self.max_async_staleness),
            "method": method_norm,
            "train_method": method_norm,
            "cos_min": cos_min,
            "cosine_min": cos_min,
            "async_cosine_min": cos_min,
            "has_active_async_cohort": bool(has_active_async_cohort),
            "max_async_weight_share": 0.50,
            "max_async_share": 0.50,
        }
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            call_kw: Dict[str, Any] = {}
            for k, v in desired.items():
                if k in params:
                    call_kw[k] = v
            if not call_kw and has_var_kw:
                call_kw = desired
            res = fn(**call_kw)
        except Exception as exc:
            log(f"WARN: aggregate_bounded_async_diloco(round={round_num}) failed ({type(exc).__name__}: {exc}); falling back to wired-only weights.")
            return None

        def _g(obj: Any, *names: str, default: Any = None) -> Any:
            for nm in names:
                if isinstance(obj, Mapping) and nm in obj:
                    return obj[nm]
                if hasattr(obj, nm):
                    return getattr(obj, nm)
            return default

        merged_weights = dict(_g(res, "merged_weights", "newWeights", default={}) or {})
        new_momentum = _g(res, "new_momentum", "momentum", default=self.outer_momentum_state)
        delta_l2 = float(_g(res, "delta_l2_norm", "deltaL2Norm", default=0.0) or 0.0)
        eff_beta = float(_g(res, "effective_beta", "effectiveBeta", default=self.outer_momentum) or self.outer_momentum)
        mean_tau = float(_g(res, "mean_staleness_tau", "meanStalenessTau", default=0.0) or 0.0)
        m_eff = float(_g(res, "effective_participants_m", "effectiveParticipantsM", default=1.0) or 1.0)
        verdicts = list(_g(res, "verdicts", default=[]) or [])
        merged_async_cnt = int(_g(res, "merged_async_count", default=0) or 0)
        rej_stale_cnt = int(_g(res, "rejected_stale_count", default=0) or 0)
        rej_div_cnt = int(_g(res, "rejected_divergent_count", default=0) or 0)
        quar_cnt = int(_g(res, "quarantined_non_finite_count", default=0) or 0)

        consumed_keys: List[str] = list(corrupt_consumed_keys)
        accepted_async_nodes: List[str] = []
        rejected_async_nodes: List[str] = []
        accepted_async_samples = 0
        accepted_async_steps = 0
        per_node_async_samples: Dict[str, int] = {}
        per_node_async_steps: Dict[str, int] = {}
        max_tau_round: Optional[int] = None

        cand_by_pair: Dict[Tuple[str, int], Any] = {}
        for c in async_candidates:
            c_nid = str(_g(c, "node_id", "nodeId", default=""))
            c_wr = int(_g(c, "worker_round", "workerRound", default=round_num) or round_num)
            cand_by_pair[(c_nid, c_wr)] = c

        for vd in verdicts:
            v_nid = str(_g(vd, "node_id", "nodeId", default=""))
            v_wr = int(_g(vd, "worker_round", "workerRound", default=round_num) or round_num)
            v_acc = bool(_g(vd, "accepted", default=False))
            v_reason = str(_g(vd, "reason", default=""))
            v_tau = int(_g(vd, "staleness_tau", "stalenessTau", default=0) or 0)
            akey = key_map.get((v_nid, v_wr))
            if akey and v_reason != "future_anchor" and akey not in consumed_keys:
                consumed_keys.append(akey)
            if v_acc:
                if v_nid and v_nid not in accepted_async_nodes:
                    accepted_async_nodes.append(v_nid)
                max_tau_round = v_tau if max_tau_round is None else max(max_tau_round, v_tau)
                c_obj = cand_by_pair.get((v_nid, v_wr))
                if c_obj is not None:
                    sc = max(1, int(_g(c_obj, "sample_count", "sampleCount", default=1) or 1))
                    st = max(0, int(_g(c_obj, "steps_completed", "stepsCompleted", default=0) or 0))
                    accepted_async_samples += sc
                    accepted_async_steps += st
                    if v_nid:
                        per_node_async_samples[v_nid] = per_node_async_samples.get(v_nid, 0) + sc
                        per_node_async_steps[v_nid] = per_node_async_steps.get(v_nid, 0) + st
            else:
                if v_nid and v_nid not in rejected_async_nodes:
                    rejected_async_nodes.append(v_nid)
                log(
                    f"Cluster round {round_num} async candidate rejected: node={v_nid}, "
                    f"worker_round={v_wr}, tau={v_tau}, reason={v_reason}"
                )

        # Update cumulative session counters
        self.async_accepted_count += merged_async_cnt
        self.async_rejected_stale_count += rej_stale_cnt
        self.async_rejected_cosine_count += rej_div_cnt
        self.async_quarantined_count += quar_cnt
        if max_tau_round is not None:
            self.last_staleness_tau = int(max_tau_round)
        if comp_ratios:
            self.last_delta_compression_ratio = round(sum(comp_ratios) / len(comp_ratios), 3)

        async_telemetry: Dict[str, Any] = {
            "round": int(round_num),
            "mergedAsyncCount": merged_async_cnt,
            "rejectedStaleCount": rej_stale_cnt,
            "rejectedCosineCount": rej_div_cnt,
            "quarantinedNonFiniteCount": quar_cnt,
            "asyncAcceptedCount": self.async_accepted_count,
            "asyncRejectedStaleCount": self.async_rejected_stale_count,
            "asyncRejectedCosineCount": self.async_rejected_cosine_count,
            "asyncPendingCount": self.async_pending_count,
            "effectiveBeta": round(eff_beta, 5),
            "meanStalenessTau": round(mean_tau, 4),
            "lastStalenessTau": self.last_staleness_tau,
            "effectiveParticipantsM": round(m_eff, 4),
            "deltaCompressionRatio": self.last_delta_compression_ratio,
        }
        self.last_async_telemetry = dict(async_telemetry)

        return {
            "mergedWeights": merged_weights,
            "newMomentum": new_momentum,
            "deltaL2Norm": round(delta_l2, 6),
            "effectiveBeta": eff_beta,
            "meanStalenessTau": mean_tau,
            "effectiveParticipantsM": m_eff,
            "mergedAsyncCount": merged_async_cnt,
            "rejectedStaleCount": rej_stale_cnt,
            "rejectedCosineCount": rej_div_cnt,
            "quarantinedCount": quar_cnt,
            "acceptedAsyncNodes": accepted_async_nodes,
            "rejectedAsyncNodes": rejected_async_nodes,
            "acceptedAsyncSamples": accepted_async_samples,
            "acceptedAsyncSteps": accepted_async_steps,
            "perNodeAsyncSamples": per_node_async_samples,
            "perNodeAsyncSteps": per_node_async_steps,
            "consumedAsyncKeys": consumed_keys,
            "asyncTelemetry": async_telemetry,
            "verdicts": verdicts,
        }

    def update_monotonic_speedup(
        self,
        *,
        current_sps: Optional[float],
        baseline_sps: Optional[float] = None,
        coord_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Track & compute monotonic speedup telemetry (`baselineStackSps`, `currentStackSps`, `monotonicSpeedupPct`)."""
        snap = coord_snapshot if isinstance(coord_snapshot, Mapping) else {}
        raw_snap = snap.get("raw") if isinstance(snap.get("raw"), Mapping) else {}
        for src in (snap, raw_snap):
            b_srv = src.get("baselineStackSps", src.get("baseline_stack_sps"))
            if _is_finite(b_srv) and float(b_srv) > 0.0:
                self.baseline_stack_sps = round(float(b_srv), 4)
            c_srv = src.get("currentStackSps", src.get("current_stack_sps"))
            if _is_finite(c_srv) and float(c_srv) > 0.0:
                self.current_stack_sps = round(float(c_srv), 4)
            reroute = src.get("autoReroutedReason", src.get("auto_rerouted_reason"))
            if isinstance(reroute, str) and reroute.strip():
                self.auto_rerouted_reason = reroute.strip()

        if baseline_sps is not None and _is_finite(baseline_sps) and float(baseline_sps) > 0.0:
            if self.baseline_stack_sps is None or self.baseline_stack_sps <= 0.0:
                self.baseline_stack_sps = round(float(baseline_sps), 4)
        if current_sps is not None and _is_finite(current_sps) and float(current_sps) > 0.0:
            self.current_stack_sps = round(float(current_sps), 4)

        mono = compute_monotonic_speedup_telemetry(
            baseline_stack_sps=self.baseline_stack_sps,
            current_stack_sps=self.current_stack_sps,
            solo_baseline_sps=baseline_sps,
        )
        self.baseline_stack_sps = mono["baselineStackSps"]
        self.current_stack_sps = mono["currentStackSps"]
        self.monotonic_speedup_pct = mono["monotonicSpeedupPct"]
        return {
            "baselineStackSps": self.baseline_stack_sps,
            "currentStackSps": self.current_stack_sps,
            "monotonicSpeedupPct": self.monotonic_speedup_pct,
            "autoReroutedReason": self.auto_rerouted_reason,
        }

    def get_status_telemetry_patch(self) -> Dict[str, Any]:
        """Return non-null async + monotonic speedup fields suitable for `_emit_status`."""
        patch: Dict[str, Any] = {}
        if self.baseline_stack_sps is not None:
            patch["baselineStackSps"] = self.baseline_stack_sps
        if self.current_stack_sps is not None:
            patch["currentStackSps"] = self.current_stack_sps
        if self.monotonic_speedup_pct is not None:
            patch["monotonicSpeedupPct"] = self.monotonic_speedup_pct
        if self.auto_rerouted_reason:
            patch["autoReroutedReason"] = self.auto_rerouted_reason
        if (
            self.active_async_node_ids
            or self.async_accepted_count > 0
            or self.async_rejected_stale_count > 0
            or self.async_rejected_cosine_count > 0
            or self.last_async_telemetry
        ):
            patch["asyncAcceptedCount"] = self.async_accepted_count
            patch["asyncRejectedStaleCount"] = self.async_rejected_stale_count
            patch["asyncRejectedCosineCount"] = self.async_rejected_cosine_count
            patch["asyncPendingCount"] = self.async_pending_count
            if self.last_staleness_tau is not None:
                patch["lastStalenessTau"] = self.last_staleness_tau
            if self.last_delta_compression_ratio is not None:
                patch["deltaCompressionRatio"] = self.last_delta_compression_ratio
        return patch

    def _record_round_history(self, entry: Dict[str, Any]) -> None:
        self.round_history.append(entry)
        if len(self.round_history) > MAX_ROUND_HISTORY:
            del self.round_history[:-MAX_ROUND_HISTORY]

    def publish_base_checkpoint(
        self,
        round_num: int,
        weights: Mapping[str, Any],
        *,
        adapter_config: Mapping[str, Any],
        adapter_version: str = "",
        delta_format: str = "safetensors",
        reason: str = "base_sync",
    ) -> Optional[str]:
        """Publish Round-0 or post-rollback checkpoint `round_num` to `:11438` and record in `AnchorCheckpointRing`."""
        try:
            ckpt_bytes, ckpt_sha, ckpt_fmt, sidecar_bytes, comp_ratio = self._encode_checkpoint_and_sidecar(
                weights,
                adapter_config=adapter_config,
                fmt=delta_format,
                metadata={"round": str(int(round_num)), "reason": str(reason)},
            )
            self._upload_checkpoint_with_async_meta(
                int(round_num),
                ckpt_bytes,
                sha256_hex=ckpt_sha,
                fmt=ckpt_fmt,
                adapter_version=adapter_version or f"sync-r{int(round_num)}",
                sidecar_zstd_bytes=sidecar_bytes,
            )
            self.last_checkpoint_round = int(round_num)
            self.last_checkpoint_sha256 = ckpt_sha
            if comp_ratio is not None:
                self.last_delta_compression_ratio = comp_ratio
            self._record_anchor_checkpoint(int(round_num), ckpt_sha, weights)
            zst_note = f", zstd={comp_ratio:.2f}x" if comp_ratio is not None else ""
            log(f"Published checkpoint round={round_num} ({reason}, sha256={ckpt_sha[:12]}{zst_note})")
            return ckpt_sha
        except Exception as exc:
            err_txt = f"publish_checkpoint_r{round_num}_failed: {type(exc).__name__}: {exc}"
            self.last_cluster_error = err_txt
            log(f"WARN: {err_txt}")
            return None

    def reset_momentum_on_rollback(
        self,
        round_num: int,
        restored_weights: Mapping[str, Any],
        *,
        adapter_config: Mapping[str, Any],
        delta_format: str = "safetensors",
    ) -> Optional[str]:
        """Zero outer DiLoCo momentum, reset `AnchorCheckpointRing`, and overwrite `:11438` checkpoint `round_num`."""
        self.outer_momentum_state = None
        ring = self._ensure_native_anchor_ring()
        rb_fn = getattr(ring, "record_rollback", None)
        if callable(rb_fn):
            try:
                rb_fn(int(round_num))
            except TypeError:
                try:
                    rb_fn()
                except Exception:
                    pass
            except Exception:
                pass
        elif callable(getattr(ring, "clear", None)):
            try:
                ring.clear()
            except Exception:
                pass
        return self.publish_base_checkpoint(
            int(round_num),
            restored_weights,
            adapter_config=adapter_config,
            adapter_version=f"rollback-r{int(round_num)}",
            delta_format=delta_format,
            reason="fit_control_rollback",
        )

    def enqueue_tier3_tasks(
        self,
        round_num: int,
        *,
        task_kind: str,
        items: Sequence[Mapping[str, Any]],
        base_model_digest: str = "",
        checkpoint_round: Optional[int] = None,
        checkpoint_sha256: Optional[str] = None,
        timeout_sec: int = 120,
        extra_payload: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Enqueue a Tier-3 (`eval_offload`) work unit batch on `:11438`."""
        if not items:
            return None
        wu_id = f"r{int(round_num)}-{task_kind}-{uuid.uuid4().hex[:8]}"
        payload_obj: Dict[str, Any] = {
            "kind": str(task_kind),
            "items": list(items),
            "checkpointSha256": str(checkpoint_sha256 or self.last_checkpoint_sha256 or ""),
        }
        if extra_payload:
            payload_obj.update(dict(extra_payload))
        wu = {
            "id": wu_id,
            "taskKind": str(task_kind),
            "checkpointRound": int(checkpoint_round) if checkpoint_round is not None else self.last_checkpoint_round,
            "checkpointSha256": str(checkpoint_sha256 or self.last_checkpoint_sha256 or ""),
            "baseModelDigest": str(base_model_digest or ""),
            "timeoutSec": int(timeout_sec),
            "payload": payload_obj,
        }
        resp = self.client.enqueue_workunits(int(round_num), [wu], raise_on_error=False)
        if resp is not None:
            out = dict(resp)
            out.setdefault("workUnitId", wu_id)
            return out
        return None

    def dispatch_tier3_eval(
        self,
        round_num: int,
        *,
        anchor_rows: Sequence[Mapping[str, Any]],
        fresh_rows: Optional[Sequence[Mapping[str, Any]]] = None,
        base_model_digest: str = "",
        checkpoint_round: Optional[int] = None,
        checkpoint_sha256: Optional[str] = None,
        eval_max_seq_len: int = 1024,
        timeout_sec: float = 45.0,
    ) -> Optional[Dict[str, Any]]:
        """Dispatch non-blocking Tier-3 `anchor_eval` (+ optional `fresh_eval`) work units for real NLL eval."""
        ckpt_r = int(checkpoint_round) if checkpoint_round is not None else self.last_checkpoint_round
        ckpt_sha = str(checkpoint_sha256 or self.last_checkpoint_sha256 or "").strip()
        anchor_wu_id: Optional[str] = None
        fresh_wu_id: Optional[str] = None
        if anchor_rows:
            a_resp = self.enqueue_tier3_tasks(
                int(round_num),
                task_kind="anchor_eval",
                items=list(anchor_rows),
                base_model_digest=base_model_digest,
                checkpoint_round=ckpt_r,
                checkpoint_sha256=ckpt_sha,
                timeout_sec=max(15, int(math.ceil(timeout_sec))),
                extra_payload={"evalMaxSeqLen": int(eval_max_seq_len)},
            )
            if isinstance(a_resp, Mapping) and a_resp.get("workUnitId"):
                anchor_wu_id = str(a_resp["workUnitId"])
        if fresh_rows:
            f_resp = self.enqueue_tier3_tasks(
                int(round_num),
                task_kind="fresh_eval",
                items=list(fresh_rows),
                base_model_digest=base_model_digest,
                checkpoint_round=ckpt_r,
                checkpoint_sha256=ckpt_sha,
                timeout_sec=max(15, int(math.ceil(timeout_sec))),
                extra_payload={"evalMaxSeqLen": int(eval_max_seq_len)},
            )
            if isinstance(f_resp, Mapping) and f_resp.get("workUnitId"):
                fresh_wu_id = str(f_resp["workUnitId"])
        if not anchor_wu_id and not fresh_wu_id:
            return None
        return {
            "round": int(round_num),
            "anchorWuId": anchor_wu_id,
            "freshWuId": fresh_wu_id,
            "checkpointRound": ckpt_r,
            "checkpointSha256": ckpt_sha,
            "dispatchedAt": time.monotonic(),
            "timeoutSec": max(1.0, float(timeout_sec)),
        }

    @staticmethod
    def _eval_summary_from_tier3_result(
        result_obj: Mapping[str, Any],
        *,
        expected_checkpoint_sha256: str = "",
        category_weights: Optional[Dict[str, float]] = None,
        ref_task_losses: Optional[Dict[str, float]] = None,
    ) -> Optional[eval_metrics.EvalSummary]:
        """Validate & convert a Tier-3 real-NLL `anchor_eval`/`fresh_eval` result into an `EvalSummary`."""
        nll_mode = str(result_obj.get("nllMode") or result_obj.get("nll_mode") or "").strip().lower()
        if nll_mode and nll_mode != "real_nll":
            return None
        res_sha = str(result_obj.get("checkpointSha256") or result_obj.get("checkpoint_sha256") or "").strip()
        if expected_checkpoint_sha256 and res_sha and res_sha.lower() != expected_checkpoint_sha256.lower():
            return None
        raw_items = result_obj.get("results")
        if not isinstance(raw_items, list) or not raw_items:
            return None
        task_results: List[eval_metrics.TaskEvalResult] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("id") or item.get("task_id") or f"t3_{idx}")
            cat = str(item.get("category") or "general").strip().lower()
            tok_cnt_raw = item.get("tokenCount", item.get("token_count"))
            nll_sum_raw = item.get("nllSum", item.get("nll_sum"))
            loss_raw = item.get("loss")
            if tok_cnt_raw is None:
                # Reject stubbed results that lack real token counts when nllMode was not explicitly real_nll
                if nll_mode != "real_nll":
                    return None
                continue
            try:
                tok_cnt = int(tok_cnt_raw)
            except (TypeError, ValueError):
                continue
            if tok_cnt <= 0:
                continue
            if nll_sum_raw is not None and _is_finite(nll_sum_raw):
                nll_val = float(nll_sum_raw)
            elif loss_raw is not None and _is_finite(loss_raw):
                nll_val = float(loss_raw) * float(tok_cnt)
            else:
                continue
            if math.isfinite(nll_val):
                task_results.append(
                    eval_metrics.TaskEvalResult(
                        task_id=tid,
                        category=cat,
                        nll_sum=nll_val,
                        token_count=tok_cnt,
                    )
                )
        if not task_results:
            return None
        return eval_metrics.summarize_eval(
            task_results,
            category_weights=category_weights,
            ref_task_losses=ref_task_losses,
        )

    def collect_tier3_eval(
        self,
        dispatch_handle: Optional[Mapping[str, Any]],
        *,
        category_weights: Optional[Dict[str, float]] = None,
        ref_task_losses: Optional[Dict[str, float]] = None,
        wait_timeout_sec: Optional[float] = None,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Optional[eval_metrics.EvalSummary], Optional[eval_metrics.EvalSummary], float]:
        """Wait up to `wait_timeout_sec` for Tier-3 real-NLL eval; returns `(anchor, fresh, elapsed)` or `(None, None, elapsed)` for inline fallback."""
        if not isinstance(dispatch_handle, Mapping):
            return None, None, 0.0
        t0 = time.monotonic()
        r_num = int(dispatch_handle.get("round") or 0)
        anchor_id = dispatch_handle.get("anchorWuId")
        fresh_id = dispatch_handle.get("freshWuId")
        expected_sha = str(dispatch_handle.get("checkpointSha256") or "")
        budget = float(wait_timeout_sec if wait_timeout_sec is not None else dispatch_handle.get("timeoutSec", 45.0))
        deadline = t0 + max(0.1, budget)

        anchor_summary: Optional[eval_metrics.EvalSummary] = None
        fresh_summary: Optional[eval_metrics.EvalSummary] = None
        anchor_done = anchor_id is None
        fresh_done = fresh_id is None

        while not (anchor_done and fresh_done):
            if stop_check is not None and stop_check():
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            poll_wait = min(5, max(0, int(math.floor(rem))))
            polled = self.client.poll_round_workunits(r_num, wait_sec=poll_wait, raise_on_error=False)
            if not polled.get("ok") and polled.get("notFound"):
                break
            for wu in polled.get("workunits") or []:
                if not isinstance(wu, Mapping):
                    continue
                wid = str(wu.get("id") or wu.get("workUnitId") or "").strip()
                status = str(wu.get("status") or "").strip().lower()
                is_failed = (wu.get("ok") is False) or status in ("failed", "error", "expired", "stale")
                is_completed = (wu.get("ok") is True and isinstance(wu.get("result"), Mapping)) or (
                    status in ("completed", "done") and isinstance(wu.get("result"), Mapping)
                )
                if anchor_id and wid == str(anchor_id) and not anchor_done:
                    if is_completed:
                        anchor_summary = self._eval_summary_from_tier3_result(
                            wu["result"],
                            expected_checkpoint_sha256=expected_sha,
                            category_weights=category_weights,
                            ref_task_losses=ref_task_losses,
                        )
                        anchor_done = True
                    elif is_failed:
                        anchor_done = True
                elif fresh_id and wid == str(fresh_id) and not fresh_done:
                    if is_completed:
                        fresh_summary = self._eval_summary_from_tier3_result(
                            wu["result"],
                            expected_checkpoint_sha256=expected_sha,
                            category_weights=category_weights,
                            ref_task_losses=None,
                        )
                        fresh_done = True
                    elif is_failed:
                        fresh_done = True
            if anchor_done and fresh_done:
                break
            if poll_wait == 0:
                time.sleep(min(0.15, max(0.02, deadline - time.monotonic())))

        return anchor_summary, fresh_summary, round(time.monotonic() - t0, 2)

    def collect_tier3_workunit_results(
        self,
        round_num: int,
        *,
        task_kind: str,
        wait_timeout_sec: float = 0.0,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """Collect completed Tier-3 workunit result payloads for `(round_num, task_kind)` with bounded wait."""
        deadline = time.monotonic() + max(0.0, float(wait_timeout_sec))
        target_kind = str(task_kind or "").strip().lower()
        while True:
            rem = deadline - time.monotonic()
            poll_wait = min(3, max(0, int(math.floor(rem)))) if rem > 0.0 else 0
            polled = self.client.poll_round_workunits(int(round_num), wait_sec=poll_wait, raise_on_error=False)
            found: List[Dict[str, Any]] = []
            for wu in polled.get("workunits") or []:
                if not isinstance(wu, Mapping):
                    continue
                res = wu.get("result")
                if not isinstance(res, Mapping):
                    continue
                w_kind = str(wu.get("taskKind") or wu.get("kind") or res.get("kind") or "").strip().lower()
                if w_kind != target_kind:
                    continue
                status = str(wu.get("status") or "").strip().lower()
                if wu.get("ok") is True or status in ("completed", "done"):
                    found.append(dict(res))
            if found or rem <= 0.0 or (stop_check is not None and stop_check()) or polled.get("notFound"):
                return found
            if poll_wait == 0:
                time.sleep(min(0.15, max(0.02, deadline - time.monotonic())))

    @staticmethod
    def filter_dpo_rows_with_scores(
        rows: Sequence[Mapping[str, Any]],
        dpo_results: Sequence[Mapping[str, Any]],
        *,
        min_keep_fraction: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Filter DPO preference rows using Tier-3 `dpo_scoring` verdicts without starving the batch."""
        row_list = [dict(r) for r in rows]
        if not row_list or not dpo_results:
            return row_list
        drop_indices: set[int] = set()
        drop_ids: set[str] = set()
        for res in dpo_results:
            for sc in (res.get("items") or res.get("scores") or []):
                if not isinstance(sc, Mapping):
                    continue
                if sc.get("keep") is False:
                    if sc.get("index") is not None:
                        try:
                            drop_indices.add(int(sc["index"]))
                        except (TypeError, ValueError):
                            pass
                    if sc.get("id") is not None:
                        drop_ids.add(str(sc["id"]))
        if not drop_indices and not drop_ids:
            return row_list
        kept = [
            r
            for idx, r in enumerate(row_list)
            if idx not in drop_indices and str(r.get("id") or "") not in drop_ids
        ]
        min_rows = max(1, min(len(row_list), int(math.ceil(len(row_list) * float(min_keep_fraction)))))
        if len(kept) < min_rows:
            return row_list
        return kept

    def prewarm(
        self,
        *,
        base_model_tag: str = "",
        base_model_digest: str = "",
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
        max_seq_len: Optional[int] = None,
        sync_every_steps: Optional[int] = None,
        start_round: int = 0,
        parallelism_mode: Optional[str] = None,
        pipeline_stage0_supported: Optional[bool] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Trigger parallel worker GPU model pre-loading on :11438 at t=0s (best-effort, non-fatal)."""
        eff_pmode = str(parallelism_mode or self.parallelism_mode or "auto").strip().lower()
        eff_pp_ok = (
            self.pipeline_stage0_supported
            if pipeline_stage0_supported is None
            else bool(pipeline_stage0_supported)
        )
        eff_master_addr = (
            str(master_addr).strip()
            if (master_addr is not None and str(master_addr).strip())
            else self.master_addr
        )
        eff_master_port = int(master_port) if master_port is not None else self.master_port
        try:
            resp = self.client.prewarm_session(
                self.session_id,
                base_model_tag=base_model_tag,
                base_model_digest=base_model_digest,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                max_seq_len=max_seq_len,
                sync_every_steps=sync_every_steps,
                start_round=start_round,
                parallelism_mode=eff_pmode,
                pipeline_stage0_supported=eff_pp_ok,
                master_addr=eff_master_addr,
                master_port=eff_master_port,
                raise_on_error=False,
            )
            if resp is not None:
                plan_mode = (
                    (resp.get("plan") or {}).get("parallelismMode")
                    if isinstance(resp.get("plan"), Mapping)
                    else resp.get("parallelismMode")
                )
                log(
                    f"Cluster :11438 parallel prewarm sent (session={self.session_id}, "
                    f"start_round={int(start_round)}, mode={plan_mode or eff_pmode}, "
                    f"ppStage0={eff_pp_ok}, master={eff_master_addr}:{eff_master_port}, "
                    f"tag={base_model_tag!r}, "
                    f"digest={(base_model_digest[:20] if base_model_digest else '')!r})"
                )
            else:
                log(
                    f"Cluster :11438 prewarm skipped/unsupported (session={self.session_id}, "
                    f"start_round={int(start_round)}); workers will wake at round begin."
                )
            return resp
        except Exception as exc:
            log(f"WARN: Cluster :11438 prewarm failed non-fatally ({type(exc).__name__}: {exc})")
            return None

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
        use_rslora: Optional[bool] = None,
        target_modules: Optional[Sequence[str]] = None,
        train_method: Optional[str] = None,
        parallelism_mode: Optional[str] = None,
        pipeline_stage0_supported: Optional[bool] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        learning_rate: Optional[float] = None,
        learning_rate_end: Optional[float] = None,
        weight_decay: Optional[float] = None,
        max_grad_norm: Optional[float] = None,
        train_on_responses_only: Optional[bool] = None,
        packing: Optional[bool] = None,
        grpo_beta: Optional[float] = None,
        dpo_beta: Optional[float] = None,
        base_checkpoint_round: Optional[int] = None,
        base_checkpoint_sha256: Optional[str] = None,
        session_seed: Optional[int] = None,
        global_step_start: Optional[int] = None,
        warmup_steps_remaining: Optional[int] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        merged_extra: Dict[str, Any] = dict(extra or {})
        if use_rslora is not None:
            merged_extra["useRslora"] = bool(use_rslora)
        eff_parallelism = str(parallelism_mode or self.parallelism_mode or "auto").strip().lower()
        eff_pp_ok = (
            self.pipeline_stage0_supported
            if pipeline_stage0_supported is None
            else bool(pipeline_stage0_supported)
        )
        eff_master_addr = (
            str(master_addr).strip()
            if (master_addr is not None and str(master_addr).strip())
            else self.master_addr
        )
        eff_master_port = int(master_port) if master_port is not None else self.master_port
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
                train_method=train_method,
                parallelism_mode=eff_parallelism,
                pipeline_stage0_supported=eff_pp_ok,
                master_addr=eff_master_addr,
                master_port=eff_master_port,
                learning_rate=learning_rate,
                learning_rate_end=learning_rate_end,
                weight_decay=weight_decay,
                max_grad_norm=max_grad_norm,
                train_on_responses_only=train_on_responses_only,
                packing=packing,
                grpo_beta=grpo_beta,
                dpo_beta=dpo_beta,
                base_checkpoint_round=base_checkpoint_round if base_checkpoint_round is not None else self.last_checkpoint_round,
                base_checkpoint_sha256=base_checkpoint_sha256 or self.last_checkpoint_sha256 or None,
                session_seed=session_seed,
                global_step_start=global_step_start,
                warmup_steps_remaining=warmup_steps_remaining,
                require_cluster=self.require_cluster,
                server_node_id=self.server_node_id,
                extra=merged_extra or None,
            )
            self.last_cluster_error = None
            self.last_degraded_solo_reason = None
            if use_rslora is not None:
                info["useRslora"] = bool(use_rslora)
            async_node_ids = self._extract_async_node_ids(info)
            info["asyncNodeIds"] = list(async_node_ids)
            info["asyncNodes"] = list(async_node_ids)
            self.active_async_node_ids = list(async_node_ids)
            if async_node_ids:
                info["isSolo"] = False
            self.update_monotonic_speedup(current_sps=None, coord_snapshot=info)
            # Adopt canonical coordinator server nodeId (e.g. "node-coordinator" vs hostname)
            cur_low = self.server_node_id.lower()
            cur_prefixed = cur_low if cur_low.startswith("node-") else f"node-{cur_low}"
            for p in info.get("participants") or []:
                if not isinstance(p, Mapping):
                    continue
                pid = str(p.get("nodeId") or "").strip()
                if not pid:
                    continue
                pl = pid.lower()
                prole = str(p.get("role") or p.get("nodeMode") or "").strip().lower()
                if pl == cur_low or pl == cur_prefixed or prole == "server":
                    if pid != self.server_node_id:
                        log(f"Cluster :11438 canonicalized server_node_id: {self.server_node_id!r} -> {pid!r}")
                        self.server_node_id = pid
                    break
            log(
                f"Cluster :11438 round {round_num} begin: isSolo={info['isSolo']}, "
                f"mode={info.get('parallelismMode', eff_parallelism)}, "
                f"participants={len(info['participants'])}, async={len(async_node_ids)}, "
                f"tier3={len(info['tier3Nodes'])}, "
                f"tag={base_model_tag!r}, digest={(base_model_digest[:20] if base_model_digest else '')!r}"
            )
            return info
        except Exception as exc:
            err_msg = f"begin_round({round_num}) failed: {type(exc).__name__}: {exc}"
            self.last_cluster_error = err_msg
            self.last_degraded_solo_reason = err_msg
            if self.require_cluster:
                log(f"ERROR: requireCluster=True and {err_msg}; refusing silent solo fallback.")
                raise
            log(
                f"WARN: Cluster :11438 {err_msg}; "
                f"degrading round {round_num} to solo mode (clusterError emitted loudly)."
            )
            return {
                "round": int(round_num),
                "isSolo": True,
                "parallelismMode": "solo_degraded",
                "serverProfile": {},
                "participants": [{"nodeId": self.server_node_id, "nodeMode": "server"}],
                "tier3Nodes": [],
                "loraR": lora_r,
                "loraAlpha": lora_alpha,
                "useRslora": bool(use_rslora) if use_rslora is not None else True,
                "targetModules": list(target_modules or []),
                "fallbackSoloReason": err_msg,
                "clusterError": err_msg,
                "degradedSoloReason": err_msg,
            }

    def _fetch_cluster_lease_health(
        self,
        pending_node_ids: Sequence[str],
    ) -> Tuple[str, Dict[str, Tuple[str, str]]]:
        """Inspect live `:11438` leases for pending workers.

        Returns `(status_kind, per_node)` where `status_kind` is `"ok"`, `"not_found_404"`,
        or `"unreachable"`, and each node maps to `(state, reason)` with `state` in
        `{"healthy", "fatal", "unhealthy"}`.
        """
        try:
            resp = self.client._request_json("GET", "/oflo/cluster/status", timeout_sec=3.0, retries=1)
        except cluster_client.ClusterHttpError as exc:
            if exc.status == 404:
                return "not_found_404", {}
            return "unreachable", {nid: ("unhealthy", f"http_{exc.status}") for nid in pending_node_ids}
        except Exception as exc:
            return "unreachable", {nid: ("unhealthy", f"{type(exc).__name__}") for nid in pending_node_ids}

        raw_leases = resp.get("leases") if isinstance(resp, Mapping) else None
        if not isinstance(raw_leases, list):
            nested_status = resp.get("status") if isinstance(resp, Mapping) else None
            if isinstance(nested_status, Mapping) and isinstance(nested_status.get("leases"), list):
                raw_leases = nested_status.get("leases")
        if not isinstance(raw_leases, list):
            return "not_found_404", {}

        by_id: Dict[str, Mapping[str, Any]] = {}
        for rec in raw_leases:
            if not isinstance(rec, Mapping):
                continue
            rid = str(rec.get("nodeId") or rec.get("node_id") or "").strip()
            if rid:
                by_id[rid.lower()] = rec

        now_utc = datetime.now(timezone.utc)
        out: Dict[str, Tuple[str, str]] = {}
        for nid in pending_node_ids:
            rec = by_id.get(str(nid).strip().lower())
            if rec is None:
                out[nid] = ("fatal", "lease_missing_or_disconnected")
                continue
            lease_state = str(rec.get("leaseState") or rec.get("lease_state") or "").strip().lower()
            if lease_state in ("expired", "opted_out"):
                out[nid] = ("fatal", f"lease_{lease_state}")
                continue
            if lease_state and lease_state != "active":
                out[nid] = ("unhealthy", f"lease_{lease_state}")
                continue
            exp_dt = _parse_iso_utc(rec.get("expiresUtc") or rec.get("expires_utc"))
            if exp_dt is not None and exp_dt <= now_utc:
                out[nid] = ("fatal", "lease_expired_utc")
                continue
            cap = rec.get("capability") if isinstance(rec.get("capability"), Mapping) else {}
            if cap.get("online") is False:
                out[nid] = ("fatal", "worker_offline")
                continue
            phase = str(
                rec.get("workerPhase")
                or cap.get("workerPhase")
                or cap.get("worker_phase")
                or ""
            ).strip().lower()
            if phase == "error":
                err_txt = str(rec.get("workerError") or cap.get("workerError") or cap.get("worker_error") or "error").strip()
                out[nid] = ("fatal", f"phase_error:{err_txt[:80]}")
            elif phase in HEALTHY_BARRIER_WORKER_PHASES:
                out[nid] = ("healthy", f"active/{phase}")
            elif phase in UNHEALTHY_BARRIER_WORKER_PHASES or not phase:
                out[nid] = ("unhealthy", f"phase_{phase or 'empty'}")
            else:
                out[nid] = ("unhealthy", f"phase_unknown:{phase}")
        return "ok", out

    def _expected_remote_trainer_ids(self, round_info: Mapping[str, Any]) -> Tuple[List[str], bool]:
        """Return `(remote_trainer_node_ids, has_expected_scope)`, excluding eval_offload / solo_excluded."""
        raw_expected_ids = [
            str(x).strip() for x in (round_info.get("expectedTrainerNodeIds") or []) if str(x).strip()
        ]
        expected_remote: List[str] = []
        if raw_expected_ids:
            for pid in raw_expected_ids:
                if pid.lower() != self.server_node_id.lower() and pid not in expected_remote:
                    expected_remote.append(pid)
            return expected_remote, True
        raw_participants = list(round_info.get("participants") or [])
        for p in raw_participants:
            if isinstance(p, Mapping):
                p_fit = p.get("fit") if isinstance(p.get("fit"), Mapping) else {}
                p_tier = str(p_fit.get("tier") or p.get("tier") or "").strip().lower()
                if p_tier not in ("full_gpu", "cpu_offload", ""):
                    continue
                pid = str(p.get("nodeId") or p.get("node_id") or "").strip()
            else:
                pid = str(p).strip()
            if pid and pid.lower() != self.server_node_id.lower() and pid not in expected_remote:
                expected_remote.append(pid)
        return expected_remote, bool(raw_participants)

    def _wait_for_round_barrier(
        self,
        round_num: int,
        *,
        round_info: Mapping[str, Any],
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Lease-aware DiLoCo barrier wait.

        Round 1 ONLY extends timeout to `max(barrier_max_wait_sec, 660s)` while pending
        workers hold an ALIVE lease in a healthy active phase (`probing`/`pulling_shard`/
        `training`/`uploading_delta`/`syncing_model`/`ready`), while failing fast in `<= 15s`
        on lease expiry, disconnect, `error`, or `idle`. Round 2+ uses tight `barrier_max_wait_sec`.
        """
        expected_remote, has_expected_scope = self._expected_remote_trainer_ids(round_info)

        is_round_1 = int(round_num) == 1 or (
            int(round_num) >= 2
            and any(nid.lower() not in self._warm_remote_nodes for nid in expected_remote)
        )
        # Allow a 45s boot-phase grace on cold remote nodes while Python/Unsloth import before posting phase
        effective_unhealthy_drop_sec = (
            max(self.unhealthy_drop_sec, self.cold_boot_grace_sec)
            if is_round_1
            else self.unhealthy_drop_sec
        )
        normal_max_wait = float(self.barrier_max_wait_sec)
        cold_round1_max_wait = max(normal_max_wait, float(self.round1_cold_barrier_max_wait_sec))
        t0 = time.monotonic()
        unhealthy_since: Optional[float] = None
        last_progress_log = t0
        last: Dict[str, Any] = {
            "round": int(round_num),
            "readyToMerge": False,
            "pendingNodes": [],
            "completedNodes": [],
            "droppedNodes": [],
            "deltas": [],
        }

        def _append_dropped(resp: Dict[str, Any], node_ids: Sequence[str]) -> Dict[str, Any]:
            existing = [str(d) for d in (resp.get("droppedNodes") or []) if d]
            seen_d = {d.lower() for d in existing}
            for nid in node_ids:
                if nid and nid.lower() not in seen_d:
                    seen_d.add(nid.lower())
                    existing.append(nid)
            resp["droppedNodes"] = existing
            return resp

        while True:
            elapsed = time.monotonic() - t0
            provisional_budget = cold_round1_max_wait if is_round_1 else normal_max_wait
            rem_provisional = max(0.0, provisional_budget - elapsed)
            if self.unhealthy_drop_sec < 1.0 or rem_provisional < 1.0:
                req_wait_sec = 0
            else:
                req_wait_sec = min(
                    self.barrier_wait_sec,
                    max(1, int(math.floor(min(rem_provisional, self.unhealthy_drop_sec)))),
                )

            last = self.client.poll_barrier(round_num, wait_sec=req_wait_sec)
            if last.get("readyToMerge"):
                for nid in last.get("completedNodes") or []:
                    ns = str(nid).strip().lower()
                    if ns and ns != self.server_node_id.lower():
                        self._warm_remote_nodes.add(ns)
                return last
            if stop_check is not None and stop_check():
                return last

            now = time.monotonic()
            elapsed = now - t0

            completed_set = {str(n).strip().lower() for n in (last.get("completedNodes") or []) if str(n).strip()}
            dropped_set = {
                str(d.get("nodeId") if isinstance(d, Mapping) else d).strip().lower()
                for d in (last.get("droppedNodes") or [])
                if (d.get("nodeId") if isinstance(d, Mapping) else d)
            }
            expected_remote_set = {nid.lower() for nid in expected_remote}
            pending_remote = [
                str(n).strip()
                for n in (last.get("pendingNodes") or [])
                if str(n).strip()
                and str(n).strip().lower() != self.server_node_id.lower()
                and (not has_expected_scope or str(n).strip().lower() in expected_remote_set)
            ]
            if not pending_remote and expected_remote:
                pending_remote = [
                    nid for nid in expected_remote
                    if nid.lower() not in completed_set and nid.lower() not in dropped_set
                ]

            active_budget = normal_max_wait
            if pending_remote:
                status_kind, node_health = self._fetch_cluster_lease_health(pending_remote)
                if status_kind == "ok":
                    healthy_nodes = [n for n in pending_remote if node_health.get(n, ("unhealthy", ""))[0] == "healthy"]
                    fatal_nodes = [n for n in pending_remote if node_health.get(n, ("unhealthy", ""))[0] == "fatal"]
                    unhealthy_nodes = [n for n in pending_remote if node_health.get(n, ("unhealthy", ""))[0] != "healthy"]

                    if healthy_nodes:
                        unhealthy_since = None
                        active_budget = cold_round1_max_wait if is_round_1 else normal_max_wait
                        if now - last_progress_log >= 30.0:
                            last_progress_log = now
                            detail = {n: node_health[n][1] for n in pending_remote if n in node_health}
                            log(
                                f"Cluster round {round_num} barrier waiting "
                                f"(elapsed={elapsed:.0f}s/{active_budget:.0f}s): pending={detail}"
                            )
                    elif fatal_nodes and len(fatal_nodes) == len(pending_remote):
                        reasons = {n: node_health[n][1] for n in fatal_nodes}
                        log(
                            f"Cluster round {round_num} fast-dropping dead/error worker(s) {fatal_nodes} "
                            f"at barrier (elapsed={elapsed:.2f}s, reasons={reasons})."
                        )
                        return _append_dropped(last, fatal_nodes)
                    else:
                        if unhealthy_since is None:
                            unhealthy_since = now
                        unhealthy_elapsed = now - unhealthy_since
                        if unhealthy_elapsed >= effective_unhealthy_drop_sec:
                            reasons = {n: node_health.get(n, ("unhealthy", "unknown"))[1] for n in unhealthy_nodes}
                            log(
                                f"Cluster round {round_num} fast-dropping idle/unhealthy worker(s) {unhealthy_nodes} "
                                f"after {unhealthy_elapsed:.2f}s grace (reasons={reasons})."
                            )
                            return _append_dropped(last, unhealthy_nodes)
                        active_budget = min(normal_max_wait, elapsed + max(0.0, effective_unhealthy_drop_sec - unhealthy_elapsed))
                elif status_kind == "unreachable":
                    if unhealthy_since is None:
                        unhealthy_since = now
                    unhealthy_elapsed = now - unhealthy_since
                    if unhealthy_elapsed >= min(self.unhealthy_drop_sec, normal_max_wait):
                        log(
                            f"Cluster round {round_num} coordinator status unreachable for {unhealthy_elapsed:.2f}s; "
                            f"dropping pending worker(s) {pending_remote}."
                        )
                        return _append_dropped(last, pending_remote)
                else:
                    # Endpoint 404 on minimal mock coordinator: use normal timeout (never extend to 660s unverified).
                    active_budget = normal_max_wait

            if elapsed >= active_budget:
                log(
                    f"Cluster round {round_num} barrier timeout reached ({elapsed:.2f}s >= {active_budget:.2f}s); "
                    f"proceeding without pending worker(s) {pending_remote}."
                )
                return _append_dropped(last, pending_remote)

            sleep_s = min(self.barrier_poll_interval_sec, max(0.02, active_budget - elapsed))
            time.sleep(sleep_s)

    def end_session(self, reason: str = "stopped") -> bool:
        """Notify coordinator :11438 to cleanly exit cluster training mode (best-effort)."""
        try:
            ok = self.client.end_session(self.session_id, reason=reason, raise_on_error=False)
            log(f"Cluster :11438 end_session(session={self.session_id}, reason={reason}) -> ok={ok}")
            return ok
        except Exception as exc:
            log(f"WARN: Cluster :11438 end_session note ({type(exc).__name__}: {exc})")
            return False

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
        local_samples_per_sec: Optional[float] = None,
        local_tokens_per_sec: Optional[float] = None,
        adapter_config: Mapping[str, Any],
        round_info: Mapping[str, Any],
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
        status_path: Optional[Path] = None,
        base_model: str = "",
        train_method: str = "sft",
        round_train_t0: Optional[float] = None,
        baseline_stack_sps: Optional[float] = None,
    ) -> Dict[str, Any]:
        round_async_ids = self._extract_async_node_ids(round_info)
        if bool(round_info.get("isSolo", True)) and not round_async_ids:
            rec = {
                "round": int(round_num),
                "isSolo": True,
                "merged": False,
                "weights": dict(local_weights),
                "momentum": self.outer_momentum_state,
                "completedNodes": [self.server_node_id],
                "droppedNodes": [],
                "participatingNodes": 1,
                "totalSampleCount": max(1, int(local_sample_count)),
                "totalStepsCompleted": max(1, int(steps_completed)),
                "nodeMetrics": [
                    {
                        "nodeId": self.server_node_id,
                        "sampleCount": max(1, int(local_sample_count)),
                        "stepsCompleted": max(1, int(steps_completed)),
                        "stepsPerSec": float(steps_per_sec),
                        "tokensPerSec": float(local_tokens_per_sec) if local_tokens_per_sec is not None else None,
                    }
                ],
                "checkpointSha256": None,
                "mergedAsyncCount": 0,
            }
            self._record_round_history(
                {"round": int(round_num), "isSolo": True, "completedNodes": [self.server_node_id], "droppedNodes": []}
            )
            return rec

        def _local_fallback_record(reason: str) -> Dict[str, Any]:
            expected_remote_ids, _ = self._expected_remote_trainer_ids(round_info)
            rec = {
                "round": int(round_num),
                "isSolo": False,
                "merged": False,
                "fallbackLocal": True,
                "fallbackReason": reason,
                "weights": dict(local_weights),
                "momentum": self.outer_momentum_state,
                "completedNodes": [self.server_node_id],
                "droppedNodes": expected_remote_ids,
                "participatingNodes": 1,
                "totalSampleCount": max(1, int(local_sample_count)),
                "totalStepsCompleted": max(1, int(steps_completed)),
                "nodeMetrics": [
                    {
                        "nodeId": self.server_node_id,
                        "sampleCount": max(1, int(local_sample_count)),
                        "stepsCompleted": max(1, int(steps_completed)),
                        "stepsPerSec": float(steps_per_sec),
                        "tokensPerSec": float(local_tokens_per_sec) if local_tokens_per_sec is not None else None,
                    }
                ],
                "checkpointSha256": None,
                "mergedAsyncCount": 0,
            }
            self.last_cluster_error = reason
            self.last_degraded_solo_reason = reason
            self._record_round_history(
                {
                    "round": int(round_num),
                    "isSolo": False,
                    "fallbackLocal": True,
                    "fallbackReason": reason,
                    "completedNodes": [self.server_node_id],
                    "droppedNodes": expected_remote_ids,
                }
            )
            return rec

        local_bytes, local_sha, norm_fmt = cluster_trainer.serialize_weights_payload(
            local_weights,
            adapter_config=adapter_config,
            fmt=delta_format,
            metadata={"node_id": self.server_node_id, "round": str(int(round_num))},
        )
        try:
            self.client.upload_delta(
                round_num,
                node_id=self.server_node_id,
                payload_bytes=local_bytes,
                sample_count=max(1, int(local_sample_count)),
                actual_trained_samples=max(1, int(local_sample_count)),
                steps_completed=max(1, int(steps_completed)),
                samples_per_sec=float(local_samples_per_sec) if local_samples_per_sec is not None else None,
                steps_per_sec=float(steps_per_sec),
                tokens_per_sec=float(local_tokens_per_sec) if local_tokens_per_sec is not None else None,
                base_checkpoint_sha256=self.last_checkpoint_sha256 or None,
                fmt=norm_fmt,
                sha256_hex=local_sha,
            )
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            if "not initialized" in err_detail.lower() and not self.require_cluster:
                log(f"Coordinator restart detected during upload_delta({round_num}); attempting idempotent re-begin once...")
                try:
                    self.begin_round(round_num, sample_count=max(1, int(local_sample_count)))
                    self.client.upload_delta(
                        round_num,
                        node_id=self.server_node_id,
                        payload_bytes=local_bytes,
                        sample_count=max(1, int(local_sample_count)),
                        actual_trained_samples=max(1, int(local_sample_count)),
                        steps_completed=max(1, int(steps_completed)),
                        samples_per_sec=float(local_samples_per_sec) if local_samples_per_sec is not None else None,
                        steps_per_sec=float(steps_per_sec),
                        tokens_per_sec=float(local_tokens_per_sec) if local_tokens_per_sec is not None else None,
                        base_checkpoint_sha256=self.last_checkpoint_sha256 or None,
                        fmt=norm_fmt,
                        sha256_hex=local_sha,
                    )
                except Exception as retry_exc:
                    err_detail = f"{type(retry_exc).__name__}: {retry_exc}"
                    return _local_fallback_record(f"upload_delta_failed: {err_detail}")
            else:
                log(
                    f"WARN: Cluster round {round_num} upload_delta failed ({err_detail}); "
                    f"gracefully falling back to local coordinator trained weights for this round."
                )
                return _local_fallback_record(f"upload_delta_failed: {err_detail}")

        try:
            barrier = self._wait_for_round_barrier(
                round_num,
                round_info=round_info,
                stop_check=stop_check,
            )
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            log(
                f"WARN: Cluster round {round_num} barrier wait failed ({err_detail}); "
                f"gracefully falling back to local coordinator trained weights for this round."
            )
            return _local_fallback_record(f"barrier_failed: {err_detail}")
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
        node_metrics: List[Dict[str, Any]] = [
            {
                "nodeId": self.server_node_id,
                "sampleCount": max(1, int(local_sample_count)),
                "stepsCompleted": max(1, int(steps_completed)),
                "stepsPerSec": float(steps_per_sec),
                "tokensPerSec": float(local_tokens_per_sec) if local_tokens_per_sec is not None else None,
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
                remote_w, _, _, w_bytes, r_bytes = self._decode_delta_entry(d_entry)
                if w_bytes > 0 and r_bytes > 0 and r_bytes > w_bytes:
                    self.last_delta_compression_ratio = round(float(r_bytes) / float(w_bytes), 3)
                r_samples = max(1, int(d_entry.get("sampleCount") or 1))
                r_steps = int(d_entry.get("stepsCompleted") or 0)
                r_sps = float(d_entry.get("stepsPerSec") or d_entry.get("observedStepsPerSec") or 0.0)
                r_tps_raw = d_entry.get("tokensPerSec") or d_entry.get("trainTokensPerSec")
                r_tps = float(r_tps_raw) if r_tps_raw is not None else None
                updates.append(
                    {
                        "nodeId": nid,
                        "nodeMode": str(d_entry.get("nodeMode") or "worker"),
                        "sampleCount": r_samples,
                        "vramTotalMb": float(d_entry.get("vramTotalMb") or 0.0),
                        "weights": remote_w,
                    }
                )
                node_metrics.append(
                    {
                        "nodeId": nid,
                        "sampleCount": r_samples,
                        "stepsCompleted": r_steps,
                        "stepsPerSec": r_sps,
                        "tokensPerSec": r_tps,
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

        # Drain eligible bounded-async Wi-Fi deltas returned by GET /barrier
        async_deltas_raw = self._extract_async_deltas_from_barrier(barrier)
        barrier_async_ids = self._extract_async_node_ids(round_info, barrier)
        self.active_async_node_ids = list(barrier_async_ids)
        self.async_pending_count = len(async_deltas_raw)
        has_active_async_cohort = bool(async_deltas_raw or barrier_async_ids)
        async_candidates, async_key_map, corrupt_keys, comp_ratios = self._build_async_candidates(
            async_deltas_raw, round_num
        )
        valid_wired_updates = [u for u in updates if not u.get("dropped") and isinstance(u.get("weights"), Mapping)]

        async_merge_out: Optional[Dict[str, Any]] = None
        if (async_candidates or has_active_async_cohort) and _get_async_diloco_merge() is not None:
            async_merge_out = self._run_bounded_async_merge(
                round_num,
                base_weights=base_weights,
                wired_updates=valid_wired_updates,
                async_candidates=async_candidates,
                key_map=async_key_map,
                corrupt_consumed_keys=corrupt_keys,
                comp_ratios=comp_ratios,
                train_method=train_method,
                has_active_async_cohort=has_active_async_cohort,
            )

        consumed_async_keys: List[str] = list(corrupt_keys)
        async_telemetry: Optional[Dict[str, Any]] = None
        merged_async_count = 0
        async_sample_count = 0

        if async_merge_out is not None and async_merge_out.get("mergedWeights"):
            merged_weights = async_merge_out["mergedWeights"]
            new_momentum = async_merge_out["newMomentum"]
            delta_l2_norm = async_merge_out["deltaL2Norm"]
            merged_async_count = int(async_merge_out["mergedAsyncCount"])
            async_sample_count = int(async_merge_out["acceptedAsyncSamples"])
            consumed_async_keys = list(async_merge_out["consumedAsyncKeys"])
            async_telemetry = dict(async_merge_out["asyncTelemetry"])
            completed_ids = [str(u["nodeId"]) for u in valid_wired_updates if u.get("nodeId")]
            per_node_samples = dict(async_merge_out.get("perNodeAsyncSamples") or {})
            per_node_steps = dict(async_merge_out.get("perNodeAsyncSteps") or {})
            for anid in async_merge_out["acceptedAsyncNodes"]:
                if anid not in completed_ids:
                    completed_ids.append(anid)
                a_sc = max(1, int(per_node_samples.get(anid) or 1))
                a_st = max(0, int(per_node_steps.get(anid) or 0))
                node_metrics.append(
                    {
                        "nodeId": anid,
                        "sampleCount": a_sc,
                        "stepsCompleted": a_st,
                        "stepsPerSec": 0.0,
                        "tokensPerSec": None,
                        "asyncReplica": True,
                    }
                )
            dropped_ids = sorted(
                set(barrier_dropped)
                | {str(u.get("nodeId")) for u in updates if u.get("dropped") and u.get("nodeId")}
            )
            eff_acfg = dict(adapter_config)
            participating_nodes = len(completed_ids)
        else:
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
            merged_weights = agg["newWeights"]
            new_momentum = agg["momentum"]
            delta_l2_norm = agg["deltaL2Norm"]
            completed_ids = [c["nodeId"] for c in agg["completedNodes"]]
            dropped_ids = sorted(
                set(barrier_dropped)
                | {str(d.get("nodeId")) for d in agg.get("droppedNodes", []) if isinstance(d, Mapping) and d.get("nodeId")}
            )
            eff_acfg = dict(agg.get("adapterConfig") or adapter_config)
            participating_nodes = int(agg["participatingNodes"])

        total_sample_count = sum(int(nm.get("sampleCount") or 0) for nm in node_metrics)
        total_steps_completed = sum(int(nm.get("stepsCompleted") or 0) for nm in node_metrics)

        # Compute Invariant #0 monotonic speedup telemetry & per-peer contributions BEFORE POST /checkpoint
        # so Rust MonotonicSpeedupGuard receives baselineStackSps, currentStackSps, and peerContributions
        # on EVERY multi-node commit (both wired-only DiLoCo and Hybrid Async DiLoCo).
        eff_wall_s: Optional[float] = None
        if round_train_t0 is not None and _is_finite(round_train_t0):
            eff_wall_s = max(1e-3, time.time() - float(round_train_t0))
        elif local_samples_per_sec is not None and _is_finite(local_samples_per_sec) and float(local_samples_per_sec) > 0.0:
            eff_wall_s = max(1e-3, float(max(1, int(local_sample_count))) / float(local_samples_per_sec))
        elif _is_finite(steps_per_sec) and float(steps_per_sec) > 0.0 and int(steps_completed) > 0:
            eff_wall_s = max(1e-3, float(int(steps_completed)) / float(steps_per_sec))

        round_current_sps: Optional[float] = (
            round(float(max(1, total_sample_count)) / eff_wall_s, 4) if (eff_wall_s is not None and eff_wall_s > 0.0) else None
        )
        eff_base_sps = baseline_stack_sps
        if (eff_base_sps is None or not _is_finite(eff_base_sps) or float(eff_base_sps) <= 0.0):
            if self.baseline_stack_sps is not None and self.baseline_stack_sps > 0.0:
                eff_base_sps = self.baseline_stack_sps
            elif local_samples_per_sec is not None and _is_finite(local_samples_per_sec) and float(local_samples_per_sec) > 0.0:
                eff_base_sps = float(local_samples_per_sec)
            elif eff_wall_s is not None and eff_wall_s > 0.0:
                eff_base_sps = float(max(1, int(local_sample_count))) / eff_wall_s

        peer_contributions: Dict[str, float] = {}
        if eff_wall_s is not None and eff_wall_s > 0.0:
            srv_low = self.server_node_id.lower()
            for nm in node_metrics:
                nid = str(nm.get("nodeId") or "").strip()
                if not nid or nid.lower() == srv_low:
                    continue
                n_sc = max(0, int(nm.get("sampleCount") or 0))
                peer_contributions[nid] = round(peer_contributions.get(nid, 0.0) + (float(n_sc) / eff_wall_s), 4)
            if async_merge_out is not None:
                for rej_nid in async_merge_out.get("rejectedAsyncNodes") or []:
                    if rej_nid and rej_nid.lower() != srv_low:
                        peer_contributions.setdefault(str(rej_nid), 0.0)
            for d_nid in dropped_ids:
                if d_nid and d_nid.lower() != srv_low:
                    peer_contributions.setdefault(str(d_nid), 0.0)

        mono_dl = self.update_monotonic_speedup(
            current_sps=round_current_sps,
            baseline_sps=eff_base_sps,
            coord_snapshot=round_info,
        )

        ckpt_bytes, ckpt_sha, ckpt_fmt, sidecar_bytes, ckpt_comp_ratio = self._encode_checkpoint_and_sidecar(
            merged_weights,
            adapter_config=eff_acfg,
            fmt=norm_fmt,
            metadata={"round": str(int(round_num)), "merged": "true"},
        )
        if ckpt_comp_ratio is not None and self.last_delta_compression_ratio is None:
            self.last_delta_compression_ratio = ckpt_comp_ratio

        commit_telemetry: Dict[str, Any] = dict(async_telemetry or {})
        if mono_dl.get("baselineStackSps") is not None:
            commit_telemetry["baselineStackSps"] = mono_dl["baselineStackSps"]
        if mono_dl.get("currentStackSps") is not None:
            commit_telemetry["currentStackSps"] = mono_dl["currentStackSps"]
        if peer_contributions:
            commit_telemetry["peerContributions"] = peer_contributions
        if self.last_delta_compression_ratio is not None:
            commit_telemetry.setdefault("deltaCompressionRatio", self.last_delta_compression_ratio)
        if commit_telemetry:
            self.last_async_telemetry = dict(commit_telemetry)

        try:
            self._upload_checkpoint_with_async_meta(
                round_num,
                ckpt_bytes,
                sha256_hex=ckpt_sha,
                fmt=ckpt_fmt,
                adapter_version=f"cluster-r{int(round_num)}",
                consumed_async_keys=consumed_async_keys,
                async_telemetry=(commit_telemetry or None),
                sidecar_zstd_bytes=sidecar_bytes,
            )
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            log(
                f"WARN: Cluster round {round_num} upload_checkpoint failed ({err_detail}); "
                f"gracefully falling back to local coordinator trained weights for this round."
            )
            return _local_fallback_record(f"upload_checkpoint_failed: {err_detail}")
        self.outer_momentum_state = new_momentum
        self.last_checkpoint_round = int(round_num)
        self.last_checkpoint_sha256 = ckpt_sha
        self._record_anchor_checkpoint(int(round_num), ckpt_sha, merged_weights)
        async_note = (
            f", async_merged={merged_async_count}, consumed={len(consumed_async_keys)}, "
            f"beta_eff={async_merge_out['effectiveBeta']:.4f}"
            if async_merge_out is not None
            else ""
        )
        log(
            f"Cluster round {round_num} DiLoCo merge complete: completed={completed_ids}, "
            f"dropped={dropped_ids}, deltaL2={delta_l2_norm}, ckpt_sha={ckpt_sha[:12]}{async_note}"
        )
        self._record_round_history(
            {
                "round": int(round_num),
                "isSolo": False,
                "completedNodes": completed_ids,
                "droppedNodes": dropped_ids,
                "checkpointSha256": ckpt_sha,
                "mergedAsyncCount": merged_async_count,
            }
        )
        return {
            "round": int(round_num),
            "isSolo": False,
            "merged": True,
            "weights": merged_weights,
            "momentum": new_momentum,
            "completedNodes": completed_ids,
            "droppedNodes": dropped_ids,
            "participatingNodes": participating_nodes,
            "totalSampleCount": total_sample_count,
            "totalStepsCompleted": total_steps_completed,
            "nodeMetrics": node_metrics,
            "checkpointSha256": ckpt_sha,
            "deltaL2Norm": delta_l2_norm,
            "mergedAsyncCount": merged_async_count,
            "asyncSampleCount": async_sample_count,
            "consumedAsyncKeys": consumed_async_keys,
            "asyncTelemetry": commit_telemetry or None,
            "monotonicTelemetry": mono_dl,
        }

    def publish_pipeline_round(
        self,
        round_num: int,
        *,
        gathered_weights: Mapping[str, Any],
        sample_count: int,
        steps_completed: int,
        steps_per_sec: float,
        samples_per_sec: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        adapter_config: Mapping[str, Any],
        stage_node_ids: Sequence[str],
        delta_format: str = "safetensors",
        base_weights: Optional[Mapping[str, Any]] = None,
        round_info: Optional[Mapping[str, Any]] = None,
        train_method: str = "sft",
        pp_coord: Optional[Any] = None,
        round_train_t0: Optional[float] = None,
        baseline_stack_sps: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Upload Stage-0's gathered 1F1B delta, drain & merge eligible Wi-Fi async deltas, publish `.bin`+`.bin.zst`, and broadcast merged LoRA to wired stages."""
        payload_bytes, payload_sha, norm_fmt = cluster_trainer.serialize_weights_payload(
            gathered_weights,
            adapter_config=adapter_config,
            fmt=delta_format,
            metadata={"node_id": self.server_node_id, "round": str(int(round_num)), "parallelism": "pipeline_model_parallel"},
        )
        final_weights: Dict[str, Any] = dict(gathered_weights)
        merged_async_count = 0
        async_sample_count = 0
        async_steps_count = 0
        consumed_async_keys: List[str] = []
        async_telemetry: Optional[Dict[str, Any]] = None
        commit_telemetry: Dict[str, Any] = {}
        mono_pp: Dict[str, Any] = {}
        accepted_async_nodes: List[str] = []
        rejected_async_nodes: List[str] = []
        per_node_async_samples: Dict[str, int] = {}
        eff_pmode = "pipeline_model_parallel"
        published_sha = payload_sha

        try:
            self.client.upload_delta(
                round_num,
                node_id=self.server_node_id,
                payload_bytes=payload_bytes,
                sample_count=max(1, int(sample_count)),
                actual_trained_samples=max(1, int(sample_count)),
                steps_completed=max(1, int(steps_completed)),
                samples_per_sec=float(samples_per_sec) if samples_per_sec is not None else None,
                steps_per_sec=float(steps_per_sec),
                tokens_per_sec=float(tokens_per_sec) if tokens_per_sec is not None else None,
                base_checkpoint_sha256=self.last_checkpoint_sha256 or None,
                fmt=norm_fmt,
                sha256_hex=payload_sha,
            )
            barrier: Dict[str, Any] = {}
            try:
                barrier = self.client.poll_barrier(round_num, wait_sec=1)
            except Exception:
                barrier = {}

            async_deltas_raw = self._extract_async_deltas_from_barrier(barrier)
            async_node_ids = self._extract_async_node_ids(round_info, barrier)
            self.active_async_node_ids = list(async_node_ids)
            self.async_pending_count = len(async_deltas_raw)
            has_active_async_cohort = bool(
                async_deltas_raw
                or async_node_ids
                or (round_info and str(round_info.get("parallelismMode") or "").strip().lower() == "hybrid")
            )
            if has_active_async_cohort:
                eff_pmode = "hybrid"

            async_candidates, async_key_map, corrupt_keys, comp_ratios = self._build_async_candidates(
                async_deltas_raw, round_num
            )
            consumed_async_keys = list(corrupt_keys)

            if (async_candidates or has_active_async_cohort) and _get_async_diloco_merge() is not None:
                eff_base = base_weights if base_weights is not None else self._get_anchor_weights(max(0, int(round_num) - 1))
                if eff_base is not None:
                    wired_ref = [
                        {
                            "nodeId": self.server_node_id,
                            "nodeMode": "server",
                            "sampleCount": max(1, int(sample_count)),
                            "weights": dict(gathered_weights),
                        }
                    ]
                    async_merge_out = self._run_bounded_async_merge(
                        round_num,
                        base_weights=eff_base,
                        wired_updates=wired_ref,
                        async_candidates=async_candidates,
                        key_map=async_key_map,
                        corrupt_consumed_keys=corrupt_keys,
                        comp_ratios=comp_ratios,
                        train_method=train_method,
                        has_active_async_cohort=has_active_async_cohort,
                    )
                    if async_merge_out is not None and async_merge_out.get("mergedWeights"):
                        final_weights = dict(async_merge_out["mergedWeights"])
                        self.outer_momentum_state = async_merge_out["newMomentum"]
                        merged_async_count = int(async_merge_out["mergedAsyncCount"])
                        async_sample_count = int(async_merge_out["acceptedAsyncSamples"])
                        async_steps_count = int(async_merge_out["acceptedAsyncSteps"])
                        consumed_async_keys = list(async_merge_out["consumedAsyncKeys"])
                        async_telemetry = dict(async_merge_out["asyncTelemetry"])
                        accepted_async_nodes = list(async_merge_out["acceptedAsyncNodes"])
                        rejected_async_nodes = list(async_merge_out.get("rejectedAsyncNodes") or [])
                        per_node_async_samples = dict(async_merge_out.get("perNodeAsyncSamples") or {})

                        # Immediately scatter merged LoRA weights across wired 1F1B stages WITHOUT resetting inner AdamW moments!
                        if pp_coord is not None and merged_async_count > 0:
                            pp_coord.broadcast_lora_state(final_weights, reset_optimizer=False)
                            log(
                                f"Hybrid 1F1B round {round_num}: broadcast merged LoRA state "
                                f"(merged_async={merged_async_count}, beta_eff={async_merge_out['effectiveBeta']:.4f}) "
                                f"across wired stages {list(stage_node_ids)} with reset_optimizer=False"
                            )

            # Compute Invariant #0 monotonic speedup telemetry & per-peer contributions BEFORE POST /checkpoint
            total_pp_samples = max(1, int(sample_count)) + async_sample_count
            eff_wall_s: Optional[float] = None
            if round_train_t0 is not None and _is_finite(round_train_t0):
                eff_wall_s = max(1e-3, time.time() - float(round_train_t0))
            elif samples_per_sec is not None and _is_finite(samples_per_sec) and float(samples_per_sec) > 0.0:
                eff_wall_s = max(1e-3, float(max(1, int(sample_count))) / float(samples_per_sec))
            elif _is_finite(steps_per_sec) and float(steps_per_sec) > 0.0 and int(steps_completed) > 0:
                eff_wall_s = max(1e-3, float(int(steps_completed)) / float(steps_per_sec))

            pp_current_sps: Optional[float] = (
                round(float(total_pp_samples) / eff_wall_s, 4) if (eff_wall_s is not None and eff_wall_s > 0.0) else None
            )
            eff_base_sps = baseline_stack_sps
            if eff_base_sps is None or not _is_finite(eff_base_sps) or float(eff_base_sps) <= 0.0:
                if self.baseline_stack_sps is not None and self.baseline_stack_sps > 0.0:
                    eff_base_sps = self.baseline_stack_sps
                elif samples_per_sec is not None and _is_finite(samples_per_sec) and float(samples_per_sec) > 0.0:
                    eff_base_sps = float(samples_per_sec)

            peer_contributions: Dict[str, float] = {}
            if eff_wall_s is not None and eff_wall_s > 0.0:
                srv_low = self.server_node_id.lower()
                n_stages = max(1, len(stage_node_ids))
                per_stage_sps = round((float(max(1, int(sample_count))) / float(n_stages)) / eff_wall_s, 4)
                for s_nid in stage_node_ids:
                    sn = str(s_nid or "").strip()
                    if sn and sn.lower() != srv_low:
                        peer_contributions[sn] = per_stage_sps
                for a_nid in accepted_async_nodes:
                    an = str(a_nid or "").strip()
                    if an and an.lower() != srv_low:
                        a_sc = max(1, int(per_node_async_samples.get(an) or 1))
                        peer_contributions[an] = round(peer_contributions.get(an, 0.0) + (float(a_sc) / eff_wall_s), 4)
                for r_nid in rejected_async_nodes:
                    rn = str(r_nid or "").strip()
                    if rn and rn.lower() != srv_low:
                        peer_contributions.setdefault(rn, 0.0)

            mono_pp = self.update_monotonic_speedup(
                current_sps=pp_current_sps,
                baseline_sps=eff_base_sps,
                coord_snapshot=round_info,
            )

            ckpt_bytes, ckpt_sha, ckpt_fmt, sidecar_bytes, ckpt_comp_ratio = self._encode_checkpoint_and_sidecar(
                final_weights,
                adapter_config=adapter_config,
                fmt=norm_fmt,
                metadata={
                    "node_id": self.server_node_id,
                    "round": str(int(round_num)),
                    "parallelism": eff_pmode,
                    "merged_async": str(merged_async_count),
                },
            )
            if ckpt_comp_ratio is not None and self.last_delta_compression_ratio is None:
                self.last_delta_compression_ratio = ckpt_comp_ratio

            commit_telemetry = dict(async_telemetry or {})
            if mono_pp.get("baselineStackSps") is not None:
                commit_telemetry["baselineStackSps"] = mono_pp["baselineStackSps"]
            if mono_pp.get("currentStackSps") is not None:
                commit_telemetry["currentStackSps"] = mono_pp["currentStackSps"]
            if peer_contributions:
                commit_telemetry["peerContributions"] = peer_contributions
            if self.last_delta_compression_ratio is not None:
                commit_telemetry.setdefault("deltaCompressionRatio", self.last_delta_compression_ratio)
            if commit_telemetry:
                self.last_async_telemetry = dict(commit_telemetry)

            self._upload_checkpoint_with_async_meta(
                round_num,
                ckpt_bytes,
                sha256_hex=ckpt_sha,
                fmt=ckpt_fmt,
                adapter_version=f"{'hybrid' if eff_pmode == 'hybrid' else 'pipeline'}-r{int(round_num)}",
                consumed_async_keys=consumed_async_keys,
                async_telemetry=(commit_telemetry or None),
                sidecar_zstd_bytes=sidecar_bytes,
            )
            published_sha = ckpt_sha
            self.last_checkpoint_round = int(round_num)
            self.last_checkpoint_sha256 = ckpt_sha
            self._record_anchor_checkpoint(int(round_num), ckpt_sha, final_weights)
            log(
                f"Cluster {eff_pmode} round {round_num} published checkpoint "
                f"(stages={list(stage_node_ids)}, async_merged={merged_async_count}, "
                f"consumed={len(consumed_async_keys)}, sha256={ckpt_sha[:12]})"
            )
        except Exception as exc:
            err_txt = f"publish_pipeline_round({round_num}) note: {type(exc).__name__}: {exc}"
            self.last_cluster_error = err_txt
            log(f"WARN: {err_txt}")

        completed = list(stage_node_ids) if stage_node_ids else [self.server_node_id]
        for anid in accepted_async_nodes:
            if anid not in completed:
                completed.append(anid)
        self._record_round_history(
            {
                "round": int(round_num),
                "isSolo": False,
                "parallelismMode": eff_pmode,
                "completedNodes": completed,
                "droppedNodes": [],
                "checkpointSha256": self.last_checkpoint_sha256 or published_sha,
                "mergedAsyncCount": merged_async_count,
            }
        )
        return {
            "round": int(round_num),
            "isSolo": False,
            "merged": merged_async_count > 0,
            "weights": final_weights,
            "parallelismMode": eff_pmode,
            "completedNodes": completed,
            "droppedNodes": [],
            "participatingNodes": len(completed),
            "totalSampleCount": max(1, int(sample_count)) + async_sample_count,
            "totalStepsCompleted": max(1, int(steps_completed)) + async_steps_count,
            "asyncSampleCount": async_sample_count,
            "mergedAsyncCount": merged_async_count,
            "consumedAsyncKeys": consumed_async_keys,
            "asyncTelemetry": commit_telemetry or None,
            "monotonicTelemetry": mono_pp or None,
            "checkpointSha256": self.last_checkpoint_sha256 or published_sha,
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

    is_fresh_session = bool(getattr(args, "fresh_session", False))
    requested_session_id = str(getattr(args, "session_id", None) or "").strip()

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
    prev_sid = str(metrics.get("trainingSessionId") or "").strip()
    should_reset_fresh = apply_fresh_session_reset_if_needed(
        metrics,
        state_dir=state_dir,
        metrics_path=metrics_path,
        is_fresh_session=is_fresh_session,
        requested_session_id=requested_session_id,
    )
    if should_reset_fresh:
        resumed_ckpt_meta: Optional[Dict[str, Any]] = None
        log(
            f"Fresh session reset applied (session={metrics['trainingSessionId']}, prev_sid={prev_sid!r}); "
            f"cleared checkpoint_meta.json, round, globalStep, lossHistory, testingLossHistory."
        )
    else:
        resumed_ckpt_meta = load_checkpoint_meta(state_dir, expected_digest=base_model_digest)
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
    elif active_digest and not base_model_digest:
        base_model_digest = active_digest
        metrics["baseModelDigest"] = base_model_digest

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

    active_ver: str = adapter_state.read_active_model(active_model_path)[0]
    session_candidate_version: str = next_candidate_version(
        adapters_dir, metrics=metrics, active_version=active_ver
    )
    _atomic_write_json(metrics_path, metrics)
    log(
        f"Allocated monotonic session candidate adapterVersion={session_candidate_version} "
        f"(activeVersion={active_ver}, highestVersionNum={metrics.get('highestVersionNum')})"
    )

    round_num = int(metrics["round"])
    global_step = int(metrics["globalStep"])
    training_session_id = str(
        metrics.get("trainingSessionId")
        if should_reset_fresh
        else (requested_session_id or metrics.get("trainingSessionId") or str(uuid.uuid4()))
    )
    run_origin = "new" if (should_reset_fresh or round_num == 0) else "resume"
    metrics["trainingSessionId"] = training_session_id
    metrics["runOrigin"] = run_origin
    session_started_utc = datetime.now(timezone.utc).isoformat()
    cluster_cfg_top = cluster_trainer.ClusterTrainingConfig.from_dict(cfg)
    parallelism_mode = str(
        getattr(args, "parallelism_mode", None)
        or (cfg.get("clusterTraining") or {}).get("parallelismMode")
        or cfg.get("parallelismMode")
        or "auto"
    ).strip().lower()
    require_cluster = bool(
        getattr(args, "require_cluster", False)
        or (cfg.get("clusterTraining") or {}).get("requireCluster")
        or cfg.get("requireCluster")
    )
    train_on_responses_only = bool(cfg.get("train_on_responses_only", True))
    warm_optimizer_slot = method_runners.WarmOptimizerSlot(
        model_digest=base_model_digest,
        method=training_method,
    )
    _set_windows_keep_awake(True)
    loss_history: List[float] = list(metrics.get("lossHistory", []))
    loss_step_indices: List[int] = list(metrics.get("lossStepIndices", []))
    test_loss_history: List[float] = list(metrics.get("testingLossHistory", []))
    test_step_indices: List[int] = list(metrics.get("testingLossStepIndices", []))
    if len(loss_step_indices) != len(loss_history):
        start_g = max(0, global_step - len(loss_history))
        loss_step_indices = [start_g + i for i in range(len(loss_history))]
    if len(test_step_indices) != len(test_loss_history):
        test_step_indices = list(range(len(test_loss_history)))

    def _latest_measured_eval_loss() -> Optional[float]:
        if test_loss_history and _is_finite(test_loss_history[-1]):
            return float(test_loss_history[-1])
        live_v = metrics.get("liveTestingLoss")
        if _is_finite(live_v):
            return float(live_v)
        return None

    cluster_session: Optional[DynamicClusterRoundSession] = None

    def _emit_status(**fields: Any) -> Dict[str, Any]:
        payload = build_session_status_fields(
            fields,
            candidate_version=session_candidate_version,
            active_version=active_ver,
            highest_version_num=int(metrics.get("highestVersionNum", 0) or 0),
            latest_eval_loss=_latest_measured_eval_loss(),
            eval_loss_history=test_loss_history,
            testing_loss_step_indices=test_step_indices,
        )
        payload.setdefault("trainingSessionId", training_session_id)
        payload.setdefault("runOrigin", run_origin)
        payload.setdefault("freshSession", is_fresh_session)
        payload.setdefault("parallelismMode", parallelism_mode)
        if cluster_session is not None:
            for tk, tv in cluster_session.get_status_telemetry_patch().items():
                payload.setdefault(tk, tv)
        for mk in ("baselineStackSps", "currentStackSps", "monotonicSpeedupPct"):
            if mk not in payload and _is_finite(metrics.get(mk)):
                payload[mk] = float(metrics[mk])
        return update_status(status_path, **payload)

    def _record_eval_point(loss_val: float, step_idx: int, *, replace_if_same_step: bool = True) -> None:
        append_eval_point(
            test_loss_history,
            test_step_indices,
            loss_val,
            step_idx,
            replace_if_same_step=replace_if_same_step,
        )
        metrics["testingLossHistory"] = list(test_loss_history)
        metrics["testingLossStepIndices"] = list(test_step_indices)

    lora_summary = f"{training_method.upper()} rsLoRA r={lora_r} a={lora_alpha} pack={max_seq_len}"
    model_disp = base_model_tag or str(cfg.get("base_model") or "local model")
    _emit_status(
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
        lossHistory=list(loss_history),
        lossStepIndices=list(loss_step_indices),
        lossHistoryStartStep=int(metrics.get("lossHistoryStartStep", 0) or 0),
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

    # Instantiate cluster session EARLY and trigger parallel worker prewarm at t=0s
    # BEFORE coordinator loads its base model & runs step-0 eval so both GPUs load VRAM in parallel.
    requested_parallelism_mode = parallelism_mode
    coord_url = (
        str(getattr(args, "coordinator_url", None) or "").strip()
        or os.environ.get("OFLO_CLUSTER_COORDINATOR_URL", "").strip()
    )
    pp_stage0_enabled = is_pipeline_stage0_enabled(training_method, parallelism_mode)
    pp_master_port = _resolve_pipeline_master_port(cfg)
    pp_master_addr: Optional[str] = None
    prewarm_resp: Optional[Dict[str, Any]] = None
    eff_prewarm_tag = base_model_tag
    eff_prewarm_digest = base_model_digest or active_digest
    prewarm_targets: List[str] = []
    prewarm_seq_len = int(profiles[start_profile_idx].get("max_seq_len", max_seq_len))
    start_round = max(1, int(round_num) + 1)
    if coord_url:
        cluster_cfg_obj = cluster_trainer.ClusterTrainingConfig.from_dict(cfg)
        cluster_session = DynamicClusterRoundSession(
            coordinator_url=coord_url,
            auth_token=getattr(args, "cluster_token", None),
            server_node_id=getattr(args, "node_id", None),
            outer_lr=cluster_cfg_obj.outer_lr,
            outer_momentum=cluster_cfg_obj.outer_momentum,
            barrier_max_wait_sec=float(cfg.get("cluster_barrier_max_wait_sec", DEFAULT_BARRIER_MAX_WAIT_SEC)),
            round1_cold_barrier_max_wait_sec=float(
                cfg.get("cluster_round1_barrier_max_wait_sec", ROUND1_COLD_BARRIER_MAX_WAIT_SEC)
            ),
            session_id=training_session_id,
            require_cluster=require_cluster,
            parallelism_mode=parallelism_mode,
            pipeline_stage0_supported=pp_stage0_enabled,
            master_port=pp_master_port,
        )
        pp_master_addr = _resolve_pipeline_master_addr(coord_url, cluster_session.client)
        cluster_session.master_addr = pp_master_addr
        log(
            f"Unified dynamic cluster training enabled via :11438 coordinator={coord_url} "
            f"(server_node_id={cluster_session.server_node_id}, outer_lr={cluster_session.outer_lr}, "
            f"outer_momentum={cluster_session.outer_momentum}, ppStage0={pp_stage0_enabled}, "
            f"master={pp_master_addr}:{pp_master_port}, "
            f"barrier_r1={cluster_session.round1_cold_barrier_max_wait_sec:.0f}s, "
            f"barrier_r2+={cluster_session.barrier_max_wait_sec:.0f}s)"
        )
        if not eff_prewarm_tag or not eff_prewarm_digest:
            oflo_t, oflo_d = resolve_active_model_from_oflo_config(cfg, training_root=ctx["training_root"])
            eff_prewarm_tag = eff_prewarm_tag or oflo_t
            eff_prewarm_digest = eff_prewarm_digest or oflo_d
        prewarm_target_plan = method_runners.discover_target_modules(
            model=None,
            arch=cfg.get("gguf_arch"),
            configured_modules=cfg.get("target_modules"),
        )
        prewarm_targets = (
            [prewarm_target_plan.target_modules]
            if isinstance(prewarm_target_plan.target_modules, str)
            else list(prewarm_target_plan.target_modules)
        )
        skip_prewarm = bool(getattr(args, "skip_prewarm", False)) or start_profile_idx > 0
        if skip_prewarm:
            log(
                f"Skipping duplicate cluster :11438 prewarm on profile retry/step-down "
                f"(start_profile_idx={start_profile_idx}, session={training_session_id})."
            )
        else:
            prewarm_resp = cluster_session.prewarm(
                base_model_tag=eff_prewarm_tag,
                base_model_digest=eff_prewarm_digest,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=prewarm_targets,
                max_seq_len=prewarm_seq_len,
                sync_every_steps=round_steps,
                start_round=start_round,
                parallelism_mode=parallelism_mode,
                pipeline_stage0_supported=pp_stage0_enabled,
                master_addr=pp_master_addr,
                master_port=pp_master_port,
            )

    model = None
    tokenizer = None
    base_label = ""
    active_profile_idx = start_profile_idx
    active_profile: Dict[str, Any] = profiles[start_profile_idx]
    last_load_exc: Optional[Exception] = None
    pp_active = False
    pp_wrapper: Any = None
    pp_link: Any = None
    pp_coord: Any = None
    pp_optimizer: Any = None
    pp_stage0_plan: Optional[Dict[str, Any]] = None
    peft_already_attached = False
    target_plan: Any = None

    # Inspect prewarm plan BEFORE loading base model: if Pipeline Model Parallelism Stage 0 is planned,
    # load ONLY Stage 0's layer slice [layerStart, layerEnd) into GPU VRAM with ZERO offload!
    planned_stage0 = (
        extract_stage0_pipeline_plan(
            prewarm_resp,
            server_node_id=cluster_session.server_node_id if cluster_session is not None else None,
        )
        if (cluster_session is not None and pp_stage0_enabled and prewarm_resp is not None)
        else None
    )
    if planned_stage0 is not None:
        s0_start = int(planned_stage0["layerStart"])
        s0_end = int(planned_stage0["layerEnd"])
        s0_total = int(planned_stage0["totalLayers"])
        s0_port = int(planned_stage0["masterPort"] or pp_master_port)
        s0_slice = planned_stage0["stageSlice"]
        if planned_stage0.get("stage0NodeId") and cluster_session is not None:
            cluster_session.server_node_id = str(planned_stage0["stage0NodeId"])
        log(
            f"Pipeline Model Parallelism Stage 0 selected by prewarm plan: "
            f"layers=[{s0_start}..{s0_end})/{s0_total}, stages={planned_stage0['stageNodeIds']}, "
            f"master={planned_stage0.get('masterAddr') or pp_master_addr}:{s0_port}"
        )
        _emit_status(
            stage="train_lora",
            stageIndex=2,
            parallelismMode="pipeline_model_parallel",
            stageDetail=(
                f"Loading Pipeline Stage 0 [{s0_start}..{s0_end})/{s0_total} into GPU VRAM "
                f"(zero offload, awaiting Stage 1 on :{s0_port})..."
            ),
        )
        try:
            model, tokenizer, base_label = load_model_unsloth_gguf(
                cfg=cfg,
                hf_home=hf_home,
                status_path=status_path,
                run_start_ts=run_start_ts,
                offload_layers_override=0,
                offload_embedding_override=False,
                disable_hf_fallback=True,
                stage_slice=s0_slice,
            )
            max_seq_len = int(profiles[start_profile_idx].get("max_seq_len", max_seq_len))
            try:
                from unsloth.models.pp_load import install_placeholder_aware_lora_init  # type: ignore

                install_placeholder_aware_lora_init()
            except Exception:
                pass
            target_plan = method_runners.discover_target_modules(
                model,
                arch=cfg.get("gguf_arch"),
                configured_modules=cfg.get("target_modules"),
            )
            pp_peft_kwargs: Dict[str, Any] = {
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
                pp_peft_kwargs["target_parameters"] = []
            model = FastLanguageModel.get_peft_model(model, **pp_peft_kwargs)
            pp_wrapper = pipeline_parallel_runner.PipelineStageWrapper.from_model(
                model,
                stage_index=0,
                total_stages=int(planned_stage0["totalStages"]),
                layer_start=s0_start,
                layer_end=s0_end,
                total_layers=s0_total,
            )

            def _cleanup_partial_stage0() -> None:
                nonlocal model, tokenizer, pp_wrapper, target_plan
                try:
                    del pp_wrapper
                except Exception:
                    pass
                pp_wrapper = None
                try:
                    del model
                except Exception:
                    pass
                model = None
                tokenizer = None
                target_plan = None
                cleanup_cuda_memory()

            pp_connect_timeout = float(cfg.get("pipeline_connect_timeout_sec", 180.0))
            log(f"Pipeline Stage 0 ready; listening on 0.0.0.0:{s0_port} for Stage 1 (timeout={pp_connect_timeout:.0f}s)...")
            pp_link, pp_conn_err = try_connect_pipeline_stage0(
                planned_stage0,
                require_cluster=require_cluster,
                timeout_sec=pp_connect_timeout,
                on_fallback_cleanup=_cleanup_partial_stage0,
            )
            if pp_link is not None:
                pp_optimizer = _build_pipeline_stage0_optimizer(model, lr=base_lr, weight_decay=weight_decay)
                pp_coord = pipeline_parallel_runner.PipelineStage0Coordinator(
                    pp_wrapper,
                    pp_link,
                    pp_optimizer,
                    max_grad_norm=max_grad_norm,
                    wire_bf16=True,
                )
                init_ack = pp_coord.init_remote_session(
                    {
                        "sessionId": training_session_id,
                        "lr": float(base_lr),
                        "weightDecay": float(weight_decay),
                        "maxGradNorm": float(max_grad_norm),
                        "loraR": int(lora_r),
                        "loraAlpha": int(lora_alpha),
                        "useRslora": bool(use_rslora),
                        "maxSeqLen": int(max_seq_len),
                        "layerStart": s0_start,
                        "layerEnd": s0_end,
                        "totalLayers": s0_total,
                    }
                )
                pp_active = True
                pp_stage0_plan = planned_stage0
                peft_already_attached = True
                batch_size = 1
                grad_accum = max(2, int(grad_accum), 8)
                parallelism_mode = str(planned_stage0.get("parallelismMode") or "pipeline_model_parallel")
                log(
                    f"Pipeline Stage 0 connected to Stage 1 on :{s0_port} "
                    f"(ack={init_ack}, mode={parallelism_mode}, layers=[{s0_start}..{s0_end})/{s0_total}, microbatches={grad_accum})"
                )
            else:
                # Stage 1 did not connect within timeout and require_cluster is False: clean fallback to Data Parallel
                pp_active = False
                pp_stage0_plan = None
                pp_stage0_enabled = False
                if cluster_session is not None:
                    cluster_session.pipeline_stage0_supported = False
                    cluster_session.last_cluster_error = pp_conn_err
                    cluster_session.prewarm(
                        base_model_tag=eff_prewarm_tag,
                        base_model_digest=eff_prewarm_digest,
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=prewarm_targets,
                        max_seq_len=prewarm_seq_len,
                        sync_every_steps=round_steps,
                        start_round=start_round,
                        parallelism_mode="data_parallel",
                        pipeline_stage0_supported=False,
                    )
        except Exception as pp_exc:
            if require_cluster:
                raise
            log(
                f"WARN: Pipeline Stage-0 initialization failed ({type(pp_exc).__name__}: {pp_exc}); "
                f"releasing partial Stage-0 model and falling back cleanly to Data Parallel."
            )
            if pp_link is not None:
                try:
                    pp_link.close()
                except Exception:
                    pass
                pp_link = None
            pp_coord = None
            pp_wrapper = None
            pp_optimizer = None
            pp_active = False
            pp_stage0_plan = None
            peft_already_attached = False
            target_plan = None
            pp_stage0_enabled = False
            try:
                if model is not None:
                    del model
            except Exception:
                pass
            model = None
            tokenizer = None
            cleanup_cuda_memory()
            if cluster_session is not None:
                cluster_session.pipeline_stage0_supported = False
                cluster_session.prewarm(
                    base_model_tag=eff_prewarm_tag,
                    base_model_digest=eff_prewarm_digest,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=prewarm_targets,
                    max_seq_len=prewarm_seq_len,
                    sync_every_steps=round_steps,
                    start_round=start_round,
                    parallelism_mode="data_parallel",
                    pipeline_stage0_supported=False,
                )

    if model is None:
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
                # Fix A: Hardware-agnostic post-load WDDM silent VRAM paging guard (zero reload!)
                if torch.cuda.is_available():
                    try:
                        free_b, total_b = torch.cuda.mem_get_info(0)
                        free_mb = float(free_b) / (1024.0 * 1024.0)
                        total_mb = float(total_b) / (1024.0 * 1024.0)
                        target_eff_b = max(8, int(batch_size) * int(grad_accum))
                        new_bs, new_ga, wddm_reason = clamp_batch_size_for_vram_headroom(
                            batch_size,
                            grad_accum,
                            free_mb,
                            total_mb,
                            target_eff_batch=target_eff_b,
                        )
                        if wddm_reason:
                            batch_size = new_bs
                            grad_accum = new_ga
                            metrics["effectiveBatchSize"] = batch_size
                            log(wddm_reason)
                    except Exception as vram_exc:
                        log(f"WARN: post-load torch.cuda.mem_get_info(0) check skipped ({vram_exc})")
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
        if cluster_session is not None:
            cluster_session.end_session(reason="model_load_failed")
        raise RuntimeError(f"All GPU saturation profiles failed to load base model '{model_disp}' (last error: {last_load_exc})")

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    eval_pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eval_batch_size = int(cfg.get("eval_batch_size", 1))
    prefetch_enabled = bool(cfg.get("prefetch_next_round", True))
    active_offload = 0 if pp_active else active_profile.get("offload_layers", 0)
    num_layers = int(pp_stage0_plan["totalLayers"]) if (pp_active and pp_stage0_plan) else resolve_num_hidden_layers(model, default=40)
    gpu_layers_tag = (
        f"PP-S0[{pp_stage0_plan['layerStart']}..{pp_stage0_plan['layerEnd']})/{num_layers}"
        if (pp_active and pp_stage0_plan)
        else format_gpu_layers_tag(num_layers, active_offload)
    )

    if is_stop_requested(cfg):
        log("Stop requested right after model load; releasing VRAM and exiting cleanly.")
        if pp_coord is not None:
            try:
                pp_coord.shutdown()
            except Exception:
                pass
        if cluster_session is not None:
            cluster_session.end_session(reason="stop_requested")
        del model
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return EXIT_CLEAN_STOP

    # 5. Attach rsLoRA adapters using dynamic target_modules discovery (Qwen4 shared_expert or general dense/hybrid)
    if not peft_already_attached:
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
                    adapter_version=session_candidate_version,
                    active_version=active_ver,
                )
            raise
    require_shexp = target_plan.architecture_mode == "qwen4_shared_expert"
    total_lora, shexp_lora = validate_peft_keys_and_coverage(model, require_shexp=require_shexp)
    log(
        f"Verified PEFT tensors ({target_plan.architecture_mode}): {total_lora} total LoRA params "
        f"({shexp_lora} shared_expert params), targets={target_plan.target_modules}."
    )

    def _build_adapter_config_dict() -> Dict[str, Any]:
        return {
            "peft_type": "LORA",
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "use_rslora": use_rslora,
            "bias": "none",
            "target_modules": (
                [target_plan.target_modules]
                if isinstance(target_plan.target_modules, str)
                else (
                    list(target_plan.target_modules)
                    if isinstance(target_plan.target_modules, (list, tuple))
                    else list(cfg.get("target_modules", []))
                )
            ),
            "task_type": "CAUSAL_LM",
        }

    def _get_full_peft_state() -> Dict[str, Any]:
        if pp_active and pp_coord is not None:
            return {k: v.detach().cpu().clone() for k, v in pp_coord.gather_full_peft_state().items()}
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

    def _restore_full_peft_state(state_dict: Mapping[str, Any], *, reset_optimizer: bool = False) -> None:
        if pp_active and pp_wrapper is not None and pp_coord is not None:
            pp_wrapper.load_owned_peft_state(state_dict)
            if reset_optimizer and pp_optimizer is not None:
                try:
                    pp_optimizer.state.clear()
                except Exception:
                    pass
            pp_coord.broadcast_lora_state(state_dict, reset_optimizer=bool(reset_optimizer))
        else:
            set_peft_model_state_dict(model, state_dict)

    def _save_peft_dir(peft_dir: Path, gathered_state: Optional[Mapping[str, Any]] = None) -> None:
        peft_dir.mkdir(parents=True, exist_ok=True)
        if pp_active and pp_coord is not None:
            full_sd = gathered_state if gathered_state is not None else pp_coord.gather_full_peft_state()
            pipeline_parallel_runner.save_gathered_peft_adapter(
                model,
                full_sd,
                peft_dir,
                _build_adapter_config_dict(),
            )
            tokenizer.save_pretrained(str(peft_dir))
        else:
            model.save_pretrained(str(peft_dir))
            tokenizer.save_pretrained(str(peft_dir))

    resume_peft, resolved_active_ver = resolve_compatible_promoted_peft(
        adapters_dir, lora_r, lora_alpha, use_rslora, active_model_path=active_model_path
    )
    if resolved_active_ver and resolved_active_ver != active_ver:
        active_ver = resolved_active_ver
        if adapter_state.parse_version_num(session_candidate_version) <= adapter_state.parse_version_num(active_ver):
            session_candidate_version = next_candidate_version(
                adapters_dir, metrics=metrics, active_version=active_ver
            )
            _atomic_write_json(metrics_path, metrics)
    if resume_peft is not None:
        from safetensors.torch import load_file

        try:
            sd = load_file(str(resume_peft / "adapter_model.safetensors"))
            _restore_full_peft_state(sd, reset_optimizer=True)
            log(f"Resumed compatible rsLoRA weights from {resume_peft} (activeVersion={active_ver})")
        except (torch.cuda.OutOfMemoryError, RuntimeError) as resume_exc:
            if is_oom_error(resume_exc):
                return _handle_cuda_oom(
                    "train_lora",
                    f"CUDA OOM loading promoted adapter weights ({type(resume_exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                    adapter_version=session_candidate_version,
                    active_version=active_ver,
                )
            raise
    if resumed_ckpt_meta is not None:
        ckpt_dir_str = str(resumed_ckpt_meta.get("checkpointDir") or "").strip()
        ckpt_weights = Path(ckpt_dir_str) / "adapter_model.safetensors" if ckpt_dir_str else None
        if resume_peft is None and ckpt_weights is not None and ckpt_weights.is_file():
            from safetensors.torch import load_file

            try:
                sd = load_file(str(ckpt_weights))
                _restore_full_peft_state(sd, reset_optimizer=True)
                log(f"Auto-resumed adapter weights from checkpoint_meta.json ({ckpt_weights})")
            except Exception as ck_exc:
                log(f"WARN: failed to auto-resume checkpoint weights ({ck_exc}); starting cleanly.")
        if not pp_active and isinstance(resumed_ckpt_meta.get("batchSize"), int) and resumed_ckpt_meta["batchSize"] >= 1:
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

    baseline_eval_done = False

    def _run_step0_baseline_eval(eval_t: List[Tuple[str, str, Any, Any]], label: str) -> Optional[int]:
        nonlocal baseline_eval_done
        if not eval_t:
            return None
        _emit_status(
            stage="evaluating",
            stageIndex=4,
            stageDetail=f"Measuring baseline step-0 Testing Loss ({len(eval_t)} {label} tasks)...",
            testRows=len(eval_t),
            holdoutRows=len(eval_t),
        )
        try:
            base_summary, t_sec = evaluate_testing_loss(
                model,
                eval_t,
                pad_token_id=eval_pad_id,
                eval_batch_size=eval_batch_size,
                category_weights=eval_cat_weights,
                pp_coord=pp_coord if pp_active else None,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if is_oom_error(exc):
                return _handle_cuda_oom(
                    "evaluating",
                    f"CUDA OOM during baseline anchor evaluation ({type(exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                    adapter_version=session_candidate_version,
                    active_version=active_ver,
                )
            raise
        if base_summary.task_count > 0 and _is_finite(base_summary.macro_loss):
            t_loss = base_summary.macro_loss
            log(
                f"Baseline step-0 Testing Loss = {t_loss:.4f} (±{base_summary.ci95:.4f}, micro={base_summary.micro_loss:.4f}, "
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
            baseline_step = max(0, int(global_step))
            _record_eval_point(t_loss, baseline_step, replace_if_same_step=True)
            _atomic_write_json(metrics_path, metrics)
            _emit_status(
                evalLoss=t_loss,
                testingLoss=t_loss,
                baseTestingLoss=metrics.get("baseTestingLoss"),
                bestTestingLoss=metrics.get("bestTestingLoss"),
                liveTestingLoss=metrics.get("liveTestingLoss"),
                microTestingLoss=metrics.get("microTestingLoss"),
                testingLossCi95=metrics.get("testingLossCi95"),
                testingLossCategories=metrics.get("testingLossCategories") or {},
                testingLossHistory=list(test_loss_history),
                evalLossHistory=list(test_loss_history),
                testingLossStepIndices=list(test_step_indices),
                evalSchemaVersion=eval_schema_version,
                testRows=len(eval_t),
                holdoutRows=len(eval_t),
            )
            baseline_eval_done = True
        return None

    # Skip duplicate step-0 baseline eval on resume when we already have a baseline eval point
    should_run_step0 = bool(test_tensors) and (
        should_reset_fresh
        or not test_loss_history
        or metrics.get("liveTestingLoss") is None
    )
    if should_run_step0:
        oom_rc = _run_step0_baseline_eval(test_tensors, "anchor")
        if oom_rc is not None:
            return oom_rc
    elif test_tensors:
        baseline_eval_done = True
        log(f"Skipping duplicate step-0 baseline eval on resume (session={training_session_id}, globalStep={global_step}).")

    # Publish Round-0 base checkpoint BEFORE Round 1 so joining workers start from exact theta^(0)
    if cluster_session is not None:
        base_adapter_cfg = _build_adapter_config_dict()
        r0_weights = _get_full_peft_state()
        cluster_session.publish_base_checkpoint(
            0,
            r0_weights,
            adapter_config=base_adapter_cfg,
            adapter_version=active_ver or "base",
            reason="round0_anchor",
        )
        del r0_weights

    if (
        audit_tensors
        and (metrics.get("liveAuditTestingLoss") is None or not metrics.get("liveAuditTaskLosses"))
    ):
        _emit_status(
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
                pp_coord=pp_coord if pp_active else None,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if is_oom_error(exc):
                return _handle_cuda_oom(
                    "evaluating",
                    f"CUDA OOM during baseline blind audit evaluation ({type(exc).__name__}); requesting VRAM profile step-down...",
                    status_path=status_path,
                    adapter_version=session_candidate_version,
                    active_version=active_ver,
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
        _emit_status(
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

    best_cpu_sd = _get_full_peft_state()
    best_candidate_dir: Optional[Path] = None
    best_candidate_version: Optional[str] = None
    has_unpromoted_best = False

    def save_best_peft(cand_ver: str, gathered_state: Optional[Mapping[str, Any]] = None) -> Path:
        nonlocal best_candidate_dir, best_candidate_version
        # Delete previous unpromoted candidate folder if we superseded it in-memory
        if best_candidate_dir is not None and best_candidate_dir.is_dir():
            if not (best_candidate_dir / "promoted.ok").is_file():
                sz = sum(f.stat().st_size for f in best_candidate_dir.rglob("*") if f.is_file())
                shutil.rmtree(best_candidate_dir, ignore_errors=True)
                metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (sz / (1024**3)), 3)
        vdir = adapters_dir / cand_ver
        peft_dir = vdir / "peft"
        _save_peft_dir(peft_dir, gathered_state=gathered_state)
        best_candidate_dir = vdir
        best_candidate_version = cand_ver
        return vdir

    round_counter_session = 0
    prev_round_restored = bool(metrics.pop("pendingReloadRestored", False))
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
                _emit_status(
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
                _emit_status(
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
                if not test_tensors:
                    rows, auto_holdout_rows = ensure_holdout_rows(rows, [])
                    auto_tensors = prepare_frozen_test_tensors(auto_holdout_rows, tokenizer, eval_max_seq_len)
                    if auto_tensors:
                        test_tensors = auto_tensors
                        # Persist auto-holdout hashes so future rounds never train on them
                        try:
                            cursor_file = Path(str(cfg.get("stream_cursor_file") or (state_dir / "stream-cursor.json")))
                            c_store = dataset_cursor.LockedCursorStore(cursor_file)
                            new_hashes = [str(tid) for tid, _, _, _ in auto_tensors if tid]
                            if new_hashes:
                                c_store.update(lambda st: st.add_eval_lockout_hashes(new_hashes))
                        except Exception as h_exc:
                            log(f"WARN: failed persisting auto-holdout hashes ({h_exc})")
                        log(
                            f"Holdout eval set was empty; auto-held out {len(test_tensors)} rows (10%, min 4, max 32) "
                            f"from round {round_num} dataset ({len(rows)} train rows remaining)."
                        )
                        if not baseline_eval_done:
                            oom_rc = _run_step0_baseline_eval(test_tensors, "auto-holdout")
                            if oom_rc is not None:
                                return oom_rc
                    else:
                        log(
                            f"WARN: Holdout eval set empty and auto-holdout produced 0 valid tensors "
                            f"(refusing eval-on-train rows[:4] fallback)."
                        )
                total_round_rows = len(rows)
                if cluster_session is not None:
                    if isinstance(target_plan.target_modules, str) and target_plan.target_modules.strip():
                        raw_targets_list = [target_plan.target_modules.strip()]
                    elif isinstance(target_plan.target_modules, (list, tuple)):
                        raw_targets_list = [str(m) for m in target_plan.target_modules]
                    else:
                        raw_targets_list = list(cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]))
                    eff_cluster_tag = base_model_tag
                    eff_cluster_digest = base_model_digest or active_digest
                    if not eff_cluster_tag or not eff_cluster_digest:
                        oflo_t, oflo_d = resolve_active_model_from_oflo_config(cfg, training_root=ctx["training_root"])
                        eff_cluster_tag = eff_cluster_tag or oflo_t
                        eff_cluster_digest = eff_cluster_digest or oflo_d
                    eff_ga_begin = max(2, grad_accum, 8) if pp_active else max(1, 8 // max(1, batch_size))
                    round_seed_val = dataset_cursor.derive_session_seed(
                        training_session_id,
                        session_started_utc,
                        round_num,
                    )
                    eff_begin_pmode = (
                        "hybrid"
                        if (
                            pp_active
                            and (
                                requested_parallelism_mode == "hybrid"
                                or (pp_stage0_plan is not None and str(pp_stage0_plan.get("parallelismMode") or "").lower() == "hybrid")
                            )
                        )
                        else ("pipeline_model_parallel" if pp_active else parallelism_mode)
                    )
                    round_cluster_info = cluster_session.begin_round(
                        round_num,
                        base_model_tag=eff_cluster_tag,
                        base_model_digest=eff_cluster_digest,
                        dataset_path=round_path,
                        sample_count=total_round_rows,
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        use_rslora=use_rslora,
                        target_modules=raw_targets_list,
                        train_method=training_method,
                        parallelism_mode=eff_begin_pmode,
                        pipeline_stage0_supported=pp_active,
                        master_addr=pp_master_addr if pp_active else None,
                        master_port=(int(pp_stage0_plan["masterPort"]) if (pp_active and pp_stage0_plan) else pp_master_port),
                        learning_rate=base_lr,
                        learning_rate_end=min_lr,
                        weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm,
                        train_on_responses_only=train_on_responses_only,
                        packing=packing,
                        grpo_beta=float(cfg.get("grpo_beta", 0.04)),
                        dpo_beta=float(cfg.get("dpo_beta", 0.1)),
                        session_seed=round_seed_val,
                        global_step_start=global_step,
                        warmup_steps_remaining=max(0, int(round(round_steps * float(cfg.get("warmup_ratio", 0.05)))) - global_step),
                        extra={
                            "useRslora": use_rslora,
                            "batchSize": 1 if pp_active else batch_size,
                            "gradAccumSteps": eff_ga_begin,
                            "targetEffectiveBatch": max(1, (1 if pp_active else batch_size) * eff_ga_begin),
                            "maxSeqLen": max_seq_len,
                            "syncEverySteps": round_steps,
                        },
                    )
                    round_async_nodes = list(round_cluster_info.get("asyncNodeIds") or [])
                    eff_round_pmode = (
                        "hybrid"
                        if (pp_active and (round_async_nodes or str(round_cluster_info.get("parallelismMode") or "").lower() == "hybrid"))
                        else (
                            "pipeline_model_parallel"
                            if pp_active
                            else (round_cluster_info.get("parallelismMode") or parallelism_mode)
                        )
                    )
                    # Surface cluster errors / degraded solo loudly (never hide silently)
                    if round_cluster_info.get("clusterError") or round_cluster_info.get("degradedSoloReason"):
                        _emit_status(
                            clusterError=round_cluster_info.get("clusterError"),
                            degradedSoloReason=round_cluster_info.get("degradedSoloReason"),
                            parallelismMode=round_cluster_info.get("parallelismMode") or "solo_degraded",
                        )
                    else:
                        _emit_status(
                            clusterError=None,
                            degradedSoloReason=None,
                            parallelismMode=eff_round_pmode,
                        )
                    # Dual-phase Tier-3 producer: enqueue & consume non-blocking rollout / preference / scoring offload
                    tier3_list = list(round_cluster_info.get("tier3Nodes") or [])
                    if tier3_list and training_method == "grpo" and rows:
                        # Consume any completed Tier-3 GRPO rollouts from previous or current round if available
                        grpo_rollout_results: List[Dict[str, Any]] = []
                        if cluster_session._pending_tier3_grpo_round is not None:
                            grpo_rollout_results = cluster_session.collect_tier3_workunit_results(
                                cluster_session._pending_tier3_grpo_round,
                                task_kind="grpo_rollout",
                                wait_timeout_sec=0.0,
                            )
                            cluster_session._pending_tier3_grpo_round = None
                        cluster_session.enqueue_tier3_tasks(
                            round_num,
                            task_kind="grpo_rollout",
                            items=rows[: min(16, len(rows))],
                            base_model_digest=eff_cluster_digest,
                        )
                        cluster_session._pending_tier3_grpo_round = round_num
                        if not grpo_rollout_results and float(cfg.get("tier3_grpo_wait_sec", 0.0)) > 0.0:
                            grpo_rollout_results = cluster_session.collect_tier3_workunit_results(
                                round_num,
                                task_kind="grpo_rollout",
                                wait_timeout_sec=float(cfg.get("tier3_grpo_wait_sec", 0.0)),
                                stop_check=lambda: is_stop_requested(cfg),
                            )
                        if grpo_rollout_results and callable(getattr(method_runners, "apply_precomputed_grpo_rollouts", None)):
                            try:
                                flat_rollouts: List[Dict[str, Any]] = []
                                for gr in grpo_rollout_results:
                                    flat_rollouts.extend(list(gr.get("rollouts") or []))
                                if flat_rollouts:
                                    applied_grpo = method_runners.apply_precomputed_grpo_rollouts(rows, flat_rollouts)
                                    if isinstance(applied_grpo, Mapping) and isinstance(applied_grpo.get("rows"), list):
                                        rows = list(applied_grpo["rows"])
                                    elif isinstance(applied_grpo, list):
                                        rows = list(applied_grpo)
                                    log(f"Round {round_num} applied {len(flat_rollouts)} Tier-3 precomputed GRPO rollouts.")
                            except Exception as grpo_t3_exc:
                                log(f"WARN: apply_precomputed_grpo_rollouts skipped ({grpo_t3_exc})")
                    elif tier3_list and training_method == "dpo" and rows:
                        dpo_results: List[Dict[str, Any]] = []
                        if cluster_session._pending_tier3_dpo_round is not None:
                            dpo_results = cluster_session.collect_tier3_workunit_results(
                                cluster_session._pending_tier3_dpo_round,
                                task_kind="dpo_scoring",
                                wait_timeout_sec=0.0,
                            )
                            cluster_session._pending_tier3_dpo_round = None
                        cluster_session.enqueue_tier3_tasks(
                            round_num,
                            task_kind="dpo_scoring",
                            items=rows[: min(64, len(rows))],
                            base_model_digest=eff_cluster_digest,
                        )
                        cluster_session._pending_tier3_dpo_round = round_num
                        dpo_wait_s = float(cfg.get("tier3_dpo_wait_sec", 5.0))
                        if not dpo_results and dpo_wait_s > 0.0:
                            dpo_results = cluster_session.collect_tier3_workunit_results(
                                round_num,
                                task_kind="dpo_scoring",
                                wait_timeout_sec=dpo_wait_s,
                                stop_check=lambda: is_stop_requested(cfg),
                            )
                        if dpo_results:
                            before_n = len(rows)
                            rows = cluster_session.filter_dpo_rows_with_scores(rows, dpo_results)
                            if len(rows) != before_n:
                                log(f"Round {round_num} Tier-3 dpo_scoring filtered preference pairs: {before_n} -> {len(rows)}")
                    elif tier3_list and rows:
                        cluster_session.enqueue_tier3_tasks(
                            round_num,
                            task_kind="dataset_scoring",
                            items=rows[: min(32, len(rows))],
                            base_model_digest=eff_cluster_digest,
                        )
                    srv_prof = round_cluster_info.get("serverProfile") or {}
                    if pp_active and pp_stage0_plan is not None:
                        steps_this_round = round_steps
                        stage_ids = list(pp_stage0_plan.get("stageNodeIds") or [cluster_session.server_node_id])
                        # Capture anchor theta^(r-1) for Hybrid 1F1B bounded-async merge without extra RPC when already in ring
                        theta_before_round = cluster_session._get_anchor_weights(max(0, round_num - 1))
                        if theta_before_round is None and (round_async_nodes or eff_round_pmode == "hybrid"):
                            theta_before_round = _get_full_peft_state()
                        # In Hybrid 1F1B with active asyncNodes, pull Stage-0's strictly disjoint shard (0.00% row overlap)
                        if round_async_nodes or eff_round_pmode == "hybrid":
                            srv_shard_tmp = state_dir / f"server_shard_r{round_num}.jsonl"
                            pulled_shard = cluster_session.maybe_pull_server_shard(round_num, srv_shard_tmp)
                            if pulled_shard is not None and pulled_shard.is_file():
                                shard_rows = load_jsonl_rows(pulled_shard)
                                if shard_rows:
                                    rows = shard_rows
                                    log(
                                        f"Cluster round {round_num} Hybrid 1F1B pulled Stage-0 disjoint shard: "
                                        f"{len(rows)}/{total_round_rows} rows (asyncNodes={round_async_nodes})"
                                    )
                                try:
                                    pulled_shard.unlink(missing_ok=True)
                                except Exception:
                                    pass
                        log(
                            f"Cluster round {round_num} {'Hybrid 1F1B' if eff_round_pmode == 'hybrid' else 'Pipeline 1F1B'}: "
                            f"rows={len(rows)}, steps={steps_this_round}, stages={stage_ids}, asyncNodes={round_async_nodes}"
                        )
                        _emit_status(
                            clusterTrainingActive=True,
                            cluster_training_active=True,
                            parallelismMode=eff_round_pmode,
                            participatingNodes=list(stage_ids) + [n for n in round_async_nodes if n not in stage_ids],
                            tier3Nodes=list(round_cluster_info.get("tier3Nodes") or []),
                        )
                    elif (not round_cluster_info.get("isSolo", True)) or bool(round_async_nodes):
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
                        steps_this_round = compute_proportional_node_steps(
                            round_steps,
                            len(rows),
                            total_round_rows,
                            batch_size=min(batch_size, int(srv_prof.get("batchSize") or batch_size)),
                            grad_accum=max(1, 8 // max(1, min(batch_size, int(srv_prof.get("batchSize") or batch_size)))),
                            server_profile=srv_prof,
                            is_solo=False,
                        )
                        participant_ids = [
                            str(p.get("nodeId") if isinstance(p, Mapping) else p)
                            for p in (round_cluster_info.get("participants") or [])
                        ]
                        log(
                            f"Cluster round {round_num} parallel split: server shard={len(rows)}/{total_round_rows} rows, "
                            f"steps={steps_this_round}/{round_steps}, participants={participant_ids}, asyncNodes={round_async_nodes}"
                        )
                        _emit_status(
                            clusterTrainingActive=True,
                            cluster_training_active=True,
                            participatingNodes=participant_ids,
                            tier3Nodes=list(round_cluster_info.get("tier3Nodes") or []),
                        )
                    else:
                        steps_this_round = compute_proportional_node_steps(
                            round_steps,
                            len(rows),
                            total_round_rows,
                            batch_size=batch_size,
                            grad_accum=max(1, 8 // max(1, batch_size)),
                            server_profile=srv_prof,
                            is_solo=True,
                        )
                        _emit_status(
                            clusterTrainingActive=False,
                            cluster_training_active=False,
                            participatingNodes=[cluster_session.server_node_id],
                        )

                round_gathered_sd: Optional[Dict[str, Any]] = None

                def _save_atomic_checkpoint(reason: str, eff_bs_val: int, eff_seq_val: int) -> Path:
                    ckpt_save_dir = checkpoints_dir / "latest_checkpoint"
                    _save_peft_dir(ckpt_save_dir, gathered_state=round_gathered_sd)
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

                if pp_active and pp_coord is not None and pp_stage0_plan is not None:
                    pp_seed = dataset_cursor.derive_session_seed(
                        training_session_id,
                        session_started_utc,
                        round_num,
                    )
                    pp_microbatches = build_pipeline_sft_microbatches(
                        rows,
                        tokenizer,
                        max_seq_len=max_seq_len,
                        train_on_responses_only=train_on_responses_only,
                        packing=packing,
                        seed=pp_seed,
                    )
                    if not pp_microbatches:
                        log(f"WARN: Round {round_num} produced 0 valid pipeline micro-batches; skipping round cleanly.")
                        continue
                    effective_bs = 1
                    effective_ga = max(2, int(grad_accum), 8)
                    avg_seq_tokens = float(
                        sum(int(mb["input_ids"].size(1)) for mb in pp_microbatches) / max(1, len(pp_microbatches))
                    )
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats(0)
                    round_train_t0 = time.time()
                    stage_ids = list(pp_stage0_plan.get("stageNodeIds") or [cluster_session.server_node_id if cluster_session else "stage0"])
                    _emit_status(
                        state="running",
                        stage="train_lora",
                        stageIndex=3,
                        stageTotal=5,
                        method=training_method,
                        datasets=selected_dataset_ids,
                        baseModelTag=base_model_tag,
                        baseModelDigest=base_model_digest,
                        datasetRows=len(rows),
                        parallelismMode="pipeline_model_parallel",
                        clusterTrainingActive=True,
                        cluster_training_active=True,
                        participatingNodes=stage_ids,
                        loraConfigSummary=f"PP-1F1B rsLoRA r={lora_r} {gpu_layers_tag} pack={max_seq_len} mb={effective_ga}x1 lr={base_lr:.1e}",
                        stageDetail=f"Round {round_num} (Pipeline 1F1B): Training {steps_this_round} steps across {len(stage_ids)} GPUs...",
                    )
                    warmup_total = max(0, int(round(round_steps * float(cfg.get("warmup_ratio", 0.05)))))
                    sched_slice = method_runners.RoundScheduleSlice(
                        round_num=round_num,
                        global_step_start=global_step,
                        steps_this_round=steps_this_round,
                        total_horizon_steps=max(global_step + steps_this_round, round_steps * 10),
                        warmup_steps_total=warmup_total,
                        lr_peak=base_lr,
                        lr_end=min_lr,
                        weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm,
                        train_on_responses_only=train_on_responses_only,
                        packing=packing,
                    )
                    mb_cursor = 0
                    pp_tokens_total = 0
                    for step_idx in range(1, steps_this_round + 1):
                        if is_stop_requested(cfg):
                            break
                        step_mbs = [
                            pp_microbatches[(mb_cursor + j) % len(pp_microbatches)]
                            for j in range(effective_ga)
                        ]
                        mb_cursor = (mb_cursor + effective_ga) % len(pp_microbatches)
                        step_lr = sched_slice.lr_at_global_step(global_step + step_idx - 1)
                        step_res = pp_coord.run_train_step(
                            step_mbs,
                            lr=step_lr,
                            step_id=global_step + step_idx,
                        )
                        ran_steps = step_idx
                        lv = step_res.get("loss")
                        gn_v = step_res.get("gradNorm")
                        step_toks = int(step_res.get("tokens") or sum(int(mb["input_ids"].size(1)) for mb in step_mbs))
                        pp_tokens_total += step_toks
                        elapsed_round = max(1e-3, time.time() - round_train_t0)
                        eta_round = round(max(0.0, (steps_this_round - step_idx) * (elapsed_round / max(1, step_idx))), 1)
                        tps = round(pp_tokens_total / elapsed_round, 1)
                        sps = round((step_idx * effective_ga) / elapsed_round, 3)
                        pct = min(99, int(round((step_idx / max(1, steps_this_round)) * 100.0)))
                        patch: Dict[str, Any] = {
                            "state": "running",
                            "stage": "train_lora",
                            "stageIndex": 3,
                            "stageTotal": 5,
                            "round": round_num,
                            "step": step_idx,
                            "totalSteps": steps_this_round,
                            "progressPct": pct,
                            "etaSec": eta_round,
                            "trainTokensPerSec": tps,
                            "samplesPerSec": sps,
                            "learningRate": float(f"{float(step_lr):.8g}"),
                            "method": training_method,
                            "datasets": selected_dataset_ids,
                            "baseModelTag": base_model_tag,
                            "baseModelDigest": base_model_digest,
                            "parallelismMode": "pipeline_model_parallel",
                            "clusterTrainingActive": True,
                            "cluster_training_active": True,
                            "participatingNodes": stage_ids,
                            "continuousEnabled": is_continuous_armed(cfg),
                            "stopRequested": is_stop_requested(cfg),
                        }
                        if _is_finite(gn_v):
                            patch["gradNorm"] = round(float(gn_v), 4)
                        if _is_finite(lv):
                            fval = round(float(lv), 4)
                            round_losses.append(fval)
                            loss_history.append(fval)
                            loss_step_indices.append(int(global_step + step_idx - 1))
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
                            patch["stageDetail"] = (
                                f"Round {round_num} (PP-1F1B) • Step {step_idx}/{steps_this_round} • loss={fval:.4f}"
                            )
                        else:
                            patch["stageDetail"] = (
                                f"Round {round_num} (PP-1F1B) • Step {step_idx}/{steps_this_round}"
                            )
                        _emit_status(**patch)

                    chunk_epochs = round((ran_steps * effective_ga) / max(1, len(pp_microbatches)), 3)
                    if torch.cuda.is_available():
                        peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**3)
                        peak_res = torch.cuda.max_memory_reserved(0) / (1024**3)
                        log(f"Round {round_num} Pipeline Stage-0 peak VRAM: alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB ({gpu_layers_tag}, mb={effective_ga}x1)")
                    pp_elapsed_s = max(1e-3, time.time() - round_train_t0)
                    pp_samples_done = max(1, ran_steps * effective_ga)
                    pp_sps = round(float(pp_samples_done) / pp_elapsed_s, 4)
                    pp_tps = round(float(pp_tokens_total) / pp_elapsed_s, 1)
                    if ran_steps > 0:
                        round_gathered_sd = pp_coord.gather_full_peft_state()
                        pipeline_peft_dir = checkpoints_dir / "latest_pipeline_peft"
                        pipeline_parallel_runner.save_gathered_peft_adapter(
                            model,
                            round_gathered_sd,
                            pipeline_peft_dir,
                            _build_adapter_config_dict(),
                        )
                        pp_pub: Optional[Dict[str, Any]] = None
                        if cluster_session is not None:
                            pp_pub = cluster_session.publish_pipeline_round(
                                round_num,
                                gathered_weights=round_gathered_sd,
                                sample_count=pp_samples_done,
                                steps_completed=ran_steps,
                                steps_per_sec=ran_steps / pp_elapsed_s,
                                samples_per_sec=pp_sps,
                                tokens_per_sec=pp_tps,
                                adapter_config=_build_adapter_config_dict(),
                                stage_node_ids=stage_ids,
                                base_weights=theta_before_round,
                                round_info=round_cluster_info,
                                train_method=training_method,
                                pp_coord=pp_coord,
                                round_train_t0=round_train_t0,
                                baseline_stack_sps=metrics.get("soloBaselineSamplesPerSec"),
                            )
                            if pp_pub.get("mergedAsyncCount", 0) > 0 and isinstance(pp_pub.get("weights"), Mapping):
                                round_gathered_sd = dict(pp_pub["weights"])
                                pipeline_parallel_runner.save_gathered_peft_adapter(
                                    model,
                                    round_gathered_sd,
                                    pipeline_peft_dir,
                                    _build_adapter_config_dict(),
                                )
                        pp_wall_total_s = max(1e-3, time.time() - round_train_t0)
                        pp_total_samples = int(pp_pub.get("totalSampleCount") or pp_samples_done) if pp_pub else pp_samples_done
                        pp_eff_sps = round(float(pp_total_samples) / pp_wall_total_s, 4)
                        solo_base = metrics.get("soloBaselineSamplesPerSec")
                        if solo_base is None or float(solo_base) <= 0:
                            solo_base = pp_sps
                        speedup_pp = round(pp_eff_sps / max(1e-6, float(solo_base)), 3)
                        mono_pp = (
                            cluster_session.update_monotonic_speedup(
                                current_sps=pp_eff_sps,
                                baseline_sps=float(solo_base),
                                coord_snapshot=round_cluster_info,
                            )
                            if cluster_session is not None
                            else compute_monotonic_speedup_telemetry(
                                baseline_stack_sps=float(solo_base),
                                current_stack_sps=pp_eff_sps,
                            )
                        )
                        metrics["clusterSamplesPerSec"] = pp_eff_sps
                        metrics["clusterTokensPerSec"] = pp_tps
                        metrics["clusterSpeedupRatio"] = speedup_pp
                        metrics["baselineStackSps"] = mono_pp.get("baselineStackSps")
                        metrics["currentStackSps"] = mono_pp.get("currentStackSps")
                        metrics["monotonicSpeedupPct"] = mono_pp.get("monotonicSpeedupPct")
                        pp_completed_nodes = list(pp_pub.get("completedNodes") or stage_ids) if pp_pub else stage_ids
                        pp_final_mode = str(pp_pub.get("parallelismMode") or "pipeline_model_parallel") if pp_pub else "pipeline_model_parallel"
                        log(
                            f"Pipeline round {round_num} complete ({pp_final_mode}): steps={ran_steps}, "
                            f"samples/s={pp_eff_sps:.4f} (wired={pp_sps:.4f}, monotonic={mono_pp.get('monotonicSpeedupPct')}%), "
                            f"tok/s={pp_tps:.1f}, nodes={pp_completed_nodes}"
                        )
                        _emit_status(
                            clusterTrainingActive=True,
                            cluster_training_active=True,
                            parallelismMode=pp_final_mode,
                            participatingNodes=pp_completed_nodes,
                            droppedNodes=[],
                            clusterSamplesPerSec=pp_eff_sps,
                            clusterTokensPerSec=pp_tps,
                            soloBaselineSamplesPerSec=round(float(solo_base), 4),
                            clusterSpeedupRatio=speedup_pp,
                            baselineStackSps=mono_pp.get("baselineStackSps"),
                            currentStackSps=mono_pp.get("currentStackSps"),
                            monotonicSpeedupPct=mono_pp.get("monotonicSpeedupPct"),
                            samplesPerSec=pp_eff_sps,
                            trainTokensPerSec=pp_tps,
                        )
                    global_step += ran_steps
                    metrics["globalStep"] = global_step
                    del pp_microbatches, rows
                else:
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
                            effective_bs = min(batch_size, max(1, int(sp_bs)))
                    effective_ga = max(grad_accum, max(1, (8 // max(1, effective_bs))))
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
                            _emit_status(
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
                            _emit_status(**patch)

                    def _run_method_round(eff_bs: int, eff_seq: int) -> Tuple[int, int, int]:
                        eff_ga_local = max(1, (8 // max(1, eff_bs)))
                        cb = ContinuousCallback(global_step, steps_this_round, eff_bs, eff_ga_local)
                        vram_gb_est: Optional[float] = None
                        if torch.cuda.is_available():
                            try:
                                vram_gb_est = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
                            except Exception:
                                vram_gb_est = None
                        round_seed_local = dataset_cursor.derive_session_seed(
                            training_session_id,
                            session_started_utc,
                            round_num,
                        )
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
                            seed=round_seed_local,
                            vram_gb=vram_gb_est,
                        )
                        if training_method == "sft":
                            trainer, _ = method_runners.apply_response_only_masking(
                                trainer,
                                method=training_method,
                                enabled=train_on_responses_only,
                                log_fn=log,
                            )
                        if hasattr(trainer, "create_optimizer"):
                            try:
                                opt = trainer.create_optimizer()
                                warm_optimizer_slot.restore_into(opt)
                                warm_optimizer_slot.bind(optimizer=opt, model_digest=base_model_digest, method=training_method)
                            except Exception:
                                pass
                        packed_len = max(1, len(getattr(trainer, "train_dataset", train_dataset)))
                        result = trainer.train()
                        warm_optimizer_slot.snapshot_state()
                        ran = int(getattr(result, "global_step", 0) or 0)
                        del trainer
                        return ran, packed_len, eff_ga_local

                    _emit_status(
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
                        _emit_status(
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
                                adapter_version=session_candidate_version,
                                active_version=active_ver,
                            )
                        return _handle_cuda_oom(
                            "train_lora",
                            f"CUDA OOM in round {round_num} on lowest VRAM profile ({type(oom_exc).__name__}); exiting for recovery.",
                            status_path=status_path,
                            adapter_version=session_candidate_version,
                            active_version=active_ver,
                        )
                    if torch.cuda.is_available():
                        peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**3)
                        peak_res = torch.cuda.max_memory_reserved(0) / (1024**3)
                        log(f"Round {round_num} GPU peak VRAM: alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB ({gpu_layers_tag}, bs={effective_bs}x{effective_ga})")
                        # Fix A: Post-round runtime WDDM spill guard (zero reload, zero GPU-SKU hardcodes)
                        try:
                            total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3)
                            if total_vram_gb > 0.0 and peak_res >= (total_vram_gb * 0.90) and batch_size > 1:
                                target_eff_post = max(8, int(batch_size) * int(grad_accum))
                                old_bs_p, old_ga_p = batch_size, grad_accum
                                batch_size = 1
                                grad_accum = max(grad_accum, target_eff_post)
                                metrics["effectiveBatchSize"] = batch_size
                                log(
                                    f"Avoiding Windows WDDM silent VRAM paging (post-round guard): "
                                    f"round {round_num} peak_reserved={peak_res:.2f} GiB >= 90% of {total_vram_gb:.2f} GiB; "
                                    f"stepping down bs={old_bs_p}x{old_ga_p} -> bs={batch_size}x{grad_accum} for subsequent rounds."
                                )
                        except Exception:
                            pass
                    local_train_elapsed_s = max(1e-3, time.time() - round_train_t0)
                    local_samples_done = max(len(rows), ran_steps * max(1, effective_bs * effective_ga)) if ran_steps > 0 else len(rows)
                    local_sps_measured = round(float(len(rows)) / local_train_elapsed_s, 4) if ran_steps > 0 else 0.0
                    local_tps_measured = round(
                        (ran_steps * max(1, effective_bs * effective_ga) * max(256.0, avg_seq_tokens)) / local_train_elapsed_s,
                        1,
                    ) if ran_steps > 0 else 0.0
                    if (
                        cluster_session is not None
                        and round_cluster_info is not None
                        and ((not round_cluster_info.get("isSolo", True)) or bool(round_cluster_info.get("asyncNodeIds")))
                        and theta_before_round is not None
                        and ran_steps > 0
                    ):
                        local_after_w = extract_peft_state_from_model(model)
                        merge_res = cluster_session.finish_round_and_merge(
                            round_num,
                            base_weights=theta_before_round,
                            local_weights=local_after_w,
                            local_sample_count=len(rows),
                            steps_completed=ran_steps,
                            steps_per_sec=ran_steps / local_train_elapsed_s,
                            local_samples_per_sec=local_sps_measured,
                            local_tokens_per_sec=local_tps_measured,
                            adapter_config=_build_adapter_config_dict(),
                            round_info=round_cluster_info,
                            stop_check=lambda: is_stop_requested(cfg),
                            status_path=status_path,
                            base_model=base_model_tag,
                            train_method=training_method,
                            round_train_t0=round_train_t0,
                            baseline_stack_sps=metrics.get("soloBaselineSamplesPerSec"),
                        )
                        round_wall_sec = max(1e-3, time.time() - round_train_t0)
                        tot_cluster_samples = int(merge_res.get("totalSampleCount") or total_round_rows or len(rows))
                        c_metrics = compute_cluster_round_metrics(
                            total_samples=tot_cluster_samples,
                            round_wall_sec=round_wall_sec,
                            local_samples=len(rows),
                            local_train_sec=local_train_elapsed_s,
                            avg_seq_tokens=avg_seq_tokens,
                            node_metrics=merge_res.get("nodeMetrics"),
                            solo_baseline_samples_per_sec=metrics.get("soloBaselineSamplesPerSec"),
                        )
                        if metrics.get("soloBaselineSamplesPerSec") is None and c_metrics["soloBaselineSamplesPerSec"] > 0:
                            metrics["soloBaselineSamplesPerSec"] = c_metrics["soloBaselineSamplesPerSec"]
                        mono_dl = cluster_session.update_monotonic_speedup(
                            current_sps=c_metrics["clusterSamplesPerSec"],
                            baseline_sps=c_metrics["soloBaselineSamplesPerSec"],
                            coord_snapshot=round_cluster_info,
                        )
                        metrics["clusterSamplesPerSec"] = c_metrics["clusterSamplesPerSec"]
                        metrics["clusterTokensPerSec"] = c_metrics["clusterTokensPerSec"]
                        metrics["clusterSpeedupRatio"] = c_metrics["clusterSpeedupRatio"]
                        metrics["baselineStackSps"] = mono_dl.get("baselineStackSps")
                        metrics["currentStackSps"] = mono_dl.get("currentStackSps")
                        metrics["monotonicSpeedupPct"] = mono_dl.get("monotonicSpeedupPct")
                        if merge_res.get("merged") and merge_res.get("weights"):
                            load_peft_state_into_model(model, merge_res["weights"])
                        log(
                            f"Cluster round {round_num} throughput: "
                            f"clusterSamplesPerSec={c_metrics['clusterSamplesPerSec']:.4f} "
                            f"(soloBaseline={c_metrics['soloBaselineSamplesPerSec']:.4f}, "
                            f"speedup={c_metrics['clusterSpeedupRatio']:.2f}x, "
                            f"monotonic={mono_dl.get('monotonicSpeedupPct')}%), "
                            f"clusterTokensPerSec={c_metrics['clusterTokensPerSec']:.1f}, "
                            f"nodes={merge_res.get('completedNodes')}"
                        )
                        _emit_status(
                            clusterTrainingActive=True,
                            cluster_training_active=True,
                            participatingNodes=list(merge_res.get("completedNodes") or []),
                            droppedNodes=list(merge_res.get("droppedNodes") or []),
                            clusterSamplesPerSec=c_metrics["clusterSamplesPerSec"],
                            clusterTokensPerSec=c_metrics["clusterTokensPerSec"],
                            soloBaselineSamplesPerSec=c_metrics["soloBaselineSamplesPerSec"],
                            clusterSpeedupRatio=c_metrics["clusterSpeedupRatio"],
                            baselineStackSps=mono_dl.get("baselineStackSps"),
                            currentStackSps=mono_dl.get("currentStackSps"),
                            monotonicSpeedupPct=mono_dl.get("monotonicSpeedupPct"),
                            samplesPerSec=c_metrics["clusterSamplesPerSec"],
                            trainTokensPerSec=c_metrics["clusterTokensPerSec"],
                        )
                    elif ran_steps > 0 and local_sps_measured > 0:
                        prev_solo = metrics.get("soloBaselineSamplesPerSec")
                        if prev_solo is None or float(prev_solo) <= 0:
                            metrics["soloBaselineSamplesPerSec"] = round(local_sps_measured, 4)
                        else:
                            metrics["soloBaselineSamplesPerSec"] = round(
                                0.7 * float(prev_solo) + 0.3 * local_sps_measured, 4
                            )
                        mono_solo = compute_monotonic_speedup_telemetry(
                            baseline_stack_sps=metrics["soloBaselineSamplesPerSec"],
                            current_stack_sps=local_sps_measured,
                        )
                        metrics["baselineStackSps"] = mono_solo.get("baselineStackSps")
                        metrics["currentStackSps"] = mono_solo.get("currentStackSps")
                        metrics["monotonicSpeedupPct"] = mono_solo.get("monotonicSpeedupPct")
                        _emit_status(
                            soloBaselineSamplesPerSec=metrics["soloBaselineSamplesPerSec"],
                            baselineStackSps=mono_solo.get("baselineStackSps"),
                            currentStackSps=mono_solo.get("currentStackSps"),
                            monotonicSpeedupPct=mono_solo.get("monotonicSpeedupPct"),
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

            # Compute balanced Testing Loss (64 anchor + 32 brand-new rotating unseen tasks):
            # prefer non-blocking Tier-3 Wi-Fi real-NLL offload when Tier-3 peers are active,
            # with seamless inline timeout fallback for 100% NLL parity.
            _emit_status(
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
            fresh_rows_loaded: List[Dict[str, Any]] = []
            if fresh_path is not None and fresh_path.is_file():
                try:
                    fresh_rows_loaded = load_jsonl_rows(fresh_path)
                except Exception:
                    fresh_rows_loaded = []

            anchor_summary: Optional[eval_metrics.EvalSummary] = None
            fresh_summary: Optional[eval_metrics.EvalSummary] = None
            anchor_sec = 0.0
            fresh_sec = 0.0

            eval_tier3_nodes = (
                list(round_cluster_info.get("tier3Nodes") or [])
                if isinstance(round_cluster_info, Mapping)
                else []
            )
            if (
                cluster_session is not None
                and eval_tier3_nodes
                and bool(cfg.get("enable_tier3_eval_offload", True))
                and cluster_session.last_checkpoint_sha256
                and (test_rows or fresh_rows_loaded)
            ):
                t3_timeout = float(cfg.get("tier3_eval_timeout_sec", 45.0))
                t3_handle = cluster_session.dispatch_tier3_eval(
                    round_num,
                    anchor_rows=test_rows,
                    fresh_rows=fresh_rows_loaded or None,
                    base_model_digest=base_model_digest or active_digest,
                    checkpoint_round=cluster_session.last_checkpoint_round,
                    checkpoint_sha256=cluster_session.last_checkpoint_sha256,
                    eval_max_seq_len=eval_max_seq_len,
                    timeout_sec=t3_timeout,
                )
                if t3_handle is not None:
                    t3_anchor, t3_fresh, t3_sec = cluster_session.collect_tier3_eval(
                        t3_handle,
                        category_weights=eval_cat_weights,
                        ref_task_losses=best_task_ref,
                        wait_timeout_sec=t3_timeout,
                        stop_check=lambda: is_stop_requested(cfg),
                    )
                    if t3_anchor is not None and t3_anchor.task_count > 0 and _is_finite(t3_anchor.macro_loss):
                        anchor_summary = t3_anchor
                        anchor_sec = t3_sec
                        log(
                            f"Round {round_num} Tier-3 offloaded real-NLL anchor_eval completed in {t3_sec:.1f}s "
                            f"(macro={t3_anchor.macro_loss:.4f}, tasks={t3_anchor.task_count})"
                        )
                    else:
                        log(
                            f"Round {round_num} Tier-3 anchor_eval timed out/unavailable after {t3_sec:.1f}s; "
                            f"falling back to inline evaluate_testing_loss()."
                        )
                    if t3_fresh is not None and t3_fresh.task_count > 0 and _is_finite(t3_fresh.macro_loss):
                        fresh_summary = t3_fresh
                        fresh_sec = 0.0 if anchor_summary is not None else t3_sec
                        log(
                            f"Round {round_num} Tier-3 offloaded real-NLL fresh_eval completed "
                            f"(macro={t3_fresh.macro_loss:.4f}, tasks={t3_fresh.task_count})"
                        )

            if anchor_summary is None:
                try:
                    anchor_summary, anchor_sec = evaluate_testing_loss(
                        model, test_tensors, pad_token_id=eval_pad_id, eval_batch_size=eval_batch_size,
                        category_weights=eval_cat_weights, ref_task_losses=best_task_ref,
                        pp_coord=pp_coord if pp_active else None,
                    )
                except (torch.cuda.OutOfMemoryError, Exception) as eval_exc:
                    if is_oom_error(eval_exc):
                        return _handle_cuda_oom(
                            "evaluating_test",
                            f"CUDA OOM during round {round_num} anchor eval ({type(eval_exc).__name__}); requesting VRAM profile step-down...",
                            status_path=status_path,
                            adapter_version=session_candidate_version,
                            active_version=active_ver,
                        )
                    raise

            try:
                if fresh_summary is None and fresh_rows_loaded:
                    fresh_tensors = prepare_frozen_test_tensors(fresh_rows_loaded, tokenizer, eval_max_seq_len)
                    if fresh_tensors:
                        try:
                            fresh_summary, fresh_sec = evaluate_testing_loss(
                                model, fresh_tensors, pad_token_id=eval_pad_id,
                                eval_batch_size=eval_batch_size, category_weights=eval_cat_weights,
                                pp_coord=pp_coord if pp_active else None,
                            )
                        except (torch.cuda.OutOfMemoryError, Exception) as fresh_exc:
                            if is_oom_error(fresh_exc):
                                return _handle_cuda_oom(
                                    "evaluating_test",
                                    f"CUDA OOM during round {round_num} fresh eval ({type(fresh_exc).__name__}); requesting VRAM profile step-down...",
                                    status_path=status_path,
                                    adapter_version=session_candidate_version,
                                    active_version=active_ver,
                                )
                            raise
            finally:
                freed_fresh = dataset_stream.cleanup_fresh_eval_data(fresh_path)
                if freed_fresh > 0:
                    metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_fresh / (1024**3)), 3)

            if (
                (anchor_summary.task_count <= 0 or not _is_finite(anchor_summary.macro_loss))
                and fresh_summary is not None
                and fresh_summary.task_count > 0
            ):
                anchor_summary = fresh_summary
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

            eval_step_idx = max(0, int(global_step) - 1)
            if test_step_indices and eval_step_idx <= test_step_indices[-1] and int(global_step) > test_step_indices[-1]:
                eval_step_idx = int(global_step)
            _record_eval_point(test_loss, eval_step_idx)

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
                cand_ver = best_candidate_version or session_candidate_version
                save_best_peft(cand_ver, gathered_state=round_gathered_sd)
                best_cpu_sd = (
                    {k: v.detach().cpu().clone() for k, v in round_gathered_sd.items()}
                    if round_gathered_sd is not None
                    else _get_full_peft_state()
                )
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
                    _restore_full_peft_state(best_cpu_sd, reset_optimizer=True)
                    warm_optimizer_slot.reset(reason="fit_control_rollback")
                    if cluster_session is not None:
                        cluster_session.reset_momentum_on_rollback(
                            round_num,
                            best_cpu_sd,
                            adapter_config=_build_adapter_config_dict(),
                        )
                    restored_this_round = True
                base_lr = float(fit_decision.levers["lr"])
                weight_decay = float(fit_decision.levers["wd"])
                round_steps = int(fit_decision.levers["round_steps"])
                gold_reuse_fraction = float(fit_decision.levers["reuse"])
            elif worse_streak_fired:
                _restore_full_peft_state(best_cpu_sd, reset_optimizer=True)
                warm_optimizer_slot.reset(reason="worse_streak_rollback")
                if cluster_session is not None:
                    cluster_session.reset_momentum_on_rollback(
                        round_num,
                        best_cpu_sd,
                        adapter_config=_build_adapter_config_dict(),
                    )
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
            _emit_status(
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
                candidateVersion=session_candidate_version,
                evalLossHistory=list(test_loss_history),
                improvedSincePromote=int(metrics.get("improvedSincePromote", 0)),
                diskFreedGb=round(float(metrics["diskFreedGb"]), 2),
                adapterVersion=session_candidate_version,
                activeVersion=active_ver,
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
                nonlocal has_unpromoted_best, best_candidate_dir, best_candidate_version, session_candidate_version
                if best_candidate_dir is None or best_candidate_version is None:
                    return False
                _restore_full_peft_state(best_cpu_sd, reset_optimizer=False)
                audit_summary: Optional[eval_metrics.EvalSummary] = None
                if audit_tensors:
                    _emit_status(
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
                        pp_coord=pp_coord if pp_active else None,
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
                    _emit_status(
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
                        session_candidate_version = next_candidate_version(
                            adapters_dir, metrics=metrics, active_version=active_ver
                        )
                        _atomic_write_json(metrics_path, metrics)
                        _emit_status()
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
                        _save_peft_dir(ckpt_save_dir, gathered_state=round_gathered_sd)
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
    except Exception as loop_exc:
        if is_oom_error(loop_exc):
            return _handle_cuda_oom(
                "train_lora",
                f"CUDA OOM in training/evaluation loop ({type(loop_exc).__name__}); requesting VRAM profile step-down...",
                status_path=status_path,
                adapter_version=session_candidate_version,
                active_version=active_ver,
            )
        try:
            _emit_status(
                lastError=f"{type(loop_exc).__name__}: {loop_exc}",
                lastErrorStage="train_lora",
            )
        except Exception:
            pass
        raise
    finally:
        # Shut down Stage-0 pipeline coordinator cleanly so Stage-1 worker exits on MSG_DONE
        if pp_coord is not None:
            try:
                pp_coord.shutdown()
            except Exception as pp_shut_exc:
                log(f"WARN: pipeline coordinator shutdown note ({pp_shut_exc})")
        elif pp_link is not None:
            try:
                pp_link.close()
            except Exception:
                pass
        # Notify :11438 cluster coordinator that training session is ending so workers exit training mode cleanly
        if cluster_session is not None:
            try:
                end_reason = (
                    "schedule_window_closed"
                    if is_schedule_window_closed(cfg)
                    else ("stop_requested" if is_stop_requested(cfg) else "session_complete")
                )
                cluster_session.end_session(reason=end_reason)
                cluster_session.client.close()
            except Exception:
                pass
            _set_windows_keep_awake(False)
            try:
                _emit_status(
                    clusterTrainingActive=False,
                    cluster_training_active=False,
                )
            except Exception:
                pass
        else:
            try:
                _emit_status()
            except Exception:
                pass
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
    p.add_argument("--session-id", default=None, help="Explicit trainingSessionId (UUIDv4)")
    p.add_argument("--fresh-session", action="store_true", help="Start a brand-new session (fresh UUID & step-0 eval)")
    p.add_argument("--skip-prewarm", action="store_true", help="Skip initial cluster prewarm (used on VRAM profile step-down retries)")
    p.add_argument("--parallelism-mode", default=None, choices=["auto", "data_parallel", "pipeline_model_parallel", "hybrid"], help="Override cluster parallelism mode")
    p.add_argument("--require-cluster", action="store_true", help="Fail loudly instead of degrading to solo mode")
    return p


def main() -> int:
    args = build_parser().parse_args()
    return run_continuous(args)


if __name__ == "__main__":
    raise SystemExit(main())
