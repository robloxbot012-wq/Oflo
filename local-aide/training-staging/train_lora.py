#!/usr/bin/env python3
"""Unsloth Direct-GGUF QLoRA trainer for Local-Aide Qwen4-35B-A3B (qwen4exp).

Loads the local GGUF shards directly via Unsloth `FastLanguageModel.from_pretrained`
(`gguf_packed=True, offload_layers="auto"`) with clean fallback to HuggingFace GGUF
download (with live download GB/progress reporting to training-status.json).
Trains a LoRA adapter with TRL SFTTrainer + DashboardMetricsCallback, verifies the
saved PEFT safetensors adapter, and updates A:\\qwen4-lora\\adapters\\latest.txt.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.8" if os.name == "nt" else "expandable_segments:True",
)
os.environ.setdefault("UNSLOTH_GC_PINNED_MAX_GB", "4")

DEFAULT_CONFIG_PATH = Path(r"A:\qwen4-lora\config.json")
EXIT_OOM_STEPDOWN = 44
QWEN4_TARGET_REGEX = r".*\.(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.shared_expert\.(gate|up|down)_proj)$"
_OOM_TOKENS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cuda_error_out_of_memory",
    "hip out of memory",
)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import status_writer as _status_writer  # type: ignore
except Exception:
    _status_writer = None


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [train_lora] {msg}", flush=True)


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if exc (or any chained cause/context) is a CUDA/Accelerator OOM error."""
    torch_mod = sys.modules.get("torch")
    oom_types = []
    if torch_mod is not None:
        for attr_path in (("cuda", "OutOfMemoryError"), ("OutOfMemoryError",)):
            cur = torch_mod
            for part in attr_path:
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if isinstance(cur, type) and issubclass(cur, BaseException):
                oom_types.append(cur)
    accel_err = getattr(torch_mod, "AcceleratorError", None) if torch_mod is not None else None

    seen: set[int] = set()
    cur_exc: Optional[BaseException] = exc
    while cur_exc is not None and id(cur_exc) not in seen:
        seen.add(id(cur_exc))
        if oom_types and isinstance(cur_exc, tuple(oom_types)):
            return True
        msg = str(cur_exc).lower()
        cls_name = type(cur_exc).__name__.lower()
        if any(tok in msg for tok in _OOM_TOKENS):
            return True
        if "outofmemory" in cls_name:
            return True
        if accel_err is not None and isinstance(cur_exc, accel_err) and ("memory" in msg or "alloc" in msg):
            return True
        cur_exc = cur_exc.__cause__ or cur_exc.__context__
    return False


def cleanup_cuda_memory() -> bool:
    """Reclaim Python + CUDA memory safely. Returns True if CUDA context is still healthy."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return True
    try:
        torch_mod.cuda.synchronize()
    except Exception:
        pass
    try:
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()
        probe = torch_mod.empty((1,), dtype=torch_mod.float16, device="cuda")
        del probe
        torch_mod.cuda.empty_cache()
        return True
    except Exception as exc:
        log(f"CUDA context unhealthy after cleanup ({type(exc).__name__}: {exc}); process-level restart required.")
        return False


# --- Atomic status_writer fallback (matches A:\qwen4-lora\scripts\status_writer.py) ---

def _fallback_atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(path))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_status(path: str | Path) -> Dict[str, Any]:
    if _status_writer is not None:
        return _status_writer.read_status(str(path))
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def update_status(path: str | Path, **fields: Any) -> Dict[str, Any]:
    if _status_writer is not None:
        return _status_writer.update_status(str(path), **fields)
    p = Path(path)
    current = read_status(p)
    fresh = bool(fields.pop("fresh_session", False))
    prev_eval = current.get("evalLoss")
    prev_ehist = list(current.get("evalLossHistory") or current.get("testingLossHistory") or [])
    prev_esteps = list(current.get("testingLossStepIndices") or [])
    for k, v in fields.items():
        if not fresh:
            if k in ("evalLoss", "testingLoss") and not _is_finite(v) and _is_finite(prev_eval):
                continue
            if k in ("evalLossHistory", "testingLossHistory") and not v and prev_ehist:
                continue
            if k == "testingLossStepIndices" and not v and prev_esteps:
                continue
        current[k] = v
    canon_hist = list(current.get("testingLossHistory") or current.get("evalLossHistory") or [])
    if canon_hist:
        current["testingLossHistory"] = canon_hist
        current["evalLossHistory"] = canon_hist
        if not _is_finite(current.get("evalLoss")):
            current["evalLoss"] = float(canon_hist[-1])
        if not _is_finite(current.get("testingLoss")):
            current["testingLoss"] = float(current["evalLoss"])
    current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
    _fallback_atomic_write(p, json.dumps(current, ensure_ascii=False, indent=2))
    return current


def _auto_split_holdout_rows(
    train_rows: Sequence[Dict[str, Any]],
    holdout_rows: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    ratio: float = 0.10,
    min_rows: int = 4,
    max_rows: int = 32,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ensure holdout_rows is non-empty by holding out 10% (min 4, max 32) deterministically."""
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


def append_loss(
    path: str | Path,
    loss: Optional[float] = None,
    eval_loss: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Update loss/evalLoss histories atomically and merge any extra fields in one write."""
    current = read_status(path)
    if loss is not None and _is_finite(loss):
        val = round(float(loss), 6)
        hist: List[float] = list(current.get("lossHistory") or [])
        hist.append(val)
        if len(hist) > 120:
            hist = hist[-120:]
        current["lossHistory"] = hist
        current["loss"] = val
        if current.get("startLoss") is None:
            current["startLoss"] = val
        prev_best = current.get("bestLoss")
        if prev_best is None or val < float(prev_best):
            current["bestLoss"] = val

    if eval_loss is not None and _is_finite(eval_loss):
        eval_val = round(float(eval_loss), 6)
        ehist: List[float] = list(current.get("evalLossHistory") or [])
        ehist.append(eval_val)
        if len(ehist) > 120:
            ehist = ehist[-120:]
        current["evalLossHistory"] = ehist
        current["evalLoss"] = eval_val

    if extra:
        for k, v in extra.items():
            current[k] = v

    return update_status(path, **current)


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _elapsed_from_status(status_path: Path, fallback_start: float) -> float:
    cur = read_status(status_path)
    started = cur.get("startedUtc")
    if isinstance(started, str) and started:
        try:
            dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
            return round(max(0.0, (datetime.now(timezone.utc) - dt).total_seconds()), 1)
        except Exception:
            pass
    return round(max(0.0, time.time() - fallback_start), 1)


def load_config(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


_WIN_ENV_VAR_RE = re.compile(r"%([^%]+)%")
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/]")


def expand_config_path(raw: Any) -> str:
    """Expand environment variables like %USERPROFILE% and ~ in config paths."""
    s = str(raw or "").strip()
    if not s:
        return ""

    def _replace_win_var(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in os.environ:
            return os.environ[key]
        if key.upper() == "USERPROFILE":
            home = os.environ.get("HOME") or os.path.expanduser("~")
            if home and home != "~":
                return home
        return match.group(0)

    # os.path.expandvars leaves %VAR% untouched on POSIX; config paths are Windows-style.
    s = _WIN_ENV_VAR_RE.sub(_replace_win_var, s)
    s = os.path.expandvars(s)
    if s.startswith("~"):
        s = os.path.expanduser(s)
    return s


def safe_status_path(raw: Any, fallback: Optional[Path] = None) -> Path:
    """Return a writable status file path, falling back cleanly if the drive (e.g. A:\\) is absent."""
    fb = fallback if fallback is not None else (Path(tempfile.gettempdir()) / "oflo-training-status.json")
    expanded = expand_config_path(raw)
    if not expanded:
        return fb
    try:
        win_drive = _WIN_DRIVE_RE.match(expanded)
        if win_drive:
            if os.name != "nt":
                return fb
            root = Path(win_drive.group(1).upper() + ":\\")
            if not root.exists():
                return fb
            return Path(expanded)
        p = Path(expanded)
        if p.drive:
            root = Path(p.drive + "\\")
            if not root.exists():
                return fb
        return p
    except Exception:
        return fb


def auto_tune_microbatch(
    *,
    vram_free_mb: Optional[float] = None,
    vram_total_mb: Optional[float] = None,
    max_seq_len: int = 1536,
    base_batch_size: int = 1,
    target_effective_batch: int = 8,
    tier: str = "full_gpu",
    target_ceiling_frac: float = 0.90,
) -> Dict[str, Any]:
    """Hardware-agnostic per-device micro-batch & packing solver targeting ~88-92% VRAM ceiling."""
    ceil_frac = max(0.75, min(0.92, float(target_ceiling_frac)))
    free_mb = float(vram_free_mb or 0.0)
    tot_mb = float(vram_total_mb or 0.0)
    if free_mb <= 0.0:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            try:
                f_b, t_b = torch_mod.cuda.mem_get_info(0)
                free_mb = float(f_b) / (1024.0 * 1024.0)
                tot_mb = float(t_b) / (1024.0 * 1024.0)
            except Exception:
                pass
    eff_target = max(1, int(target_effective_batch))
    seq = max(256, int(max_seq_len))
    norm_tier = str(tier or "full_gpu").strip().lower()
    if norm_tier == "cpu_offload":
        bs = max(1, int(base_batch_size))
        if free_mb >= 6000.0 and seq <= 1536:
            bs = max(bs, 2)
        ga = max(1, int(math.ceil(float(eff_target) / float(bs))))
        return {
            "batch_size": bs,
            "grad_accum": ga,
            "max_seq_len": min(seq, 1536),
            "packing": True,
            "target_ceiling_frac": ceil_frac,
            "vram_free_mb": round(free_mb, 1),
        }
    usable_mb = free_mb * ceil_frac if free_mb > 0.0 else (tot_mb * 0.45 if tot_mb > 0.0 else 0.0)
    if usable_mb <= 0.0:
        bs = max(1, int(base_batch_size))
    else:
        # Rough activation budget per sequence sample scales linearly with seq_len
        est_mb_per_sample = max(512.0, (seq / 512.0) * 900.0)
        raw_bs = int(max(1, min(eff_target, usable_mb // est_mb_per_sample)))
        # Round down to power-of-2 for tensor core efficiency
        bs = 1
        while (bs * 2) <= raw_bs:
            bs *= 2
        bs = max(int(base_batch_size), bs) if base_batch_size <= raw_bs else max(1, bs)
    ga = max(1, int(math.ceil(float(eff_target) / float(bs))))
    return {
        "batch_size": bs,
        "grad_accum": ga,
        "max_seq_len": seq,
        "packing": True,
        "target_ceiling_frac": ceil_frac,
        "vram_free_mb": round(free_mb, 1),
    }


def configure_hf_env(cfg: Dict[str, Any]) -> Path:
    raw_hf = expand_config_path(cfg.get("hf_home") or cfg.get("hf_cache_dir") or "")
    if raw_hf:
        hf_home = safe_status_path(raw_hf, fallback=Path.home() / ".cache" / "oflo-hf-cache")
    elif Path("A:\\").exists():
        hf_home = Path(r"A:\qwen4-lora\hf-cache")
    else:
        env_hf = os.environ.get("HF_HOME", "").strip()
        hf_home = Path(env_hf) if env_hf else (Path.home() / ".cache" / "oflo-hf-cache")
    try:
        hf_home.mkdir(parents=True, exist_ok=True)
    except OSError:
        hf_home = Path.home() / ".cache" / "oflo-hf-cache"
        hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_home / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Force accelerate.init_empty_weights() to use torch.device("meta") directly instead of
    # allocating tensors on CPU first (which tries to allocate 81.9 GB for Qwen4Exp PLE
    # ngram_embedding in Unsloth exclude_no_placement_params / build_meta_model).
    os.environ.setdefault("ACCELERATE_INIT_INCLUDE_BUFFERS", "1")
    os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.8" if os.name == "nt" else "expandable_segments:True",
)
    pinned_gb = cfg.get("gc_pinned_max_gb", 4)
    if pinned_gb is not None:
        os.environ.setdefault("UNSLOTH_GC_PINNED_MAX_GB", str(pinned_gb))
    frozen_mode = cfg.get("frozen_table_mode")
    if isinstance(frozen_mode, str) and frozen_mode.strip():
        os.environ.setdefault("UNSLOTH_FROZEN_TABLE", frozen_mode.strip().lower())
    return hf_home


def next_adapter_version(adapters_dir: Path) -> str:
    import adapter_state
    return adapter_state.next_candidate_version(adapters_dir)


def resolve_latest_peft(adapters_dir: Path) -> Optional[Path]:
    import adapter_state
    am_path = adapters_dir.parent / "state" / "active-model.json"
    ver, digest, _ = adapter_state.read_active_model(am_path)
    if ver != "base" and digest and (adapters_dir / ver / "promoted.ok").is_file():
        candidate = adapters_dir / ver / "peft"
        if (candidate / "adapter_config.json").is_file():
            return candidate
    return None


def update_latest_pointer(adapters_dir: Path, version: str, peft_dir: Path) -> None:
    """Deprecated no-op: only eval_and_promote.py updates latest.txt after promotion."""
    return None


def format_chatml_fallback(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = str(msg.get("content", "")).strip()
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts) + "\n"


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            log(f"Skipping malformed JSONL line {line_no} in {path.name}: {exc}")
            continue
        if not isinstance(obj, dict):
            continue
        meta_extra: Dict[str, Any] = {}
        for meta_key in (
            "source",
            "category",
            "prompt_hash",
            "task_id",
            "id",
            "pack_id",
            "method",
        ):
            if meta_key in obj and obj[meta_key] is not None:
                meta_extra[meta_key] = str(obj[meta_key])
        if "prompt_hash" not in meta_extra and "promptHash" in obj and obj["promptHash"] is not None:
            meta_extra["prompt_hash"] = str(obj["promptHash"])
        if "task_id" not in meta_extra and "taskId" in obj and obj["taskId"] is not None:
            meta_extra["task_id"] = str(obj["taskId"])

        # DPO preference schema: prompt / chosen / rejected
        if (
            "chosen" in obj
            and "rejected" in obj
            and obj.get("chosen") is not None
            and obj.get("rejected") is not None
            and str(obj.get("chosen")).strip()
            and str(obj.get("rejected")).strip()
        ):
            dpo_prompt = str(obj.get("prompt") or "").strip()
            if not dpo_prompt and isinstance(obj.get("messages"), list):
                user_parts = [
                    str(m.get("content") or "")
                    for m in obj["messages"]
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                dpo_prompt = "\n".join(p for p in user_parts if p).strip()
            if dpo_prompt:
                rows.append(
                    {
                        "prompt": dpo_prompt,
                        "chosen": str(obj["chosen"]),
                        "rejected": str(obj["rejected"]),
                        **meta_extra,
                    }
                )
                continue

        # GRPO verifiable RL schema: prompt + tests / expected_answer / gold_answer
        if "prompt" in obj and (
            "tests" in obj or "expected_answer" in obj or "gold_answer" in obj
        ):
            grpo_row: Dict[str, Any] = {
                "prompt": str(obj.get("prompt") or ""),
                **meta_extra,
            }
            if "tests" in obj and obj["tests"] is not None:
                grpo_row["tests"] = list(obj["tests"]) if isinstance(obj["tests"], (list, tuple)) else [str(obj["tests"])]
            if "expected_answer" in obj and obj["expected_answer"] is not None:
                grpo_row["expected_answer"] = str(obj["expected_answer"])
            if "gold_answer" in obj and obj["gold_answer"] is not None:
                grpo_row["gold_answer"] = str(obj["gold_answer"])
                grpo_row.setdefault("expected_answer", str(obj["gold_answer"]))
            if "entry_point" in obj and obj["entry_point"] is not None:
                grpo_row["entry_point"] = str(obj["entry_point"])
            if "language" in obj and obj["language"] is not None:
                grpo_row["language"] = str(obj["language"])
            if "messages" in obj and isinstance(obj["messages"], list) and obj["messages"]:
                grpo_row["messages"] = obj["messages"]
            if "response" in obj and obj["response"] is not None:
                grpo_row["response"] = str(obj["response"])
            rows.append(grpo_row)
            continue

        if "messages" in obj and isinstance(obj["messages"], list) and obj["messages"]:
            rows.append({"messages": obj["messages"], **meta_extra})
        elif "text" in obj and isinstance(obj["text"], str) and obj["text"].strip():
            rows.append({"text": obj["text"], **meta_extra})
        elif "prompt" in obj and "response" in obj:
            msgs = []
            sys_p = obj.get("systemPrompt") or obj.get("system_prompt")
            if sys_p:
                msgs.append({"role": "system", "content": str(sys_p)})
            msgs.append({"role": "user", "content": str(obj["prompt"])})
            msgs.append({"role": "assistant", "content": str(obj["response"])})
            rows.append({"messages": msgs, **meta_extra})
        elif "prompt" in obj and str(obj.get("prompt") or "").strip():
            # Preserve bare GRPO prompt rows when explicitly tagged
            rows.append({"prompt": str(obj["prompt"]), **meta_extra})
    return rows


def build_text_dataset(rows: List[Dict[str, Any]], tokenizer: Any):
    from datasets import Dataset

    texts: List[Dict[str, str]] = []
    has_template = bool(getattr(tokenizer, "chat_template", None))
    for row in rows:
        if "messages" in row:
            msgs = row["messages"]
            if has_template:
                try:
                    rendered = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    )
                    if isinstance(rendered, str) and rendered.strip():
                        texts.append({"text": rendered})
                        continue
                except Exception:
                    pass
            texts.append({"text": format_chatml_fallback(msgs)})
        elif "text" in row:
            texts.append({"text": row["text"]})
    return Dataset.from_list(texts)


def estimate_avg_tokens(dataset: Any, tokenizer: Any, max_seq_len: int) -> float:
    if len(dataset) == 0:
        return 0.0
    sample_n = min(len(dataset), 64)
    total_toks = 0
    for i in range(sample_n):
        txt = dataset[i].get("text", "")
        if not txt:
            continue
        try:
            ids = tokenizer(txt, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
            total_toks += len(ids)
        except Exception:
            total_toks += min(max_seq_len, max(1, len(txt) // 4))
    return float(total_toks) / max(1, sample_n)


def estimate_hf_gguf_total_bytes(repo_id: str, gguf_file: str) -> float:
    """Query HuggingFace repo metadata to determine total byte size of all GGUF shards."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().repo_info(repo_id=repo_id, files_metadata=True)
        siblings = getattr(info, "siblings", None) or []
        norm_target = gguf_file.replace("\\", "/")
        split_m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", norm_target)
        expected: set[str] = {norm_target}
        if split_m:
            stem, count_s = split_m.group(1), split_m.group(3)
            for idx in range(1, int(count_s) + 1):
                expected.add(f"{stem}-{idx:05d}-of-{count_s}.gguf")
        total = 0
        for s in siblings:
            rname = getattr(s, "rfilename", "") or ""
            if rname in expected:
                size = getattr(s, "size", None)
                if isinstance(size, (int, float)) and size > 0:
                    total += int(size)
        if total > 0:
            return round(total / (1024**3), 3)
    except Exception as exc:
        log(f"Could not query HF shard sizes for {repo_id}/{gguf_file}: {exc}")
    return 18.0


class DownloadProgressMonitor:
    """Background thread reporting live HF GGUF download GB & progressPct every 1s."""

    def __init__(
        self,
        hf_home: Path,
        repo_id: str,
        total_gb: float,
        status_path: Path,
        run_start_ts: float,
    ) -> None:
        self.blobs_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "blobs"
        self.total_gb = max(0.01, float(total_gb))
        self.status_path = status_path
        self.run_start_ts = run_start_ts
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="hf-dl-monitor", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.5)

    def _current_gb(self) -> float:
        if not self.blobs_dir.is_dir():
            return 0.0
        total_bytes = 0
        try:
            for entry in os.scandir(self.blobs_dir):
                try:
                    if entry.is_file(follow_symlinks=False):
                        total_bytes += entry.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
        except OSError:
            return 0.0
        return round(total_bytes / (1024**3), 3)

    def _loop(self) -> None:
        while not self._stop.is_set():
            dl_gb = self._current_gb()
            pct = min(99, int((dl_gb / self.total_gb) * 100)) if self.total_gb > 0 else 0
            try:
                update_status(
                    self.status_path,
                    state="running",
                    stage="train_lora",
                    stageIndex=3,
                    stageTotal=5,
                    stageDetail=f"Downloading fallback GGUF ({dl_gb:.2f} / {self.total_gb:.2f} GB)...",
                    downloadGb=dl_gb,
                    downloadTotalGb=round(self.total_gb, 3),
                    progressPct=pct,
                    elapsedSec=_elapsed_from_status(self.status_path, self.run_start_ts),
                )
            except Exception:
                pass
            self._stop.wait(1.0)


def load_model_unsloth_gguf(
    cfg: Dict[str, Any],
    hf_home: Path,
    status_path: Path,
    run_start_ts: float,
    override_base_model: Optional[str] = None,
    override_gguf_file: Optional[str] = None,
    offload_layers_override: Any = None,
    offload_embedding_override: Optional[bool] = None,
    unsloth_tiled_mlp_override: Optional[bool] = None,
    disable_hf_fallback: bool = False,
    stage_slice: Optional[Tuple[int, int, int, bool, bool]] = None,
) -> tuple[Any, Any, str]:
    import contextlib
    from unsloth import FastLanguageModel

    max_seq_len = int(cfg.get("max_seq_len", 1024))
    gguf_packed = bool(cfg.get("gguf_packed", True))
    if stage_slice is not None:
        # Pipeline stage sharded load: keep ONLY this stage's slice in VRAM with ZERO CPU/disk offload!
        offload_layers: Any = 0
        offload_embedding: Optional[bool] = False
    else:
        offload_layers = cfg.get("offload_layers", "auto") if offload_layers_override is None else offload_layers_override
        offload_embedding = cfg.get("offload_embedding", None) if offload_embedding_override is None else offload_embedding_override
    unsloth_tiled_mlp = bool(cfg.get("unsloth_tiled_mlp", False)) if unsloth_tiled_mlp_override is None else bool(unsloth_tiled_mlp_override)
    if bool(cfg.get("forbid_disk_offload", False)) or stage_slice is not None:
        os.environ["UNSLOTH_OFFLOAD_DISK"] = "0"

    def _call_from_pretrained(base_kwargs: Dict[str, Any]) -> tuple[Any, Any]:
        kw = dict(base_kwargs)
        if offload_embedding is not None:
            kw["offload_embedding"] = bool(offload_embedding)
        if unsloth_tiled_mlp:
            kw["unsloth_tiled_mlp"] = True
        ctx_mgr: Any = contextlib.nullcontext()
        if stage_slice is not None:
            import torch
            import pipeline_parallel_runner as _ppr

            s_start, s_end, s_total, s_first, s_last = stage_slice
            kw["offload_layers"] = 0
            kw["offload_embedding"] = False
            kw["device_map"] = {"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"}
            log(
                f"Using stage_sharded_gguf_loading slice=[{s_start},{s_end})/{s_total} "
                f"(is_first={s_first}, is_last={s_last}, device_map={kw['device_map']})"
            )
            ctx_mgr = _ppr.stage_sharded_gguf_loading(
                int(s_start), int(s_end), int(s_total), bool(s_first), bool(s_last)
            )
        with ctx_mgr:
            try:
                loaded = FastLanguageModel.from_pretrained(**kw)
            except Exception as exc:
                if kw.pop("unsloth_tiled_mlp", False):
                    log(f"unsloth_tiled_mlp unsupported/failed ({type(exc).__name__}: {exc}); retrying without tiled MLP.")
                    loaded = FastLanguageModel.from_pretrained(**kw)
                else:
                    raise
        if stage_slice is not None:
            try:
                from unsloth.models.pp_load import install_placeholder_aware_lora_init

                install_placeholder_aware_lora_init()
            except ImportError:
                pass
            except Exception as exc:
                log(f"install_placeholder_aware_lora_init note: {type(exc).__name__}: {exc}")
        return loaded

    # Explicit CLI override
    if override_base_model:
        override_path = Path(override_base_model)
        if override_path.is_file() and override_path.suffix.lower() == ".gguf":
            label = override_path.name
            log(f"Loading override local GGUF: {override_path}")
            model, tokenizer = _call_from_pretrained({
                "model_name": str(override_path.parent),
                "gguf_file": override_path.name,
                "max_seq_length": max_seq_len,
                "dtype": None,
                "load_in_4bit": False,
                "gguf_packed": gguf_packed,
                "offload_layers": offload_layers,
                "local_files_only": True,
            })
            return model, tokenizer, label
        label = f"{override_base_model}" + (f" ({override_gguf_file})" if override_gguf_file else "")
        kwargs: Dict[str, Any] = {
            "model_name": override_base_model,
            "max_seq_length": max_seq_len,
            "dtype": None,
            "load_in_4bit": False if override_gguf_file else True,
            "offload_layers": offload_layers,
        }
        if override_gguf_file:
            kwargs["gguf_file"] = override_gguf_file
            kwargs["gguf_packed"] = gguf_packed
        model, tokenizer = _call_from_pretrained(kwargs)
        return model, tokenizer, label

    # Primary path: Local IQ4_XS GGUF shard 1 (zero download!)
    local_shard_str = expand_config_path(cfg.get("local_gguf_shard1", ""))
    local_shard1 = Path(local_shard_str) if local_shard_str else None
    if local_shard1 is not None and local_shard1.is_file():
        label = f"local:{local_shard1.name}"
        log(
            f"Attempting Unsloth Direct-GGUF local load: dir={local_shard1.parent} "
            f"gguf_file={local_shard1.name} gguf_packed={gguf_packed} "
            f"offload_layers={offload_layers!r} offload_embedding={offload_embedding!r} "
            f"tiled_mlp={unsloth_tiled_mlp} max_seq_length={max_seq_len} "
            f"UNSLOTH_OFFLOAD_DISK={os.environ.get('UNSLOTH_OFFLOAD_DISK', 'default')}"
        )
        update_status(
            status_path,
            stage="train_lora",
            stageIndex=3,
            stageTotal=5,
            stageDetail=f"Loading local GGUF ({local_shard1.name}, offload={offload_layers})...",
            baseModelLabel=label,
            downloadGb=0.0,
            downloadTotalGb=0.0,
            elapsedSec=_elapsed_from_status(status_path, run_start_ts),
        )
        try:
            model, tokenizer = _call_from_pretrained({
                "model_name": str(local_shard1.parent),
                "gguf_file": local_shard1.name,
                "max_seq_length": max_seq_len,
                "dtype": None,
                "load_in_4bit": False,
                "gguf_packed": gguf_packed,
                "offload_layers": offload_layers,
                "local_files_only": True,
            })
            try:
                import psutil
                import torch

                vm = psutil.virtual_memory()
                rss_gib = psutil.Process().memory_info().rss / (1024**3)
                vram_alloc = torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
                vram_res = torch.cuda.memory_reserved(0) / (1024**3) if torch.cuda.is_available() else 0.0
                log(
                    f"Loaded local GGUF successfully: {label} "
                    f"(RSS={rss_gib:.2f} GiB, avail_RAM={vm.available/(1024**3):.2f} GiB, "
                    f"VRAM_alloc={vram_alloc:.2f} GiB, VRAM_reserved={vram_res:.2f} GiB)"
                )
            except Exception:
                log(f"Loaded local GGUF successfully: {label}")
            return model, tokenizer, label
        except Exception as exc:
            if disable_hf_fallback:
                raise
            log(f"Local GGUF load failed ({type(exc).__name__}: {exc}); falling back to HF GGUF repo.")
    else:
        if disable_hf_fallback:
            raise FileNotFoundError(f"Local GGUF shard 1 not found at '{local_shard_str}'")
        log(f"Local GGUF shard 1 not found at '{local_shard_str}'; falling back to HF GGUF repo.")

    # Fallback path: HuggingFace GGUF repo with live download GB telemetry
    fallback_repo = str(cfg.get("fallback_gguf_repo", "unsloth/Qwen4-35B-A3B-GGUF"))
    fallback_file = str(
        cfg.get("fallback_gguf_file", "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")
    )
    label = f"{fallback_repo}:{Path(fallback_file).name}"
    total_gb = estimate_hf_gguf_total_bytes(fallback_repo, fallback_file)
    log(
        f"Loading fallback HF GGUF: repo={fallback_repo} gguf_file={fallback_file} "
        f"(est {total_gb:.2f} GB)"
    )
    update_status(
        status_path,
        stage="train_lora",
        stageIndex=3,
        stageTotal=5,
        stageDetail=f"Downloading fallback GGUF (0.00 / {total_gb:.2f} GB)...",
        baseModelLabel=label,
        downloadGb=0.0,
        downloadTotalGb=total_gb,
        elapsedSec=_elapsed_from_status(status_path, run_start_ts),
    )

    monitor = DownloadProgressMonitor(
        hf_home=hf_home,
        repo_id=fallback_repo,
        total_gb=total_gb,
        status_path=status_path,
        run_start_ts=run_start_ts,
    )
    monitor.start()
    try:
        model, tokenizer = _call_from_pretrained({
            "model_name": fallback_repo,
            "gguf_file": fallback_file,
            "max_seq_length": max_seq_len,
            "dtype": None,
            "load_in_4bit": False,
            "gguf_packed": gguf_packed,
            "offload_layers": offload_layers,
        })
    finally:
        monitor.stop()

    update_status(
        status_path,
        downloadGb=total_gb,
        downloadTotalGb=total_gb,
        stageDetail=f"Loaded fallback GGUF ({Path(fallback_file).name})",
        elapsedSec=_elapsed_from_status(status_path, run_start_ts),
    )
    return model, tokenizer, label


def run_dry_run(
    cfg: Dict[str, Any],
    dataset_path: Path,
    holdout_path: Path,
    adapters_dir: Path,
    version: str,
    resume_from: Optional[Path],
    max_steps: int,
) -> int:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    import transformers
    import trl
    import peft
    import gguf
    import bitsandbytes as bnb
    import datasets
    import psutil

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU-only"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)

    rows = load_jsonl_rows(dataset_path)
    holdout_rows = load_jsonl_rows(holdout_path)
    cfg_ga = int(cfg.get("gradient_accumulation_steps", 4))
    batch_size = int(cfg.get("batch_size", 1))
    grad_accum = min(cfg_ga, max(1, len(rows) // 4)) if rows else cfg_ga
    num_epochs = float(cfg.get("num_train_epochs", 2))
    min_steps = int(cfg.get("min_steps", 8))
    steps_per_epoch = max(1, math.ceil(len(rows) / max(1, batch_size * grad_accum))) if rows else 0
    est_steps = max(1, int(math.ceil(steps_per_epoch * num_epochs))) if rows else 0
    resolved_max_steps = (
        max_steps
        if max_steps > 0
        else (min_steps if (rows and est_steps < min_steps) else -1)
    )

    local_shard1 = Path(str(cfg.get("local_gguf_shard1", "")))
    shards_info = []
    for sp in cfg.get("base_gguf_shards", []):
        p = Path(sp)
        shards_info.append(
            {
                "path": str(p),
                "exists": p.is_file(),
                "size_gb": round(p.stat().st_size / (1024**3), 2) if p.is_file() else 0.0,
            }
        )

    summary = {
        "mode": "dry_run",
        "hf_home": os.environ.get("HF_HOME"),
        "local_gguf_shard1": str(local_shard1),
        "local_gguf_shard1_exists": local_shard1.is_file(),
        "base_gguf_shards": shards_info,
        "fallback_gguf_repo": cfg.get("fallback_gguf_repo"),
        "fallback_gguf_file": cfg.get("fallback_gguf_file"),
        "gguf_packed": bool(cfg.get("gguf_packed", True)),
        "offload_layers": cfg.get("offload_layers", "auto"),
        "gguf_arch": cfg.get("gguf_arch", "qwen4exp"),
        "target_version": version,
        "output_peft_dir": str(adapters_dir / version / "peft"),
        "resume_from": str(resume_from) if resume_from else None,
        "dataset_path": str(dataset_path),
        "dataset_rows": len(rows),
        "holdout_path": str(holdout_path),
        "holdout_rows": len(holdout_rows),
        "lora_r": int(cfg.get("lora_r", 16)),
        "lora_alpha": int(cfg.get("lora_alpha", 16)),
        "lora_dropout": float(cfg.get("lora_dropout", 0.0)),
        "target_modules": cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]),
        "max_seq_len": int(cfg.get("max_seq_len", 1024)),
        "batch_size": batch_size,
        "adaptive_grad_accum": grad_accum,
        "num_train_epochs": num_epochs,
        "min_steps": min_steps,
        "resolved_max_steps": resolved_max_steps,
        "status_writer_imported": _status_writer is not None,
        "cuda_available": cuda_ok,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "ram_gb": ram_gb,
        "bf16_supported": bf16_ok,
        "from_pretrained_sig": str(inspect.signature(FastLanguageModel.from_pretrained)),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "unsloth": getattr(unsloth, "__version__", "unknown"),
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
            "gguf": getattr(gguf, "__version__", "installed"),
            "bitsandbytes": bnb.__version__,
            "datasets": datasets.__version__,
            "psutil": psutil.__version__,
        },
    }
    log("DRY-RUN SUMMARY:\n" + json.dumps(summary, indent=2))
    if not local_shard1.is_file():
        log(f"WARNING: local_gguf_shard1 not found at {local_shard1}; live run will use HF fallback.")
    if not rows:
        log(f"NOTE: Dataset {dataset_path} currently has 0 rows.")
    log("Dry-run checks passed.")
    return 0


def _detect_unsloth() -> Tuple[bool, Any]:
    """Import Unsloth FIRST when installed; return (False, None) cleanly when absent."""
    try:
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel  # type: ignore

        return True, FastLanguageModel
    except ImportError:
        return False, None


def build_tier2_offload_plan(
    cfg: Mapping[str, Any],
    *,
    tier: str = "full_gpu",
    has_unsloth: bool = True,
    offload_layers: Any = None,
    offload_embedding: Optional[bool] = None,
    unsloth_tiled_mlp: Optional[bool] = None,
    max_gpu_vram_gb: Optional[float] = None,
    max_cpu_ram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute canonical Tier 1 (full_gpu) or Tier 2 (cpu_offload) model load settings.

    Tier 2 (`cpu_offload`) ALWAYS drives native Unsloth `offload_layers`, `offload_embedding`,
    `unsloth_tiled_mlp`, and `UNSLOTH_OFFLOAD_DISK=0` when Unsloth is installed, falling back
    to HuggingFace `max_memory`/`device_map="auto"` ONLY when Unsloth is absent.
    """
    norm_tier = str(tier or "full_gpu").strip().lower().replace("-", "_")
    if norm_tier in ("cpuoffload", "cpu_offload", "tier2"):
        norm_tier = "cpu_offload"
    elif norm_tier in ("evaloffload", "eval_offload", "tier3"):
        norm_tier = "eval_offload"
    else:
        norm_tier = "full_gpu"

    if norm_tier == "cpu_offload":
        if has_unsloth:
            total_ram_gb = 64.0
            if max_cpu_ram_gb is not None and float(max_cpu_ram_gb) > 0:
                total_ram_gb = float(max_cpu_ram_gb)
            else:
                try:
                    import psutil

                    total_ram_gb = psutil.virtual_memory().total / (1024**3)
                except Exception:
                    pass
            allow_disk_offload = bool(total_ram_gb <= 40.0)
            if cfg.get("forbid_disk_offload") is False:
                allow_disk_offload = True
            elif cfg.get("force_disable_disk_offload") is True:
                allow_disk_offload = False
            # Also check available local disk space (>= 20 GiB free) before turning on disk offload
            if allow_disk_offload:
                try:
                    probe_dir = expand_config_path(cfg.get("base_dir") or cfg.get("hf_home") or "")
                    if not probe_dir or not Path(probe_dir).exists():
                        probe_dir = tempfile.gettempdir()
                    disk_free_gb = shutil.disk_usage(probe_dir).free / (1024**3)
                    if disk_free_gb < 12.0:
                        allow_disk_offload = False
                except Exception:
                    pass
            resolved_offload = offload_layers
            if allow_disk_offload:
                resolved_offload = "auto"
            elif resolved_offload is None:
                cfg_off = cfg.get("offload_layers")
                resolved_offload = cfg_off if (cfg_off not in (None, 0, False)) else "auto"
            resolved_emb = True if offload_embedding is None else bool(offload_embedding)
            resolved_tiled = True if unsloth_tiled_mlp is None else bool(unsloth_tiled_mlp)
            return {
                "tier": "cpu_offload",
                "backend": "unsloth_native_offload",
                "has_unsloth": True,
                "allow_disk_offload": bool(allow_disk_offload),
                "offload_layers": resolved_offload,
                "offload_embedding": resolved_emb,
                "unsloth_tiled_mlp": resolved_tiled,
                "env": {"UNSLOTH_OFFLOAD_DISK": "1" if allow_disk_offload else "0"},
                "hf_device_map": None,
                "hf_max_memory": None,
                "use_kernels": False,
                "attn_implementation": "sdpa",
            }
        gpu_gb = float(max_gpu_vram_gb) if max_gpu_vram_gb is not None else 0.0
        if gpu_gb <= 0.0:
            try:
                import torch

                if torch.cuda.is_available():
                    gpu_gb = max(1.0, (torch.cuda.get_device_properties(0).total_memory / (1024**3)) * 0.85)
            except Exception:
                gpu_gb = 0.0
        cpu_gb = float(max_cpu_ram_gb) if max_cpu_ram_gb is not None else 0.0
        if cpu_gb <= 0.0:
            try:
                import psutil

                cpu_gb = max(4.0, (psutil.virtual_memory().available / (1024**3)) * 0.80)
            except Exception:
                cpu_gb = 24.0
        hf_max_memory: Dict[Any, str] = {"cpu": f"{max(4, int(math.floor(cpu_gb)))}GiB"}
        if gpu_gb > 0.0:
            hf_max_memory[0] = f"{max(1, int(math.floor(gpu_gb)))}GiB"
        return {
            "tier": "cpu_offload",
            "backend": "hf_device_map_offload",
            "has_unsloth": False,
            "offload_layers": offload_layers if offload_layers is not None else "auto",
            "offload_embedding": True if offload_embedding is None else bool(offload_embedding),
            "unsloth_tiled_mlp": False,
            "env": {"UNSLOTH_OFFLOAD_DISK": "0"},
            "hf_device_map": "auto",
            "hf_max_memory": hf_max_memory,
            "use_kernels": False,
            "attn_implementation": "sdpa",
        }

    resolved_offload = cfg.get("offload_layers", 0) if offload_layers is None else offload_layers
    resolved_emb = cfg.get("offload_embedding", None) if offload_embedding is None else bool(offload_embedding)
    resolved_tiled = (
        bool(cfg.get("unsloth_tiled_mlp", False))
        if unsloth_tiled_mlp is None
        else bool(unsloth_tiled_mlp)
    )
    env_map: Dict[str, str] = {}
    if bool(cfg.get("forbid_disk_offload", False)):
        env_map["UNSLOTH_OFFLOAD_DISK"] = "0"
    return {
        "tier": norm_tier,
        "backend": "unsloth_full_gpu" if has_unsloth else "hf_full_gpu",
        "has_unsloth": bool(has_unsloth),
        "offload_layers": resolved_offload,
        "offload_embedding": resolved_emb,
        "unsloth_tiled_mlp": resolved_tiled,
        "env": env_map,
        "hf_device_map": "auto" if not has_unsloth else None,
        "hf_max_memory": None,
        "use_kernels": False,
        "attn_implementation": "sdpa",
    }


def load_peft_state_into_model(
    model: Any,
    weights_or_path: Union[Mapping[str, Any], str, Path],
) -> Dict[str, int]:
    """Load LoRA weights in-memory into an already-loaded warm PEFT model."""
    import torch
    from peft import set_peft_model_state_dict

    if isinstance(weights_or_path, (str, Path)):
        p = Path(weights_or_path)
        if p.is_dir():
            p = p / "adapter_model.safetensors"
        from safetensors.torch import load_file

        sd = load_file(str(p))
    elif isinstance(weights_or_path, Mapping):
        sd = {
            str(k): (v if isinstance(v, torch.Tensor) else torch.as_tensor(v))
            for k, v in weights_or_path.items()
        }
    else:
        raise TypeError(f"Unsupported PEFT weights input: {type(weights_or_path).__name__}")

    incompatible = set_peft_model_state_dict(model, sd)
    missing = len(getattr(incompatible, "missing_keys", []) or [])
    unexpected = len(getattr(incompatible, "unexpected_keys", []) or [])
    return {"loaded": len(sd), "missing": missing, "unexpected": unexpected}


def extract_peft_state_from_model(model: Any) -> Dict[str, Any]:
    """Snapshot LoRA trainable state dict from a warm PEFT model onto CPU tensors."""
    try:
        from peft import get_peft_model_state_dict

        raw_sd = get_peft_model_state_dict(model)
    except Exception:
        raw_sd = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    out: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        if hasattr(v, "detach"):
            out[str(k)] = v.detach().cpu().clone()
        else:
            out[str(k)] = v
    return out


def load_model_and_tokenizer(
    cfg: Mapping[str, Any],
    *,
    hf_home: Optional[Path] = None,
    status_path: Optional[Path] = None,
    run_start_ts: Optional[float] = None,
    override_base_model: Optional[str] = None,
    override_gguf_file: Optional[str] = None,
    start_profile_idx: int = 0,
    tier: str = "full_gpu",
    offload_layers: Any = None,
    offload_embedding: Optional[bool] = None,
    unsloth_tiled_mlp: Optional[bool] = None,
    lora_r: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    use_rslora: Optional[bool] = None,
    target_modules: Optional[Sequence[str]] = None,
    max_seq_len: Optional[int] = None,
    batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    resume_from: Optional[Union[Path, str, Mapping[str, Any]]] = None,
    attach_peft: bool = True,
    max_gpu_vram_gb: Optional[float] = None,
    max_cpu_ram_gb: Optional[float] = None,
    stage_slice: Optional[Tuple[int, int, int, bool, bool]] = None,
) -> Dict[str, Any]:
    """Load base model + tokenizer once (warm across rounds) and optionally attach PEFT LoRA.

    Supports Tier 1 (`full_gpu`) and Tier 2 (`cpu_offload`, native Unsloth offload with
    `UNSLOTH_OFFLOAD_DISK=0` when Unsloth is installed, or HF `max_memory`/`device_map`
    fallback only when Unsloth is absent). Preserves `use_kernels=False` and
    `attn_implementation="sdpa"`.
    """
    cfg_dict = dict(cfg)
    resolved_hf_home = hf_home if hf_home is not None else configure_hf_env(cfg_dict)
    resolved_status = status_path if status_path is not None else safe_status_path(
        cfg_dict.get("status_file"),
        fallback=Path(tempfile.gettempdir()) / "oflo-training-status.json",
    )
    ts0 = float(run_start_ts) if run_start_ts is not None else time.time()

    has_unsloth, FastLanguageModel = _detect_unsloth()
    if not has_unsloth:
        log("Unsloth not installed on this PC; using native PyTorch CUDA + transformers + PEFT QLoRA backend.")

    import torch

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    eff_lora_r = int(lora_r if lora_r is not None else cfg_dict.get("lora_r", 16))
    eff_lora_alpha = int(lora_alpha if lora_alpha is not None else cfg_dict.get("lora_alpha", 16))
    lora_dropout = float(cfg_dict.get("lora_dropout", 0.0))
    eff_use_rslora = bool(use_rslora if use_rslora is not None else cfg_dict.get("use_rslora", True))
    use_rslora = eff_use_rslora
    gguf_arch = str(cfg_dict.get("gguf_arch", "qwen4exp")).lower()
    skip_moe_routed = bool(cfg_dict.get("skip_moe_routed_experts", True))
    if isinstance(target_modules, str):
        explicit_targets: Optional[List[str]] = [target_modules]
    elif target_modules:
        explicit_targets = [str(m) for m in target_modules]
    else:
        explicit_targets = None
    eff_target_modules = list(
        explicit_targets
        if explicit_targets is not None
        else cfg_dict.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"])
    )
    eff_max_seq_len = int(max_seq_len if max_seq_len is not None else cfg_dict.get("max_seq_len", 1024))
    eff_batch_size = int(batch_size if batch_size is not None else cfg_dict.get("batch_size", 1))
    eff_grad_accum = int(grad_accum if grad_accum is not None else cfg_dict.get("gradient_accumulation_steps", 4))

    offload_plan = build_tier2_offload_plan(
        cfg_dict,
        tier=tier,
        has_unsloth=has_unsloth,
        offload_layers=offload_layers,
        offload_embedding=offload_embedding,
        unsloth_tiled_mlp=unsloth_tiled_mlp,
        max_gpu_vram_gb=max_gpu_vram_gb,
        max_cpu_ram_gb=max_cpu_ram_gb,
    )
    for env_k, env_v in offload_plan.get("env", {}).items():
        os.environ[str(env_k)] = str(env_v)

    if offload_plan["tier"] == "cpu_offload":
        profiles: List[Dict[str, Any]] = [
            {
                "name": "tier2-cpu-offload",
                "offload_layers": offload_plan["offload_layers"],
                "offload_embedding": offload_plan["offload_embedding"],
                "unsloth_tiled_mlp": offload_plan["unsloth_tiled_mlp"],
                "batch_size": eff_batch_size,
                "grad_accum": eff_grad_accum,
                "max_seq_len": eff_max_seq_len,
            }
        ]
    else:
        profiles = list(
            cfg_dict.get("gpu_saturation_profiles")
            or [
                {
                    "name": "configured",
                    "offload_layers": offload_plan["offload_layers"],
                    "offload_embedding": offload_plan["offload_embedding"],
                    "unsloth_tiled_mlp": offload_plan["unsloth_tiled_mlp"],
                    "batch_size": eff_batch_size,
                    "grad_accum": eff_grad_accum,
                    "max_seq_len": eff_max_seq_len,
                }
            ]
        )

    idx_start = max(0, min(int(start_profile_idx or 0), len(profiles) - 1))
    model = None
    tokenizer = None
    base_label = ""
    active_profile_idx = idx_start
    active_profile = profiles[idx_start]
    last_load_exc: Optional[Exception] = None
    explicit_override = bool(override_base_model or override_gguf_file)
    lora_summary = f"{'rsLoRA' if use_rslora else 'LoRA'} r={eff_lora_r}, alpha={eff_lora_alpha}, seq={eff_max_seq_len}, targets={len(eff_target_modules)}"

    for idx_p in range(idx_start, len(profiles)):
        prof = profiles[idx_p]
        p_name = str(prof.get("name", f"profile-{idx_p}"))
        use_disk_offload = (
            offload_plan["tier"] == "cpu_offload"
            and offload_plan.get("env", {}).get("UNSLOTH_OFFLOAD_DISK") == "1"
        )
        p_offload = (
            offload_plan["offload_layers"]
            if use_disk_offload
            else (offload_layers if offload_layers is not None else prof.get("offload_layers", offload_plan["offload_layers"]))
        )
        p_offload_emb = (
            bool(offload_embedding)
            if offload_embedding is not None
            else prof.get("offload_embedding", offload_plan["offload_embedding"])
        )
        p_tiled_mlp = (
            bool(unsloth_tiled_mlp)
            if unsloth_tiled_mlp is not None
            else prof.get("unsloth_tiled_mlp", offload_plan["unsloth_tiled_mlp"])
        )
        log(
            f"Trying GPU saturation profile [{idx_p + 1}/{len(profiles)}]: {p_name} "
            f"(tier={offload_plan['tier']}, backend={offload_plan['backend']}, "
            f"offload_layers={p_offload}, offload_embedding={p_offload_emb}, tiled_mlp={p_tiled_mlp}, "
            f"UNSLOTH_OFFLOAD_DISK={os.environ.get('UNSLOTH_OFFLOAD_DISK', 'default')})"
        )
        try:
            if has_unsloth:
                load_cfg = dict(cfg_dict)
                load_cfg["max_seq_len"] = int(max_seq_len if max_seq_len is not None else prof.get("max_seq_len", eff_max_seq_len))
                if offload_plan["tier"] == "cpu_offload":
                    load_cfg["forbid_disk_offload"] = not use_disk_offload
                model, tokenizer, base_label = load_model_unsloth_gguf(
                    cfg=load_cfg,
                    hf_home=resolved_hf_home,
                    status_path=resolved_status,
                    run_start_ts=ts0,
                    override_base_model=override_base_model,
                    override_gguf_file=override_gguf_file,
                    offload_layers_override=0 if stage_slice is not None else p_offload,
                    offload_embedding_override=False if stage_slice is not None else p_offload_emb,
                    unsloth_tiled_mlp_override=p_tiled_mlp,
                    disable_hf_fallback=not explicit_override,
                    stage_slice=stage_slice,
                )
            else:
                import importlib.util
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

                model_id = str(
                    override_base_model
                    or cfg_dict.get("hf_base_model")
                    or cfg_dict.get("base_model")
                    or "Qwen/Qwen2.5-0.5B-Instruct"
                ).strip()
                if model_id.lower().endswith(".gguf") or "gguf" in model_id.lower():
                    official_hf = str(cfg_dict.get("official_hf_model") or "").strip()
                    if official_hf and "gguf" not in official_hf.lower():
                        log(f"Non-Unsloth backend cannot load GGUF '{model_id}'; switching to official HF model '{official_hf}'.")
                        model_id = official_hf
                    else:
                        raise RuntimeError(
                            f"Unsloth is required to train GGUF model '{model_id}'. "
                            f"Install unsloth on this node or provide a non-GGUF hf_base_model / official_hf_model."
                        )
                base_label = model_id
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                use_bf16_load = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                load_dtype = torch.bfloat16 if use_bf16_load else torch.float16
                has_triton = importlib.util.find_spec("triton") is not None
                has_bnb = importlib.util.find_spec("bitsandbytes") is not None
                use_4bit = bool(cfg_dict.get("load_in_4bit", True)) and torch.cuda.is_available() and (has_triton or has_bnb)
                # Guard against silent 70 GB FP16 OOM when quantization is unavailable for large models
                if not use_4bit and torch.cuda.is_available():
                    est_total_vram_gb = 0.0
                    try:
                        for d_idx in range(max(1, torch.cuda.device_count())):
                            est_total_vram_gb += torch.cuda.get_device_properties(d_idx).total_memory / (1024.0**3)
                    except Exception:
                        est_total_vram_gb = 0.0
                    est_model_b = float(cfg_dict.get("model_params_billions") or 0.0)
                    if est_model_b <= 0.0:
                        m_sz = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_id)
                        est_model_b = float(m_sz.group(1)) if m_sz else 0.0
                    if est_model_b >= 14.0 and (est_model_b * 2.2) > max(8.0, est_total_vram_gb):
                        raise RuntimeError(
                            f"Refusing unquantized FP16/BF16 load of ~{est_model_b:.0f}B model '{model_id}' "
                            f"(needs ~{est_model_b * 2.2:.0f} GiB > {est_total_vram_gb:.1f} GiB VRAM; "
                            f"triton={has_triton}, bitsandbytes={has_bnb}). Install triton-windows/bitsandbytes or unsloth."
                        )
                # Intra-node multi-PCIe support: shard across all visible CUDA GPUs via device_map="auto"
                cuda_dev_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
                hf_max_mem = offload_plan.get("hf_max_memory")
                if cuda_dev_count > 1 and hf_max_mem is None:
                    hf_max_mem = {}
                    for d_idx in range(cuda_dev_count):
                        try:
                            d_free_gb = torch.cuda.mem_get_info(d_idx)[0] / (1024.0**3)
                            hf_max_mem[d_idx] = f"{max(1, int(math.floor(d_free_gb * 0.90)))}GiB"
                        except Exception:
                            pass
                hf_dev_map = offload_plan.get("hf_device_map") or ("auto" if torch.cuda.is_available() else None)
                model = None
                if use_4bit:
                    try:
                        bnb_cfg = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=load_dtype,
                            llm_int8_enable_fp32_cpu_offload=(offload_plan["tier"] == "cpu_offload"),
                        )
                        q_kwargs: Dict[str, Any] = {
                            "quantization_config": bnb_cfg,
                            "device_map": hf_dev_map or "auto",
                            "trust_remote_code": True,
                            "attn_implementation": "sdpa",
                            "use_kernels": False,
                        }
                        if hf_max_mem:
                            q_kwargs["max_memory"] = hf_max_mem
                        try:
                            model = AutoModelForCausalLM.from_pretrained(model_id, **q_kwargs)
                        except TypeError:
                            q_kwargs.pop("use_kernels", None)
                            model = AutoModelForCausalLM.from_pretrained(model_id, **q_kwargs)
                    except (ImportError, ModuleNotFoundError, RuntimeError) as q_exc:
                        log(f"4-bit BitsAndBytes unavailable ({type(q_exc).__name__}: {q_exc}); falling back to native CUDA {load_dtype}.")
                        model = None
                if model is None:
                    load_kwargs: Dict[str, Any] = {
                        "dtype": load_dtype,
                        "device_map": hf_dev_map,
                        "trust_remote_code": True,
                        "attn_implementation": "sdpa",
                        "use_kernels": False,
                    }
                    if hf_max_mem:
                        load_kwargs["max_memory"] = hf_max_mem
                    try:
                        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
                    except TypeError:
                        load_kwargs.pop("use_kernels", None)
                        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
                if hasattr(model, "set_use_kernels"):
                    try:
                        model.set_use_kernels(False)
                    except Exception:
                        pass
                if hasattr(model, "gradient_checkpointing_enable") and bool(cfg_dict.get("gradient_checkpointing", True)):
                    model.gradient_checkpointing_enable()

            active_profile_idx = idx_p
            active_profile = prof
            eff_batch_size = int(batch_size if batch_size is not None else prof.get("batch_size", eff_batch_size))
            eff_grad_accum = int(grad_accum if grad_accum is not None else prof.get("grad_accum", eff_grad_accum))
            eff_max_seq_len = int(max_seq_len if max_seq_len is not None else prof.get("max_seq_len", eff_max_seq_len))
            gpu_layers_tag = f"{40 - int(p_offload)}/40L" if isinstance(p_offload, int) else "autoL"
            lora_summary = f"{'rsLoRA' if use_rslora else 'LoRA'} r={eff_lora_r} {gpu_layers_tag} bs={eff_batch_size}x{eff_grad_accum} seq={eff_max_seq_len}"
            log(f"Activated profile '{p_name}': {lora_summary}")
            break
        except Exception as exc:
            last_load_exc = exc
            log(f"Profile '{p_name}' failed to load ({type(exc).__name__}: {exc}); stepping down VRAM ladder...")
            model = None
            cuda_ok = cleanup_cuda_memory()
            if not cuda_ok and idx_p + 1 < len(profiles):
                update_status(
                    resolved_status,
                    stage="train_lora",
                    stageDetail=f"CUDA OOM on profile '{p_name}'; restarting cleanly on next VRAM profile...",
                    elapsedSec=_elapsed_from_status(resolved_status, ts0),
                )
                return {
                    "model": None,
                    "tokenizer": None,
                    "base_label": base_label,
                    "has_unsloth": has_unsloth,
                    "active_profile_idx": idx_p,
                    "active_profile": prof,
                    "profiles": profiles,
                    "batch_size": eff_batch_size,
                    "grad_accum": eff_grad_accum,
                    "max_seq_len": eff_max_seq_len,
                    "lora_r": eff_lora_r,
                    "lora_alpha": eff_lora_alpha,
                    "lora_dropout": lora_dropout,
                    "use_rslora": use_rslora,
                    "target_modules": eff_target_modules,
                    "tier": offload_plan["tier"],
                    "offload_plan": offload_plan,
                    "lora_summary": lora_summary,
                    "oom_stepdown_requested": True,
                }

    if model is None or tokenizer is None:
        raise RuntimeError(f"All GPU saturation profiles failed to load base model (last error: {last_load_exc})")

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if attach_peft:
        update_status(
            resolved_status,
            stage="train_lora",
            stageIndex=3,
            stageTotal=5,
            stageDetail=f"Attaching LoRA adapters ({lora_summary})...",
            baseModelLabel=base_label,
            loraConfigSummary=lora_summary,
            elapsedSec=_elapsed_from_status(resolved_status, ts0),
        )
        gc_mode: Any = "unsloth"
        if stage_slice is not None:
            try:
                from unsloth.models.pp_load import install_placeholder_aware_lora_init

                install_placeholder_aware_lora_init()
            except ImportError:
                pass
            except Exception as exc:
                log(f"install_placeholder_aware_lora_init note: {type(exc).__name__}: {exc}")
            try:
                from unsloth.models.pp_native import _zoo_slot_lease_present

                if _zoo_slot_lease_present() is False:
                    log("unsloth_zoo lacks _CpuSlotLease for 1F1B; falling back to PyTorch gradient checkpointing.")
                    gc_mode = True
            except Exception:
                pass
        peft_kwargs: Dict[str, Any] = {
            "r": eff_lora_r,
            "lora_alpha": eff_lora_alpha,
            "lora_dropout": lora_dropout,
            "use_rslora": use_rslora,
            "bias": "none",
            "use_gradient_checkpointing": gc_mode,
            "max_seq_length": eff_max_seq_len,
            "random_state": 3407,
        }
        if explicit_targets is not None:
            if (
                len(explicit_targets) == 1
                and (
                    explicit_targets[0] == QWEN4_TARGET_REGEX
                    or explicit_targets[0].startswith(".*")
                    or explicit_targets[0].startswith("^")
                )
            ):
                peft_kwargs["target_modules"] = explicit_targets[0]
                if explicit_targets[0] == QWEN4_TARGET_REGEX or (gguf_arch == "qwen4exp" and skip_moe_routed):
                    peft_kwargs["target_parameters"] = []
            else:
                peft_kwargs["target_modules"] = eff_target_modules
        elif gguf_arch == "qwen4exp" and skip_moe_routed:
            peft_kwargs["target_modules"] = QWEN4_TARGET_REGEX
            peft_kwargs["target_parameters"] = []
        else:
            peft_kwargs["target_modules"] = eff_target_modules

        if has_unsloth and FastLanguageModel is not None:
            model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
        else:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if bool(cfg_dict.get("load_in_4bit", True)) and torch.cuda.is_available():
                try:
                    model = prepare_model_for_kbit_training(
                        model,
                        use_gradient_checkpointing=bool(cfg_dict.get("gradient_checkpointing", True)),
                    )
                except Exception:
                    pass
            lora_cfg = LoraConfig(
                r=eff_lora_r,
                lora_alpha=eff_lora_alpha,
                lora_dropout=lora_dropout,
                use_rslora=use_rslora,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=eff_target_modules,
            )
            model = get_peft_model(model, lora_cfg)

        if resume_from is not None:
            try:
                if isinstance(resume_from, Mapping):
                    stats = load_peft_state_into_model(model, resume_from)
                    log(f"Loaded initial LoRA weights in-memory ({stats['loaded']} tensors)")
                else:
                    prior_path = Path(resume_from)
                    prior_weights = prior_path / "adapter_model.safetensors" if prior_path.is_dir() else prior_path
                    if prior_weights.is_file():
                        stats = load_peft_state_into_model(model, prior_weights)
                        log(
                            f"Resumed LoRA weights from {prior_weights} "
                            f"(missing={stats['missing']}, unexpected={stats['unexpected']})"
                        )
            except Exception as exc:
                log(f"Could not resume prior LoRA weights from {resume_from} ({exc}); starting fresh.")

        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()

    return {
        "model": model,
        "tokenizer": tokenizer,
        "base_label": base_label,
        "has_unsloth": has_unsloth,
        "active_profile_idx": active_profile_idx,
        "active_profile": active_profile,
        "profiles": profiles,
        "batch_size": eff_batch_size,
        "grad_accum": eff_grad_accum,
        "max_seq_len": eff_max_seq_len,
        "lora_r": eff_lora_r,
        "lora_alpha": eff_lora_alpha,
        "lora_dropout": lora_dropout,
        "use_rslora": use_rslora,
        "target_modules": eff_target_modules,
        "tier": offload_plan["tier"],
        "offload_plan": offload_plan,
        "lora_summary": lora_summary,
        "oom_stepdown_requested": False,
    }


def run_lora_round_in_process(
    model: Any,
    tokenizer: Any,
    cfg: Mapping[str, Any],
    *,
    rows: Optional[List[Dict[str, Any]]] = None,
    dataset_path: Optional[Union[str, Path]] = None,
    holdout_rows: Optional[List[Dict[str, Any]]] = None,
    output_peft_dir: Optional[Union[str, Path]] = None,
    work_tmp_dir: Optional[Union[str, Path]] = None,
    max_steps: int = 0,
    batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    learning_rate: Optional[float] = None,
    lora_r: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    use_rslora: Optional[bool] = None,
    target_modules: Optional[Sequence[str]] = None,
    status_path: Optional[Path] = None,
    run_start_ts: Optional[float] = None,
    version: str = "round",
    base_label: str = "",
    has_unsloth: bool = False,
    active_profile_idx: int = 0,
    profiles: Optional[Sequence[Mapping[str, Any]]] = None,
    initial_weights: Optional[Union[Mapping[str, Any], str, Path]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    extra_callbacks: Optional[Sequence[Any]] = None,
    seed: int = 3407,
    update_dashboard_status: bool = True,
    method: str = "sft",
    weight_decay: Optional[float] = None,
    train_on_responses_only: bool = True,
    schedule_slice: Optional[Any] = None,
    warm_optimizer_slot: Optional[Any] = None,
    auto_tune: bool = False,
) -> Dict[str, Any]:
    """Execute one SFT/GRPO/DPO LoRA round on an ALREADY-LOADED warm ``(model, tokenizer)``."""
    import importlib.util as _ilu
    import torch
    from transformers import TrainerCallback
    import method_runners

    clean_method = str(method or "sft").strip().lower()
    if clean_method not in method_runners.VALID_METHODS:
        raise ValueError(f"Unsupported training method {method!r}; expected one of {method_runners.VALID_METHODS}")

    cfg_dict = dict(cfg)
    ts0 = float(run_start_ts) if run_start_ts is not None else time.time()
    resolved_status = status_path if status_path is not None else safe_status_path(
        cfg_dict.get("status_file"),
        fallback=Path(tempfile.gettempdir()) / "oflo-training-status.json",
    )

    if initial_weights is not None:
        load_peft_state_into_model(model, initial_weights)

    resolved_rows = list(rows) if rows is not None else (load_jsonl_rows(Path(dataset_path)) if dataset_path else [])
    if not resolved_rows:
        raise ValueError("No training rows provided to run_lora_round_in_process.")
    resolved_holdout = list(holdout_rows) if holdout_rows else []
    if update_dashboard_status and clean_method == "sft" and not resolved_holdout:
        resolved_rows, resolved_holdout = _auto_split_holdout_rows(resolved_rows, resolved_holdout)
        log(
            f"Auto-split {len(resolved_holdout)} holdout rows from round dataset "
            f"({len(resolved_rows)} train rows remaining) so testing loss is always measured."
        )

    eff_bs = int(batch_size if batch_size is not None else cfg_dict.get("batch_size", 1))
    cfg_ga = int(grad_accum if grad_accum is not None else cfg_dict.get("gradient_accumulation_steps", 4))
    eff_seq = int(max_seq_len if max_seq_len is not None else cfg_dict.get("max_seq_len", 1024))
    if auto_tune:
        tuned = auto_tune_microbatch(
            max_seq_len=eff_seq,
            base_batch_size=eff_bs,
            target_effective_batch=max(1, eff_bs * cfg_ga),
            tier=str(cfg_dict.get("tier") or "full_gpu"),
        )
        eff_bs = int(tuned["batch_size"])
        cfg_ga = int(tuned["grad_accum"])
        eff_seq = int(tuned["max_seq_len"])
    eff_ga = min(cfg_ga, max(1, len(resolved_rows) // 4)) if len(resolved_rows) >= 4 else max(1, min(cfg_ga, len(resolved_rows)))
    eff_lr = float(
        learning_rate
        if learning_rate is not None
        else (
            schedule_slice.lr_at_global_step(schedule_slice.global_step_start)
            if schedule_slice is not None
            else cfg_dict.get("learning_rate", 2e-5)
        )
    )
    eff_wd = float(
        weight_decay
        if weight_decay is not None
        else (schedule_slice.weight_decay if schedule_slice is not None else cfg_dict.get("weight_decay", 0.01))
    )
    num_train_epochs = float(cfg_dict.get("num_train_epochs", 2))
    min_steps = int(cfg_dict.get("min_steps", 8))
    logging_steps = max(1, int(cfg_dict.get("logging_steps", 1)))
    warmup_ratio = float(cfg_dict.get("warmup_ratio", 0.05))

    if clean_method == "sft":
        train_dataset = build_text_dataset(resolved_rows, tokenizer)
        eval_dataset = build_text_dataset(resolved_holdout, tokenizer) if resolved_holdout else None
        avg_seq_tokens = estimate_avg_tokens(train_dataset, tokenizer, eff_seq)
    else:
        from datasets import Dataset

        eval_dataset = None
        if clean_method == "grpo":
            g_recs = []
            for r in resolved_rows:
                p = str(r.get("prompt") or "").strip()
                if not p and isinstance(r.get("messages"), list):
                    users = [str(m.get("content") or "") for m in r["messages"] if isinstance(m, dict) and m.get("role") == "user"]
                    p = users[0].strip() if users else ""
                if p:
                    g_recs.append(
                        {
                            "prompt": p,
                            "tests": list(r.get("tests") or []),
                            "expected_answer": str(r.get("expected_answer") or r.get("gold_answer") or ""),
                        }
                    )
            train_dataset = Dataset.from_list(g_recs) if g_recs else Dataset.from_dict({"prompt": [], "tests": [], "expected_answer": []})
        else:  # dpo
            d_recs = [
                {"prompt": str(r["prompt"]).strip(), "chosen": str(r["chosen"]).strip(), "rejected": str(r["rejected"]).strip()}
                for r in resolved_rows
                if str(r.get("prompt") or "").strip()
                and str(r.get("chosen") or "").strip()
                and str(r.get("rejected") or "").strip()
                and str(r["chosen"]).strip() != str(r["rejected"]).strip()
            ]
            train_dataset = Dataset.from_list(d_recs) if d_recs else Dataset.from_dict({"prompt": [], "chosen": [], "rejected": []})
        if len(train_dataset) == 0:
            raise ValueError(f"No valid {clean_method} rows after schema filtering.")
        avg_seq_tokens = float(min(eff_seq, 512))
    log(
        f"Prepared {clean_method.upper()} datasets: train={len(train_dataset)}, "
        f"holdout={len(eval_dataset) if eval_dataset else 0}, avg_tokens={avg_seq_tokens:.1f}"
    )

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:
        pass
    steps_per_epoch = max(1, math.ceil(len(resolved_rows) / max(1, eff_bs * eff_ga)))
    est_epoch_steps = max(1, int(math.ceil(steps_per_epoch * num_train_epochs)))
    if int(max_steps) > 0:
        resolved_max_steps = int(max_steps)
    elif est_epoch_steps < min_steps:
        resolved_max_steps = min_steps
    else:
        resolved_max_steps = -1

    planned_steps = resolved_max_steps if resolved_max_steps > 0 else est_epoch_steps
    effective_epochs = (
        round(planned_steps / max(1, steps_per_epoch), 2)
        if resolved_max_steps > 0
        else num_train_epochs
    )
    use_packing = bool(cfg_dict.get("packing", False))
    log(
        f"Schedule: batch_size={eff_bs}, grad_accum={eff_ga} (cfg={cfg_ga}), "
        f"epochs={num_train_epochs}, min_steps={min_steps}, max_steps={resolved_max_steps}, "
        f"planned_steps={planned_steps}, bf16={use_bf16}, packing={use_packing}, lr={eff_lr}"
    )

    cleanup_tmp = work_tmp_dir is None
    run_tmp_dir = Path(work_tmp_dir) if work_tmp_dir is not None else Path(tempfile.mkdtemp(prefix="oflo_round_"))
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    has_8bit_optim = bool(has_unsloth or _ilu.find_spec("bitsandbytes") is not None or _ilu.find_spec("triton") is not None)
    cfg_optim = str(cfg_dict.get("optim") or "").strip()
    if cfg_optim:
        _optim_name = cfg_optim
    elif has_8bit_optim:
        _optim_name = "paged_adamw_8bit" if str(cfg_dict.get("tier") or "").lower() == "cpu_offload" else "adamw_8bit"
    else:
        _optim_name = "adamw_torch"
    has_eval = eval_dataset is not None and len(eval_dataset) > 0
    sft_kwargs: Dict[str, Any] = {
        "output_dir": str(run_tmp_dir),
        "per_device_train_batch_size": eff_bs,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": eff_ga,
        "learning_rate": eff_lr,
        "num_train_epochs": num_train_epochs,
        "max_steps": resolved_max_steps,
        "logging_steps": logging_steps,
        "optim": _optim_name,
        "lr_scheduler_type": "constant" if schedule_slice is not None else "cosine",
        "weight_decay": eff_wd,
        "bf16": use_bf16,
        "fp16": (not use_bf16) and torch.cuda.is_available(),
        "save_strategy": "no",
        "report_to": [],
        "dataset_text_field": "text",
        "packing": use_packing,
        "dataloader_num_workers": 0,
        "seed": int(seed),
    }

    class DashboardMetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self.train_begin_ts: float = time.time()
            self.last_logged_eval: bool = False
            self.samples_per_step = max(1, eff_bs * eff_ga)
            self.loss_hist: List[float] = []
            self.eval_hist: List[float] = []
            self.eval_step_indices: List[int] = []
            self.last_sps: Optional[float] = None
            self.last_tps: Optional[float] = None
            self.peak_vram_gb: float = 0.0

        def _timing(self, step: int, total_steps: int) -> tuple[float, Optional[float], Optional[float], Optional[float], int]:
            now = time.time()
            train_elapsed = max(1e-3, now - self.train_begin_ts)
            total = max(1, total_steps)
            pct = min(99, int(round((step / total) * 100.0))) if step < total else 100
            eta: Optional[float] = None
            sps: Optional[float] = None
            tps: Optional[float] = None
            if step > 0:
                sec_per_step = train_elapsed / step
                eta = round(max(0.0, (total - step) * sec_per_step), 1)
                sps = round((step * self.samples_per_step) / train_elapsed, 3)
                if avg_seq_tokens > 0:
                    tps = round((step * self.samples_per_step * avg_seq_tokens) / train_elapsed, 1)
            return _elapsed_from_status(resolved_status, ts0), eta, sps, tps, pct

        def on_train_begin(self, cb_args, state, control, **kwargs):
            self.train_begin_ts = time.time()
            if not update_dashboard_status:
                return
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
            total_ep = float(state.num_train_epochs) if state.num_train_epochs else effective_epochs
            update_status(
                resolved_status,
                state="running",
                stage="train_lora",
                stageIndex=3,
                stageTotal=5,
                stageDetail=f"Training LoRA {version} (step 0/{total_steps})...",
                step=0,
                totalSteps=total_steps,
                epoch=0.0,
                totalEpochs=round(total_ep, 2),
                progressPct=0,
                etaSec=None,
                elapsedSec=_elapsed_from_status(resolved_status, ts0),
            )

        def on_log(self, cb_args, state, control, logs=None, **kwargs):
            if not isinstance(logs, dict):
                return
            step = int(state.global_step)
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
            elapsed_sec, eta_sec, sps, tps, pct = self._timing(step, total_steps)
            epoch_val = logs.get("epoch", state.epoch)
            total_ep = float(state.num_train_epochs) if state.num_train_epochs else effective_epochs

            loss_val = logs.get("loss")
            eval_val = logs.get("eval_loss")
            lr_val = logs.get("learning_rate")
            gn_val = logs.get("grad_norm")

            if _is_finite(logs.get("train_samples_per_second")):
                sps = round(float(logs["train_samples_per_second"]), 3)

            extra: Dict[str, Any] = {
                "state": "running",
                "stage": "train_lora",
                "stageIndex": 3,
                "stageTotal": 5,
                "step": step,
                "totalSteps": total_steps,
                "totalEpochs": round(total_ep, 2),
                "progressPct": pct,
                "elapsedSec": elapsed_sec,
            }
            if eta_sec is not None:
                extra["etaSec"] = eta_sec
            if _is_finite(epoch_val):
                extra["epoch"] = round(float(epoch_val), 3)
            if _is_finite(lr_val):
                extra["learningRate"] = float(f"{float(lr_val):.8g}")
            if _is_finite(gn_val):
                extra["gradNorm"] = round(float(gn_val), 4)
            if sps is not None and _is_finite(sps):
                extra["samplesPerSec"] = sps
                self.last_sps = float(sps)
            if tps is not None and _is_finite(tps):
                extra["trainTokensPerSec"] = tps
                self.last_tps = float(tps)
            try:
                if torch.cuda.is_available():
                    self.peak_vram_gb = max(
                        self.peak_vram_gb,
                        torch.cuda.max_memory_allocated(0) / (1024.0**3),
                    )
            except Exception:
                pass
            if _is_finite(loss_val) or step > 0:
                tps_str = f"{float(tps):.1f}" if (tps is not None and _is_finite(tps)) else "n/a"
                loss_str = f"{float(loss_val):.4f}" if _is_finite(loss_val) else "n/a"
                round_m = re.match(r"^r(\d+)_", str(version))
                if round_m:
                    log(
                        f"Round {round_m.group(1)} step {step}/{total_steps} "
                        f"tok/s={tps_str} loss={loss_str} peak_vram_gb={self.peak_vram_gb:.2f} [{version}]"
                    )
                else:
                    log(
                        f"[{version}] step {step}/{total_steps}, tok/s={tps_str}, "
                        f"loss={loss_str}, peak_vram_gb={self.peak_vram_gb:.2f}"
                    )

            loss_part = f", loss={float(loss_val):.4f}" if _is_finite(loss_val) else ""
            eval_part = f", eval_loss={float(eval_val):.4f}" if _is_finite(eval_val) else ""
            extra["stageDetail"] = f"Step {step}/{total_steps}{loss_part}{eval_part}"

            if _is_finite(loss_val):
                lv = round(float(loss_val), 6)
                self.loss_hist.append(lv)
                if len(self.loss_hist) > 120:
                    self.loss_hist = self.loss_hist[-120:]
                extra["loss"] = lv
                extra["lossHistory"] = list(self.loss_hist)
                extra["startLoss"] = self.loss_hist[0]
                extra["bestLoss"] = min(self.loss_hist)
            if _is_finite(eval_val):
                ev = round(float(eval_val), 6)
                self.eval_hist.append(ev)
                self.eval_step_indices.append(max(0, step))
                if len(self.eval_hist) > 120:
                    self.eval_hist = self.eval_hist[-120:]
                    self.eval_step_indices = self.eval_step_indices[-120:]
                extra["evalLoss"] = ev
                extra["testingLoss"] = ev
                extra["evalLossHistory"] = list(self.eval_hist)
                extra["testingLossHistory"] = list(self.eval_hist)
                extra["testingLossStepIndices"] = list(self.eval_step_indices)
                self.last_logged_eval = True

            if update_dashboard_status:
                update_status(resolved_status, **extra)

        def on_step_end(self, cb_args, state, control, **kwargs):
            if stop_check is not None and stop_check():
                control.should_training_stop = True
            if not update_dashboard_status:
                return
            step = int(state.global_step)
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
            elapsed_sec, eta_sec, sps, tps, pct = self._timing(step, total_steps)
            fields: Dict[str, Any] = {
                "step": step,
                "totalSteps": total_steps,
                "progressPct": pct,
                "elapsedSec": elapsed_sec,
            }
            if eta_sec is not None:
                fields["etaSec"] = eta_sec
            if _is_finite(state.epoch):
                fields["epoch"] = round(float(state.epoch), 3)
            if sps is not None and _is_finite(sps):
                fields["samplesPerSec"] = sps
            if tps is not None and _is_finite(tps):
                fields["trainTokensPerSec"] = tps
            update_status(resolved_status, **fields)

        def on_evaluate(self, cb_args, state, control, metrics=None, **kwargs):
            if not isinstance(metrics, dict):
                return
            eval_val = metrics.get("eval_loss")
            if _is_finite(eval_val):
                step = int(state.global_step)
                self.last_logged_eval = True
                ev = round(float(eval_val), 6)
                if not self.eval_hist or self.eval_hist[-1] != ev or (self.eval_step_indices and self.eval_step_indices[-1] != step):
                    self.eval_hist.append(ev)
                    self.eval_step_indices.append(max(0, step))
                    if len(self.eval_hist) > 120:
                        self.eval_hist = self.eval_hist[-120:]
                        self.eval_step_indices = self.eval_step_indices[-120:]
                if update_dashboard_status:
                    total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
                    update_status(
                        resolved_status,
                        evalLoss=ev,
                        testingLoss=ev,
                        evalLossHistory=list(self.eval_hist),
                        testingLossHistory=list(self.eval_hist),
                        testingLossStepIndices=list(self.eval_step_indices),
                        stageDetail=f"Evaluated holdout at step {step}/{total_steps} (eval_loss={ev:.4f})",
                        elapsedSec=_elapsed_from_status(resolved_status, ts0),
                    )

        def on_train_end(self, cb_args, state, control, **kwargs):
            if not update_dashboard_status:
                return
            step = int(state.global_step)
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else max(1, step)
            update_status(
                resolved_status,
                step=step,
                totalSteps=total_steps,
                progressPct=100,
                etaSec=0.0,
                stageDetail=f"Training loop finished ({step} steps); saving PEFT adapter {version}...",
                elapsedSec=_elapsed_from_status(resolved_status, ts0),
            )

    metrics_cb = DashboardMetricsCallback()
    callbacks_list: List[Any] = [metrics_cb]
    if extra_callbacks:
        callbacks_list.extend(list(extra_callbacks))

    def _build_trainer(cur_bs: int, cur_ga: int, cur_seq: int):
        vram_gb_est: Optional[float] = None
        if torch.cuda.is_available():
            try:
                vram_gb_est = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
            except Exception:
                vram_gb_est = None
        dispatch_cfg = dict(cfg_dict)
        dispatch_cfg["optim"] = _optim_name
        dispatch_cfg["weight_decay"] = eff_wd
        dispatch_cfg["logging_steps"] = logging_steps
        dispatch_cfg["warmup_ratio"] = warmup_ratio
        tr = method_runners.create_trainer(
            clean_method,
            cfg=dispatch_cfg,
            output_dir=run_tmp_dir,
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            callbacks=callbacks_list,
            batch_size=cur_bs,
            grad_accum=cur_ga,
            learning_rate=eff_lr,
            max_steps=planned_steps,
            max_seq_len=cur_seq,
            weight_decay=eff_wd,
            packing=use_packing,
            seed=int(seed),
            vram_gb=vram_gb_est,
            schedule_slice=schedule_slice,
        )
        if has_eval and clean_method == "sft" and getattr(tr, "eval_dataset", None) is None:
            tr.eval_dataset = eval_dataset
        if clean_method == "sft":
            tr, _ = method_runners.apply_response_only_masking(
                tr,
                method=clean_method,
                enabled=bool(train_on_responses_only),
                log_fn=log,
            )
        if warm_optimizer_slot is not None and hasattr(tr, "create_optimizer"):
            try:
                opt = tr.create_optimizer()
                warm_optimizer_slot.restore_into(opt)
                warm_optimizer_slot.bind(optimizer=opt, method=clean_method)
                if schedule_slice is not None:
                    sched = method_runners.build_round_lr_scheduler(opt, schedule_slice)
                    if sched is not None:
                        tr.lr_scheduler = sched
                        warm_optimizer_slot.bind(scheduler=sched)
            except Exception as opt_exc:
                log(f"WarmOptimizerSlot restore skipped ({type(opt_exc).__name__}: {opt_exc})")
        return tr

    prof_list = list(profiles) if profiles else []
    active_prof_name = (
        str(prof_list[active_profile_idx].get("name", f"profile-{active_profile_idx}"))
        if 0 <= active_profile_idx < len(prof_list)
        else "warm"
    )
    train_started = time.time()
    trainer = None
    train_result = None
    tier2_seq_ladder: Tuple[int, ...] = (1536, 1024, 768, 512)
    try:
        while True:
            try:
                trainer = _build_trainer(eff_bs, eff_ga, eff_seq)
                if has_eval and clean_method == "sft" and update_dashboard_status and not metrics_cb.eval_hist:
                    try:
                        log("Running baseline step-0 holdout evaluation before training...")
                        base_eval_dict = trainer.evaluate()
                        if isinstance(base_eval_dict, dict) and _is_finite(base_eval_dict.get("eval_loss")):
                            metrics_cb.last_logged_eval = False
                    except Exception as b_exc:
                        if is_cuda_oom_error(b_exc):
                            cleanup_cuda_memory()
                        log(f"Baseline step-0 holdout evaluation warning: {b_exc}")
                train_result = trainer.train()
                if warm_optimizer_slot is not None:
                    try:
                        warm_optimizer_slot.snapshot_state()
                    except Exception:
                        pass
                break
            except Exception as exc:
                if not is_cuda_oom_error(exc):
                    raise
                log(
                    f"CUDA OOM caught during training ({type(exc).__name__}: {exc}) "
                    f"at profile='{active_prof_name}', bs={eff_bs}x{eff_ga}, seq={eff_seq}"
                )
                try:
                    if trainer is not None:
                        del trainer
                except Exception:
                    pass
                trainer = None
                cuda_healthy = cleanup_cuda_memory()
                if cuda_healthy and eff_bs > 1:
                    next_bs = max(1, eff_bs // 2)
                    next_ga = max(1, min(8, (eff_bs * eff_ga) // next_bs))
                    log(f"Retrying in-process with reduced batch_size={next_bs}, grad_accum={next_ga}...")
                    eff_bs = next_bs
                    eff_ga = next_ga
                    if update_dashboard_status:
                        update_status(
                            resolved_status,
                            stage="train_lora",
                            stageDetail=f"VRAM OOM recovery: retrying at bs={eff_bs}x{eff_ga}...",
                            elapsedSec=_elapsed_from_status(resolved_status, ts0),
                        )
                    continue
                next_seq_cand = next((s for s in tier2_seq_ladder if s < eff_seq), None)
                if cuda_healthy and next_seq_cand is not None:
                    log(f"Tier-2 OOM backoff: stepping max_seq_len {eff_seq} -> {next_seq_cand} and retrying...")
                    eff_seq = next_seq_cand
                    if update_dashboard_status:
                        update_status(
                            resolved_status,
                            stage="train_lora",
                            stageDetail=f"VRAM OOM recovery: retrying at max_seq_len={eff_seq}...",
                            elapsedSec=_elapsed_from_status(resolved_status, ts0),
                        )
                    continue
                if prof_list and active_profile_idx + 1 < len(prof_list):
                    next_name = str(prof_list[active_profile_idx + 1].get("name", f"profile-{active_profile_idx + 1}"))
                    log(f"Requesting clean process-level VRAM step-down to profile '{next_name}' (exit {EXIT_OOM_STEPDOWN}).")
                    if update_dashboard_status:
                        update_status(
                            resolved_status,
                            stage="train_lora",
                            stageDetail=f"CUDA OOM at '{active_prof_name}'; stepping down to '{next_name}'...",
                            elapsedSec=_elapsed_from_status(resolved_status, ts0),
                        )
                    return {
                        "ok": False,
                        "oomStepdownRequested": True,
                        "stepsCompleted": 0,
                        "sampleCount": len(resolved_rows),
                        "actualTrainedSamples": 0,
                        "trainingLoss": None,
                        "evalLoss": None,
                        "elapsedSec": round(time.time() - train_started, 3),
                        "stepsPerSec": 0.0,
                        "batchSize": eff_bs,
                        "gradAccum": eff_ga,
                        "maxSeqLen": eff_seq,
                        "peftDir": None,
                        "weights": {},
                        "adapterConfig": {},
                    }
                raise

        train_elapsed = max(1e-3, time.time() - train_started)
        final_eval_loss: Optional[float] = None
        if has_eval and not metrics_cb.last_logged_eval and trainer is not None:
            try:
                log("Running final holdout evaluation...")
                eval_metrics_dict = trainer.evaluate()
                if isinstance(eval_metrics_dict, dict) and _is_finite(eval_metrics_dict.get("eval_loss")):
                    final_eval_loss = float(eval_metrics_dict["eval_loss"])
            except Exception as exc:
                if is_cuda_oom_error(exc):
                    log(f"Final holdout evaluation skipped due to CUDA OOM ({type(exc).__name__}: {exc}); preserving trained adapter.")
                    cleanup_cuda_memory()
                else:
                    log(f"Final holdout evaluation warning: {exc}")

        saved_peft_dir: Optional[Path] = None
        if output_peft_dir is not None:
            saved_peft_dir = Path(output_peft_dir)
            saved_peft_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(saved_peft_dir))
            tokenizer.save_pretrained(str(saved_peft_dir))

        weights_sd = extract_peft_state_from_model(model)
        steps_completed = int(getattr(train_result, "global_step", 0) or 0)
        final_loss = (
            float(train_result.training_loss)
            if train_result is not None and _is_finite(getattr(train_result, "training_loss", None))
            else None
        )
        steps_per_sec = round(steps_completed / train_elapsed, 4) if steps_completed > 0 else 0.0
        final_sps = (
            round(float(metrics_cb.last_sps), 3)
            if metrics_cb.last_sps is not None and _is_finite(metrics_cb.last_sps)
            else round((steps_completed * max(1, eff_bs * eff_ga)) / train_elapsed, 3)
        )
        final_tps = (
            round(float(metrics_cb.last_tps), 1)
            if metrics_cb.last_tps is not None and _is_finite(metrics_cb.last_tps)
            else round((steps_completed * max(1, eff_bs * eff_ga) * max(1.0, avg_seq_tokens)) / train_elapsed, 1)
        )
        peak_vram_gb = metrics_cb.peak_vram_gb
        try:
            if torch.cuda.is_available():
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(0) / (1024.0**3))
        except Exception:
            pass
        raw_cfg_targets = (
            target_modules
            if target_modules is not None
            else cfg_dict.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"])
        )
        norm_targets = [raw_cfg_targets] if isinstance(raw_cfg_targets, str) else list(raw_cfg_targets)
        adapter_cfg = {
            "peft_type": "LORA",
            "r": int(lora_r if lora_r is not None else cfg_dict.get("lora_r", 16)),
            "lora_alpha": int(lora_alpha if lora_alpha is not None else cfg_dict.get("lora_alpha", 16)),
            "lora_dropout": float(cfg_dict.get("lora_dropout", 0.0)),
            "use_rslora": bool(use_rslora if use_rslora is not None else cfg_dict.get("use_rslora", True)),
            "target_modules": norm_targets,
            "task_type": "CAUSAL_LM",
        }
        actual_trained_samples = max(0, int(steps_completed) * max(1, int(eff_bs) * int(eff_ga)))
        return {
            "ok": True,
            "oomStepdownRequested": False,
            "stepsCompleted": steps_completed,
            "sampleCount": len(resolved_rows),
            "actualTrainedSamples": actual_trained_samples,
            "method": clean_method,
            "trainingLoss": final_loss,
            "evalLoss": final_eval_loss if final_eval_loss is not None else (metrics_cb.eval_hist[-1] if metrics_cb.eval_hist else None),
            "elapsedSec": round(train_elapsed, 2),
            "stepsPerSec": steps_per_sec,
            "samplesPerSec": final_sps,
            "trainTokensPerSec": final_tps,
            "peakVramGb": round(float(peak_vram_gb), 2),
            "batchSize": eff_bs,
            "gradAccum": eff_ga,
            "maxSeqLen": eff_seq,
            "peftDir": str(saved_peft_dir) if saved_peft_dir is not None else None,
            "weights": weights_sd,
            "adapterConfig": adapter_cfg,
            "baseModelLabel": base_label,
        }
    finally:
        try:
            if trainer is not None:
                del trainer
        except Exception:
            pass
        if cleanup_tmp:
            shutil.rmtree(run_tmp_dir, ignore_errors=True)
        cleanup_cuda_memory()


def train(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    hf_home = configure_hf_env(cfg)

    dataset_path = Path(args.dataset or cfg.get("dataset_train_path", r"A:\qwen4-lora\datasets\train.jsonl"))
    holdout_path = Path(args.holdout or cfg.get("dataset_holdout_path", r"A:\qwen4-lora\datasets\holdout.jsonl"))
    adapters_dir = Path(cfg.get("adapters_dir", r"A:\qwen4-lora\adapters"))
    status_path = safe_status_path(cfg.get("status_file"), fallback=Path(tempfile.gettempdir()) / "oflo-training-status.json")
    version = args.version or next_adapter_version(adapters_dir)
    resume_from = None if args.no_resume else resolve_latest_peft(adapters_dir)

    if args.dry_run:
        return run_dry_run(
            cfg=cfg,
            dataset_path=dataset_path,
            holdout_path=holdout_path,
            adapters_dir=adapters_dir,
            version=version,
            resume_from=resume_from,
            max_steps=args.max_steps,
        )

    run_start_ts = time.time()
    rows = load_jsonl_rows(dataset_path)
    if not rows:
        raise SystemExit(f"No training rows found in {dataset_path}. Run prepare_dataset.py first.")
    holdout_rows = load_jsonl_rows(holdout_path)

    start_profile_idx = max(0, int(getattr(args, "profile_index", 0) or 0))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 16))
    lora_dropout = float(cfg.get("lora_dropout", 0.0))
    use_rslora = bool(cfg.get("use_rslora", True))
    target_modules = list(
        cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"])
    )
    max_seq_len = int(cfg.get("max_seq_len", 1024))
    lora_summary = f"{'rsLoRA' if use_rslora else 'LoRA'} r={lora_r}, alpha={lora_alpha}, seq={max_seq_len}, targets={len(target_modules)}"

    existing_status = read_status(status_path)
    started_utc = existing_status.get("startedUtc") or datetime.now(timezone.utc).isoformat()

    update_status(
        status_path,
        state="running",
        stage="train_lora",
        stageIndex=3,
        stageTotal=5,
        stageDetail="Initializing Unsloth Direct-GGUF QLoRA trainer...",
        startedUtc=started_utc,
        elapsedSec=_elapsed_from_status(status_path, run_start_ts),
        datasetRows=len(rows),
        holdoutRows=len(holdout_rows),
        adapterVersion=version,
        loraConfigSummary=lora_summary,
    )

    log(
        f"Starting Unsloth Direct-GGUF QLoRA | version={version} | train_rows={len(rows)} "
        f"| holdout_rows={len(holdout_rows)} | profile_start={start_profile_idx} | {lora_summary}"
    )

    bundle = load_model_and_tokenizer(
        cfg=cfg,
        hf_home=hf_home,
        status_path=status_path,
        run_start_ts=run_start_ts,
        override_base_model=args.base_model,
        override_gguf_file=args.gguf_file,
        start_profile_idx=start_profile_idx,
        tier=str(getattr(args, "tier", "full_gpu") or "full_gpu"),
        resume_from=resume_from,
        attach_peft=True,
    )
    if bundle.get("oom_stepdown_requested"):
        return EXIT_OOM_STEPDOWN

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    base_label = bundle["base_label"]
    version_dir = adapters_dir / version
    peft_dir = version_dir / "peft"
    run_tmp_dir = version_dir / "_checkpoints"
    peft_dir.mkdir(parents=True, exist_ok=True)
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    round_res = run_lora_round_in_process(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        rows=rows,
        holdout_rows=holdout_rows,
        output_peft_dir=peft_dir,
        work_tmp_dir=run_tmp_dir,
        max_steps=int(args.max_steps),
        batch_size=int(bundle["batch_size"]),
        grad_accum=int(bundle["grad_accum"]),
        max_seq_len=int(bundle["max_seq_len"]),
        lora_r=int(bundle["lora_r"]),
        lora_alpha=int(bundle["lora_alpha"]),
        target_modules=bundle["target_modules"],
        status_path=status_path,
        run_start_ts=run_start_ts,
        version=version,
        base_label=base_label,
        has_unsloth=bool(bundle["has_unsloth"]),
        active_profile_idx=int(bundle["active_profile_idx"]),
        profiles=bundle.get("profiles"),
        update_dashboard_status=True,
    )
    shutil.rmtree(run_tmp_dir, ignore_errors=True)
    if round_res.get("oomStepdownRequested"):
        try:
            del model
        except Exception:
            pass
        cleanup_cuda_memory()
        return EXIT_OOM_STEPDOWN

    # Verify adapter_model.safetensors is non-empty and log sample layer keys
    safetensors_path = peft_dir / "adapter_model.safetensors"
    if not safetensors_path.is_file() or safetensors_path.stat().st_size == 0:
        raise RuntimeError(f"Saved PEFT adapter missing or empty: {safetensors_path}")

    adapter_size_mb = round(safetensors_path.stat().st_size / (1024**2), 2)
    sample_keys: List[str] = []
    total_tensors = 0
    try:
        from safetensors import safe_open

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
            all_keys = sorted(sf.keys())
            total_tensors = len(all_keys)
            sample_keys = all_keys[:8]
    except Exception as exc:
        log(f"Warning: could not inspect safetensors keys: {exc}")

    log(
        f"Verified {safetensors_path} ({adapter_size_mb} MB, {total_tensors} tensors). "
        f"Sample keys: {sample_keys}"
    )

    final_loss = round_res.get("trainingLoss")
    final_eval_loss = round_res.get("evalLoss")
    train_elapsed = round(float(round_res.get("elapsedSec", 0.0)), 1)
    cur_status = read_status(status_path)
    meta = {
        "version": version,
        "base_model_label": base_label,
        "resumed_from": str(resume_from) if resume_from else None,
        "dataset_path": str(dataset_path),
        "dataset_rows": len(rows),
        "holdout_rows": len(holdout_rows),
        "lora_r": int(bundle["lora_r"]),
        "lora_alpha": int(bundle["lora_alpha"]),
        "lora_dropout": lora_dropout,
        "target_modules": list(bundle["target_modules"]),
        "max_seq_len": int(bundle["max_seq_len"]),
        "batch_size": int(round_res["batchSize"]),
        "gradient_accumulation_steps": int(round_res["gradAccum"]),
        "global_step": int(round_res["stepsCompleted"]),
        "training_loss": final_loss,
        "best_loss": cur_status.get("bestLoss"),
        "eval_loss": final_eval_loss if final_eval_loss is not None else cur_status.get("evalLoss"),
        "adapter_safetensors_mb": adapter_size_mb,
        "adapter_tensor_count": total_tensors,
        "sample_keys": sample_keys,
        "elapsed_sec": train_elapsed,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (version_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Do NOT update adapters/latest.txt here; only eval_and_promote.py writes latest.txt on promote.

    update_status(
        status_path,
        stage="train_lora",
        stageIndex=3,
        stageTotal=5,
        stageDetail=f"Saved PEFT adapter {version} ({total_tensors} tensors, {adapter_size_mb} MB)",
        adapterVersion=version,
        progressPct=100,
        etaSec=0.0,
        elapsedSec=_elapsed_from_status(status_path, run_start_ts),
    )

    loss_disp = f"{final_loss:.4f}" if final_loss is not None else "n/a"
    log(f"Saved PEFT adapter to {peft_dir} (steps={meta['global_step']}, loss={loss_disp}, {train_elapsed}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train an Unsloth Direct-GGUF QLoRA adapter for Local-Aide Qwen4-35B-A3B."
    )
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    p.add_argument("--dataset", default=None, help="Override path to training JSONL")
    p.add_argument("--holdout", default=None, help="Override path to holdout JSONL")
    p.add_argument("--base-model", default=None, help="Override base model (local .gguf or HF repo)")
    p.add_argument("--gguf-file", default=None, help="Override gguf_file inside HF repo")
    p.add_argument("--max-steps", type=int, default=0, help="Cap optimizer steps (0 = auto epochs/min_steps)")
    p.add_argument("--version", default=None, help="Explicit adapter version dir name (e.g. v3)")
    p.add_argument("--no-resume", action="store_true", help="Do not resume from adapters/latest")
    p.add_argument("--profile-index", type=int, default=0, help="Starting index into gpu_saturation_profiles")
    p.add_argument("--dry-run", action="store_true", help="Validate environment, config, shards, and dataset without training")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
