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
from typing import Any, Dict, List, Optional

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
    for k, v in fields.items():
        current[k] = v
    current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
    _fallback_atomic_write(p, json.dumps(current, ensure_ascii=False, indent=2))
    return current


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


def configure_hf_env(cfg: Dict[str, Any]) -> Path:
    hf_home = Path(cfg.get("hf_home", r"A:\qwen4-lora\hf-cache"))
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
        if isinstance(obj, dict):
            meta_extra: Dict[str, Any] = {}
            if "source" in obj and obj["source"] is not None:
                meta_extra["source"] = str(obj["source"])
            if "category" in obj and obj["category"] is not None:
                meta_extra["category"] = str(obj["category"])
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
) -> tuple[Any, Any, str]:
    from unsloth import FastLanguageModel

    max_seq_len = int(cfg.get("max_seq_len", 1024))
    gguf_packed = bool(cfg.get("gguf_packed", True))
    offload_layers = cfg.get("offload_layers", "auto") if offload_layers_override is None else offload_layers_override
    offload_embedding = cfg.get("offload_embedding", None) if offload_embedding_override is None else offload_embedding_override
    unsloth_tiled_mlp = bool(cfg.get("unsloth_tiled_mlp", False)) if unsloth_tiled_mlp_override is None else bool(unsloth_tiled_mlp_override)
    if bool(cfg.get("forbid_disk_offload", False)):
        os.environ["UNSLOTH_OFFLOAD_DISK"] = "0"

    def _call_from_pretrained(base_kwargs: Dict[str, Any]) -> tuple[Any, Any]:
        kw = dict(base_kwargs)
        if offload_embedding is not None:
            kw["offload_embedding"] = bool(offload_embedding)
        if unsloth_tiled_mlp:
            kw["unsloth_tiled_mlp"] = True
        try:
            return FastLanguageModel.from_pretrained(**kw)
        except Exception as exc:
            if kw.pop("unsloth_tiled_mlp", False):
                log(f"unsloth_tiled_mlp unsupported/failed ({type(exc).__name__}: {exc}); retrying without tiled MLP.")
                return FastLanguageModel.from_pretrained(**kw)
            raise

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
    local_shard_str = str(cfg.get("local_gguf_shard1", "")).strip()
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
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=fallback_repo,
            gguf_file=fallback_file,
            max_seq_length=max_seq_len,
            dtype=None,
            load_in_4bit=False,
            gguf_packed=gguf_packed,
            offload_layers=offload_layers,
        )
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


def train(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    hf_home = configure_hf_env(cfg)

    dataset_path = Path(args.dataset or cfg.get("dataset_train_path", r"A:\qwen4-lora\datasets\train.jsonl"))
    holdout_path = Path(args.holdout or cfg.get("dataset_holdout_path", r"A:\qwen4-lora\datasets\holdout.jsonl"))
    adapters_dir = Path(cfg.get("adapters_dir", r"A:\qwen4-lora\adapters"))
    status_path = Path(cfg.get("status_file", r"A:\qwen4-lora\state\training-status.json"))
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

    # Import Unsloth FIRST when installed; fall back cleanly to standard transformers+PEFT on worker GPUs
    _has_unsloth = False
    FastLanguageModel = None  # type: ignore
    try:
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel  # type: ignore
        _has_unsloth = True
    except ImportError:
        log("Unsloth not installed on this PC; using native PyTorch CUDA + transformers + PEFT QLoRA backend.")

    import torch
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    run_start_ts = time.time()
    rows = load_jsonl_rows(dataset_path)
    if not rows:
        raise SystemExit(f"No training rows found in {dataset_path}. Run prepare_dataset.py first.")
    holdout_rows = load_jsonl_rows(holdout_path)

    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 16))
    lora_dropout = float(cfg.get("lora_dropout", 0.0))
    use_rslora = bool(cfg.get("use_rslora", True))
    gguf_arch = str(cfg.get("gguf_arch", "qwen4exp")).lower()
    skip_moe_routed = bool(cfg.get("skip_moe_routed_experts", True))
    target_modules = list(
        cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"])
    )
    max_seq_len = int(cfg.get("max_seq_len", 1024))
    batch_size = int(cfg.get("batch_size", 1))
    cfg_ga = int(cfg.get("gradient_accumulation_steps", 4))

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    profiles = cfg.get("gpu_saturation_profiles") or [
        {
            "name": "configured",
            "offload_layers": cfg.get("offload_layers", 0),
            "offload_embedding": cfg.get("offload_embedding", True),
            "batch_size": batch_size,
            "grad_accum": cfg_ga,
            "max_seq_len": max_seq_len,
        }
    ]
    start_profile_idx = max(0, min(int(getattr(args, "profile_index", 0) or 0), len(profiles) - 1))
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
        f"| holdout_rows={len(holdout_rows)} | profile_start={start_profile_idx}/{len(profiles)} | {lora_summary}"
    )

    model = None
    tokenizer = None
    base_label = ""
    active_profile_idx = start_profile_idx
    active_profile = profiles[start_profile_idx]
    last_load_exc: Optional[Exception] = None
    explicit_override = bool(args.base_model or args.gguf_file)
    for idx_p in range(start_profile_idx, len(profiles)):
        prof = profiles[idx_p]
        p_name = str(prof.get("name", f"profile-{idx_p}"))
        p_offload = prof.get("offload_layers", cfg.get("offload_layers", 0))
        p_offload_emb = prof.get("offload_embedding", cfg.get("offload_embedding", True))
        log(f"Trying GPU saturation profile [{idx_p + 1}/{len(profiles)}]: {p_name} (offload_layers={p_offload}, offload_embedding={p_offload_emb})")
        try:
            if _has_unsloth:
                model, tokenizer, base_label = load_model_unsloth_gguf(
                    cfg=cfg,
                    hf_home=hf_home,
                    status_path=status_path,
                    run_start_ts=run_start_ts,
                    override_base_model=args.base_model,
                    override_gguf_file=args.gguf_file,
                    offload_layers_override=p_offload,
                    offload_embedding_override=p_offload_emb,
                    disable_hf_fallback=not explicit_override,
                )
            else:
                import importlib.util
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

                model_id = str(args.base_model or cfg.get("hf_base_model") or cfg.get("base_model") or "Qwen/Qwen2.5-0.5B-Instruct").strip()
                base_label = model_id
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                use_bf16_load = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                load_dtype = torch.bfloat16 if use_bf16_load else torch.float16
                has_triton = importlib.util.find_spec("triton") is not None
                use_4bit = bool(cfg.get("load_in_4bit", True)) and torch.cuda.is_available() and has_triton
                model = None
                if use_4bit:
                    try:
                        bnb_cfg = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=load_dtype,
                        )
                        q_kwargs: Dict[str, Any] = {
                            "quantization_config": bnb_cfg,
                            "device_map": "auto",
                            "trust_remote_code": True,
                            "attn_implementation": "sdpa",
                            "use_kernels": False,
                        }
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
                        "device_map": "auto" if torch.cuda.is_available() else None,
                        "trust_remote_code": True,
                        "attn_implementation": "sdpa",
                        "use_kernels": False,
                    }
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
                if hasattr(model, "gradient_checkpointing_enable") and bool(cfg.get("gradient_checkpointing", True)):
                    model.gradient_checkpointing_enable()
            active_profile_idx = idx_p
            active_profile = prof
            batch_size = int(prof.get("batch_size", batch_size))
            cfg_ga = int(prof.get("grad_accum", cfg_ga))
            max_seq_len = int(prof.get("max_seq_len", max_seq_len))
            gpu_layers_tag = f"{40 - int(p_offload)}/40L" if isinstance(p_offload, int) else "autoL"
            lora_summary = f"{'rsLoRA' if use_rslora else 'LoRA'} r={lora_r} {gpu_layers_tag} bs={batch_size}x{cfg_ga} seq={max_seq_len}"
            log(f"Activated profile '{p_name}': {lora_summary}")
            break
        except Exception as exc:
            last_load_exc = exc
            log(f"Profile '{p_name}' failed to load ({type(exc).__name__}: {exc}); stepping down VRAM ladder...")
            model = None
            cuda_ok = cleanup_cuda_memory()
            if not cuda_ok and idx_p + 1 < len(profiles):
                update_status(
                    status_path,
                    stage="train_lora",
                    stageDetail=f"CUDA OOM on profile '{p_name}'; restarting cleanly on next VRAM profile...",
                    elapsedSec=_elapsed_from_status(status_path, run_start_ts),
                )
                return EXIT_OOM_STEPDOWN

    if model is None or tokenizer is None:
        raise RuntimeError(f"All GPU saturation profiles failed to load Qwen4 GGUF (last error: {last_load_exc})")

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    update_status(
        status_path,
        stage="train_lora",
        stageIndex=3,
        stageTotal=5,
        stageDetail=f"Attaching LoRA adapters ({lora_summary})...",
        baseModelLabel=base_label,
        loraConfigSummary=lora_summary,
        elapsedSec=_elapsed_from_status(status_path, run_start_ts),
    )

    peft_kwargs: Dict[str, Any] = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "use_rslora": use_rslora,
        "bias": "none",
        "use_gradient_checkpointing": "unsloth",
        "max_seq_length": max_seq_len,
        "random_state": 3407,
    }
    if gguf_arch == "qwen4exp" and skip_moe_routed:
        # Target only Q8_0 Attention + all 40 shared_expert MLP layers; skip 256 routed MoE experts
        # (prevents 1.87B-param VRAM explosion & guarantees 100% merge parity with export_adapter.py).
        peft_kwargs["target_modules"] = QWEN4_TARGET_REGEX
        peft_kwargs["target_parameters"] = []
    else:
        peft_kwargs["target_modules"] = target_modules

    if _has_unsloth and FastLanguageModel is not None:
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if bool(cfg.get("load_in_4bit", True)) and torch.cuda.is_available():
            try:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)))
            except Exception:
                pass
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_rslora=use_rslora,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)

    if resume_from is not None:
        prior_weights = resume_from / "adapter_model.safetensors"
        if prior_weights.is_file():
            try:
                from safetensors.torch import load_file
                from peft import set_peft_model_state_dict

                sd = load_file(str(prior_weights))
                incompatible = set_peft_model_state_dict(model, sd)
                log(
                    f"Resumed LoRA weights from {prior_weights} "
                    f"(missing={len(getattr(incompatible, 'missing_keys', []))}, "
                    f"unexpected={len(getattr(incompatible, 'unexpected_keys', []))})"
                )
            except Exception as exc:
                log(f"Could not resume prior LoRA weights from {resume_from} ({exc}); starting fresh.")

    model.print_trainable_parameters()

    train_dataset = build_text_dataset(rows, tokenizer)
    eval_dataset = build_text_dataset(holdout_rows, tokenizer) if holdout_rows else None
    avg_seq_tokens = estimate_avg_tokens(train_dataset, tokenizer, max_seq_len)
    log(
        f"Prepared datasets: train={len(train_dataset)}, holdout={len(eval_dataset) if eval_dataset else 0}, "
        f"avg_tokens={avg_seq_tokens:.1f}"
    )

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    grad_accum = min(cfg_ga, max(1, len(rows) // 4))
    num_train_epochs = float(cfg.get("num_train_epochs", 2))
    min_steps = int(cfg.get("min_steps", 8))
    logging_steps = max(1, int(cfg.get("logging_steps", 1)))
    learning_rate = float(cfg.get("learning_rate", 2e-4))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))

    steps_per_epoch = max(1, math.ceil(len(rows) / max(1, batch_size * grad_accum)))
    est_epoch_steps = max(1, int(math.ceil(steps_per_epoch * num_train_epochs)))
    if args.max_steps > 0:
        resolved_max_steps = int(args.max_steps)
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
    log(
        f"Schedule: batch_size={batch_size}, grad_accum={grad_accum} (cfg={cfg_ga}), "
        f"epochs={num_train_epochs}, min_steps={min_steps}, max_steps={resolved_max_steps}, "
        f"planned_steps={planned_steps}, bf16={use_bf16}, lr={learning_rate}"
    )

    version_dir = adapters_dir / version
    peft_dir = version_dir / "peft"
    run_tmp_dir = version_dir / "_checkpoints"
    peft_dir.mkdir(parents=True, exist_ok=True)
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    import importlib.util as _ilu
    _optim_name = "adamw_8bit" if (_has_unsloth or _ilu.find_spec("triton") is not None) else "adamw_torch"
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: Dict[str, Any] = {
        "output_dir": str(run_tmp_dir),
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "max_steps": resolved_max_steps,
        "logging_steps": logging_steps,
        "optim": _optim_name,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "save_strategy": "no",
        "report_to": [],
        "dataset_text_field": "text",
        "packing": False,
        "dataloader_num_workers": 0,
        "seed": 3407,
    }
    if "warmup_steps" in sft_params:
        sft_kwargs["warmup_steps"] = max(1, int(round(planned_steps * warmup_ratio)))
    elif "warmup_ratio" in sft_params:
        sft_kwargs["warmup_ratio"] = warmup_ratio

    if "max_length" in sft_params:
        sft_kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = max_seq_len

    has_eval = eval_dataset is not None and len(eval_dataset) > 0
    eval_key = "eval_strategy" if "eval_strategy" in sft_params else "evaluation_strategy"
    if has_eval and planned_steps >= 2:
        sft_kwargs[eval_key] = "steps"
        sft_kwargs["eval_steps"] = max(2, planned_steps // 2)
    else:
        sft_kwargs[eval_key] = "no"

    class DashboardMetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self.train_begin_ts: float = time.time()
            self.last_logged_eval: bool = False
            self.samples_per_step = max(1, batch_size * grad_accum)
            self.loss_hist: List[float] = []
            self.eval_hist: List[float] = []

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
            return _elapsed_from_status(status_path, run_start_ts), eta, sps, tps, pct

        def on_train_begin(self, cb_args, state, control, **kwargs):
            self.train_begin_ts = time.time()
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
            total_ep = float(state.num_train_epochs) if state.num_train_epochs else effective_epochs
            update_status(
                status_path,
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
                elapsedSec=_elapsed_from_status(status_path, run_start_ts),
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
            if tps is not None and _is_finite(tps):
                extra["trainTokensPerSec"] = tps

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
                if len(self.eval_hist) > 120:
                    self.eval_hist = self.eval_hist[-120:]
                extra["evalLoss"] = ev
                extra["evalLossHistory"] = list(self.eval_hist)
                self.last_logged_eval = True

            update_status(status_path, **extra)

        def on_step_end(self, cb_args, state, control, **kwargs):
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
            update_status(status_path, **fields)

        def on_evaluate(self, cb_args, state, control, metrics=None, **kwargs):
            if not isinstance(metrics, dict):
                return
            eval_val = metrics.get("eval_loss")
            if _is_finite(eval_val):
                self.last_logged_eval = True
                ev = round(float(eval_val), 6)
                if not self.eval_hist or self.eval_hist[-1] != ev:
                    self.eval_hist.append(ev)
                    if len(self.eval_hist) > 120:
                        self.eval_hist = self.eval_hist[-120:]
                step = int(state.global_step)
                total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else planned_steps
                update_status(
                    status_path,
                    evalLoss=ev,
                    evalLossHistory=list(self.eval_hist),
                    stageDetail=f"Evaluated holdout at step {step}/{total_steps} (eval_loss={ev:.4f})",
                    elapsedSec=_elapsed_from_status(status_path, run_start_ts),
                )

        def on_train_end(self, cb_args, state, control, **kwargs):
            step = int(state.global_step)
            total_steps = int(state.max_steps) if state.max_steps and state.max_steps > 0 else max(1, step)
            update_status(
                status_path,
                step=step,
                totalSteps=total_steps,
                progressPct=100,
                etaSec=0.0,
                stageDetail=f"Training loop finished ({step} steps); saving PEFT adapter {version}...",
                elapsedSec=_elapsed_from_status(status_path, run_start_ts),
            )

    metrics_cb = DashboardMetricsCallback()

    def _build_trainer(eff_bs: int, eff_ga: int):
        cur_sft_kwargs = dict(sft_kwargs)
        cur_sft_kwargs["per_device_train_batch_size"] = eff_bs
        cur_sft_kwargs["gradient_accumulation_steps"] = eff_ga
        cur_sft_config = SFTConfig(**cur_sft_kwargs)

        trainer_params = inspect.signature(SFTTrainer.__init__).parameters
        trainer_kwargs: Dict[str, Any] = {
            "model": model,
            "args": cur_sft_config,
            "train_dataset": train_dataset,
            "callbacks": [metrics_cb],
        }
        if has_eval:
            trainer_kwargs["eval_dataset"] = eval_dataset
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer

        tr = SFTTrainer(**trainer_kwargs)

        # Apply train_on_responses_only with safety verification & fallback
        try:
            from unsloth.chat_templates import train_on_responses_only

            orig_train_ds = tr.train_dataset
            orig_eval_ds = tr.eval_dataset
            tr = train_on_responses_only(
                tr,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
            sample0 = tr.train_dataset[0] if len(tr.train_dataset) > 0 else {}
            labels0 = sample0.get("labels") if isinstance(sample0, dict) else None
            if labels0 is not None and not any(x != -100 for x in labels0):
                log("WARNING: train_on_responses_only masked 100% of labels; reverting to full-sequence SFT.")
                tr.train_dataset = orig_train_ds
                tr.eval_dataset = orig_eval_ds
            else:
                log("Enabled train_on_responses_only (<|im_start|>user\\n -> <|im_start|>assistant\\n).")
        except Exception as exc:
            log(f"train_on_responses_only unavailable/skipped ({type(exc).__name__}: {exc}); continuing with standard SFT.")
        return tr

    train_started = time.time()
    trainer = None
    train_result = None
    while True:
        try:
            trainer = _build_trainer(batch_size, grad_accum)
            train_result = trainer.train()
            break
        except Exception as exc:
            if not is_cuda_oom_error(exc):
                raise
            log(f"CUDA OOM caught during training ({type(exc).__name__}: {exc}) at profile='{active_profile.get('name')}', bs={batch_size}x{grad_accum}")
            try:
                if trainer is not None:
                    del trainer
            except Exception:
                pass
            trainer = None
            cuda_healthy = cleanup_cuda_memory()
            if cuda_healthy and batch_size > 1:
                next_bs = max(1, batch_size // 2)
                next_ga = max(1, min(8, (batch_size * grad_accum) // next_bs))
                log(f"Retrying in-process with reduced batch_size={next_bs}, grad_accum={next_ga}...")
                batch_size = next_bs
                grad_accum = next_ga
                update_status(
                    status_path,
                    stage="train_lora",
                    stageDetail=f"VRAM OOM recovery: retrying at bs={batch_size}x{grad_accum}...",
                    elapsedSec=_elapsed_from_status(status_path, run_start_ts),
                )
                continue
            # Either already at bs=1 or CUDA context was poisoned by async AcceleratorError:
            # request a clean process-level step-down in run-training.ps1 if another profile exists.
            if active_profile_idx + 1 < len(profiles):
                next_name = str(profiles[active_profile_idx + 1].get("name", f"profile-{active_profile_idx + 1}"))
                log(f"Requesting clean process-level VRAM step-down to profile '{next_name}' (exit {EXIT_OOM_STEPDOWN}).")
                update_status(
                    status_path,
                    stage="train_lora",
                    stageDetail=f"CUDA OOM at '{active_profile.get('name')}'; stepping down to '{next_name}'...",
                    elapsedSec=_elapsed_from_status(status_path, run_start_ts),
                )
                try:
                    del model
                except Exception:
                    pass
                cleanup_cuda_memory()
                return EXIT_OOM_STEPDOWN
            raise
    train_elapsed = round(time.time() - train_started, 1)

    final_eval_loss: Optional[float] = None
    if has_eval and not metrics_cb.last_logged_eval and trainer is not None:
        try:
            log("Running final holdout evaluation...")
            eval_metrics = trainer.evaluate()
            if isinstance(eval_metrics, dict) and _is_finite(eval_metrics.get("eval_loss")):
                final_eval_loss = float(eval_metrics["eval_loss"])
        except Exception as exc:
            if is_cuda_oom_error(exc):
                log(f"Final holdout evaluation skipped due to CUDA OOM ({type(exc).__name__}: {exc}); preserving trained adapter.")
                cleanup_cuda_memory()
            else:
                log(f"Final holdout evaluation warning: {exc}")

    # Save PEFT adapter & tokenizer
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))
    shutil.rmtree(run_tmp_dir, ignore_errors=True)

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

    final_loss = float(train_result.training_loss) if _is_finite(train_result.training_loss) else None
    cur_status = read_status(status_path)
    meta = {
        "version": version,
        "base_model_label": base_label,
        "resumed_from": str(resume_from) if resume_from else None,
        "dataset_path": str(dataset_path),
        "dataset_rows": len(rows),
        "holdout_rows": len(holdout_rows),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": target_modules,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "global_step": int(train_result.global_step),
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
