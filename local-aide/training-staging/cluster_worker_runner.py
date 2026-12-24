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
import ctypes
import gc
import json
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
import method_runners  # noqa: E402
import train_lora  # noqa: E402

DEFAULT_EVAL_TASK_KINDS: Tuple[str, ...] = (
    "anchor_eval",
    "fresh_eval",
    "blind_audit_eval",
    "grpo_rollout",
    "dataset_scoring",
)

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
    """Optionally compress floating-point LoRA tensors to bf16 for ~2x smaller wire transfers."""
    norm = str(wire_dtype or "").strip().lower()
    if norm not in ("bf16", "bfloat16"):
        return dict(weights)
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return dict(weights)
    out: Dict[str, Any] = {}
    for k, v in weights.items():
        if isinstance(v, torch_mod.Tensor) and v.is_floating_point() and v.dtype != torch_mod.bfloat16:
            out[str(k)] = v.detach().cpu().to(dtype=torch_mod.bfloat16)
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


def execute_eval_workunit(
    work_unit: Mapping[str, Any],
    *,
    local_ollama_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a Tier-3 (`eval_offload`) work unit cleanly without cloud APIs.

    Supports:
      - `grpo_rollout`: score candidate completions (or generate via local Ollama if specified)
      - `blind_audit_eval`: grade prompt/response audit items against reference expectations
      - `dataset_scoring`: score/rank JSONL dataset samples for training quality
    """
    t0 = time.monotonic()
    kind = str(work_unit.get("kind") or work_unit.get("taskKind") or "").strip().lower()
    payload = work_unit.get("payload") if isinstance(work_unit.get("payload"), Mapping) else {}
    items = list(payload.get("items") or payload.get("tasks") or payload.get("rows") or [])
    ollama_url = str(payload.get("ollamaUrl") or local_ollama_url or "").strip()
    model_tag = str(payload.get("modelTag") or payload.get("baseModelTag") or "").strip()

    if kind == "grpo_rollout":
        rollouts: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            prompt = str(item.get("prompt") or "")
            expected = str(item.get("expected") or item.get("answer") or "").strip()
            completions = list(item.get("completions") or [])
            if not completions and ollama_url and model_tag and prompt:
                completions = [_ollama_generate_text(ollama_url, model_tag, prompt)]
            if not completions:
                completions = [str(item.get("completion") or item.get("response") or "")]
            scored_group: List[Dict[str, Any]] = []
            for comp in completions:
                comp_s = str(comp)
                if expected:
                    exact = 1.0 if expected.lower() in comp_s.lower() else 0.0
                    overlap = len(set(expected.lower().split()) & set(comp_s.lower().split())) / max(
                        1, len(set(expected.lower().split()))
                    )
                    reward = round(0.7 * exact + 0.3 * overlap, 4)
                else:
                    words = len(comp_s.split())
                    reward = round(min(1.0, words / 32.0), 4) if words > 0 else 0.0
                scored_group.append({"completion": comp_s, "reward": reward})
            mean_reward = (
                round(sum(x["reward"] for x in scored_group) / len(scored_group), 4)
                if scored_group
                else 0.0
            )
            rollouts.append(
                {
                    "index": idx,
                    "id": item.get("id", f"rollout-{idx}"),
                    "meanReward": mean_reward,
                    "completions": scored_group,
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "grpo_rollout",
            "itemCount": len(rollouts),
            "rollouts": rollouts,
            "meanReward": round(
                sum(r["meanReward"] for r in rollouts) / max(1, len(rollouts)), 4
            ),
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(rollouts) / elapsed, 3),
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
        scores: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            item_id = item.get("id") or item.get("prompt_hash") or f"{kind}-{idx}"
            expected = str(item.get("expected") or item.get("reference") or "").strip()
            response = str(item.get("response") or "")
            if not response and ollama_url and model_tag and item.get("prompt"):
                response = _ollama_generate_text(ollama_url, model_tag, str(item["prompt"]))
            raw_loss = item.get("loss")
            if raw_loss is not None:
                try:
                    loss_val = float(raw_loss)
                except (TypeError, ValueError):
                    loss_val = 0.0
            elif expected:
                hit = 1.0 if expected.lower() in response.lower() else 0.0
                loss_val = round(0.1 if hit > 0 else 1.5, 4)
            else:
                loss_val = 0.5 if response.strip() else 2.0
            scores.append(
                {
                    "index": idx,
                    "id": item_id,
                    "loss": loss_val,
                    "category": str(item.get("category") or "general"),
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        macro_loss = round(sum(s["loss"] for s in scores) / max(1, len(scores)), 5) if scores else 0.0
        return {
            "kind": kind,
            "checkpointSha256": str(work_unit.get("checkpointSha256") or payload.get("checkpointSha256") or ""),
            "itemCount": len(scores),
            "macroLoss": macro_loss,
            "results": scores,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(scores) / elapsed, 3),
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


def resolve_cached_gguf_path(
    model_cache_dir: Optional[Union[str, Path]],
    base_model_digest: Optional[str],
    base_model_tag: Optional[str],
    work_dir: Union[str, Path],
) -> Optional[Path]:
    """Locate the main GGUF model inside `<model_cache_dir>` and ensure a `.gguf` path for Unsloth.

    Handles both `.gguf` files (preferring `*-00001-of-*.gguf`) and extensionless Ollama blobs
    (`sha256-...`) by reading the 16-byte GGUF header (`b"GGUF"` + uint64 `tensor_count`) and
    selecting the highest `tensor_count` (tie-breaking by largest size) so auxiliary 1-tensor
    blobs are deterministically ignored. When the winning blob lacks a `.gguf` suffix, creates
    a zero-copy hardlink at `<work_dir>/model_links/<sanitized_tag>.gguf`.
    """
    work_root = Path(work_dir)
    cache_root = Path(model_cache_dir) if model_cache_dir else (work_root / "model-cache")
    if not cache_root.is_dir():
        return None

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
    for bucket in (priority_a, priority_b, priority_c):
        if bucket:
            chosen = _pick_best(bucket)
            if chosen is not None:
                break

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
            for sib in sorted(winner_path.parent.iterdir(), key=lambda p: p.name.lower()):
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
            log(
                f"Resolved {len(split_shards)}/{split_count} split GGUF blobs via zero-copy hardlinks: "
                f"{primary_link} (primary tensors={tensor_count}, size={size_gb:.2f} GiB)"
            )
            return primary_link

    link_path = work_root / "model_links" / f"{stem}.gguf"
    final_path = _create_zero_copy_gguf_link(winner_path, link_path)
    log(
        f"Resolved cached Ollama GGUF blob via zero-copy link: {final_path} -> {winner_path.name} "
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
        task_kinds: Optional[Sequence[str]] = None,
        local_ollama_url: Optional[str] = None,
        model_loader: Optional[Callable[..., Dict[str, Any]]] = None,
        round_runner: Optional[Callable[..., Dict[str, Any]]] = None,
        eval_executor: Optional[Callable[[Mapping[str, Any]], Dict[str, Any]]] = None,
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
        self.task_kinds = list(task_kinds) if task_kinds else list(DEFAULT_EVAL_TASK_KINDS)
        self.local_ollama_url = local_ollama_url

        self._model_loader = model_loader or train_lora.load_model_and_tokenizer
        self._round_runner = round_runner or train_lora.run_lora_round_in_process
        self._eval_executor = eval_executor or (
            lambda wu: execute_eval_workunit(wu, local_ollama_url=self.local_ollama_url)
        )

        self._loaded_bundle: Optional[Dict[str, Any]] = None
        self._loaded_signature: Optional[Tuple[Any, ...]] = None
        self.model_load_count: int = 0
        self.last_synced_checkpoint_round: int = 0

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
        return {
            "tier": eff_tier,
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
            if cache_dir is not None:
                resolved_gguf = resolve_cached_gguf_path(
                    cache_dir,
                    hp.get("base_model_digest"),
                    hp.get("base_model_tag"),
                    self.work_dir,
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
    ) -> Optional[Dict[str, Any]]:
        if prev_round < 0:
            return None
        if prev_round > 0 and prev_round <= self.last_synced_checkpoint_round and not expected_sha256:
            return None
        if expected_sha256 and expected_sha256 == self.loaded_checkpoint_sha256:
            # 0-byte content-addressed skip!
            return None
        try:
            ckpt = self.client.download_checkpoint(
                prev_round,
                expected_sha256=expected_sha256 or None,
                if_none_match=self.loaded_checkpoint_sha256 or None,
            )
            if ckpt.get("notModified"):
                self.last_synced_checkpoint_round = max(self.last_synced_checkpoint_round, prev_round)
                return None
            weights, _ = ct.deserialize_weights_payload(
                ckpt["bytes"],
                expected_sha256=ckpt["sha256"],
                fmt=ckpt.get("format") or "safetensors",
            )
            self.last_synced_checkpoint_round = max(self.last_synced_checkpoint_round, prev_round)
            self.loaded_checkpoint_sha256 = str(ckpt.get("sha256") or "")
            # Reset warm optimizer moments when jumping to a different base checkpoint (e.g. rollback)
            self.optimizer_slot.reset(reason=f"checkpoint_sync_r{prev_round}")
            return weights
        except cc.ClusterHttpError as exc:
            if exc.status == 404:
                return None
            raise

    def run_train_round(
        self,
        round_num: int,
        *,
        round_spec: Optional[Mapping[str, Any]] = None,
        sync_prev_checkpoint: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
    ) -> Dict[str, Any]:
        """Run a single DiLoCo training round on the warm model and upload the verified delta."""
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

        try:
            self._report_phase("pulling_shard")
            shard_file = self.work_dir / f"round_{int(round_num)}_{self.node_id}.jsonl"
            shard_info = self.client.download_shard(int(round_num), self.node_id, dest_path=shard_file)

            bundle = self._ensure_warm_model(hp)

            initial_weights: Optional[Dict[str, Any]] = None
            base_ckpt_round = hp.get("base_checkpoint_round")
            target_ckpt_round = (
                int(base_ckpt_round)
                if base_ckpt_round is not None
                else max(0, int(round_num) - 1)
            )
            if sync_prev_checkpoint:
                initial_weights = self._sync_previous_checkpoint(
                    target_ckpt_round,
                    expected_sha256=str(hp.get("base_checkpoint_sha256") or ""),
                )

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
                f"shard_samples={shard_info.get('sampleCount')}, "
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

            self._report_phase("uploading_delta")
            wire_weights = cast_weights_for_wire(weights, wire_dtype=str(self.cfg.get("delta_wire_dtype", "bf16")))
            raw_bytes, digest_hex, norm_fmt = ct.serialize_weights_payload(
                wire_weights,
                adapter_config=adapter_cfg,
                fmt=delta_format,
                metadata={
                    "node_id": self.node_id,
                    "round": str(int(round_num)),
                    "tier": hp["tier"],
                    "method": hp["method"],
                },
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

            upload_resp = self.client.upload_delta(
                int(round_num),
                node_id=self.node_id,
                payload_bytes=raw_bytes,
                sample_count=actual_trained_samples,
                actual_trained_samples=actual_trained_samples,
                steps_completed=steps_done,
                samples_per_sec=samples_per_sec,
                steps_per_sec=steps_per_sec,
                tokens_per_sec=float(tokens_per_sec) if tokens_per_sec is not None else None,
                base_checkpoint_sha256=self.loaded_checkpoint_sha256 or hp.get("base_checkpoint_sha256") or None,
                fmt=norm_fmt,
                sha256_hex=digest_hex,
            )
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
                "format": norm_fmt,
                "modelLoadCount": self.model_load_count,
                "uploadResponse": upload_resp,
                "adapterConfig": adapter_cfg,
            }
        except cc.ClusterHttpError as exc:
            if exc.status == 409:
                log(
                    f"WARN: Round {round_num} HTTP 409 Conflict (node={self.node_id}): {exc} "
                    f"— invalidating cached checkpoint SHA for fresh re-sync"
                )
                self.loaded_checkpoint_sha256 = ""
                self.last_synced_checkpoint_round = 0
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

    def run_eval_workunit_once(self) -> Optional[Dict[str, Any]]:
        """Claim, execute, and complete a single Tier-3 `eval_offload` work unit."""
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
        wu_ckpt_sha = str(wu.get("checkpointSha256") or "").strip()
        wu_ckpt_round = wu.get("checkpointRound")
        if wu_ckpt_sha and wu_ckpt_round is not None:
            try:
                self._sync_previous_checkpoint(int(wu_ckpt_round), expected_sha256=wu_ckpt_sha)
            except Exception as sync_exc:
                log(f"WARN: Tier-3 checkpoint SHA sync failed for {wu_id}: {sync_exc}")
        try:
            res = self._eval_executor(wu)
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
        task_kinds=task_kinds,
        local_ollama_url=args.ollama_url,
    )
    worker.run_loop(
        start_round=args.start_round,
        max_rounds=args.max_rounds,
        poll_interval_sec=args.poll_interval_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

