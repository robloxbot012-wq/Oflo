#!/usr/bin/env python3
"""Export a versioned PEFT LoRA adapter to GGUF and register Ollama candidate tag.

Converts <trainingDir>/adapters[/by-digest/<digest>]/v<N>/peft -> adapter.gguf
using exact architecture tensor names (qwen4exp or dense attention+MLP).

Ollama 0.40.22 Compatibility Note:
  Ollama 0.40.22 rejects Modelfile ADAPTER with:
    "Error: LoRA adapters are no longer supported"
  Therefore, export_adapter.py supports:
    - merge (default): merges adapter.gguf deltas (alpha/sqrt(r), rsLoRA) into base shard 1,
      writes merged shard, reuses extra shards verbatim in Modelfile, and runs
      `ollama create <candidate_tag> -f Modelfile`.
    - adapter: attempts `FROM <base_tag>` + `ADAPTER <adapter.gguf>` directly.
    - auto: tries adapter mode first and falls back to merge mode automatically if
      Ollama rejects ADAPTER.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Safely import sibling helpers from the same directory
try:
    from . import status_writer
except ImportError:
    try:
        import status_writer
    except ImportError:
        status_writer = None

try:
    from . import method_runners
except ImportError:
    try:
        import method_runners
    except ImportError:
        method_runners = None

try:
    from . import adapter_state
except ImportError:
    try:
        import adapter_state
    except ImportError:
        adapter_state = None


def _training_dir() -> Path:
    env = (os.environ.get("OFLO_TRAINING_DIR") or os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    return Path(env) if env else (Path.home() / "oflo" / "training")


def resolve_scoped_adapters_dir(cfg: dict[str, Any]) -> Path:
    """Resolve adapters directory scoped by baseModelDigest / base_model_digest when set."""
    base_dir = Path(cfg.get("adapters_dir", str(_training_dir() / "adapters")))
    digest = str(cfg.get("baseModelDigest") or cfg.get("base_model_digest") or "").strip()
    if method_runners is not None:
        return method_runners.scope_adapters_dir(base_dir, digest)
    if not digest:
        return base_dir
    clean = digest.lower().removeprefix("sha256:")
    clean = re.sub(r"[^a-z0-9_-]+", "", clean)[:16]
    if not clean:
        return base_dir
    if base_dir.name == clean and base_dir.parent.name == "by-digest":
        return base_dir
    return base_dir / "by-digest" / clean


def compute_lora_scale(lora_alpha: float, lora_r: int, use_rslora: bool) -> float:
    r = max(int(lora_r), 1)
    return float(lora_alpha) / (math.sqrt(r) if use_rslora else float(r))


def assert_not_llama_router(ollama_url: str) -> str:
    import urllib.request
    url = ollama_url.rstrip("/") + "/api/version"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8-sig"))
    ver = str(data.get("version") or "")
    if ver.endswith("-llama-router"):
        raise RuntimeError(f"Refusing Ollama export against llama-router ({url} returned {ver!r}).")
    return ver


TRAINING_DIR = _training_dir()
DEFAULT_CONFIG_PATH = TRAINING_DIR / "config.json"
STATUS_FILE = TRAINING_DIR / "state" / "training-status.json"

# Exact HF module suffix -> qwen4exp GGUF tensor suffix mapping.
# Every qwen4exp target below is Q8_0 in Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf.
HF_TO_GGUF_MAP: dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "attn.o_proj": "attn_output.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    # Dense fallback mappings
    "mlp.down_proj": "ffn_down.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [export_adapter] {msg}", flush=True)


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _parse_version_num(name: str) -> int:
    if adapter_state is not None:
        return adapter_state.parse_version_num(name)
    m = re.fullmatch(r"v(\d+)", (name or "").strip(), flags=re.IGNORECASE)
    return int(m.group(1)) if m else 0


def resolve_version(adapters_dir: Path, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    pointer = adapters_dir / "latest.txt"
    if pointer.is_file():
        ver = pointer.read_text(encoding="utf-8-sig").strip()
        if ver and (adapters_dir / ver / "promoted.ok").is_file():
            return ver
    if not adapters_dir.is_dir():
        return None
    versions: list[str] = []
    for entry in adapters_dir.iterdir():
        if entry.is_dir() and (entry / "promoted.ok").is_file():
            if _parse_version_num(entry.name) > 0:
                versions.append(entry.name)
    if not versions:
        return None
    versions.sort(key=lambda v: (_parse_version_num(v), v))
    return versions[-1]


def parse_peft_layer_key(key: str) -> tuple[str, str, str] | None:
    """Parse a PEFT safetensors key into (layer_idx, module_path, 'A'|'B').

    Explicitly skips MTP layers (mtp.layers.*) so mtp.layers.0 never collides
    with model.language_model.layers.0.
    Supports HF PEFT prefixes (model.language_model.layers.N...) and
    Unsloth direct-GGUF prefixes (base_model.model.model.layers.N...).
    """
    if ".mtp." in key or key.startswith("mtp."):
        return None
    if ".layers." not in key:
        return None
    
    # Find the last occurrence of .layers. to handle nested prefixes
    parts = key.split(".layers.")
    if len(parts) < 2:
        return None
        
    # The layer index and module path are in the last segment
    rest = parts[-1]
    sub_parts = rest.split(".", 1)
    if len(sub_parts) != 2 or not sub_parts[0].isdigit():
        return None
        
    idx_s, rem = sub_parts
    # Handle optional PEFT adapter name segment like .lora_A.default.weight
    m = re.match(r"^(.+?)\.lora_([AB])(?:\.[^.]+)?\.weight$", rem)
    if not m:
        return None
    mod_path, which = m.group(1), m.group(2)
    return idx_s, mod_path, which


def convert_peft_to_gguf(peft_dir: Path, out_gguf: Path, arch: str) -> tuple[int, float, int, bool]:
    """Convert PEFT safetensors adapter to GGUF LoRA adapter.

    Returns (pair_count, lora_alpha, lora_r, use_rslora).
    """
    from gguf import GGMLQuantizationType, GGUFWriter
    from safetensors.torch import load_file

    st_path = peft_dir / "adapter_model.safetensors"
    cfg_path = peft_dir / "adapter_config.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing PEFT weights: {st_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing PEFT config: {cfg_path}")

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    lora_r = int(adapter_cfg.get("r", 16))
    lora_alpha = float(adapter_cfg.get("lora_alpha", 32.0))
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    tensors = load_file(str(st_path))

    pairs: dict[str, dict[str, Any]] = {}
    matched_keys: list[str] = []
    unmatched_keys: list[str] = []
    
    for key, val in tensors.items():
        parsed = parse_peft_layer_key(key)
        if parsed is None:
            if "lora_" in key and "mtp" not in key.lower():
                unmatched_keys.append(key)
            continue
        idx_s, mod_path, which = parsed
        gg = HF_TO_GGUF_MAP.get(mod_path)
        if not gg:
            unmatched_keys.append(key)
            continue
        matched_keys.append(key)
        base_name = f"blk.{idx_s}.{gg}"
        pairs.setdefault(base_name, {})[which] = val

    if not pairs:
        sample = ", ".join(list(tensors.keys())[:8])
        raise RuntimeError(f"Converted 0 LoRA pairs from {st_path} (sample keys: {sample})")
        
    log(f"Matched {len(matched_keys)} PEFT tensors, unmatched {len(unmatched_keys)}")
    if unmatched_keys:
        raise RuntimeError(
            f"Found {len(unmatched_keys)} unmapped PEFT keys (sample: {unmatched_keys[:5]}); refusing partial merge."
        )

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_gguf), arch)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", lora_alpha)
    writer.add_name(out_gguf.stem)

    written = 0
    unpaired: list[str] = []
    for base_name, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            unpaired.append(base_name)
            continue
        a = ab["A"].float()  # [r, in]
        b = ab["B"].float()  # [out, r]
        lora_a = a.T.contiguous().numpy()  # [in, r]
        lora_b = b.T.contiguous().numpy()  # [r, out]
        writer.add_tensor(base_name + ".lora_a", lora_a, raw_dtype=GGMLQuantizationType.F32)
        writer.add_tensor(base_name + ".lora_b", lora_b, raw_dtype=GGMLQuantizationType.F32)
        written += 1
    if unpaired:
        raise RuntimeError(f"Found {len(unpaired)} unpaired LoRA tensors (sample: {unpaired[:5]}); refusing partial export.")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    log(f"Wrote GGUF LoRA adapter: {out_gguf} (arch={arch}, pairs={written}, r={lora_r}, alpha={lora_alpha}, rslora={use_rslora})")
    return written, lora_alpha, lora_r, use_rslora


_STREAM_CHUNK_BYTES = 32 * 1024 * 1024


def _is_loopback_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urllib.parse.urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").strip().lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _resolve_ollama_models_root() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama" / "models")))


def _resolve_ollama_blobs_dir(models_root: Path | None = None) -> Path:
    return (models_root or _resolve_ollama_models_root()) / "blobs"


def _compute_file_sha256(path: Path, chunk_bytes: int = _STREAM_CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _get_cached_file_sha256(path: Path, state_dir: Path | None = None) -> str:
    resolved = path.resolve()
    st = resolved.stat()
    key = str(resolved)
    cache_path = (Path(state_dir) if state_dir else (_training_dir() / "state")) / "gguf-blob-cache.json"
    cache: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                cache = loaded
        except Exception:
            cache = {}
    entry = cache.get(key)
    if (
        isinstance(entry, dict)
        and int(entry.get("size", -1)) == st.st_size
        and int(entry.get("mtime_ns", -1)) == st.st_mtime_ns
        and isinstance(entry.get("sha256"), str)
        and len(entry["sha256"]) == 64
    ):
        return entry["sha256"].lower()
    digest = _compute_file_sha256(resolved)
    cache[key] = {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": digest,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
        tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        os.replace(tmp, cache_path)
    except Exception:
        pass
    return digest


def _ollama_manifest_path(models_root: Path, model_tag: str) -> Path | None:
    tag_s = (model_tag or "").strip()
    if not tag_s:
        return None
    if ":" in tag_s.rsplit("/", 1)[-1]:
        name_part, tag_part = tag_s.rsplit(":", 1)
    else:
        name_part, tag_part = tag_s, "latest"
    parts = [p for p in name_part.split("/") if p]
    if not parts:
        return None
    if len(parts) == 1:
        return models_root / "manifests" / "registry.ollama.ai" / "library" / parts[0] / tag_part
    if "." in parts[0] or ":" in parts[0]:
        return models_root / "manifests" / Path(*parts) / tag_part
    return models_root / "manifests" / "registry.ollama.ai" / Path(*parts) / tag_part


def _extract_manifest_digests(manifest_path: Path) -> set[str]:
    digests: set[str] = set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return digests
    if not isinstance(data, dict):
        return digests
    cfg = data.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("digest"), str) and cfg["digest"].startswith("sha256:"):
        digests.add(cfg["digest"].lower())
    for layer in data.get("layers") or []:
        if isinstance(layer, dict) and isinstance(layer.get("digest"), str) and layer["digest"].startswith("sha256:"):
            digests.add(layer["digest"].lower())
    return digests


def _read_ollama_manifest_digests(models_root: Path, model_tag: str) -> set[str]:
    mp = _ollama_manifest_path(models_root, model_tag)
    if mp is None or not mp.is_file():
        return set()
    return _extract_manifest_digests(mp)


def _gc_unreferenced_blobs(models_root: Path, candidate_digests: set[str]) -> tuple[int, float]:
    if not candidate_digests:
        return 0, 0.0
    manifests_root = models_root / "manifests"
    blobs_dir = _resolve_ollama_blobs_dir(models_root)
    if not manifests_root.is_dir() or not blobs_dir.is_dir():
        return 0, 0.0
    referenced: set[str] = set()
    for root, _dirs, files in os.walk(manifests_root):
        for fname in files:
            referenced.update(_extract_manifest_digests(Path(root) / fname))
    removed = 0
    freed_bytes = 0
    for digest in sorted(candidate_digests):
        d = digest.lower()
        if d in referenced or not d.startswith("sha256:"):
            continue
        blob_path = blobs_dir / d.replace(":", "-")
        if blob_path.is_file():
            try:
                sz = blob_path.stat().st_size
                blob_path.unlink(missing_ok=True)
                removed += 1
                freed_bytes += sz
            except OSError:
                pass
    return removed, freed_bytes / (1024**3)


def _head_ollama_blob(ollama_url: str, digest_hex: str, timeout: float = 10.0) -> int:
    url = f"{ollama_url.rstrip('/')}/api/blobs/sha256:{digest_hex}"
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return 0


def _compute_merged_tensors_parallel(
    tasks: list[tuple[str, bytes, Any, tuple[int, ...], np.ndarray, np.ndarray]],
    scale: float,
    max_workers: int | None = None,
) -> dict[str, tuple[np.ndarray, Any, int]]:
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import dequantize, quantize

    def _work(item: tuple[str, bytes, Any, tuple[int, ...], np.ndarray, np.ndarray, int]) -> tuple[str, np.ndarray, Any, int]:
        name, raw_bytes, orig_qtype, np_shape, a, b, abs_offset = item
        raw = np.frombuffer(raw_bytes, dtype=np.uint8)
        weight = np.asarray(dequantize(raw, orig_qtype), dtype=np.float32).reshape(np_shape)
        delta = a @ b
        if delta.shape == weight.shape:
            weight = weight + scale * delta
        elif delta.T.shape == weight.shape:
            weight = weight + scale * delta.T
        else:
            raise RuntimeError(
                f"Shape mismatch for {name}: delta={delta.shape} vs weight={weight.shape}"
            )
        weight = np.ascontiguousarray(weight)
        out_qtype = orig_qtype
        try:
            q_data = quantize(weight, orig_qtype)
        except NotImplementedError:
            out_qtype = GGMLQuantizationType.Q8_0
            q_data = quantize(weight, out_qtype)
        q_u8 = np.ascontiguousarray(q_data).view(np.uint8).reshape(-1)
        return name, q_u8, out_qtype, abs_offset

    workers = max(1, min(max_workers or min(8, os.cpu_count() or 4), len(tasks)))
    results: dict[str, tuple[np.ndarray, Any, int]] = {}
    total_targets = len(tasks)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_work, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            name, q_u8, out_qtype, abs_offset = fut.result()
            results[name] = (q_u8, out_qtype, abs_offset)
            done += 1
            if done % 32 == 0 and status_writer:
                pct = 10 + int((done / max(1, total_targets)) * 65)
                status_writer.update_status(
                    str(STATUS_FILE),
                    stage="export_adapter",
                    stageIndex=4,
                    stageTotal=5,
                    progressPct=pct,
                    stageDetail=f"Merging tensor {done}/{total_targets}",
                )
    return results


def _stream_splice_gguf_with_sha256(
    base_shard: Path,
    out_gguf: Path,
    patches: list[tuple[int, bytes]],
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> str:
    """Copy `base_shard` -> `out_gguf` in one sequential pass, splicing `patches` and hashing SHA-256."""
    file_size = base_shard.stat().st_size
    ordered = sorted(patches, key=lambda x: x[0])
    cursor_check = 0
    for off, buf in ordered:
        if off < cursor_check:
            raise RuntimeError(f"Overlapping GGUF splice range at offset {off} (< {cursor_check})")
        if off + len(buf) > file_size:
            raise RuntimeError(f"GGUF splice range [{off}, {off + len(buf)}) exceeds file size {file_size}")
        cursor_check = off + len(buf)

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    pos = 0
    with base_shard.open("rb") as fin, out_gguf.open("wb", buffering=4 * 1024 * 1024) as fout:
        for off, buf in ordered:
            gap = off - pos
            while gap > 0:
                to_read = min(gap, chunk_bytes)
                chunk = fin.read(to_read)
                if not chunk:
                    raise RuntimeError(f"Unexpected EOF reading {base_shard} at offset {pos}")
                fout.write(chunk)
                h.update(chunk)
                pos += len(chunk)
                gap -= len(chunk)
            fout.write(buf)
            h.update(buf)
            fin.seek(len(buf), os.SEEK_CUR)
            pos += len(buf)
        while True:
            chunk = fin.read(chunk_bytes)
            if not chunk:
                break
            fout.write(chunk)
            h.update(chunk)
            pos += len(chunk)
    return h.hexdigest()


def merge_lora_into_gguf_with_sha256(
    base_shard: Path,
    lora_gguf: Path,
    out_gguf: Path,
    scale: float,
) -> tuple[int, str]:
    """Merge GGUF LoRA deltas into `base_shard` using parallel compute + single-pass binary splice.

    Returns `(merged_tensor_count, output_sha256_hex)`. Falls back automatically to `GGUFWriter`
    if any target tensor changes quantization type or byte size.
    """
    from gguf.constants import GGUFValueType
    from gguf.gguf_reader import GGUFReader
    from gguf.gguf_writer import GGUFWriter

    t_start = time.perf_counter()
    base = GGUFReader(str(base_shard))
    lora = GGUFReader(str(lora_gguf))

    deltas: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pending_a: dict[str, np.ndarray] = {}
    pending_b: dict[str, np.ndarray] = {}
    for t in lora.tensors:
        arr = np.array(t.data, dtype=np.float32, copy=True)
        if t.name.endswith(".lora_a"):
            key = t.name[: -len(".lora_a")]
            if key in pending_b:
                deltas[key] = (arr, pending_b.pop(key))
            else:
                pending_a[key] = arr
        elif t.name.endswith(".lora_b"):
            key = t.name[: -len(".lora_b")]
            if key in pending_a:
                deltas[key] = (pending_a.pop(key), arr)
            else:
                pending_b[key] = arr

    if not deltas:
        del lora, base
        raise RuntimeError(f"No LoRA pairs found in {lora_gguf}")
    if pending_a or pending_b:
        del lora, base
        raise RuntimeError(f"Unpaired LoRA tensors in {lora_gguf}: A={len(pending_a)}, B={len(pending_b)}")

    target_tasks: list[tuple[str, bytes, Any, tuple[int, ...], np.ndarray, np.ndarray, int]] = []
    target_meta: dict[str, tuple[Any, int]] = {}
    for t in base.tensors:
        if t.name in deltas:
            a, b = deltas[t.name]
            gguf_shape = tuple(int(x) for x in t.shape)
            np_shape = tuple(reversed(gguf_shape))
            raw_bytes = np.ascontiguousarray(np.asarray(t.data)).tobytes()
            # GGUFReader tensor.data_offset is absolute byte offset from file start.
            abs_off = int(t.data_offset)
            target_tasks.append((t.name, raw_bytes, t.tensor_type, np_shape, a, b, abs_off))
            target_meta[t.name] = (t.tensor_type, int(t.n_bytes))

    if not target_tasks:
        del lora, base
        raise RuntimeError(f"Zero tensors matched between {lora_gguf} and {base_shard}")
    if len(target_tasks) < len(deltas):
        matched_n = len(target_tasks)
        total_n = len(deltas)
        del lora, base
        raise RuntimeError(f"Partial GGUF merge: merged {matched_n}/{total_n} LoRA tensors into {base_shard}")

    t_merge0 = time.perf_counter()
    computed = _compute_merged_tensors_parallel(target_tasks, scale=scale)
    t_merge_s = time.perf_counter() - t_merge0

    can_splice = all(
        computed[name][1] == target_meta[name][0] and int(computed[name][0].nbytes) == target_meta[name][1]
        for name in computed
    )

    if out_gguf.exists():
        out_gguf.unlink()

    if status_writer:
        status_writer.update_status(
            str(STATUS_FILE),
            stage="export_adapter",
            stageIndex=4,
            stageTotal=5,
            progressPct=80,
            stageDetail="Writing merged GGUF shard",
        )

    t_write0 = time.perf_counter()
    if can_splice:
        # Release memmap handles on Windows before streaming.
        _close_gguf_reader(lora)
        _close_gguf_reader(base)
        del lora, base
        patches = [(off, q_u8.tobytes()) for (q_u8, _qtype, off) in computed.values()]
        sha256_hex = _stream_splice_gguf_with_sha256(base_shard, out_gguf, patches)
        mode_used = "binary_splice"
    else:
        arch = str(base.fields["general.architecture"].contents())
        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        w = GGUFWriter(str(out_gguf), arch)
        skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
        for key, field in base.fields.items():
            if key in skip:
                continue
            try:
                val = field.contents()
            except Exception:
                continue
            typ = field.types[0] if field.types else None
            sub_typ = field.types[1] if len(field.types) > 1 else None
            try:
                if typ == GGUFValueType.ARRAY:
                    arr_val = list(val) if not isinstance(val, str) else [val]
                    if sub_typ is not None:
                        w.add_key_value(key, arr_val, GGUFValueType.ARRAY, sub_type=sub_typ)
                    else:
                        w.add_array(key, arr_val)
                elif typ == GGUFValueType.STRING:
                    if isinstance(val, (list, tuple)):
                        w.add_array(key, [str(x) for x in val])
                    else:
                        w.add_string(key, str(val))
                elif typ == GGUFValueType.FLOAT32:
                    w.add_float32(key, float(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.FLOAT64:
                    w.add_float64(key, float(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.UINT32:
                    w.add_uint32(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.INT32:
                    w.add_int32(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.UINT64:
                    w.add_uint64(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.INT64:
                    w.add_int64(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.UINT16:
                    w.add_uint16(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.INT16:
                    w.add_int16(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.UINT8:
                    w.add_uint8(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.INT8:
                    w.add_int8(key, int(val[0] if isinstance(val, (list, tuple)) else val))
                elif typ == GGUFValueType.BOOL:
                    w.add_bool(key, bool(val[0] if isinstance(val, (list, tuple)) else val))
            except Exception:
                continue
        for t in base.tensors:
            if t.name in computed:
                q_u8, qtype, _off = computed[t.name]
                w.add_tensor(t.name, q_u8, raw_dtype=qtype)
            else:
                w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file(progress=False)
        w.close()
        _close_gguf_reader(lora)
        _close_gguf_reader(base)
        del lora, base
        sha256_hex = _compute_file_sha256(out_gguf)
        mode_used = "gguf_writer_fallback"
    t_write_s = time.perf_counter() - t_write0

    if status_writer:
        status_writer.update_status(
            str(STATUS_FILE),
            stage="export_adapter",
            stageIndex=4,
            stageTotal=5,
            progressPct=92,
            stageDetail="Creating Ollama candidate tag",
        )

    merged = len(computed)
    log(
        f"Merged {merged} LoRA tensors into {out_gguf} ({out_gguf.stat().st_size / (1024**3):.2f} GiB, "
        f"mode={mode_used}, tensor_merge_parallel={t_merge_s:.2f}s, stream_splice_and_hash={t_write_s:.2f}s, "
        f"total={time.perf_counter() - t_start:.2f}s, sha256={sha256_hex[:12]})"
    )
    return merged, sha256_hex


def merge_lora_into_gguf(
    base_shard: Path,
    lora_gguf: Path,
    out_gguf: Path,
    scale: float,
) -> int:
    """Backward-compatible wrapper returning merged tensor count."""
    merged, _sha = merge_lora_into_gguf_with_sha256(base_shard, lora_gguf, out_gguf, scale)
    return merged


def format_ollama_params(params: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for k, v in params.items():
        lines.append(f"PARAMETER {k} {v}")
    return lines


def create_ollama_via_adapter(
    base_tag: str,
    candidate_tag: str,
    adapter_gguf: Path,
    modelfile_path: Path,
    params: dict[str, Any],
) -> tuple[bool, str]:
    lines = [f"FROM {base_tag}", f"ADAPTER {adapter_gguf.as_posix()}"]
    lines.extend(format_ollama_params(params))
    modelfile_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exe = shutil.which("ollama") or "ollama"
    proc = subprocess.run(
        [exe, "create", candidate_tag, "-f", str(modelfile_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, combined


def _ollama_env_for_url(ollama_url: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if ollama_url:
        host = ollama_url.strip().rstrip("/")
        for prefix in ("http://", "https://"):
            if host.lower().startswith(prefix):
                host = host[len(prefix):]
        if host:
            env["OLLAMA_HOST"] = host
    return env


def _close_gguf_reader(reader: Any) -> None:
    """Release `np.memmap` file handles opened by `GGUFReader` on Windows."""
    if reader is None:
        return
    mm = getattr(getattr(reader, "data", None), "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass
    for t in getattr(reader, "tensors", ()) or ():
        tmm = getattr(getattr(t, "data", None), "_mmap", None)
        if tmm is not None:
            try:
                tmm.close()
            except Exception:
                pass


def _try_create_ollama_via_direct_blobs(
    merged_shard1: Path,
    extra_shards: list[Path],
    candidate_tag: str,
    params: dict[str, Any],
    ollama_url: str,
    *,
    shard1_filename: str | None = None,
    merged_sha256: str | None = None,
    state_dir: Path | None = None,
) -> tuple[bool, str]:
    """Stage merged shard directly in `OLLAMA_MODELS/blobs` and overwrite tag via `POST /api/create`."""
    models_root = _resolve_ollama_models_root()
    blobs_dir = _resolve_ollama_blobs_dir(models_root)
    if not blobs_dir.is_dir():
        return False, f"blobs_dir_missing:{blobs_dir}"

    t0 = time.perf_counter()
    old_digests = _read_ollama_manifest_digests(models_root, candidate_tag)
    sha1 = (merged_sha256 or "").strip().lower()
    if len(sha1) != 64:
        sha1 = _compute_file_sha256(merged_shard1)

    target_blob1 = blobs_dir / f"sha256-{sha1}"
    staged_new_blob1 = False
    try:
        same_dir = merged_shard1.parent.resolve() == blobs_dir.resolve()
    except OSError:
        same_dir = False

    if target_blob1.is_file() and target_blob1.stat().st_size == merged_shard1.stat().st_size:
        if same_dir and merged_shard1.resolve() != target_blob1.resolve():
            merged_shard1.unlink(missing_ok=True)
    elif same_dir:
        os.replace(merged_shard1, target_blob1)
        staged_new_blob1 = True
    else:
        tmp_blob1 = blobs_dir / f".oflo-stage-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
        try:
            shutil.copyfile(merged_shard1, tmp_blob1)
            os.replace(tmp_blob1, target_blob1)
            staged_new_blob1 = True
        except Exception as exc:
            tmp_blob1.unlink(missing_ok=True)
            return False, f"stage_blob1_failed:{type(exc).__name__}:{exc}"

    head1 = _head_ollama_blob(ollama_url, sha1)
    if head1 != 200:
        if staged_new_blob1 and f"sha256:{sha1}" not in old_digests:
            _gc_unreferenced_blobs(models_root, {f"sha256:{sha1}"})
        return False, f"head_blob1_http_{head1}"

    files_map: dict[str, str] = {shard1_filename or merged_shard1.name: f"sha256:{sha1}"}
    for extra in extra_shards:
        sha_e = _get_cached_file_sha256(extra, state_dir=state_dir)
        head_e = _head_ollama_blob(ollama_url, sha_e)
        if head_e != 200:
            target_e = blobs_dir / f"sha256-{sha_e}"
            tmp_e = blobs_dir / f".oflo-extra-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
            try:
                shutil.copyfile(extra, tmp_e)
                os.replace(tmp_e, target_e)
            except Exception as exc:
                tmp_e.unlink(missing_ok=True)
                return False, f"stage_extra_failed:{extra.name}:{type(exc).__name__}:{exc}"
            head_e = _head_ollama_blob(ollama_url, sha_e)
            if head_e != 200:
                return False, f"head_extra_http_{head_e}:{extra.name}"
        files_map[extra.name] = f"sha256:{sha_e}"

    payload = {
        "model": candidate_tag,
        "files": files_map,
        "parameters": params,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/create",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_api0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status_code = int(resp.status)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return False, f"api_create_http_{exc.code}:{err_body[:200]}"
    except Exception as exc:
        return False, f"api_create_err:{type(exc).__name__}:{exc}"
    t_api_s = time.perf_counter() - t_api0

    ok_status = False
    for line in raw.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        try:
            obj = json.loads(line_s)
        except Exception:
            continue
        if isinstance(obj, dict) and str(obj.get("status", "")).lower() == "success":
            ok_status = True
            break
    if status_code != 200 or not ok_status:
        return False, f"api_create_unexpected_status:{status_code}:{raw[:200]}"

    new_digests = _read_ollama_manifest_digests(models_root, candidate_tag)
    t_gc0 = time.perf_counter()
    removed, freed_gb = _gc_unreferenced_blobs(models_root, old_digests - new_digests)
    t_gc_s = time.perf_counter() - t_gc0
    log(
        f"Created/overwrote Ollama candidate tag via direct blob POST /api/create: {candidate_tag} "
        f"(ollama_api_create={t_api_s:.2f}s, orphan_gc={t_gc_s:.2f}s removed={removed} freed={freed_gb:.2f}GiB, "
        f"fast_path_total={time.perf_counter() - t0:.2f}s)"
    )
    return True, "ok"


def create_ollama_via_merge(
    merged_shard1: Path,
    extra_shards: list[Path],
    candidate_tag: str,
    modelfile_path: Path,
    params: dict[str, Any],
    ollama_url: str | None = None,
    *,
    shard1_filename: str | None = None,
    merged_sha256: str | None = None,
    state_dir: Path | None = None,
) -> None:
    if ollama_url and _is_loopback_url(ollama_url):
        fast_ok, fast_reason = _try_create_ollama_via_direct_blobs(
            merged_shard1,
            extra_shards,
            candidate_tag,
            params,
            ollama_url,
            shard1_filename=shard1_filename,
            merged_sha256=merged_sha256,
            state_dir=state_dir,
        )
        if fast_ok:
            return
        log(f"Direct blob POST /api/create skipped ({fast_reason}); falling back to ollama create CLI.")

    if not merged_shard1.is_file():
        raise FileNotFoundError(
            f"Merged shard missing for CLI fallback after direct blob path did not succeed: {merged_shard1}"
        )
    lines = [f"FROM {merged_shard1.as_posix()}"]
    for shard in extra_shards:
        lines.append(f"FROM {shard.as_posix()}")
    lines.extend(format_ollama_params(params))
    modelfile_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exe = shutil.which("ollama") or "ollama"
    cli_env = _ollama_env_for_url(ollama_url)
    try:
        subprocess.run(
            [exe, "rm", candidate_tag],
            env=cli_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception:
        pass
    models_root = _resolve_ollama_models_root()
    check_path = models_root if models_root.exists() else Path.home()
    free_gb = shutil.disk_usage(str(check_path)).free / (1024**3)
    if free_gb < 40.0:
        log(f"WARNING: LOW_DISK ({check_path.drive or check_path}): {free_gb:.1f} GiB free < 40.0 GiB (existing Ollama blobs left untouched).")
    need_gb = (merged_shard1.stat().st_size / (1024**3)) + 1.5
    if free_gb < need_gb:
        raise RuntimeError(
            f"Insufficient free space on {check_path.drive or check_path} for ollama create: "
            f"{free_gb:.1f} GiB free, need ~{need_gb:.1f} GiB."
        )
    log(f"Running: {exe} create {candidate_tag} -f {modelfile_path} (OLLAMA_HOST={cli_env.get('OLLAMA_HOST', 'default')})")
    proc = subprocess.run(
        [exe, "create", candidate_tag, "-f", str(modelfile_path)],
        env=cli_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ollama create {candidate_tag} failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    log(f"Created Ollama candidate tag: {candidate_tag}")


def run_dry_run(
    cfg: dict[str, Any],
    adapters_dir: Path,
    version: str | None,
    mode: str,
) -> int:
    import gguf
    import safetensors

    shards = [Path(p) for p in cfg.get("base_gguf_shards", [])]
    shard_status = [
        {"path": str(p), "exists": p.is_file(), "size_gb": round(p.stat().st_size / (1024**3), 2) if p.is_file() else 0.0}
        for p in shards
    ]
    exe = shutil.which("ollama") or "ollama"
    ollama_ver = "unknown"
    try:
        p = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
        ollama_ver = (p.stdout or p.stderr).strip()
    except Exception as exc:
        ollama_ver = f"error: {exc}"

    peft_dir = (adapters_dir / version / "peft") if version else None
    base_model_tag = str(cfg.get("base_model_tag") or cfg.get("baseModelTag") or cfg.get("ollama_live_tag") or "local-model:latest")
    base_model_digest = str(cfg.get("baseModelDigest") or cfg.get("base_model_digest") or "")
    method = str(cfg.get("method") or cfg.get("training_method") or "sft").strip().lower()
    summary = {
        "mode": "dry_run",
        "method": method,
        "export_mode": mode,
        "gguf_arch": cfg.get("gguf_arch", "qwen4exp"),
        "baseModelTag": base_model_tag,
        "baseModelDigest": base_model_digest,
        "scoped_adapters_dir": str(adapters_dir),
        "resolved_version": version,
        "peft_dir": str(peft_dir) if peft_dir else None,
        "peft_exists": bool(peft_dir and (peft_dir / "adapter_model.safetensors").is_file()),
        "adapter_gguf_target": str(adapters_dir / (version or "v1") / "adapter.gguf"),
        "ollama_base_tag": cfg.get("ollama_base_tag", f"{base_model_tag}-base"),
        "ollama_candidate_tag": cfg.get("ollama_candidate_tag", f"{base_model_tag}-candidate"),
        "ollama_version": ollama_ver,
        "base_gguf_shards": shard_status,
        "mapped_modules": sorted(HF_TO_GGUF_MAP.keys()),
        "gguf_pkg": getattr(gguf, "__version__", "installed"),
        "safetensors_pkg": getattr(safetensors, "__version__", "installed"),
        "note": cfg.get("export_note", ""),
    }
    log("DRY-RUN SUMMARY:\n" + json.dumps(summary, indent=2))
    missing_shards = [s["path"] for s in shard_status if not s["exists"]]
    if missing_shards:
        log(f"WARNING: Base GGUF shard(s) missing: {missing_shards}")
    log("Dry-run checks passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert PEFT LoRA adapter to GGUF and create Ollama candidate tag."
    )
    p.add_argument("--config", default=str(_training_dir() / "config.json"), help="Path to config.json")
    p.add_argument("--version", default=None, help="Adapter version to export (default: latest)")
    p.add_argument(
        "--mode",
        choices=["auto", "merge", "adapter"],
        default=None,
        help="Ollama export strategy (default: config export_mode, i.e. merge for Ollama 0.40.22)",
    )
    p.add_argument("--skip-ollama", action="store_true", help="Only write adapter.gguf without calling ollama create")
    p.add_argument("--candidate-tag", default=None, help="Override Ollama candidate tag (e.g. diagnostic tag)")
    p.add_argument("--ollama-url", default=None, help="Ollama API URL to verify is not llama-router")
    p.add_argument("--dry-run", action="store_true", help="Validate config, shards, and Ollama without exporting")
    return p


def main(argv: list[str] | None = None) -> int:
    global STATUS_FILE
    args = build_parser().parse_args(argv)
    cfg = load_config(Path(args.config))
    if cfg.get("status_file"):
        STATUS_FILE = Path(cfg["status_file"])
    adapters_dir = resolve_scoped_adapters_dir(cfg)
    version = resolve_version(adapters_dir, args.version)
    mode = args.mode or str(cfg.get("export_mode", "merge"))

    if args.dry_run:
        return run_dry_run(cfg, adapters_dir, version, mode)

    if not version:
        raise SystemExit(f"No adapter versions found under {adapters_dir}. Run train_lora.py first.")

    version_dir = adapters_dir / version
    peft_dir = version_dir / "peft"
    adapter_gguf = version_dir / "adapter.gguf"
    arch = str(cfg.get("gguf_arch", "qwen4exp"))
    live_tag = str(cfg.get("baseModelTag") or cfg.get("ollama_live_tag") or "local-model:latest")
    base_tag = str(cfg.get("ollama_base_tag") or f"{live_tag}-base")
    candidate_tag = str(args.candidate_tag or cfg.get("ollama_candidate_tag") or f"{live_tag}-candidate")
    params = dict(cfg.get("ollama_parameters", {"num_ctx": 262144, "temperature": 0, "num_gpu": 99}))

    if candidate_tag.strip() == live_tag.strip():
        raise SystemExit(f"Refusing to overwrite live Ollama tag {live_tag}")

    t_all0 = time.perf_counter()
    t_conv0 = time.perf_counter()
    conv = convert_peft_to_gguf(peft_dir, adapter_gguf, arch)
    t_conv_s = time.perf_counter() - t_conv0
    if len(conv) == 4:
        pairs, lora_alpha, lora_r, use_rslora = conv
    else:
        pairs, lora_alpha, lora_r = conv  # type: ignore[misc]
        use_rslora = bool(cfg.get("use_rslora", True))
    scale = compute_lora_scale(lora_alpha, lora_r, use_rslora)
    log(f"Resolved LoRA merge scale={scale:.6f} (r={lora_r}, alpha={lora_alpha}, use_rslora={use_rslora}, peft_to_gguf={t_conv_s:.2f}s)")

    if args.skip_ollama:
        log(f"--skip-ollama set; stopping after writing {adapter_gguf} ({pairs} pairs)")
        return 0

    ollama_url = args.ollama_url or (f"http://{os.environ['OLLAMA_HOST']}" if os.environ.get("OLLAMA_HOST") else "")
    if ollama_url:
        if not ollama_url.startswith("http"):
            ollama_url = f"http://{ollama_url}"
        ver = assert_not_llama_router(ollama_url)
        log(f"Verified native Ollama endpoint {ollama_url} (version={ver})")

    if mode in ("adapter", "auto"):
        ok, output = create_ollama_via_adapter(
            base_tag=base_tag,
            candidate_tag=candidate_tag,
            adapter_gguf=adapter_gguf,
            modelfile_path=version_dir / "Modelfile.adapter",
            params=params,
        )
        if ok:
            log(f"Created Ollama candidate tag via ADAPTER: {candidate_tag}")
            return 0
        if mode == "adapter":
            raise RuntimeError(f"Ollama ADAPTER creation failed: {output}")
        log(f"Ollama ADAPTER rejected ({output}); falling back to qwen4exp GGUF merge.")

    shards = [Path(p) for p in cfg.get("base_gguf_shards", [])]
    if not shards or not shards[0].is_file():
        raise FileNotFoundError(f"Base GGUF shard 1 missing: {shards[0] if shards else '<unset>'}")
    for extra in shards[1:]:
        if not extra.is_file():
            raise FileNotFoundError(f"Base GGUF shard missing: {extra}")

    # Stage merged shard directly inside local OLLAMA_MODELS/blobs when --ollama-url is loopback
    # so `os.replace` promotes it to `sha256-<digest>` in 0.001s with zero cross-drive copy.
    blobs_dir = _resolve_ollama_blobs_dir()
    stage_in_blobs = bool(ollama_url and _is_loopback_url(ollama_url) and blobs_dir.is_dir())
    if stage_in_blobs:
        merged_shard1 = blobs_dir / f".oflo-merge-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
    else:
        merged_shard1 = version_dir / shards[0].name
    state_dir = STATUS_FILE.parent if STATUS_FILE else (_training_dir() / "state")
    try:
        if stage_in_blobs:
            _merged_cnt, merged_sha256 = merge_lora_into_gguf_with_sha256(
                shards[0], adapter_gguf, merged_shard1, scale=scale
            )
            create_ollama_via_merge(
                merged_shard1=merged_shard1,
                extra_shards=shards[1:],
                candidate_tag=candidate_tag,
                modelfile_path=version_dir / "Modelfile",
                params=params,
                ollama_url=ollama_url,
                shard1_filename=shards[0].name,
                merged_sha256=merged_sha256,
                state_dir=state_dir,
            )
        else:
            merge_lora_into_gguf(shards[0], adapter_gguf, merged_shard1, scale=scale)
            create_ollama_via_merge(
                merged_shard1=merged_shard1,
                extra_shards=shards[1:],
                candidate_tag=candidate_tag,
                modelfile_path=version_dir / "Modelfile",
                params=params,
                ollama_url=ollama_url,
            )
        log(f"export_adapter total_sec={time.perf_counter() - t_all0:.2f}s (candidate={candidate_tag})")
    finally:
        merged_shard1.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
