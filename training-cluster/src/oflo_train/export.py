"""Canonical PEFT gather, streaming BF16 merge, GGUF export, and Ollama 0.40.22+ registration.

Key guarantees:
  1. Canonical unprefixed PEFT export: strips pipeline/stage/DDP wrapper prefixes
     so the emitted ``adapter_model.safetensors`` + ``adapter_config.json`` reload
     cleanly in vanilla ``peft.PeftModel.from_pretrained`` with zero missing or
     unexpected keys.
  2. Streaming layer-by-layer BF16 merge: iterates base model safetensors shards
     tensor-by-tensor (never loading the full FP32 base model into memory at once)
     and refuses partial merges if any LoRA pair fails to match.
  3. GGUF conversion via ``convert_hf_to_gguf.py``.
  4. Ollama 0.40.22+ registration: uses ``FROM <merged.gguf>`` (never the removed
     ``ADAPTER`` Modelfile directive) and explicitly rejects ``-llama-router``
     endpoints via ``GET /api/version``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


class LlamaRouterExportError(RuntimeError):
    """Raised when Ollama export is pointed at a ``-llama-router`` endpoint."""


@dataclasses.dataclass
class ExportResult:
    format: str
    peft_dir: Path
    merged_dir: Optional[Path] = None
    gguf_path: Optional[Path] = None
    ollama_tag: Optional[str] = None
    lora_pairs_merged: int = 0
    skipped_routed_pairs: int = 0
    verified_reload: bool = False


# ---------------------------------------------------------------------------
# Canonical PEFT Key Normalization, Gather & Reload Verification
# ---------------------------------------------------------------------------

_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:(?:_orig_mod|module|stage_module|stage|model_stage|wrapped)\.|stages\.\d+\.)+"
)
_LORA_KEY_RE = re.compile(r"^(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$")


def compute_lora_scale(lora_alpha: float, lora_r: int, use_rslora: bool) -> float:
    r = max(1, int(lora_r))
    return float(lora_alpha) / (math.sqrt(r) if use_rslora else float(r))


def canonicalize_peft_key(key: str) -> Optional[str]:
    """Normalize any stage/wrapper-prefixed LoRA key to canonical PEFT format.

    Canonical PEFT ``adapter_model.safetensors`` format is:
      ``base_model.model.<module_path>.lora_A.weight``
      ``base_model.model.<module_path>.lora_B.weight``
    Returns ``None`` for non-LoRA keys.
    """
    k = key.strip()
    if "lora_" not in k:
        return None
    # Remove leading wrapper prefixes (DDP / compile / stage wrapper)
    k = _WRAPPER_PREFIX_RE.sub("", k)
    # Strip existing base_model.model. prefix so we can re-apply cleanly once
    while k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    k = _WRAPPER_PREFIX_RE.sub("", k)
    m = _LORA_KEY_RE.match(k)
    if not m:
        return None
    mod_path, which = m.group(1), m.group(2)
    return f"base_model.model.{mod_path}.{which}.weight"


def gather_peft_state_dict(
    stage_state_dicts: Sequence[Mapping[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Merge and canonicalize LoRA tensors from one or more pipeline stages."""
    gathered: Dict[str, torch.Tensor] = {}
    for sd in stage_state_dicts:
        for raw_key, tensor in sd.items():
            canon = canonicalize_peft_key(raw_key)
            if canon is None:
                continue
            if canon in gathered:
                # Tied or duplicate key check: ensure identical shape
                if tuple(gathered[canon].shape) != tuple(tensor.shape):
                    raise RuntimeError(
                        f"Conflicting LoRA tensor shape for {canon}: "
                        f"{tuple(gathered[canon].shape)} vs {tuple(tensor.shape)}"
                    )
            gathered[canon] = tensor.detach().cpu().contiguous()
    if not gathered:
        raise RuntimeError("No LoRA tensors found to gather into canonical PEFT adapter.")
    # Verify every lora_A has a matching lora_B
    a_bases = {k[: -len(".lora_A.weight")] for k in gathered if k.endswith(".lora_A.weight")}
    b_bases = {k[: -len(".lora_B.weight")] for k in gathered if k.endswith(".lora_B.weight")}
    unpaired = (a_bases ^ b_bases)
    if unpaired:
        raise RuntimeError(f"Unpaired LoRA tensors found during PEFT gather: {sorted(unpaired)[:5]}")
    return gathered


def save_canonical_peft_adapter(
    stage_state_dicts: Sequence[Mapping[str, torch.Tensor]],
    adapter_config: Mapping[str, Any],
    output_dir: Path | str,
) -> Path:
    """Write canonical ``adapter_model.safetensors`` and ``adapter_config.json``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gathered = gather_peft_state_dict(stage_state_dicts)
    save_file(gathered, str(out / "adapter_model.safetensors"))

    cfg = dict(adapter_config)
    cfg.setdefault("peft_type", "LORA")
    cfg.setdefault("task_type", "CAUSAL_LM")
    cfg.setdefault("inference_mode", True)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out


def verify_peft_reload(base_model: torch.nn.Module, adapter_dir: Path | str) -> Tuple[int, float]:
    """Reload ``adapter_dir`` onto ``base_model`` using vanilla ``peft`` and verify exact match.

    Returns ``(loaded_lora_tensor_count, max_abs_diff)``.
    """
    from peft import PeftModel

    ad = Path(adapter_dir)
    st_path = ad / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing PEFT adapter weights: {st_path}")
    saved = load_file(str(st_path))

    peft_model = PeftModel.from_pretrained(base_model, str(ad), is_trainable=False)
    live_sd = peft_model.state_dict()

    # Map canonical keys (without .default.) to live PeftModel keys (with .default.)
    live_by_canon: Dict[str, torch.Tensor] = {}
    for k, v in live_sd.items():
        ck = canonicalize_peft_key(k)
        if ck is not None:
            live_by_canon[ck] = v.detach().cpu()

    missing = [k for k in saved if k not in live_by_canon]
    if missing:
        raise RuntimeError(f"PEFT reload verification failed; missing keys in PeftModel: {missing[:5]}")

    max_diff = 0.0
    for k, expected in saved.items():
        actual = live_by_canon[k]
        if tuple(actual.shape) != tuple(expected.shape):
            raise RuntimeError(
                f"PEFT reload shape mismatch for {k}: {tuple(actual.shape)} vs {tuple(expected.shape)}"
            )
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"PEFT reload encountered non-finite values in {k}")
        diff = float((actual.float() - expected.float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    if max_diff > 1e-5:
        raise RuntimeError(f"PEFT reload tensor mismatch max_abs_diff={max_diff:.6e}")
    return len(saved), max_diff


# ---------------------------------------------------------------------------
# Streaming Layer-by-Layer BF16 Merge
# ---------------------------------------------------------------------------


def _parse_lora_base_tensor_pairs(
    adapter_dir: Path,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], float]:
    st_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing adapter weights: {st_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter config: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    r = int(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 32.0))
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = compute_lora_scale(alpha, r, use_rslora)

    raw = load_file(str(st_path))
    buckets: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, val in raw.items():
        canon = canonicalize_peft_key(key)
        if canon is None:
            continue
        if canon.endswith(".lora_A.weight"):
            base = canon[len("base_model.model.") : -len(".lora_A.weight")] + ".weight"
            buckets.setdefault(base, {})["A"] = val
        elif canon.endswith(".lora_B.weight"):
            base = canon[len("base_model.model.") : -len(".lora_B.weight")] + ".weight"
            buckets.setdefault(base, {})["B"] = val

    pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for base_name, ab in buckets.items():
        if "A" not in ab or "B" not in ab:
            raise RuntimeError(f"Incomplete LoRA pair for {base_name}")
        pairs[base_name] = (ab["A"], ab["B"])
    if not pairs:
        raise RuntimeError(f"No LoRA pairs discovered in {st_path}")
    return pairs, scale


def _discover_base_shards(base_model_dir: Path) -> Tuple[List[Path], Optional[Path]]:
    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8-sig"))
        weight_map = idx.get("weight_map") or {}
        shard_names = sorted(set(weight_map.values()))
        shards = [base_model_dir / name for name in shard_names]
        for s in shards:
            if not s.is_file():
                raise FileNotFoundError(f"Missing base model shard referenced by index: {s}")
        return shards, index_path
    single = base_model_dir / "model.safetensors"
    if single.is_file():
        return [single], None
    found = sorted(base_model_dir.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(f"No .safetensors files found in base model directory {base_model_dir}")
    return found, None


def streaming_merge_bf16(
    base_model_dir: Path | str,
    adapter_dir: Path | str,
    output_dir: Path | str,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Path, int]:
    """Merge PEFT LoRA adapter into HF base safetensors shard-by-shard in BF16.

    Streams one safetensors shard at a time (and merges tensor-by-tensor) so peak
    RAM is bounded by a single shard rather than the entire model.
    Returns ``(output_dir, merged_pair_count)``.
    """
    base_dir = Path(base_model_dir)
    ad_dir = Path(adapter_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, scale = _parse_lora_base_tensor_pairs(ad_dir)
    shards, index_path = _discover_base_shards(base_dir)

    matched: set[str] = set()
    for shard in shards:
        merged_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as reader:
            metadata = reader.metadata() or {}
            for name in reader.keys():
                tensor = reader.get_tensor(name)
                # Match exact name or model.<name> / stripped model. prefix
                pair_key: Optional[str] = None
                if name in pairs:
                    pair_key = name
                elif f"model.{name}" in pairs:
                    pair_key = f"model.{name}"
                elif name.startswith("model.") and name[len("model.") :] in pairs:
                    pair_key = name[len("model.") :]

                if pair_key is not None:
                    a_t, b_t = pairs[pair_key]
                    delta = torch.matmul(b_t.to(torch.float32), a_t.to(torch.float32))
                    if tuple(delta.shape) != tuple(tensor.shape):
                        raise RuntimeError(
                            f"LoRA merge shape mismatch for {name}: "
                            f"base={tuple(tensor.shape)}, delta={tuple(delta.shape)}"
                        )
                    merged = (tensor.to(torch.float32) + scale * delta).to(target_dtype).contiguous()
                    merged_tensors[name] = merged
                    matched.add(pair_key)
                    del delta, tensor
                else:
                    if tensor.is_floating_point():
                        merged_tensors[name] = tensor.to(target_dtype).contiguous()
                    else:
                        merged_tensors[name] = tensor.contiguous()
                    del tensor
        save_file(merged_tensors, str(out_dir / shard.name), metadata=dict(metadata) if metadata else None)
        del merged_tensors

    unmatched = set(pairs.keys()) - matched
    if unmatched:
        raise RuntimeError(
            f"Refusing partial BF16 merge: {len(unmatched)} LoRA pairs did not match base shards "
            f"(sample: {sorted(unmatched)[:5]})"
        )

    # Copy config, index, and tokenizer artifacts alongside merged shards
    for fname in (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
    ):
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    if index_path is not None and not (out_dir / index_path.name).is_file():
        shutil.copy2(index_path, out_dir / index_path.name)

    return out_dir, len(matched)


# ---------------------------------------------------------------------------
# GGUF Conversion (convert_hf_to_gguf.py)
# ---------------------------------------------------------------------------


def find_convert_hf_to_gguf(explicit_path: Optional[Path | str] = None) -> Path:
    """Locate ``convert_hf_to_gguf.py`` from explicit flag, env, or standard paths."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("OFLO_CONVERT_HF_TO_GGUF", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("/opt/oflo/convert_hf_to_gguf.py"),
            Path("/usr/local/bin/convert_hf_to_gguf.py"),
            Path(__file__).resolve().parents[2] / "vendor" / "convert_hf_to_gguf.py",
        ]
    )
    which_hit = shutil.which("convert_hf_to_gguf.py")
    if which_hit:
        candidates.append(Path(which_hit))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate convert_hf_to_gguf.py. Pass --convert-script or set OFLO_CONVERT_HF_TO_GGUF."
    )


def convert_hf_to_gguf(
    merged_hf_dir: Path | str,
    out_gguf: Path | str,
    *,
    outtype: str = "bf16",
    convert_script: Optional[Path | str] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Path:
    """Invoke ``convert_hf_to_gguf.py`` on a merged HF directory."""
    script = find_convert_hf_to_gguf(convert_script)
    out_path = Path(out_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        str(Path(merged_hf_dir)),
        "--outfile",
        str(out_path),
        "--outtype",
        str(outtype),
    ]
    run_fn = runner or subprocess.run
    proc = run_fn(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        raise RuntimeError(f"convert_hf_to_gguf.py failed (rc={proc.returncode}): {detail[:400]}")
    return out_path


# ---------------------------------------------------------------------------
# Ollama 0.40.22+ Registration (FROM <merged.gguf>, rejecting -llama-router)
# ---------------------------------------------------------------------------


def assert_not_llama_router(
    ollama_url: str,
    *,
    timeout: float = 10.0,
    opener: Optional[Callable[..., Any]] = None,
) -> str:
    """Verify ``ollama_url`` is a genuine Ollama daemon and NOT ``-llama-router``."""
    base = ollama_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    url = f"{base}/api/version"
    open_fn = opener or urllib.request.urlopen
    with open_fn(url, timeout=timeout) as resp:
        raw = resp.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig")
        data = json.loads(raw)
    ver = str(data.get("version") or "")
    if ver.lower().endswith("-llama-router") or "llama-router" in ver.lower():
        raise LlamaRouterExportError(
            f"Refusing Ollama export against llama-router endpoint ({url} returned version={ver!r}). "
            "Point --ollama-url to native Ollama (e.g. http://127.0.0.1:11434)."
        )
    return ver


def build_ollama_modelfile(
    merged_gguf: Path | str,
    *,
    parameters: Optional[Mapping[str, Any]] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Build an Ollama 0.40.22+-compatible Modelfile using ``FROM <merged.gguf>``."""
    gguf_path = Path(merged_gguf)
    lines = [f"FROM {gguf_path.as_posix()}"]
    if system_prompt:
        escaped = system_prompt.replace('"""', r'\"\"\"')
        lines.append(f'SYSTEM """{escaped}"""')
    for k, v in (parameters or {}).items():
        lines.append(f"PARAMETER {k} {v}")
    return "\n".join(lines) + "\n"


def _ollama_env_for_url(ollama_url: Optional[str]) -> Dict[str, str]:
    env = dict(os.environ)
    if ollama_url:
        host = ollama_url.strip().rstrip("/")
        for prefix in ("http://", "https://"):
            if host.lower().startswith(prefix):
                host = host[len(prefix) :]
        if host:
            env["OLLAMA_HOST"] = host
    return env


def register_ollama_model(
    merged_gguf: Path | str,
    model_tag: str,
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    modelfile_dir: Optional[Path | str] = None,
    parameters: Optional[Mapping[str, Any]] = None,
    system_prompt: Optional[str] = None,
    live_tag: Optional[str] = None,
    opener: Optional[Callable[..., Any]] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Path:
    """Register ``merged_gguf`` in native Ollama via ``FROM <merged.gguf>``."""
    tag = model_tag.strip()
    if not tag:
        raise ValueError("model_tag must be non-empty")
    if live_tag and tag == live_tag.strip():
        raise RuntimeError(f"Refusing to overwrite live Ollama tag {live_tag!r}")

    assert_not_llama_router(ollama_url, opener=opener)

    gguf_path = Path(merged_gguf)
    mf_dir = Path(modelfile_dir) if modelfile_dir else gguf_path.parent
    mf_dir.mkdir(parents=True, exist_ok=True)
    mf_path = mf_dir / "Modelfile"
    mf_content = build_ollama_modelfile(gguf_path, parameters=parameters, system_prompt=system_prompt)
    mf_path.write_text(mf_content, encoding="utf-8")

    exe = shutil.which("ollama") or "ollama"
    run_fn = runner or subprocess.run
    proc = run_fn(
        [exe, "create", tag, "-f", str(mf_path)],
        env=_ollama_env_for_url(ollama_url),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        raise RuntimeError(f"ollama create {tag} failed (rc={proc.returncode}): {detail[:400]}")
    return mf_path


# ---------------------------------------------------------------------------
# Native Standalone GGUF LoRA Adapter Export (Phase 1 Strata llama-server Ready)
# ---------------------------------------------------------------------------

_INTERLEAVED_ROPE_ARCH_NAMES = frozenset({"LLAMA", "LLAMA4", "DEEPSEEK2"})

_DENSE_MLP_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(?:mlp|feed_forward)\.(gate_proj|up_proj|down_proj|w1|w2|w3)$"
)
_SHARED_EXP_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(?:mlp|feed_forward)\.shared_experts?\.(gate_proj|up_proj|down_proj|w1|w2|w3)$"
)
_ROUTED_EXP_RE = re.compile(r"\.experts(?:\.|$)")


def _effective_text_cfg_dict(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, Mapping) else cfg


def _resolve_gguf_arch(cfg: Mapping[str, Any]) -> Any:
    import gguf

    tcfg = _effective_text_cfg_dict(cfg)
    model_type = str(tcfg.get("model_type") or cfg.get("model_type") or "llama").lower().strip()
    alias_map = {
        "mixtral": "LLAMA",
        "mistral": "LLAMA",
        "llama": "LLAMA",
        "llama4": "LLAMA4",
        "llama4_text": "LLAMA4",
        "deepseek_v2": "DEEPSEEK2",
        "deepseek_v3": "DEEPSEEK2",
        "deepseek_v4": "DEEPSEEK2",
        "qwen2": "QWEN2",
        "qwen2_moe": "QWEN2MOE",
        "qwen3": "QWEN3",
        "qwen3_moe": "QWEN3MOE",
        "glm4": "GLM4",
        "glm4_moe": "GLM4_MOE",
        "gpt_oss": "GPT_OSS",
        "olmoe": "OLMOE",
    }
    enum_name = alias_map.get(model_type)
    if enum_name and hasattr(gguf.MODEL_ARCH, enum_name):
        return getattr(gguf.MODEL_ARCH, enum_name)
    norm_type = model_type.replace("-", "_")
    for arch_enum, arch_str in gguf.MODEL_ARCH_NAMES.items():
        if str(arch_str).lower().replace("-", "_") == norm_type:
            return arch_enum
    return gguf.MODEL_ARCH.LLAMA


def _map_hf_base_key_to_gguf(base_key: str, tmap: Any) -> Optional[str]:
    candidates = [base_key]
    if base_key.startswith("model."):
        candidates.append(base_key[len("model.") :])
    else:
        candidates.append(f"model.{base_key}")
    for cand in candidates:
        mapped = tmap.get_name(cand)
        if mapped:
            return str(mapped)

    # Structural regex fallback for Qwen3MoE / DeepSeek dense prefix & shared_expert(s)
    m_sh = _SHARED_EXP_RE.match(base_key)
    if m_sh:
        l_idx, proj = m_sh.group(1), m_sh.group(2)
        kind = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}[proj]
        return f"blk.{l_idx}.ffn_{kind}_shexp"
    m_dn = _DENSE_MLP_RE.match(base_key)
    if m_dn:
        l_idx, proj = m_dn.group(1), m_dn.group(2)
        kind = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}[proj]
        return f"blk.{l_idx}.ffn_{kind}"
    return None


def _permute_rope_lora_b(
    w_b: torch.Tensor,
    *,
    gguf_base: str,
    arch_name: str,
    tcfg: Mapping[str, Any],
) -> torch.Tensor:
    """Apply HF -> GGML interleaved RoPE head-row permutation on `attn_q`/`attn_k` `lora_B`."""
    if arch_name not in _INTERLEAVED_ROPE_ARCH_NAMES:
        return w_b
    out_dim, r = int(w_b.shape[0]), int(w_b.shape[1])
    n_heads = int(tcfg.get("num_attention_heads") or 0)
    n_kv = int(tcfg.get("num_key_value_heads") or n_heads)

    # DeepSeek-V2/V3/V4 MLA: permute ONLY trailing qk_rope_head_dim slice!
    if arch_name == "DEEPSEEK2":
        rope_dim = int(tcfg.get("qk_rope_head_dim") or 0)
        nope_dim = int(tcfg.get("qk_nope_head_dim") or 0)
        kv_rank = int(tcfg.get("kv_lora_rank") or 0)
        if rope_dim > 0 and (rope_dim % 2 == 0):
            if gguf_base.endswith(".attn_q_b") and n_heads > 0 and out_dim == n_heads * (nope_dim + rope_dim):
                view = w_b.clone().view(n_heads, nope_dim + rope_dim, r)
                rope_sl = view[:, nope_dim:, :]
                view[:, nope_dim:, :] = (
                    rope_sl.view(n_heads, 2, rope_dim // 2, r).transpose(1, 2).reshape(n_heads, rope_dim, r)
                )
                return view.reshape(out_dim, r)
            if gguf_base.endswith(".attn_kv_a_mqa") and out_dim == kv_rank + rope_dim:
                out = w_b.clone()
                rope_sl = out[kv_rank:, :]
                out[kv_rank:, :] = (
                    rope_sl.view(2, rope_dim // 2, r).transpose(0, 1).reshape(rope_dim, r)
                )
                return out
        return w_b

    # Standard Llama / Mixtral / Llama4 interleaved RoPE on attn_q / attn_k
    if gguf_base.endswith(".attn_q") and n_heads > 0 and out_dim % (2 * n_heads) == 0:
        head_dim = out_dim // n_heads
        return w_b.view(n_heads, 2, head_dim // 2, r).transpose(1, 2).contiguous().reshape(out_dim, r)
    if gguf_base.endswith(".attn_k") and n_kv > 0 and out_dim % (2 * n_kv) == 0:
        head_dim = out_dim // n_kv
        return w_b.view(n_kv, 2, head_dim // 2, r).transpose(1, 2).contiguous().reshape(out_dim, r)
    return w_b


def verify_gguf_lora_adapter(gguf_path: Path | str) -> Dict[str, Any]:
    """Validate GGUF LoRA metadata, paired F16 tensors, and finite stats (Windows-safe mmap close)."""
    import gguf

    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF LoRA file not found: {path}")

    reader: Any = None
    try:
        reader = gguf.GGUFReader(str(path))
        kv_map: Dict[str, Any] = {}
        for k, field in reader.fields.items():
            try:
                if field.types and field.types[0] == gguf.GGUFValueType.STRING:
                    kv_map[k] = bytes(field.parts[field.data[0]]).decode("utf-8", errors="replace")
                elif field.data:
                    kv_map[k] = field.parts[field.data[0]][0].item()
            except Exception:
                pass

        if kv_map.get("general.type") != "adapter":
            raise ValueError(f"Expected general.type='adapter', got {kv_map.get('general.type')!r}")
        if kv_map.get(gguf.Keys.Adapter.TYPE) != "lora":
            raise ValueError(f"Expected adapter.type='lora', got {kv_map.get(gguf.Keys.Adapter.TYPE)!r}")
        alpha_val = float(kv_map.get(gguf.Keys.Adapter.LORA_ALPHA, float("nan")))
        if not math.isfinite(alpha_val) or alpha_val <= 0.0:
            raise ValueError(f"Invalid adapter.lora.alpha={alpha_val}")

        lora_a_bases: set[str] = set()
        lora_b_bases: set[str] = set()
        tensor_count = 0
        for t in reader.tensors:
            tensor_count += 1
            tname = str(t.name)
            if tname.endswith(".lora_a"):
                lora_a_bases.add(tname[: -len(".lora_a")])
            elif tname.endswith(".lora_b"):
                lora_b_bases.add(tname[: -len(".lora_b")])
            else:
                raise ValueError(f"Unexpected tensor name in GGUF LoRA: {tname!r}")
            if t.tensor_type != gguf.GGMLQuantizationType.F16:
                raise ValueError(f"Expected F16 tensor type for {tname}, got {t.tensor_type}")
            arr = np.asarray(t.data, dtype=np.float16)
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in GGUF LoRA tensor {tname}")

        if not lora_a_bases or lora_a_bases != lora_b_bases:
            raise ValueError(
                f"Unpaired or empty GGUF LoRA tensors: a={len(lora_a_bases)}, b={len(lora_b_bases)}"
            )

        return {
            "ok": True,
            "path": str(path),
            "architecture": kv_map.get("general.architecture", "unknown"),
            "alpha": alpha_val,
            "pair_count": len(lora_a_bases),
            "tensor_count": tensor_count,
        }
    finally:
        # Critical on Windows: release numpy.memmap handle BEFORE os.replace() to prevent [WinError 32]!
        if reader is not None:
            try:
                data_arr = getattr(reader, "data", None)
                mm = getattr(data_arr, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:
                pass
            del reader


def export_peft_to_gguf_lora(
    *,
    base_model_dir: Path | str | None,
    adapter_dir: Path | str,
    out_gguf: Path | str,
    base_config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, int, int]:
    """Export canonical PEFT adapter directly to standalone verified F16 GGUF LoRA for llama-server."""
    import gguf

    ad_dir = Path(adapter_dir)
    ad_weights_path = ad_dir / "adapter_model.safetensors"
    ad_cfg_path = ad_dir / "adapter_config.json"
    if not ad_weights_path.is_file() or not ad_cfg_path.is_file():
        raise FileNotFoundError(
            f"Adapter directory {ad_dir} missing adapter_model.safetensors or adapter_config.json"
        )

    ad_cfg = json.loads(ad_cfg_path.read_text(encoding="utf-8"))
    lora_r = max(1, int(ad_cfg.get("r", 16)))
    lora_alpha = float(ad_cfg.get("lora_alpha", 32.0))
    use_rslora = bool(ad_cfg.get("use_rslora", False))
    # llama.cpp multiplies by (adapter.lora.alpha / r), so rsLoRA needs alpha * sqrt(r) -> (alpha*sqrt(r))/r = alpha/sqrt(r)
    effective_alpha = lora_alpha * math.sqrt(lora_r) if use_rslora else lora_alpha

    cfg_dict: Mapping[str, Any]
    if base_config is not None:
        cfg_dict = base_config
    elif base_model_dir is not None and (Path(base_model_dir) / "config.json").is_file():
        cfg_dict = json.loads((Path(base_model_dir) / "config.json").read_text(encoding="utf-8"))
    else:
        cfg_dict = {"model_type": "llama", "num_hidden_layers": 128}

    tcfg = _effective_text_cfg_dict(cfg_dict)
    arch_enum = _resolve_gguf_arch(cfg_dict)
    arch_name = arch_enum.name
    arch_str = str(gguf.MODEL_ARCH_NAMES[arch_enum])
    num_layers = int(tcfg.get("num_hidden_layers") or tcfg.get("n_layer") or 128)
    tmap = gguf.get_tensor_name_map(arch_enum, num_layers)

    raw_sd = load_file(str(ad_weights_path), device="cpu")
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in raw_sd.items():
        ck = canonicalize_peft_key(k) or k
        clean = ck
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        if clean.endswith(".lora_A.weight"):
            base = clean[: -len(".lora_A.weight")]
            pairs.setdefault(base, {})["A"] = v.detach().to(device="cpu", dtype=torch.float32)
        elif clean.endswith(".lora_B.weight"):
            base = clean[: -len(".lora_B.weight")]
            pairs.setdefault(base, {})["B"] = v.detach().to(device="cpu", dtype=torch.float32)

    out_path = Path(out_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gguf.tmp")

    writer = gguf.GGUFWriter(str(tmp_path), arch=arch_str)
    writer.add_type("adapter")
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(effective_alpha))
    writer.add_string("general.name", str(ad_cfg.get("base_model_name_or_path") or "oflo-strata-lora"))

    exported_pairs = 0
    skipped_routed = 0
    for base_key in sorted(pairs.keys()):
        pair = pairs[base_key]
        if "A" not in pair or "B" not in pair:
            continue
        if _ROUTED_EXP_RE.search(base_key):
            # llama-server 2D LoRA loader cannot bind 3D ffn_*_exps.weight directly; kept in safetensors
            skipped_routed += 1
            continue

        gguf_base = _map_hf_base_key_to_gguf(base_key, tmap)
        if gguf_base is None:
            continue

        w_a = pair["A"]
        w_b = _permute_rope_lora_b(
            pair["B"],
            gguf_base=gguf_base,
            arch_name=arch_name,
            tcfg=tcfg,
        )
        # Explicit float16 cast + raw_dtype=None (GGUFWriter raw_dtype=F16 does NOT cast float32!)
        arr_a = np.ascontiguousarray(w_a.numpy().astype(np.float16))
        arr_b = np.ascontiguousarray(w_b.numpy().astype(np.float16))
        writer.add_tensor(f"{gguf_base}.weight.lora_a", arr_a, raw_dtype=None)
        writer.add_tensor(f"{gguf_base}.weight.lora_b", arr_b, raw_dtype=None)
        exported_pairs += 1

    if exported_pairs == 0:
        writer.close()
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"No 2D LoRA pairs matched GGUF architecture '{arch_str}' in {ad_dir} "
            f"(skipped_routed={skipped_routed})."
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with tmp_path.open("r+b") as fh:
        os.fsync(fh.fileno())

    verify_gguf_lora_adapter(tmp_path)
    os.replace(str(tmp_path), str(out_path))
    return out_path, exported_pairs, skipped_routed


def export_pipeline(
    *,
    base_model_dir: Path | str,
    adapter_dir: Path | str,
    output_dir: Path | str,
    fmt: str = "gguf",
    quant: str = "bf16",
    ollama_tag: Optional[str] = None,
    ollama_url: str = "http://127.0.0.1:11434",
    convert_script: Optional[Path | str] = None,
    ollama_parameters: Optional[Mapping[str, Any]] = None,
) -> ExportResult:
    """End-to-end export: canonical PEFT -> standalone gguf_lora OR streaming BF16 merge -> GGUF -> Ollama."""
    fmt_l = fmt.strip().lower()
    if fmt_l not in ("peft", "gguf_lora", "merged_bf16", "gguf", "ollama"):
        raise ValueError(f"Unsupported export format {fmt!r}")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ad_dir = Path(adapter_dir)

    if fmt_l == "peft":
        return ExportResult(format="peft", peft_dir=ad_dir)

    if fmt_l == "gguf_lora":
        gguf_lora_path, pairs_exported, skipped_routed = export_peft_to_gguf_lora(
            base_model_dir=base_model_dir,
            adapter_dir=ad_dir,
            out_gguf=out_root / "adapter-lora-f16.gguf",
        )
        return ExportResult(
            format="gguf_lora",
            peft_dir=ad_dir,
            gguf_path=gguf_lora_path,
            lora_pairs_merged=pairs_exported,
            skipped_routed_pairs=skipped_routed,
            verified_reload=True,
        )

    merged_dir, merged_count = streaming_merge_bf16(
        base_model_dir=base_model_dir,
        adapter_dir=ad_dir,
        output_dir=out_root / "merged_bf16",
    )
    if fmt_l == "merged_bf16":
        return ExportResult(
            format="merged_bf16",
            peft_dir=ad_dir,
            merged_dir=merged_dir,
            lora_pairs_merged=merged_count,
        )

    gguf_path = convert_hf_to_gguf(
        merged_hf_dir=merged_dir,
        out_gguf=out_root / f"merged-{quant}.gguf",
        outtype=quant,
        convert_script=convert_script,
    )
    if fmt_l == "gguf":
        return ExportResult(
            format="gguf",
            peft_dir=ad_dir,
            merged_dir=merged_dir,
            gguf_path=gguf_path,
            lora_pairs_merged=merged_count,
        )

    if not ollama_tag:
        raise ValueError("--ollama-tag is required when --format ollama is selected")
    register_ollama_model(
        merged_gguf=gguf_path,
        model_tag=ollama_tag,
        ollama_url=ollama_url,
        modelfile_dir=out_root,
        parameters=ollama_parameters,
    )
    return ExportResult(
        format="ollama",
        peft_dir=ad_dir,
        merged_dir=merged_dir,
        gguf_path=gguf_path,
        ollama_tag=ollama_tag,
        lora_pairs_merged=merged_count,
    )
