"""Zero-monkey-patch HuggingFace meta-skeleton inspector and ModelParityDigest hasher."""

from __future__ import annotations

import hashlib
import inspect
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from oflo_train.schemas import LoraConfigSpec, ModelParityDigest

_CACHE_KWARG_CANDIDATES = ("cache", "past_key_value", "past_key_values", "layer_past")
_KNOWN_BACKBONE_LAYOUTS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("model", "layers", ("embed_tokens",), ("norm", "final_layernorm")),
    ("transformer", "h", ("wte", "word_embeddings"), ("ln_f", "norm_f")),
    ("gpt_neox", "layers", ("embed_in",), ("final_layer_norm",)),
)
_POS_EMBED_CANDIDATES = ("wpe", "embed_positions")
_EMB_DROPOUT_CANDIDATES = ("drop", "emb_dropout")
_LM_HEAD_CANDIDATES = ("lm_head", "embed_out", "output")
_ROTARY_CANDIDATES = ("rotary_emb", "rotary_emb_local")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "added_tokens.json",
)


@dataclass(frozen=True)
class LayerCallSpec:
    """Introspected decoder-layer forward contract (zero monkey-patching)."""

    cache_kwarg: str | None
    accepts_position_embeddings: bool
    accepts_position_ids: bool
    accepts_cache_position: bool
    accepts_use_cache: bool
    accepts_attention_mask: bool
    accepts_kwargs: bool
    hybrid_layer_types: tuple[str, ...] | None = None
    uses_sliding_window: bool = False


@dataclass
class ModelArchitectureSpec:
    """Complete zero-monkey-patch structural specification of an HF CausalLM."""

    model_id_or_path: str
    model_type: str
    arch_class: str
    backbone_attr: str
    layers_attr: str
    embed_attr: str
    pos_embed_attr: str | None
    emb_dropout_attr: str | None
    norm_attr: str | None
    rotary_attrs: tuple[str, ...]
    lm_head_attr: str
    embed_scale: float | None
    logit_softcap: float | None
    num_layers: int
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    is_moe: bool
    hybrid_layer_types: tuple[str, ...] | None
    layer_call_spec: LayerCallSpec
    embed_param_count: int
    lm_head_param_count: int
    norm_param_count: int
    per_layer_param_counts: list[int]
    total_param_count: int
    linear_target_modules: list[str]
    config: PretrainedConfig
    safetensors_weight_map: dict[str, str] = field(default_factory=dict)
    model_dir: Path | None = None

    @property
    def backbone_prefix(self) -> str:
        return f"{self.backbone_attr}."

    @property
    def layers_prefix(self) -> str:
        return f"{self.backbone_attr}.{self.layers_attr}"

    @property
    def embed_weight_key(self) -> str:
        return f"{self.backbone_attr}.{self.embed_attr}.weight"

    @property
    def lm_head_weight_key(self) -> str:
        return f"{self.lm_head_attr}.weight"


def _count_module_params(module: nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(int(p.numel()) for p in module.parameters())


def _find_child_attr(parent: nn.Module, candidates: tuple[str, ...]) -> str | None:
    children = dict(parent.named_children())
    for cand in candidates:
        if cand in children:
            return cand
    return None


def _detect_backbone_and_layers(
    meta_model: nn.Module,
) -> tuple[str, nn.Module, str, nn.ModuleList, str, str | None]:
    """Detect `(backbone_attr, backbone, layers_attr, layers, embed_attr, norm_attr)`."""
    top_children = dict(meta_model.named_children())

    for backbone_attr, layers_attr, embed_cands, norm_cands in _KNOWN_BACKBONE_LAYOUTS:
        backbone = top_children.get(backbone_attr)
        if backbone is None:
            continue
        layers = getattr(backbone, layers_attr, None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            embed_attr = _find_child_attr(backbone, embed_cands)
            if embed_attr is None:
                for cname, cmod in backbone.named_children():
                    if isinstance(cmod, nn.Embedding):
                        embed_attr = cname
                        break
            if embed_attr is None:
                raise ValueError(
                    f"Backbone '{backbone_attr}' has '{layers_attr}' but no recognizable embedding module."
                )
            norm_attr = _find_child_attr(backbone, norm_cands)
            return backbone_attr, backbone, layers_attr, layers, embed_attr, norm_attr

    # Generic fallback: scan top-level children for a container holding an nn.ModuleList
    for b_name, b_mod in top_children.items():
        b_children = dict(b_mod.named_children())
        for l_name, l_mod in b_children.items():
            if isinstance(l_mod, nn.ModuleList) and len(l_mod) > 0:
                embed_attr = None
                norm_attr = None
                for cname, cmod in b_children.items():
                    if embed_attr is None and isinstance(cmod, nn.Embedding):
                        embed_attr = cname
                    elif cname in ("norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f"):
                        norm_attr = cname
                if embed_attr is not None:
                    return b_name, b_mod, l_name, l_mod, embed_attr, norm_attr

    raise ValueError(
        f"Unsupported CausalLM skeleton {type(meta_model).__name__}: "
        f"could not locate decoder ModuleList in top-level children {list(top_children)}."
    )


def _detect_lm_head_attr(meta_model: nn.Module) -> str:
    top_children = dict(meta_model.named_children())
    for cand in _LM_HEAD_CANDIDATES:
        if cand in top_children:
            return cand
    for name, mod in reversed(list(top_children.items())):
        if isinstance(mod, nn.Linear):
            return name
    raise ValueError(
        f"Could not locate output lm_head Linear module on {type(meta_model).__name__} "
        f"(children={list(top_children)})."
    )


def _inspect_layer_call_spec(
    layer0: nn.Module,
    layers: nn.ModuleList,
    config: PretrainedConfig,
) -> LayerCallSpec:
    sig = inspect.signature(layer0.forward)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    cache_kwarg: str | None = None
    for cand in _CACHE_KWARG_CANDIDATES:
        if cand in params:
            cache_kwarg = cand
            break

    # Hybrid attention mask routing (e.g. Gemma2, Qwen2/3 sliding + full attention)
    raw_layer_types = getattr(config, "layer_types", None)
    hybrid_layer_types: tuple[str, ...] | None = None
    if isinstance(raw_layer_types, (list, tuple)) and len(raw_layer_types) == len(layers):
        hybrid_layer_types = tuple(str(t) for t in raw_layer_types)
    else:
        layer_attn_types = [getattr(layer, "attention_type", None) for layer in layers]
        if any(t is not None for t in layer_attn_types):
            normalized = tuple(str(t or "full_attention") for t in layer_attn_types)
            if len(set(normalized)) > 1 or "sliding_attention" in normalized:
                hybrid_layer_types = normalized

    uses_sliding_window = bool(
        getattr(config, "sliding_window", None) is not None
        or (hybrid_layer_types is not None and "sliding_attention" in hybrid_layer_types)
    )

    return LayerCallSpec(
        cache_kwarg=cache_kwarg,
        accepts_position_embeddings="position_embeddings" in params,
        accepts_position_ids="position_ids" in params,
        accepts_cache_position="cache_position" in params,
        accepts_use_cache="use_cache" in params,
        accepts_attention_mask="attention_mask" in params,
        accepts_kwargs=accepts_kwargs,
        hybrid_layer_types=hybrid_layer_types,
        uses_sliding_window=uses_sliding_window,
    )


def _discover_linear_target_modules(layer0: nn.Module) -> list[str]:
    """Discover leaf Linear/Conv1D module names inside a decoder layer for default LoRA targeting."""
    names: list[str] = []
    seen: set[str] = set()
    for mod_name, mod in layer0.named_modules():
        cls_name = type(mod).__name__
        if isinstance(mod, nn.Linear) or cls_name == "Conv1D":
            leaf = mod_name.rsplit(".", 1)[-1]
            # Exclude MoE router gates by default unless explicitly targeted by user
            if leaf in ("gate", "router") and "gate_proj" not in leaf:
                continue
            if leaf and leaf not in seen:
                seen.add(leaf)
                names.append(leaf)
    return names


def _detect_is_moe(config: PretrainedConfig, layer0: nn.Module) -> bool:
    for attr in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val > 1:
            return True
    for name, _ in layer0.named_modules():
        lower = name.lower()
        if "experts" in lower or "sparse_moe" in lower or "block_sparse_moe" in lower:
            return True
    return False


def _read_safetensors_weight_map(model_dir: Path | None) -> dict[str, str]:
    if model_dir is None or not model_dir.is_dir():
        return {}
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map", {})
        if isinstance(weight_map, dict):
            return {str(k): str(v) for k, v in weight_map.items()}
    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        header = _read_safetensors_header_json(single_path)
        return {
            str(k): "model.safetensors"
            for k in header.keys()
            if k != "__metadata__"
        }
    return {}


def _read_safetensors_header_json(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    return json.loads(header_bytes.decode("utf-8"))


def _extract_config_geometry(config: PretrainedConfig, num_layers: int) -> tuple[int, int, int, int, int, int, int]:
    hidden_size = int(
        getattr(config, "hidden_size", None)
        or getattr(config, "n_embd", None)
        or getattr(config, "d_model", 768)
    )
    vocab_size = int(getattr(config, "vocab_size", 32000))
    num_attention_heads = int(
        getattr(config, "num_attention_heads", None)
        or getattr(config, "n_head", None)
        or 1
    )
    num_key_value_heads = int(
        getattr(config, "num_key_value_heads", None)
        or getattr(config, "num_kv_heads", None)
        or num_attention_heads
    )
    head_dim = int(
        getattr(config, "head_dim", None)
        or max(1, hidden_size // max(1, num_attention_heads))
    )
    intermediate_size = int(
        getattr(config, "intermediate_size", None)
        or getattr(config, "n_inner", None)
        or getattr(config, "ffn_dim", None)
        or (4 * hidden_size)
    )
    max_pos = int(
        getattr(config, "max_position_embeddings", None)
        or getattr(config, "n_positions", None)
        or 2048
    )
    return (
        hidden_size,
        vocab_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        intermediate_size,
        max_pos,
    )


def inspect_hf_config(
    config: PretrainedConfig,
    *,
    model_id_or_path: str = "in-memory",
    model_dir: Path | None = None,
    safetensors_weight_map: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> ModelArchitectureSpec:
    """Inspect a HuggingFace CausalLM strictly via `init_empty_weights()` (zero weight RAM/VRAM)."""
    with init_empty_weights():
        meta_model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=trust_remote_code,
        )

    backbone_attr, backbone, layers_attr, layers, embed_attr, norm_attr = _detect_backbone_and_layers(
        meta_model
    )
    lm_head_attr = _detect_lm_head_attr(meta_model)
    pos_embed_attr = _find_child_attr(backbone, _POS_EMBED_CANDIDATES)
    emb_dropout_attr = _find_child_attr(backbone, _EMB_DROPOUT_CANDIDATES)
    rotary_attrs = tuple(
        attr for attr in _ROTARY_CANDIDATES if attr in dict(backbone.named_children())
    )

    num_layers = len(layers)
    layer_call_spec = _inspect_layer_call_spec(layers[0], layers, config)
    (
        hidden_size,
        vocab_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        intermediate_size,
        max_pos,
    ) = _extract_config_geometry(config, num_layers)

    embed_mod = getattr(backbone, embed_attr)
    pos_mod = getattr(backbone, pos_embed_attr) if pos_embed_attr else None
    norm_mod = getattr(backbone, norm_attr) if norm_attr else None
    lm_head_mod = getattr(meta_model, lm_head_attr)

    embed_param_count = _count_module_params(embed_mod) + _count_module_params(pos_mod)
    lm_head_param_count = _count_module_params(lm_head_mod)
    norm_param_count = _count_module_params(norm_mod)
    per_layer_param_counts = [_count_module_params(layer) for layer in layers]

    tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
    total_param_count = (
        embed_param_count
        + sum(per_layer_param_counts)
        + norm_param_count
        + (0 if tie_word_embeddings else lm_head_param_count)
    )

    model_type = str(getattr(config, "model_type", "unknown"))
    # Gemma/Gemma2/Gemma3 scale token embeddings by sqrt(hidden_size) unless handled inside embed module
    embed_scale: float | None = None
    if model_type in ("gemma", "gemma2", "gemma3_text") and not hasattr(embed_mod, "embed_scale"):
        embed_scale = float(hidden_size ** 0.5)

    raw_softcap = getattr(config, "final_logit_softcapping", None)
    logit_softcap = float(raw_softcap) if raw_softcap is not None and float(raw_softcap) > 0 else None

    weight_map = (
        dict(safetensors_weight_map)
        if safetensors_weight_map is not None
        else _read_safetensors_weight_map(model_dir)
    )

    return ModelArchitectureSpec(
        model_id_or_path=str(model_id_or_path),
        model_type=model_type,
        arch_class=type(meta_model).__name__,
        backbone_attr=backbone_attr,
        layers_attr=layers_attr,
        embed_attr=embed_attr,
        pos_embed_attr=pos_embed_attr,
        emb_dropout_attr=emb_dropout_attr,
        norm_attr=norm_attr,
        rotary_attrs=rotary_attrs,
        lm_head_attr=lm_head_attr,
        embed_scale=embed_scale,
        logit_softcap=logit_softcap,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        max_position_embeddings=max_pos,
        tie_word_embeddings=tie_word_embeddings,
        is_moe=_detect_is_moe(config, layers[0]),
        hybrid_layer_types=layer_call_spec.hybrid_layer_types,
        layer_call_spec=layer_call_spec,
        embed_param_count=embed_param_count,
        lm_head_param_count=lm_head_param_count,
        norm_param_count=norm_param_count,
        per_layer_param_counts=per_layer_param_counts,
        total_param_count=total_param_count,
        linear_target_modules=_discover_linear_target_modules(layers[0]),
        config=config,
        safetensors_weight_map=weight_map,
        model_dir=model_dir,
    )


def inspect_hf_model(
    model_id_or_path: str | Path,
    *,
    config: PretrainedConfig | None = None,
    trust_remote_code: bool = False,
) -> ModelArchitectureSpec:
    """Load HF config and inspect the CausalLM meta skeleton with zero weight materialization."""
    path_candidate = Path(model_id_or_path)
    model_dir = path_candidate if path_candidate.is_dir() else None
    cfg = config
    if cfg is None:
        cfg = AutoConfig.from_pretrained(
            str(model_id_or_path),
            trust_remote_code=trust_remote_code,
        )
    return inspect_hf_config(
        cfg,
        model_id_or_path=str(model_id_or_path),
        model_dir=model_dir,
        trust_remote_code=trust_remote_code,
    )


def _hash_safetensors_file_fingerprint(path: Path) -> str:
    """Fast deterministic fingerprint of a safetensors shard (full hash <=4MiB, else header+ends+size)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(f"size:{size}:".encode("utf-8"))
    if size <= 4 * 1024 * 1024:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        h.update(raw_len)
        (header_len,) = struct.unpack("<Q", raw_len)
        h.update(fh.read(header_len))
        h.update(fh.read(65536))
        if size > 65536:
            fh.seek(max(0, size - 65536))
            h.update(fh.read(65536))
    return h.hexdigest()


def _hash_weights_manifest(
    model_dir: Path | None,
    model: nn.Module | None,
    spec: ModelArchitectureSpec,
) -> str:
    h = hashlib.sha256()
    if model_dir is not None and model_dir.is_dir():
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            index_bytes = index_path.read_bytes()
            h.update(b"index:")
            h.update(hashlib.sha256(index_bytes).digest())
            index_data = json.loads(index_bytes.decode("utf-8"))
            shard_names = sorted(set(index_data.get("weight_map", {}).values()))
            for shard_name in shard_names:
                shard_path = model_dir / shard_name
                if shard_path.is_file():
                    h.update(f"|{shard_name}:{_hash_safetensors_file_fingerprint(shard_path)}".encode("utf-8"))
                else:
                    h.update(f"|{shard_name}:MISSING".encode("utf-8"))
            return h.hexdigest()

        safetensor_files = sorted(model_dir.glob("*.safetensors"))
        if safetensor_files:
            for sf in safetensor_files:
                h.update(f"|{sf.name}:{_hash_safetensors_file_fingerprint(sf)}".encode("utf-8"))
            return h.hexdigest()

        bin_files = sorted(model_dir.glob("pytorch_model*.bin"))
        if bin_files:
            for bf in bin_files:
                h.update(f"|{bf.name}:{bf.stat().st_size}".encode("utf-8"))
            return h.hexdigest()

    if model is not None:
        for name, param in sorted(model.state_dict().items()):
            t_cpu = param.detach().contiguous().cpu()
            h.update(f"|{name}:{tuple(t_cpu.shape)}:{t_cpu.dtype}:".encode("utf-8"))
            h.update(bytes(memoryview(t_cpu.view(torch.uint8).numpy())))
        return h.hexdigest()

    # Fallback: structural digest when inspecting a remote model ID before local weights exist
    structural = {
        "model_id": spec.model_id_or_path,
        "arch_class": spec.arch_class,
        "num_layers": spec.num_layers,
        "per_layer_param_counts": spec.per_layer_param_counts,
        "total_param_count": spec.total_param_count,
    }
    h.update(json.dumps(structural, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _hash_tokenizer_and_chat_template(
    model_dir: Path | None,
    tokenizer: Any | None,
) -> tuple[str, str]:
    tok_h = hashlib.sha256()
    found_files = False
    if model_dir is not None and model_dir.is_dir():
        for fname in _TOKENIZER_FILES:
            fpath = model_dir / fname
            if fpath.is_file():
                found_files = True
                tok_h.update(f"|{fname}:".encode("utf-8"))
                tok_h.update(hashlib.sha256(fpath.read_bytes()).digest())

    chat_template_str: str = ""
    if tokenizer is not None:
        raw_ct = getattr(tokenizer, "chat_template", None)
        if isinstance(raw_ct, str):
            chat_template_str = raw_ct
        elif raw_ct is not None:
            chat_template_str = json.dumps(raw_ct, sort_keys=True)
        if not found_files:
            tok_meta = {
                "class": type(tokenizer).__name__,
                "vocab_size": getattr(tokenizer, "vocab_size", None),
                "bos_token_id": getattr(tokenizer, "bos_token_id", None),
                "eos_token_id": getattr(tokenizer, "eos_token_id", None),
                "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            }
            tok_h.update(json.dumps(tok_meta, sort_keys=True).encode("utf-8"))
            found_files = True
    elif model_dir is not None and (model_dir / "tokenizer_config.json").is_file():
        tcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        raw_ct = tcfg.get("chat_template")
        if isinstance(raw_ct, str):
            chat_template_str = raw_ct
        elif raw_ct is not None:
            chat_template_str = json.dumps(raw_ct, sort_keys=True)

    if not found_files:
        tok_h.update(b"no-local-tokenizer-files")

    ct_sha = hashlib.sha256(chat_template_str.encode("utf-8")).hexdigest()
    return tok_h.hexdigest(), ct_sha


def compute_model_parity_digest(
    model_id_or_path: str | Path,
    *,
    spec: ModelArchitectureSpec | None = None,
    lora_config: LoraConfigSpec | None = None,
    container_image_digest: str = "dev-local",
    tokenizer: Any | None = None,
    model: nn.Module | None = None,
) -> ModelParityDigest:
    """Compute exact cross-node ModelParityDigest (weights, config, tokenizer, chat_template, LoRA)."""
    resolved_spec = spec if spec is not None else inspect_hf_model(model_id_or_path)
    model_dir = resolved_spec.model_dir
    if model_dir is None:
        candidate = Path(model_id_or_path)
        if candidate.is_dir():
            model_dir = candidate

    cfg_dict = resolved_spec.config.to_dict()
    # Strip runtime-only paths that differ between nodes
    cfg_dict.pop("_name_or_path", None)
    canonical_cfg = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=str)
    config_sha256 = hashlib.sha256(canonical_cfg.encode("utf-8")).hexdigest()

    weights_manifest_sha256 = _hash_weights_manifest(model_dir, model, resolved_spec)
    tokenizer_sha256, chat_template_sha256 = _hash_tokenizer_and_chat_template(model_dir, tokenizer)

    resolved_lora = lora_config if lora_config is not None else LoraConfigSpec()
    lora_config_sha256 = resolved_lora.canonical_sha256()

    return ModelParityDigest(
        model_id=str(model_id_or_path),
        weights_manifest_sha256=weights_manifest_sha256,
        config_sha256=config_sha256,
        tokenizer_sha256=tokenizer_sha256,
        chat_template_sha256=chat_template_sha256,
        lora_config_sha256=lora_config_sha256,
        container_image_digest=container_image_digest,
        num_hidden_layers=resolved_spec.num_layers,
        hidden_size=resolved_spec.hidden_size,
        vocab_size=resolved_spec.vocab_size,
        tie_word_embeddings=resolved_spec.tie_word_embeddings,
    )


__all__ = [
    "LayerCallSpec",
    "ModelArchitectureSpec",
    "inspect_hf_config",
    "inspect_hf_model",
    "compute_model_parity_digest",
]
