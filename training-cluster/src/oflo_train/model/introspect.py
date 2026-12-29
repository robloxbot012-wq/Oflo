"""Zero-monkey-patch HuggingFace meta-skeleton inspector and ModelParityDigest hasher."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import transformers
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover - older transformers
    AutoModelForImageTextToText = None

from oflo_train.schemas import LoraConfigSpec, ModelParityDigest

_CACHE_KWARG_CANDIDATES = ("cache", "past_key_value", "past_key_values", "layer_past")
_KNOWN_BACKBONE_LAYOUTS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("model", "layers", ("embed_tokens",), ("norm", "final_layernorm")),
    ("model.language_model", "layers", ("embed_tokens",), ("norm", "final_layernorm")),
    ("language_model.model", "layers", ("embed_tokens",), ("norm", "final_layernorm")),
    ("language_model", "layers", ("embed_tokens",), ("norm", "final_layernorm")),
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


from oflo_train.model.strata_experts import (
    MoELayerTopology,
    discover_dense_ffn_topologies,
    discover_model_moe_topologies,
    extract_weight_renamings,
    is_router_module,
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
    accepts_input_ids: bool = False
    uses_hyper_connections: bool = False
    dict_attention_mask: bool = False
    dict_position_embeddings: bool = False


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
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    moe_topologies: list[MoELayerTopology] = field(default_factory=list)
    dense_ffn_topologies: list[MoELayerTopology] = field(default_factory=list)
    resident_per_layer_param_counts: list[int] = field(default_factory=list)
    routed_expert_per_layer_param_counts: list[int] = field(default_factory=list)
    total_resident_param_count: int = 0
    total_routed_expert_param_count: int = 0
    has_hash_moe: bool = False
    weight_renamings: list[tuple[str, str]] = field(default_factory=list)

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


def get_effective_text_config(config: PretrainedConfig) -> PretrainedConfig:
    """Return the underlying text sub-config for composite VLM/multimodal configs, else `config`."""
    if hasattr(config, "get_text_config"):
        try:
            tc = config.get_text_config()
            if tc is not None:
                return tc
        except Exception:
            pass
    tc_attr = getattr(config, "text_config", None)
    if tc_attr is not None:
        return tc_attr
    return config


def resolve_dotted_module(root: nn.Module, dotted_path: str) -> nn.Module | None:
    """Traverse a single or dotted attribute path (`model` or `model.language_model`) on `root`."""
    cur: Any = root
    for part in dotted_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur if isinstance(cur, nn.Module) else None


def build_meta_model_from_config(
    config: PretrainedConfig,
    *,
    trust_remote_code: bool = False,
) -> nn.Module:
    """Instantiate an empty-weight HF CausalLM or multimodal ConditionalGeneration meta skeleton."""
    last_err: Exception | None = None
    try:
        return AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)
    except ValueError as exc:
        last_err = exc

    if AutoModelForImageTextToText is not None:
        try:
            return AutoModelForImageTextToText.from_config(
                config,
                trust_remote_code=trust_remote_code,
            )
        except ValueError as exc:
            last_err = exc

    for arch_name in getattr(config, "architectures", None) or ():
        arch_cls = getattr(transformers, str(arch_name), None)
        if arch_cls is not None:
            if hasattr(arch_cls, "_from_config"):
                return arch_cls._from_config(config)
            return arch_cls(config)

    if last_err is not None:
        raise last_err
    raise ValueError(f"Unsupported HuggingFace model config class: {type(config).__name__}")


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
        backbone = resolve_dotted_module(meta_model, backbone_attr)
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

    # Generic fallback: scan depth 1 and depth 2 containers holding a decoder nn.ModuleList + Embedding
    scan_containers: list[tuple[str, nn.Module]] = list(top_children.items())
    for p_name, p_mod in top_children.items():
        for c_name, c_mod in p_mod.named_children():
            scan_containers.append((f"{p_name}.{c_name}", c_mod))
    for b_name, b_mod in scan_containers:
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

    accepts_input_ids = "input_ids" in params
    if not accepts_input_ids:
        for lyr in layers:
            if "input_ids" in inspect.signature(lyr.forward).parameters:
                accepts_input_ids = True
                break

    hc_mult = getattr(config, "hc_mult", None)
    uses_hyper_connections = bool(
        (isinstance(hc_mult, int) and hc_mult > 1)
        or any(hasattr(lyr, "hc_mult") or hasattr(lyr, "hyper_conn") for lyr in layers[: min(4, len(layers))])
    )

    ann_mask = str(params["attention_mask"].annotation) if "attention_mask" in params else ""
    ann_pe = str(params["position_embeddings"].annotation) if "position_embeddings" in params else ""
    dict_attention_mask = "dict" in ann_mask.lower()
    dict_position_embeddings = "dict" in ann_pe.lower()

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
        accepts_input_ids=accepts_input_ids,
        uses_hyper_connections=uses_hyper_connections,
        dict_attention_mask=dict_attention_mask,
        dict_position_embeddings=dict_position_embeddings,
    )


def _discover_linear_target_modules(
    layers: nn.ModuleList | nn.Module,
    moe_topologies: Sequence[MoELayerTopology] = (),
    hidden_size: int = 0,
) -> list[str]:
    """Discover leaf Linear/Conv1D module names across ALL decoder layers excluding routers & routed experts."""
    layer_list: list[nn.Module] = list(layers) if isinstance(layers, (nn.ModuleList, list, tuple)) else [layers]
    topo_by_layer = {t.layer_idx: t for t in moe_topologies}
    expert_counts = {t.num_experts for t in moe_topologies}
    names: list[str] = []
    seen: set[str] = set()
    for l_idx, layer in enumerate(layer_list):
        topo = topo_by_layer.get(l_idx)
        routed_pfx = topo.module_path if topo is not None else None
        for mod_name, mod in layer.named_modules():
            if not mod_name:
                continue
            if routed_pfx is not None and (mod_name == routed_pfx or mod_name.startswith(f"{routed_pfx}.")):
                continue
            cls_name = type(mod).__name__
            if isinstance(mod, nn.Linear) or cls_name == "Conv1D":
                if is_router_module(mod_name, mod, hidden_size, expert_counts):
                    continue
                leaf = mod_name.rsplit(".", 1)[-1]
                if leaf in ("gate", "router") and "gate_proj" not in leaf and "shared_expert" not in mod_name.lower():
                    continue
                if leaf and leaf not in seen:
                    seen.add(leaf)
                    names.append(leaf)
    return names


def _detect_is_moe(
    config: PretrainedConfig,
    layers: nn.ModuleList | nn.Module,
    moe_topologies: Sequence[MoELayerTopology] = (),
) -> bool:
    if moe_topologies:
        return True
    for attr in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val > 1:
            return True
    layer_list: list[nn.Module] = list(layers) if isinstance(layers, (nn.ModuleList, list, tuple)) else [layers]
    for layer in layer_list:
        for name, _ in layer.named_modules():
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
        meta_model = build_meta_model_from_config(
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

    text_cfg = get_effective_text_config(config)
    num_layers = len(layers)
    layer_call_spec = _inspect_layer_call_spec(layers[0], layers, text_cfg)
    (
        hidden_size,
        vocab_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        intermediate_size,
        max_pos,
    ) = _extract_config_geometry(text_cfg, num_layers)

    embed_mod = getattr(backbone, embed_attr)
    pos_mod = getattr(backbone, pos_embed_attr) if pos_embed_attr else None
    norm_mod = getattr(backbone, norm_attr) if norm_attr else None
    lm_head_mod = getattr(meta_model, lm_head_attr)

    embed_param_count = _count_module_params(embed_mod) + _count_module_params(pos_mod)
    lm_head_param_count = _count_module_params(lm_head_mod)
    norm_param_count = _count_module_params(norm_mod)
    per_layer_param_counts = [_count_module_params(layer) for layer in layers]

    layers_pfx = f"{backbone_attr}.{layers_attr}"
    moe_topologies = discover_model_moe_topologies(
        layers,
        hidden_size=hidden_size,
        config=text_cfg,
        layers_prefix=layers_pfx,
    )
    moe_layer_set = {t.layer_idx for t in moe_topologies}
    dense_ffn_topologies = discover_dense_ffn_topologies(
        layers,
        hidden_size=hidden_size,
        layers_prefix=layers_pfx,
        exclude_layer_indices=moe_layer_set,
    )
    moe_by_layer = {t.layer_idx: t for t in moe_topologies}
    routed_per_layer = [
        moe_by_layer[i].total_expert_params if i in moe_by_layer else 0
        for i in range(num_layers)
    ]
    resident_per_layer = [
        max(0, per_layer_param_counts[i] - routed_per_layer[i])
        for i in range(num_layers)
    ]
    weight_renamings = extract_weight_renamings(meta_model)

    tie_word_embeddings = bool(
        getattr(text_cfg, "tie_word_embeddings", getattr(config, "tie_word_embeddings", False))
    )
    total_param_count = (
        embed_param_count
        + sum(per_layer_param_counts)
        + norm_param_count
        + (0 if tie_word_embeddings else lm_head_param_count)
    )
    total_routed_expert_param_count = sum(routed_per_layer)
    total_resident_param_count = max(0, total_param_count - total_routed_expert_param_count)

    model_type = str(getattr(text_cfg, "model_type", getattr(config, "model_type", "unknown")))
    # Gemma/Gemma2/Gemma3 scale token embeddings by sqrt(hidden_size) unless handled inside embed module
    embed_scale: float | None = None
    if model_type in ("gemma", "gemma2", "gemma3_text") and not hasattr(embed_mod, "embed_scale"):
        embed_scale = float(hidden_size ** 0.5)

    raw_softcap = getattr(text_cfg, "final_logit_softcapping", getattr(config, "final_logit_softcapping", None))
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
        is_moe=_detect_is_moe(text_cfg, layers, moe_topologies),
        hybrid_layer_types=layer_call_spec.hybrid_layer_types,
        layer_call_spec=layer_call_spec,
        embed_param_count=embed_param_count,
        lm_head_param_count=lm_head_param_count,
        norm_param_count=norm_param_count,
        per_layer_param_counts=per_layer_param_counts,
        total_param_count=total_param_count,
        linear_target_modules=_discover_linear_target_modules(layers, moe_topologies, hidden_size),
        config=config,
        safetensors_weight_map=weight_map,
        model_dir=model_dir,
        moe_topologies=moe_topologies,
        dense_ffn_topologies=dense_ffn_topologies,
        resident_per_layer_param_counts=resident_per_layer,
        routed_expert_per_layer_param_counts=routed_per_layer,
        total_resident_param_count=total_resident_param_count,
        total_routed_expert_param_count=total_routed_expert_param_count,
        has_hash_moe=any(t.is_hash_moe for t in moe_topologies),
        weight_renamings=weight_renamings,
    )


@dataclass(frozen=True)
class ResolvedModelSource:
    """Resolved HuggingFace safetensors directory / repo identity for any local or Ollama/GGUF spec."""

    raw_spec: str
    load_source: str
    canonical_id: str
    model_dir: Path | None = None
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    resolution_note: str = ""


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_GGUF_SUFFIX_RE = re.compile(r"(?i)(?:[-_.]gguf)$")


def _extract_hf_snapshot_meta(model_dir: Path | None) -> tuple[str | None, str | None]:
    """Extract `(repo_id, commit_sha)` if `model_dir` is a HuggingFace Hub `snapshots/<sha>` folder."""
    if model_dir is None:
        return None, None
    try:
        resolved = model_dir.resolve()
    except OSError:
        resolved = model_dir
    if resolved.parent.name != "snapshots":
        return None, None
    rev = resolved.name
    repo_folder = resolved.parent.parent.name
    if not repo_folder.startswith("models--"):
        return None, None
    parts = repo_folder[len("models--") :].split("--", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None, None
    repo_id = f"{parts[0]}/{parts[1]}"
    return repo_id, (rev if _HEX40_RE.match(rev) else rev)


def _iter_local_hf_hub_dirs() -> list[Path]:
    """Return existing HuggingFace Hub cache directories (`HF_HOME/hub`, `~/.cache/huggingface/hub`)."""
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in (
        Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME", "").strip() else None,
        Path(os.environ["HUGGINGFACE_HUB_CACHE"]) if os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip() else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    ):
        if candidate is None:
            continue
        try:
            key = str(candidate.resolve()).lower()
        except OSError:
            key = str(candidate).lower()
        if key not in seen and candidate.is_dir():
            seen.add(key)
            roots.append(candidate)
    return roots


def _pick_valid_snapshot_dir(repo_cache_dir: Path) -> Path | None:
    """Return the newest snapshot directory containing `config.json` and safetensors metadata."""
    snaps_root = repo_cache_dir / "snapshots"
    if not snaps_root.is_dir():
        return None
    # Honor refs/main when present so we pick the active Hub revision deterministically.
    ref_main = repo_cache_dir / "refs" / "main"
    ordered: list[Path] = []
    if ref_main.is_file():
        try:
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev and (snaps_root / rev).is_dir():
                ordered.append(snaps_root / rev)
        except OSError:
            pass
    for child in sorted(snaps_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if child.is_dir() and child not in ordered:
            ordered.append(child)
    for cand in ordered:
        if not (cand / "config.json").is_file():
            continue
        has_st = (
            (cand / "model.safetensors.index.json").is_file()
            or (cand / "model.safetensors").is_file()
            or any(cand.glob("*.safetensors"))
        )
        if has_st:
            return cand
    return None


def _find_cached_hf_snapshot(query: str) -> tuple[Path, str, str] | None:
    """Locate a cached safetensors HF Hub snapshot matching an exact `org/repo` or short Ollama tag."""
    q_norm = re.sub(r"[^a-z0-9]+", "", query.lower())
    if not q_norm:
        return None

    exact_folder = f"models--{query.replace('/', '--')}".lower() if "/" in query else None
    best_fuzzy: tuple[int, Path, str, str] | None = None

    for hub_dir in _iter_local_hf_hub_dirs():
        for entry in hub_dir.iterdir():
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            name_low = entry.name.lower()
            if "gguf" in name_low:
                continue
            parts = entry.name[len("models--") :].split("--", 1)
            if len(parts) != 2:
                continue
            repo_id = f"{parts[0]}/{parts[1]}"
            snap = _pick_valid_snapshot_dir(entry)
            if snap is None:
                continue
            if exact_folder is not None and name_low == exact_folder:
                return snap, repo_id, snap.name
            repo_leaf_norm = re.sub(r"[^a-z0-9]+", "", parts[1].lower())
            full_norm = re.sub(r"[^a-z0-9]+", "", repo_id.lower())
            score = 0
            if repo_leaf_norm == q_norm or full_norm == q_norm:
                score = 100
            elif q_norm in repo_leaf_norm or repo_leaf_norm in q_norm:
                score = 70
            if score > 0:
                # Prefer full safetensors base models over pre-quantized bnb-4bit when matching short tags.
                if "bnb4bit" not in repo_leaf_norm and "4bit" not in repo_leaf_norm:
                    score += 10
                if best_fuzzy is None or score > best_fuzzy[0]:
                    best_fuzzy = (score, snap, repo_id, snap.name)

    if best_fuzzy is not None:
        return best_fuzzy[1], best_fuzzy[2], best_fuzzy[3]
    return None


def _normalize_ollama_or_hf_spec(raw: str) -> tuple[str, str | None]:
    """Normalize Ollama / Oflo `gguf/...` / `hf.co/...-GGUF:Q8_0` tags into `(candidate_repo_or_name, gguf_repo_id)`."""
    cleaned = raw.strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/", "gguf/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    cleaned = cleaned.strip("/")
    # Strip trailing Ollama quant tag (e.g. `:Q8_0`, `:iq4xs`, `:latest`) when not a Windows drive letter.
    if ":" in cleaned and not (len(cleaned) >= 2 and cleaned[1] == ":"):
        cleaned = cleaned.split(":", 1)[0].strip()

    # Strip trailing GGUF quant suffixes (e.g. `-UD-IQ1_S`, `-UD-Q4_K_XL`, `-IQ4_XS`, `-Q4_K_M`)
    # so local GGUF tags map cleanly to base HF model names/repos.
    cleaned = re.sub(
        r"-(?:UD-)?(?:IQ[1-4]_[A-Z0-9]+|Q[2-8]_[A-Z0-9_]+|BF16|F16|FP16|FP8|MXFP4)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip("-/")

    gguf_repo: str | None = None
    if "/" in cleaned and _GGUF_SUFFIX_RE.search(cleaned):
        gguf_repo = cleaned
        cleaned = _GGUF_SUFFIX_RE.sub("", cleaned)
    return cleaned, gguf_repo


def _query_hf_gguf_base_model(gguf_repo: str) -> str | None:
    """Inspect a GGUF repo card on HuggingFace Hub to recover its upstream safetensors `base_model`."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(gguf_repo, timeout=8)
        card = getattr(info, "card_data", None)
        base = getattr(card, "base_model", None) if card is not None else None
        if isinstance(base, list) and base:
            base = base[0]
        if isinstance(base, str) and "/" in base.strip():
            return base.strip()
    except Exception:
        return None
    return None


def _download_hf_metadata_snapshot(repo_id: str) -> tuple[Path, str] | None:
    """Download lightweight config/tokenizer/safetensors-index metadata so stage_loader can pull only needed shards."""
    try:
        from huggingface_hub import snapshot_download

        snap_str = snapshot_download(
            repo_id=repo_id,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "tokenizer*",
                "vocab*",
                "merges*",
                "special_tokens_map.json",
                "added_tokens.json",
                "chat_template*",
                "*.model",
            ],
        )
        snap = Path(snap_str)
        if (snap / "config.json").is_file():
            # Single-shard models have no index.json; fetch model.safetensors directly when present.
            if not (snap / "model.safetensors.index.json").is_file() and not any(snap.glob("*.safetensors")):
                try:
                    from huggingface_hub import hf_hub_download

                    hf_hub_download(repo_id=repo_id, filename="model.safetensors", revision=snap.name if _HEX40_RE.match(snap.name) else None)
                except Exception:
                    pass
            return snap, snap.name
    except Exception:
        return None
    return None


def resolve_model_source(
    model_spec: str | Path,
    *,
    allow_hub_lookup: bool = True,
) -> ResolvedModelSource:
    """Resolve a local path, HuggingFace repo ID, or Ollama/GGUF tag to a safetensors model source.

    - Local directories containing `config.json` are returned directly.
    - `hf.co/<org>/<name>-GGUF:<quant>` tags strip `hf.co/`, `:<quant>`, and `-GGUF`, check local
      HuggingFace Hub caches first, and fall back to HuggingFace metadata download (plus GGUF
      model-card `base_model` lookup if needed).
    - Short Ollama tags (e.g. `qwen4-35b-a3b:iq4xs`) match local cached safetensors snapshots.
    """
    raw = str(model_spec).strip()
    if not raw:
        raise FileNotFoundError("Model specification is empty.")

    local_path = Path(raw)
    if local_path.is_dir():
        repo_id, rev = _extract_hf_snapshot_meta(local_path)
        canonical = repo_id if repo_id else local_path.name
        return ResolvedModelSource(
            raw_spec=raw,
            load_source=str(local_path),
            canonical_id=canonical,
            model_dir=local_path,
            hf_repo_id=repo_id,
            hf_revision=rev,
            resolution_note="local_dir",
        )

    candidate, gguf_repo = _normalize_ollama_or_hf_spec(raw)

    # 1. Check local HuggingFace Hub caches first (zero network latency & works offline).
    cached = _find_cached_hf_snapshot(candidate)
    if cached is not None:
        snap, repo_id, rev = cached
        return ResolvedModelSource(
            raw_spec=raw,
            load_source=str(snap),
            canonical_id=repo_id,
            model_dir=snap,
            hf_repo_id=repo_id,
            hf_revision=rev,
            resolution_note=f"local_hf_cache({repo_id})",
        )

    # 2. Try HuggingFace Hub metadata snapshot for `org/repo` (and GGUF card `base_model` fallback).
    if allow_hub_lookup:
        repo_candidates: list[str] = []
        if "/" in candidate:
            repo_candidates.append(candidate)
        if gguf_repo is not None:
            card_base = _query_hf_gguf_base_model(gguf_repo)
            if card_base and card_base not in repo_candidates:
                repo_candidates.append(card_base)
        for repo_id in repo_candidates:
            cached_alt = _find_cached_hf_snapshot(repo_id)
            if cached_alt is not None:
                snap, cid, rev = cached_alt
                return ResolvedModelSource(
                    raw_spec=raw,
                    load_source=str(snap),
                    canonical_id=cid,
                    model_dir=snap,
                    hf_repo_id=cid,
                    hf_revision=rev,
                    resolution_note=f"local_hf_cache({cid})",
                )
            downloaded = _download_hf_metadata_snapshot(repo_id)
            if downloaded is not None:
                snap, rev = downloaded
                return ResolvedModelSource(
                    raw_spec=raw,
                    load_source=str(snap),
                    canonical_id=repo_id,
                    model_dir=snap,
                    hf_repo_id=repo_id,
                    hf_revision=rev if _HEX40_RE.match(rev) else None,
                    resolution_note=f"hf_hub_metadata({repo_id})",
                )

    if "/" in candidate:
        return ResolvedModelSource(
            raw_spec=raw,
            load_source=candidate,
            canonical_id=candidate,
            model_dir=None,
            hf_repo_id=candidate,
            hf_revision=None,
            resolution_note="hf_repo_id_passthrough",
        )

    raise FileNotFoundError(
        f"Cannot resolve Ollama/model tag '{raw}' to a HuggingFace safetensors model. "
        f"Download the HuggingFace safetensors repo into ~/.cache/huggingface/hub or pass a "
        f"HuggingFace repo ID (e.g. 'org/model-name') or local safetensors directory."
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
    hf_repo_id, hf_revision = _extract_hf_snapshot_meta(model_dir)
    if hf_repo_id is None and model_dir is None and "/" in str(model_id_or_path):
        hf_repo_id = str(model_id_or_path).strip()
    cfg = config
    if cfg is None:
        cfg = AutoConfig.from_pretrained(
            str(model_id_or_path),
            trust_remote_code=trust_remote_code,
        )
    spec = inspect_hf_config(
        cfg,
        model_id_or_path=str(model_id_or_path),
        model_dir=model_dir,
        trust_remote_code=trust_remote_code,
    )
    spec.hf_repo_id = hf_repo_id
    spec.hf_revision = hf_revision
    return spec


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
            hf_repo_id, hf_rev = _extract_hf_snapshot_meta(model_dir)
            if hf_repo_id is not None and hf_rev is not None and _HEX40_RE.match(hf_rev):
                # Content-addressed HF Hub Git LFS commit snapshot: shard-selective workers that
                # only pull their assigned stage shards match a fully-cached coordinator identically.
                h.update(f"|hf_hub_snapshot:{hf_repo_id}@{hf_rev}".encode("utf-8"))
                return h.hexdigest()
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

    # Prefer canonical on-disk config.json when present (immune to minor transformers default drift
    # across physical PCs); fall back to config.to_dict() for in-memory configs.
    cfg_json_path = (model_dir / "config.json") if model_dir is not None else None
    if cfg_json_path is not None and cfg_json_path.is_file():
        cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8-sig"))
    else:
        cfg_dict = resolved_spec.config.to_dict()
    # Strip runtime-only metadata that differs across host paths or minor library versions
    cfg_dict.pop("_name_or_path", None)
    cfg_dict.pop("transformers_version", None)
    canonical_cfg = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=str)
    config_sha256 = hashlib.sha256(canonical_cfg.encode("utf-8")).hexdigest()

    weights_manifest_sha256 = _hash_weights_manifest(model_dir, model, resolved_spec)
    tokenizer_sha256, chat_template_sha256 = _hash_tokenizer_and_chat_template(model_dir, tokenizer)

    resolved_lora = lora_config if lora_config is not None else LoraConfigSpec()
    lora_config_sha256 = resolved_lora.canonical_sha256()

    # Normalize local filesystem paths and HF Hub snapshots so identical models mounted at
    # different paths across physical PCs (e.g. C:\... vs A:\... or ~/.cache/huggingface/hub)
    # produce identical Stage 5 parity identifiers.
    hf_repo_id, _ = _extract_hf_snapshot_meta(model_dir)
    if hf_repo_id is not None:
        resolved_model_id = hf_repo_id
    elif resolved_spec.hf_repo_id:
        resolved_model_id = resolved_spec.hf_repo_id
    elif model_dir is not None:
        resolved_model_id = model_dir.name
    else:
        resolved_model_id = str(model_id_or_path)

    return ModelParityDigest(
        model_id=resolved_model_id,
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
    "ResolvedModelSource",
    "build_meta_model_from_config",
    "get_effective_text_config",
    "resolve_dotted_module",
    "resolve_model_source",
    "inspect_hf_config",
    "inspect_hf_model",
    "compute_model_parity_digest",
]
