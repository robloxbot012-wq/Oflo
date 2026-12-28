"""Unit tests for Ollama/GGUF -> HuggingFace safetensors model resolution and HF Hub parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import Qwen2Config

from oflo_train.model.introspect import (
    _normalize_ollama_or_hf_spec,
    compute_model_parity_digest,
    inspect_hf_model,
    resolve_model_source,
)


def _write_fake_hf_snapshot(
    hub_dir: Path,
    org: str,
    repo: str,
    rev: str,
    *,
    include_shards: bool = True,
) -> Path:
    snap = hub_dir / f"models--{org}--{repo}" / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    refs = hub_dir / f"models--{org}--{repo}" / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(rev, encoding="utf-8")

    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    cfg.save_pretrained(snap)
    index = {
        "metadata": {"total_size": 1024},
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors",
        },
    }
    (snap / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    if include_shards:
        (snap / "model-00001-of-00002.safetensors").write_bytes(b"fake-shard-1")
        (snap / "model-00002-of-00002.safetensors").write_bytes(b"fake-shard-2")
    return snap


def test_normalize_ollama_and_hf_gguf_specs() -> None:
    assert _normalize_ollama_or_hf_spec("hf.co/unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0") == (
        "unsloth/Muse-Glimmer-1.5-30B",
        "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    )
    assert _normalize_ollama_or_hf_spec("unsloth/Qwen4-35B-A3B-GGUF:IQ4_XS") == (
        "unsloth/Qwen4-35B-A3B",
        "unsloth/Qwen4-35B-A3B-GGUF",
    )
    assert _normalize_ollama_or_hf_spec("qwen4-35b-a3b:iq4xs") == ("qwen4-35b-a3b", None)
    assert _normalize_ollama_or_hf_spec("Qwen/Qwen4-35B-A3B") == ("Qwen/Qwen4-35B-A3B", None)


def test_resolve_ollama_tags_from_local_hf_cache_and_selective_shard_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rev = "a" * 40
    hub_a = tmp_path / "pc_a" / "hub"
    hub_b = tmp_path / "pc_b" / "hub"
    snap_a = _write_fake_hf_snapshot(hub_a, "Qwen", "Qwen4-35B-A3B", rev, include_shards=True)
    snap_b = _write_fake_hf_snapshot(hub_b, "Qwen", "Qwen4-35B-A3B", rev, include_shards=False)

    monkeypatch.setenv("HF_HOME", str(tmp_path / "pc_a"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    res_short = resolve_model_source("qwen4-35b-a3b:iq4xs", allow_hub_lookup=False)
    assert res_short.canonical_id == "Qwen/Qwen4-35B-A3B"
    assert res_short.model_dir == snap_a

    res_gguf = resolve_model_source("hf.co/Qwen/Qwen4-35B-A3B-GGUF:Q8_0", allow_hub_lookup=False)
    assert res_gguf.canonical_id == "Qwen/Qwen4-35B-A3B"
    assert res_gguf.model_dir == snap_a

    # PC A (all shards cached) and PC B (metadata+index only, selective shard download) MUST match Stage 5 parity!
    spec_a = inspect_hf_model(snap_a)
    spec_b = inspect_hf_model(snap_b)
    p_a = compute_model_parity_digest(snap_a, spec=spec_a)
    p_b = compute_model_parity_digest(snap_b, spec=spec_b)
    assert p_a.model_id == "Qwen/Qwen4-35B-A3B"
    assert p_b.model_id == "Qwen/Qwen4-35B-A3B"
    assert p_a.weights_manifest_sha256 == p_b.weights_manifest_sha256
    assert p_a.config_sha256 == p_b.config_sha256
    assert p_a == p_b


def test_resolve_unknown_short_ollama_tag_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")
    with pytest.raises(FileNotFoundError, match="Cannot resolve Ollama/model tag"):
        resolve_model_source("nonexistent-custom-tag:q4", allow_hub_lookup=False)
