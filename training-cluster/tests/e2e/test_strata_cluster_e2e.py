"""Gate 3, Gate 4, and Gate 5 E2E tests: 2-node Strata 1F1B & DiLoCo, GGUF LoRA export, and 100-step resilience."""

from __future__ import annotations

import json
import math
import socket
import threading
from pathlib import Path
from typing import Any, Dict, List

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from oflo_train.backends.base import detect_best_backend
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.loop_supervisor import AtomicCheckpointStore, NanGuard
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from dataclasses import dataclass

from oflo_train.engine.workloads import (
    DPOWorkload,
    DPOWorkloadConfig,
    GRPOWorkload,
    GRPOWorkloadConfig,
    SFTWorkload,
    SFTWorkloadConfig,
)
from oflo_train.export import export_peft_to_gguf_lora, export_pipeline, verify_gguf_lora_adapter
from oflo_train.model.calibrator import OomRecoveryController
from oflo_train.model.introspect import inspect_hf_config
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.model.strata_experts import build_stage_optimizer
from oflo_train.oflo_bridge import OfloStatusBridge
from oflo_train.schemas import LoraConfigSpec, StrataOffloadConfig
from oflo_train.transport.nat_tcp import NatTcpTransport


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_paired_nat_tcp(
    *,
    fwd_codec: str = "bf16_raw",
    bwd_codec: str = "bf16_raw",
    coll_codec: str = "int8_zstd",
) -> tuple[NatTcpTransport, NatTcpTransport]:
    port = _free_tcp_port()
    token = "0123456789abcdef0123456789abcdef"
    t0 = NatTcpTransport(
        rank=0,
        world_size=2,
        token=token,
        bind_host="127.0.0.1",
        data_port=port,
        listen=True,
        fwd_codec=fwd_codec,  # type: ignore[arg-type]
        bwd_codec=bwd_codec,  # type: ignore[arg-type]
        coll_codec=coll_codec,  # type: ignore[arg-type]
    )
    t1 = NatTcpTransport(
        rank=1,
        world_size=2,
        token=token,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", t0.bound_port)},
        fwd_codec=fwd_codec,  # type: ignore[arg-type]
        bwd_codec=bwd_codec,  # type: ignore[arg-type]
        coll_codec=coll_codec,  # type: ignore[arg-type]
    )
    t0.wait_until_connected(timeout_sec=10.0)
    t1.wait_until_connected(timeout_sec=10.0)
    return t0, t1


class _SimpleTok:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "ok " + " ".join(str(x) for x in ids)


@dataclass
class _FastRewardBatchResult:
    scores: list[float]
    mean_reward: float
    pass_rate: float
    timed_out_indices: list[int]


class _FastInProcessVerifier:
    def evaluate(self, decoded: list[str], metas: list[dict[str, Any]]) -> _FastRewardBatchResult:
        scores = [1.0 if "ok" in text else 0.0 for text in decoded]
        return _FastRewardBatchResult(
            scores=scores,
            mean_reward=sum(scores) / max(1, len(scores)),
            pass_rate=sum(1 for s in scores if s > 0.5) / max(1, len(scores)),
            timed_out_indices=[],
        )


# ---------------------------------------------------------------------------
# Gate 3A: 2-Node Loopback 1F1B Pipeline with Strata (Zero Expert LAN Traffic)
# ---------------------------------------------------------------------------


def test_gate3_two_node_strata_pipeline_1f1b_zero_expert_lan_bytes(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    src = Qwen3MoeForCausalLM(cfg).to(torch.float32)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, target_modules=spec.linear_target_modules)

    s0_cfg = StrataOffloadConfig(
        mode="auto", active=True, fit_tier="cluster_strata_1f1b",
        vram_cache_mb=1, ram_cache_mb=1, nvme_cache_dir=str(tmp_path / "nvme_s0"),
        routed_expert_lora=True,
    )
    s1_cfg = StrataOffloadConfig(
        mode="auto", active=True, fit_tier="cluster_strata_1f1b",
        vram_cache_mb=1, ram_cache_mb=1, nvme_cache_dir=str(tmp_path / "nvme_s1"),
        routed_expert_lora=True,
    )

    stage0 = load_pipeline_stage(
        spec, stage_index=0, num_stages=2, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec,
        source_model=src, strata_config=s0_cfg,
    )
    stage1 = load_pipeline_stage(
        spec, stage_index=1, num_stages=2, layer_start=2, layer_end=4,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec,
        source_model=src, strata_config=s1_cfg,
    )
    t0, t1 = _make_paired_nat_tcp(fwd_codec="fp32_raw", bwd_codec="fp32_raw")
    wire_bytes = [0]

    def _spy_send(tr: NatTcpTransport) -> None:
        orig = tr._enqueue_and_send_frame

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            payload = kwargs.get("payload") if "payload" in kwargs else args[-1]
            wire_bytes[0] += len(payload)
            return orig(*args, **kwargs)

        tr._enqueue_and_send_frame = _wrapped  # type: ignore[method-assign]

    _spy_send(t0)
    _spy_send(t1)
    try:
        eng0 = Asymmetric1F1BEngine(stage0, t0, lr=1e-2, fwd_codec="fp32_raw", bwd_codec="fp32_raw")
        eng1 = Asymmetric1F1BEngine(stage1, t1, lr=1e-2, fwd_codec="fp32_raw", bwd_codec="fp32_raw")

        mbs = [
            {"input_ids": torch.randint(0, 128, (2, 16)), "labels": torch.randint(0, 128, (2, 16))}
            for _ in range(8)
        ]
        for mb in mbs:
            mb["labels"] = mb["input_ids"].clone()

        losses0: list[float] = []
        losses1: list[float] = []
        errs: list[BaseException] = []

        def _run_rank1() -> None:
            try:
                for step_i in range(4):
                    r1 = eng1.run_step(mbs, step_id=step_i + 1)
                    losses1.append(r1.loss)
            except BaseException as exc:
                errs.append(exc)

        th = threading.Thread(target=_run_rank1, daemon=True)
        th.start()
        for step_i in range(4):
            r0 = eng0.run_step(mbs, step_id=step_i + 1)
            losses0.append(r0.loss)
        th.join(timeout=30.0)
        assert not errs, f"Stage 1 failed: {errs[0]}"
        assert len(losses0) == 4 and len(losses1) == 4
        assert losses0[-1] < losses0[0], f"Expected 1F1B Strata loss drop, got {losses0}"
        assert abs(losses0[-1] - losses1[-1]) < 1e-5

        # Verify ZERO routed-expert weights crossed TCP:
        # Total routed expert FP32 footprint = 4 layers * 16 experts * 3 * 64 * 64 * 4B = 3,145,728 bytes (3.15 MB)
        # Actual TCP traffic over 4 steps * 8 mbs * 2*(2*16*64*4B) = ~524 KB (boundary activations/grads ONLY!)
        expert_bytes_total = spec.total_routed_expert_param_count * 4
        wire_sent_total = wire_bytes[0]
        assert wire_sent_total > 0
        assert wire_sent_total < expert_bytes_total * 0.45, (
            f"TCP traffic ({wire_sent_total} B) looks too large vs expert footprint ({expert_bytes_total} B)"
        )
        # Verify each stage ONLY opened its own local layers in NVMe
        assert stage0.strata_store is not None and sorted(stage0.strata_store.arenas.keys()) == [0, 1]
        assert stage1.strata_store is not None and sorted(stage1.strata_store.arenas.keys()) == [2, 3]
    finally:
        t0.close()
        t1.close()
        stage0.close_strata()
        stage1.close_strata()


# ---------------------------------------------------------------------------
# Gate 3B: 2-Node Loopback Weighted DiLoCo with Strata (Wi-Fi / Sparse Deltas)
# ---------------------------------------------------------------------------


def test_gate3_two_node_strata_weighted_diloco_sparse_dirty_sync(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    src = Qwen3MoeForCausalLM(cfg).to(torch.float32)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, target_modules=spec.linear_target_modules)

    s0 = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec,
        source_model=src,
        strata_config=StrataOffloadConfig(
            active=True, fit_tier="cluster_strata_diloco",
            vram_cache_mb=1, ram_cache_mb=1, nvme_cache_dir=str(tmp_path / "d0"),
            routed_expert_lora=True,
        ),
    )
    s1 = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec,
        source_model=src,
        strata_config=StrataOffloadConfig(
            active=True, fit_tier="cluster_strata_diloco",
            vram_cache_mb=1, ram_cache_mb=1, nvme_cache_dir=str(tmp_path / "d1"),
            routed_expert_lora=True,
        ),
    )
    # Match initial LoRA weights across replicas
    s1.load_adapter_state_dict(s0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True))

    t0, t1 = _make_paired_nat_tcp(coll_codec="int8_zstd")
    try:
        d0 = WeightedDiLoCoEngine(s0, t0, h_sync=2, inner_lr=5e-3, coll_codec="int8_zstd")
        d1 = WeightedDiLoCoEngine(s1, t1, h_sync=2, inner_lr=5e-3, coll_codec="int8_zstd")

        tok0 = torch.randint(0, 128, (2, 16))
        tok1 = torch.randint(0, 128, (2, 16))
        b0 = [{"input_ids": tok0, "labels": tok0.clone()}]
        b1 = [{"input_ids": tok1, "labels": tok1.clone()}]

        res1_box: list[Any] = []
        err_box: list[BaseException] = []

        def _worker() -> None:
            try:
                d1.broadcast_initial_weights()
                for r in range(2):
                    res1_box.append(d1.run_round(b1, round_idx=r))
            except BaseException as exc:
                err_box.append(exc)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        d0.broadcast_initial_weights()
        res0 = [d0.run_round(b0, round_idx=r) for r in range(2)]
        th.join(timeout=30.0)
        assert not err_box, f"DiLoCo worker failed: {err_box[0]}"
        assert len(res0) == 2 and len(res1_box) == 2
        assert res0[-1].loss < res0[0].loss

        # Verify exact post-sync weight parity across both Wi-Fi replicas (dense + routed LoRA!)
        sd0 = s0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        sd1 = s1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        for k, v0 in sd0.items():
            if k in sd1:
                assert float((v0 - sd1[k]).abs().max().item()) < 1e-5, f"Replica drift on {k}"
    finally:
        t0.close()
        t1.close()
        s0.close_strata()
        s1.close_strata()


# ---------------------------------------------------------------------------
# Gate 4: Native GGUF LoRA Export, RoPE Permutation & Windows Zero-WinError32
# ---------------------------------------------------------------------------


def test_gate4_gguf_lora_export_rope_permutation_rslora_and_windows_atomic_replace(tmp_path: Path) -> None:
    torch.manual_seed(55)
    r = 8
    alpha = 16.0

    # --- Case 1: Mixtral (LLAMA arch, interleaved RoPE permute on q_proj & k_proj!) ---
    mix_ad = tmp_path / "mixtral_ad"
    mix_ad.mkdir()
    (mix_ad / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": True, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    n_h, n_kv, hd = 4, 2, 16
    q_b = torch.arange(n_h * hd * r, dtype=torch.float32).reshape(n_h * hd, r) * 0.01
    k_b = torch.arange(n_kv * hd * r, dtype=torch.float32).reshape(n_kv * hd, r) * 0.01
    v_b = torch.arange(n_kv * hd * r, dtype=torch.float32).reshape(n_kv * hd, r) * 0.01
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, n_h * hd),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b,
            "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": torch.randn(r, n_h * hd),
            "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": k_b,
            "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(r, n_h * hd),
            "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": v_b,
        },
        str(mix_ad / "adapter_model.safetensors"),
    )
    mix_cfg = {
        "model_type": "mixtral",
        "num_hidden_layers": 2,
        "num_attention_heads": n_h,
        "num_key_value_heads": n_kv,
    }
    mix_out = tmp_path / "mixtral_lora.gguf"
    # Export TWICE to the exact same path on Windows -> proves ZERO [WinError 32] memmap lock!
    for _ in range(2):
        out_p, n_exp, n_skip = export_peft_to_gguf_lora(
            base_model_dir=None, adapter_dir=mix_ad, out_gguf=mix_out, base_config=mix_cfg
        )
        assert out_p == mix_out and n_exp == 3 and n_skip == 0

    meta = verify_gguf_lora_adapter(mix_out)
    assert meta["architecture"] == "llama"
    assert abs(meta["alpha"] - (alpha * math.sqrt(r))) < 1e-3

    # Verify exact RoPE permutation on attn_q.weight.lora_b and NON-permutation on attn_v.weight.lora_b
    reader = gguf.GGUFReader(str(mix_out))
    try:
        t_by_name = {t.name: np.asarray(t.data, dtype=np.float16).copy() for t in reader.tensors}
    finally:
        mm = getattr(getattr(reader, "data", None), "_mmap", None)
        if mm is not None:
            mm.close()
        del reader

    expected_q_b = q_b.view(n_h, 2, hd // 2, r).transpose(1, 2).contiguous().reshape(n_h * hd, r).numpy().astype(np.float16)
    assert np.allclose(t_by_name["blk.0.attn_q.weight.lora_b"], expected_q_b, atol=1e-3)
    assert np.allclose(t_by_name["blk.0.attn_v.weight.lora_b"], v_b.numpy().astype(np.float16), atol=1e-3)

    # --- Case 2: Qwen3-MoE (NeoX RoPE -> NO permute; dense & shared_expert regex fallback; 3D routed skipped) ---
    q3_ad = tmp_path / "qwen3_ad"
    q3_ad.mkdir()
    (q3_ad / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": False, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, 64),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b,
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": torch.randn(r, 64),
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": torch.randn(128, r),
            "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_A.weight": torch.randn(r, 128),
            "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_B.weight": torch.randn(64, r),
            "base_model.model.model.layers.1.mlp.experts.0.gate_up_proj.lora_A.weight": torch.randn(r, 64),
            "base_model.model.model.layers.1.mlp.experts.0.gate_up_proj.lora_B.weight": torch.randn(128, r),
        },
        str(q3_ad / "adapter_model.safetensors"),
    )
    q3_base = tmp_path / "qwen3_base"
    q3_base.mkdir()
    (q3_base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2}),
        encoding="utf-8",
    )
    res = export_pipeline(base_model_dir=q3_base, adapter_dir=q3_ad, output_dir=tmp_path / "q3_out", fmt="gguf_lora")
    assert res.verified_reload is True and res.lora_pairs_merged == 3 and res.skipped_routed_pairs == 1
    assert res.gguf_path is not None and res.gguf_path.is_file()

    reader2 = gguf.GGUFReader(str(res.gguf_path))
    try:
        t2 = {t.name: np.asarray(t.data, dtype=np.float16).copy() for t in reader2.tensors}
    finally:
        mm2 = getattr(getattr(reader2, "data", None), "_mmap", None)
        if mm2 is not None:
            mm2.close()
        del reader2
    # NeoX Qwen3 MUST NOT permute attn_q lora_B!
    assert np.allclose(t2["blk.0.attn_q.weight.lora_b"], q_b.numpy().astype(np.float16), atol=1e-3)
    assert "blk.0.ffn_gate.weight.lora_a" in t2
    assert "blk.1.ffn_down_shexp.weight.lora_a" in t2

    # --- Case 3: DeepSeek-V3 MLA (permute ONLY trailing qk_rope_head_dim slice!) ---
    ds_ad = tmp_path / "ds_ad"
    ds_ad.mkdir()
    (ds_ad / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": True, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    kv_rank, rope_d = 24, 8
    kv_a_b = torch.arange((kv_rank + rope_d) * r, dtype=torch.float32).reshape(kv_rank + rope_d, r) * 0.01
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.kv_a_proj_with_mqa.lora_A.weight": torch.randn(r, 64),
            "base_model.model.model.layers.0.self_attn.kv_a_proj_with_mqa.lora_B.weight": kv_a_b,
        },
        str(ds_ad / "adapter_model.safetensors"),
    )
    ds_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "kv_lora_rank": kv_rank,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": rope_d,
    }
    ds_out = tmp_path / "ds_lora.gguf"
    export_peft_to_gguf_lora(base_model_dir=None, adapter_dir=ds_ad, out_gguf=ds_out, base_config=ds_cfg)
    reader3 = gguf.GGUFReader(str(ds_out))
    try:
        t3 = {t.name: np.asarray(t.data, dtype=np.float16).copy() for t in reader3.tensors}
    finally:
        mm3 = getattr(getattr(reader3, "data", None), "_mmap", None)
        if mm3 is not None:
            mm3.close()
        del reader3
    got_kv = t3["blk.0.attn_kv_a_mqa.weight.lora_b"]
    # First kv_rank rows untouched; trailing rope_d rows interleaved-permuted!
    assert np.allclose(got_kv[:kv_rank], kv_a_b[:kv_rank].numpy().astype(np.float16), atol=1e-3)
    exp_rope = kv_a_b[kv_rank:].view(2, rope_d // 2, r).transpose(0, 1).contiguous().reshape(rope_d, r).numpy().astype(np.float16)
    assert np.allclose(got_kv[kv_rank:], exp_rope, atol=1e-3)


# ---------------------------------------------------------------------------
# Gate 5: 100-Step Multi-Workload Resilience & Hardware Maximization Gate
# ---------------------------------------------------------------------------


def test_gate5_100_step_multi_workload_resilience_pause_oom_nanguard_and_bridge(tmp_path: Path) -> None:
    torch.manual_seed(77)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    compute_dtype = "bf16" if use_cuda else "fp32"
    quant_mode = "nf4" if use_cuda else "none"

    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    src = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16 if use_cuda else torch.float32)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, target_modules=spec.linear_target_modules)
    strata_cfg = StrataOffloadConfig(
        mode="auto",
        active=True,
        fit_tier="vram_ram_nvme_stream",
        vram_cache_mb=1,
        ram_cache_mb=1,
        nvme_cache_dir=str(tmp_path / "gate5_nvme"),
        routed_expert_lora=True,
    )

    stage = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device=device, compute_dtype=compute_dtype, quantization_mode=quant_mode,
        lora_config=lora_spec, grad_checkpointing=True, source_model=src,
        strata_config=strata_cfg,
    )
    assert stage.strata_store is not None
    opt = build_stage_optimizer(stage, lr=2e-3, weight_decay=0.01)
    nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-6)
    oom_ctrl = OomRecoveryController(
        global_batch_size=8, micro_batch_size=2, num_microbatches=4, grad_accum_steps=4,
        grad_checkpointing=True, max_seq_len=32,
        strata_vram_cache_shrink_cb=stage.strata_store.shrink_vram_cache,
    )
    ckpt_store = AtomicCheckpointStore(tmp_path / "gate5_ckpts")
    bridge = OfloStatusBridge(
        status_path=tmp_path / "training-status.json",
        run_id="gate5-100step",
        base_model_label="qwen3-moe-strata-test",
    )

    sft = SFTWorkload(SFTWorkloadConfig(chunk_size=32, max_grad_norm=1.0))
    dpo = DPOWorkload(DPOWorkloadConfig(beta=0.1, max_grad_norm=1.0))
    grpo = GRPOWorkload(
        GRPOWorkloadConfig(group_size=2, max_new_tokens=4, max_grad_norm=1.0),
        reward_verifier=_FastInProcessVerifier(),  # type: ignore[arg-type]
    )
    tok = _SimpleTok()

    sft_ids = torch.randint(3, 120, (2, 16), device=device)
    sft_batch = {"input_ids": sft_ids, "labels": sft_ids.clone()}
    dpo_batch = {
        "chosen_input_ids": torch.randint(3, 120, (2, 12), device=device),
        "chosen_attention_mask": torch.ones((2, 12), dtype=torch.long, device=device),
        "chosen_labels": torch.randint(3, 120, (2, 12), device=device),
        "rejected_input_ids": torch.randint(3, 120, (2, 12), device=device),
        "rejected_attention_mask": torch.ones((2, 12), dtype=torch.long, device=device),
        "rejected_labels": torch.randint(3, 120, (2, 12), device=device),
    }
    grpo_prompts = torch.randint(3, 120, (1, 8), device=device)
    grpo_mask = torch.ones_like(grpo_prompts)
    grpo_metas = [{"plugin": "regex_format", "pattern": "ok"}]

    completed_steps = 0
    try:
        for step in range(1, 101):
            nan_guard.capture_pre_step_snapshot(stage)

            if step <= 50 or step > 80:
                res = sft.step_solo(stage, sft_batch, opt)
            elif step <= 70:
                res = dpo.step_solo(stage, dpo_batch, opt)
            else:
                res = grpo.step_solo(stage, grpo_prompts, grpo_mask, tok, grpo_metas, opt)

            assert math.isfinite(res.loss), f"Non-finite loss at step {step}: {res.loss}"
            completed_steps += 1

            # Step 50: pause-for-query full VRAM release + atomic checkpoint save/verify/reload + resume
            if step == 50:
                sd_before = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
                ckpt_dir = ckpt_store.save_round(
                    1, sd_before, {"r": 4, "lora_alpha": 8, "use_rslora": True},
                    {"round": 1, "completed_rounds": 1, "global_step": step},
                    optimizer_state=opt.state_dict(),
                )
                assert ckpt_store.verify_checkpoint(ckpt_dir)
                stage.release_strata_gpu()
                assert stage.strata_store.telemetry_snapshot()["vram_cache_used_mb"] == 0.0
                loaded = ckpt_store.load_checkpoint(ckpt_dir)
                stage.load_adapter_state_dict(loaded.adapter_state_dict, strict=False)

            # Step 65: Inject NaN into BOTH GPU dense LoRA & CPU routed LoRA -> NanGuard atomic rollback!
            if step == 65:
                nan_guard.capture_pre_step_snapshot(stage)
                first_p = stage.trainable_parameters()[0]
                with torch.no_grad():
                    first_p.grad = torch.full_like(first_p, float("nan"))
                assert stage.strata_store.lora_bank is not None
                any_ent = next(iter(stage.strata_store.lora_bank.entries.values()))
                any_ent.g_a_gu = torch.full_like(any_ent.a_gu, float("nan"))
                stage.strata_store.lora_bank.dirty_step.add(next(iter(stage.strata_store.lora_bank.entries.keys())))
                ng = nan_guard.inspect_before_step(model=stage, optimizer=opt, loss=float("nan"), grad_norm=float("nan"), step_id=step)
                assert ng.ok is False and ng.rolled_back is True
                assert nan_guard.rollback_count >= 1
                assert all(torch.isfinite(p).all() for p in stage.trainable_parameters())
                assert all(torch.isfinite(e.a_gu).all() for e in stage.strata_store.lora_bank.entries.values())

            # Step 75: Simulated OOM -> Level-1 Strata VRAM cache shrink (preserves micro_batch_size!)
            if step == 75 and use_cuda and stage.strata_store.n_vram_slots > 0:
                dec = oom_ctrl.on_oom(step=step)
                assert dec.strata_cache_shrunk is True and dec.micro_batch_size == 2
                assert stage.strata_store.cache_oom_evictions >= 1

        assert completed_steps == 100

        # Emit final camelCase bridge status and verify Strata telemetry DTO
        snap = stage.strata_store.telemetry_snapshot(exported_gguf_lora_path=str(tmp_path / "adapter-lora-f16.gguf"))
        written = bridge.write_snapshot(
            {
                "state": "completed",
                "step": 100,
                "total_steps": 100,
                "loss": 1.23,
                "strata_training": snap,
                "exported_gguf_lora_path": snap["exported_gguf_lora_path"],
            }
        )
        st = written["strataTraining"]
        assert st["active"] is True
        assert st["routedExpertLora"] is True
        assert abs((st["vramHitRate"] + st["ramHitRate"] + st["nvmeHitRate"]) - 1.0) < 0.02
        assert st["h2dOverlapPct"] > 0.0
        assert written["exportedGgufLoraPath"] == str(tmp_path / "adapter-lora-f16.gguf")
    finally:
        stage.close_strata()
