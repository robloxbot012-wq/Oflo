"""Unit & numerical-equivalence tests for data.py, Asymmetric 1F1B, and Weighted DiLoCo over NatTcpTransport."""

from __future__ import annotations

import copy
import socket
import threading
from typing import Any

import peft
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from oflo_train.engine.data import (
    DataCursor,
    PackedBlockDiagonalCollator,
    PrefetchAsyncDataLoader,
    WeightedShardSampler,
)
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from oflo_train.model.calibrator import OomRecoveryController
from oflo_train.model.introspect import inspect_hf_config
from oflo_train.model.stage_loader import (
    build_peft_lora_config,
    chunked_causal_lm_loss,
    load_pipeline_stage,
)
from oflo_train.schemas import LoraConfigSpec
from oflo_train.security import generate_cluster_token
from oflo_train.transport.nat_tcp import NatTcpTransport


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_loopback_pair(
    *,
    fwd_codec: str = "fp32_raw",
    bwd_codec: str = "fp32_raw",
    coll_codec: str = "fp32_raw",
) -> tuple[NatTcpTransport, NatTcpTransport]:
    token = generate_cluster_token()
    port = _free_tcp_port()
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
        bind_host="127.0.0.1",
        data_port=0,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", t0.bound_port)},
        fwd_codec=fwd_codec,  # type: ignore[arg-type]
        bwd_codec=bwd_codec,  # type: ignore[arg-type]
        coll_codec=coll_codec,  # type: ignore[arg-type]
    )
    t0.wait_until_connected(timeout_sec=10.0)
    t1.wait_until_connected(timeout_sec=10.0)
    return t0, t1


def _run_two_threads(fn0, fn1) -> tuple[Any, Any]:
    results: list[Any] = [None, None]
    errors: list[BaseException | None] = [None, None]

    def _wrap(idx: int, fn) -> None:
        try:
            results[idx] = fn()
        except BaseException as exc:
            errors[idx] = exc

    th0 = threading.Thread(target=_wrap, args=(0, fn0))
    th1 = threading.Thread(target=_wrap, args=(1, fn1))
    th0.start()
    th1.start()
    th0.join(timeout=60.0)
    th1.join(timeout=60.0)
    assert not th0.is_alive() and not th1.is_alive(), "Deadlock detected across 2-rank threads!"
    if errors[0] is not None:
        raise errors[0]
    if errors[1] is not None:
        raise errors[1]
    return results[0], results[1]


# ---------------------------------------------------------------------------
# 1. Data Pipeline: WeightedShardSampler, Cursors, Packed Block-Diagonal Mask
# ---------------------------------------------------------------------------


def test_weighted_shard_sampler_disjoint_and_cursor_resume() -> None:
    n = 103
    weights = [0.65, 0.25, 0.10]
    samplers = [
        WeightedShardSampler(n, rank=r, world_size=3, shard_weights=weights, seed=99)
        for r in range(3)
    ]
    shards = [list(s) for s in samplers]

    # Strictly disjoint & exact union == full dataset
    all_seen = [idx for shard in shards for idx in shard]
    assert len(all_seen) == n
    assert set(all_seen) == set(range(n))
    assert len(shards[0]) > len(shards[1]) > len(shards[2]) > 0

    # Deterministic checkpoint cursor mid-epoch resume
    s0_fresh = WeightedShardSampler(n, rank=0, world_size=3, shard_weights=weights, seed=99)
    full_order = list(s0_fresh)

    s0_part = WeightedShardSampler(n, rank=0, world_size=3, shard_weights=weights, seed=99)
    it = iter(s0_part)
    first_half = [next(it) for _ in range(15)]
    cursor = DataCursor.from_dict(s0_part.get_cursor().to_dict())
    assert cursor.sample_offset == 15

    s0_resumed = WeightedShardSampler(n, rank=0, world_size=3, shard_weights=weights, seed=99)
    s0_resumed.load_cursor(cursor)
    second_half = list(s0_resumed)
    assert first_half + second_half == full_order


def test_packed_block_diagonal_collator_prevents_cross_doc_leakage() -> None:
    collator = PackedBlockDiagonalCollator(max_seq_len=16, pad_token_id=0)
    batch = collator(
        [
            {"input_ids": [10, 11, 12, 13, 14]},
            {"input_ids": [20, 21, 22, 23]},
            {"input_ids": [30, 31, 32, 33, 34, 35]},
        ]
    )
    # All 3 fit into 1 row of 15 tokens (5 + 4 + 6 = 15 <= 16)
    assert batch["input_ids"].shape == (1, 15)
    assert batch["position_ids"][0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
    assert batch["cu_seqlens"].tolist() == [0, 5, 9, 15]

    # Boundary labels masked so doc k's last token NEVER predicts doc k+1's first token
    assert batch["labels"][0, 5].item() == -100
    assert batch["labels"][0, 9].item() == -100
    assert batch["labels"][0, 0].item() == 10

    # Verify zero cross-document attention leakage through a real Llama model!
    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    spec = inspect_hf_config(cfg)
    stage = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=1,
        layer_start=0,
        layer_end=2,
        device="cpu",
        compute_dtype="fp32",
        source_model=LlamaForCausalLM(cfg).eval(),
    )
    stage.eval()

    inp_a = batch["input_ids"].clone()
    inp_b = batch["input_ids"].clone()
    # Mutate document 0 completely; document 1 (indices 5..8) MUST remain bit-identical!
    inp_b[0, :5] = torch.tensor([50, 51, 52, 53, 54])

    with torch.no_grad():
        out_a = stage(
            input_ids=inp_a,
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        ).hidden_states
        out_b = stage(
            input_ids=inp_b,
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        ).hidden_states
    assert torch.allclose(out_a[0, 5:9], out_b[0, 5:9], atol=1e-6)
    assert not torch.allclose(out_a[0, :5], out_b[0, :5], atol=1e-4)


def test_prefetch_async_dataloader_cursor_exact() -> None:
    dataset = [{"input_ids": [i + 1, i + 2, i + 3, i + 4]} for i in range(20)]
    sampler = WeightedShardSampler(len(dataset), rank=0, world_size=1, seed=7, shuffle=False)
    collator = PackedBlockDiagonalCollator(max_seq_len=16)

    with PrefetchAsyncDataLoader(
        dataset,
        batch_size=2,
        sampler=sampler,
        collate_fn=collator,
        prefetch_factor=2,
        pin_memory=False,
    ) as loader:
        it = iter(loader)
        b0 = next(it)
        b1 = next(it)
        cursor = loader.get_cursor()
        assert b0["input_ids"].shape[0] >= 1 and b1["input_ids"].shape[0] >= 1
        assert cursor.sample_offset == 4


# ---------------------------------------------------------------------------
# 2. Flagship 1-GPU vs 2-Stage 1F1B Numerical Equivalence over Loopback NatTcpTransport
# ---------------------------------------------------------------------------


def _run_1gpu_vs_2stage_equivalence(
    *,
    device_str: str,
    compute_dtype: str,
    atol: float,
    grad_checkpointing: bool = False,
) -> None:
    torch.manual_seed(2026)
    device = torch.device(device_str)
    torch_dtype = torch.float32 if compute_dtype == "fp32" else torch.bfloat16
    wire_codec = "fp32_raw" if compute_dtype == "fp32" else "bf16_raw"

    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    base_model = LlamaForCausalLM(cfg).to(dtype=torch_dtype)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(
        r=4,
        alpha=8,
        dropout=0.0,
        use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # 1-GPU reference model (single stage spanning [0, 4) with identical PEFT init!)
    ref_stage = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=1,
        layer_start=0,
        layer_end=4,
        device=device,
        compute_dtype=compute_dtype,  # type: ignore[arg-type]
        lora_config=lora_spec,
        grad_checkpointing=grad_checkpointing,
        source_model=copy.deepcopy(base_model),
    )

    # 2-stage pipeline stages initialized with EXACT same LoRA weights from ref_stage
    stage0 = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=2,
        layer_start=0,
        layer_end=2,
        device=device,
        compute_dtype=compute_dtype,  # type: ignore[arg-type]
        lora_config=lora_spec,
        grad_checkpointing=grad_checkpointing,
        source_model=copy.deepcopy(base_model),
    )
    stage1 = load_pipeline_stage(
        spec,
        stage_index=1,
        num_stages=2,
        layer_start=2,
        layer_end=4,
        device=device,
        compute_dtype=compute_dtype,  # type: ignore[arg-type]
        lora_config=lora_spec,
        grad_checkpointing=grad_checkpointing,
        source_model=copy.deepcopy(base_model),
    )
    ref_adapter_sd = ref_stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
    stage0.load_adapter_state_dict(ref_adapter_sd, strict=False)
    stage1.load_adapter_state_dict(ref_adapter_sd, strict=False)

    # Build 3 steps x M=8 microbatches (M >= 4*P!) with VARYING valid token counts across microbatches!
    g = torch.Generator().manual_seed(777)
    steps_data: list[list[dict[str, torch.Tensor]]] = []
    for _step in range(3):
        mbs = []
        for mb_i in range(8):
            ids = torch.randint(1, cfg.vocab_size, (2, 16), generator=g, dtype=torch.long)
            labels = ids.clone()
            # Unequal prompt masking per microbatch tests token-exact global loss scaling!
            labels[:, : (mb_i % 5) + 1] = -100
            mbs.append({"input_ids": ids, "labels": labels})
        steps_data.append(mbs)

    lr = 1e-3
    max_grad_norm = 0.5  # Deliberately active clipping to prove cross-stage FP32 grad-norm parity!

    # ---- Run 1-GPU Reference ----
    ref_opt = torch.optim.AdamW(ref_stage.trainable_parameters(), lr=lr, weight_decay=0.01)
    ref_losses: list[float] = []
    ref_gnorms: list[float] = []
    ref_stage.train()
    for mbs in steps_data:
        ref_opt.zero_grad(set_to_none=True)
        total_valid = sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in mbs)
        step_loss_sum = 0.0
        for mb in mbs:
            out = ref_stage(
                input_ids=mb["input_ids"].to(device),
                labels=mb["labels"].to(device),
                chunk_size=512,
                loss_reduction="sum",
            )
            assert out.loss is not None
            step_loss_sum += float(out.loss.detach().item())
            (out.loss / float(total_valid)).backward()
        gn = float(
            torch.nn.utils.clip_grad_norm_(ref_stage.trainable_parameters(), max_grad_norm).item()
        )
        ref_opt.step()
        ref_losses.append(step_loss_sum / float(total_valid))
        ref_gnorms.append(gn)

    # ---- Run 2-Stage 1F1B over real loopback NatTcpTransport ----
    t0, t1 = _make_loopback_pair(fwd_codec=wire_codec, bwd_codec=wire_codec, coll_codec="fp32_raw")
    try:
        eng0 = Asymmetric1F1BEngine(
            stage0,
            t0,
            lr=lr,
            weight_decay=0.01,
            max_grad_norm=max_grad_norm,
            chunk_size=512,
            enforce_min_microbatches=True,
        )
        eng1 = Asymmetric1F1BEngine(
            stage1,
            t1,
            lr=lr,
            weight_decay=0.01,
            max_grad_norm=max_grad_norm,
            chunk_size=512,
            enforce_min_microbatches=True,
        )

        for step_idx, mbs in enumerate(steps_data):
            r0, r1 = _run_two_threads(
                lambda m=mbs, s=step_idx: eng0.run_step(m, step_id=s),
                lambda m=mbs, s=step_idx: eng1.run_step(m, step_id=s),
            )
            assert r0.loss == pytest.approx(r1.loss, abs=1e-6)
            assert r0.grad_norm == pytest.approx(r1.grad_norm, abs=1e-6)
            assert abs(r0.loss - ref_losses[step_idx]) <= atol, (
                f"Step {step_idx} loss drift: 1F1B={r0.loss} vs 1GPU={ref_losses[step_idx]}"
            )
            assert abs(r0.grad_norm - ref_gnorms[step_idx]) <= atol * 10.0, (
                f"Step {step_idx} grad_norm drift: 1F1B={r0.grad_norm} vs 1GPU={ref_gnorms[step_idx]}"
            )

        # Verify gathered canonical PEFT adapter weights match 1-GPU within exact tolerance!
        final_ref_sd = ref_stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        gathered_sd = {
            **stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
            **stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
        }
        assert set(gathered_sd.keys()) == set(final_ref_sd.keys())
        for k in sorted(final_ref_sd.keys()):
            diff = (gathered_sd[k].float() - final_ref_sd[k].float()).abs().max().item()
            assert diff <= atol, f"Adapter weight {k} max diff {diff} > atol={atol}"
    finally:
        t0.close()
        t1.close()


def test_1gpu_vs_2stage_1f1b_equivalence_fp32_over_nat_tcp() -> None:
    _run_1gpu_vs_2stage_equivalence(
        device_str="cpu",
        compute_dtype="fp32",
        atol=1e-5,
        grad_checkpointing=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 equivalence test")
def test_1gpu_vs_2stage_1f1b_equivalence_bf16_cuda_over_nat_tcp() -> None:
    _run_1gpu_vs_2stage_equivalence(
        device_str="cuda:0",
        compute_dtype="bf16",
        atol=5e-3,
        grad_checkpointing=True,
    )


def test_1f1b_coordinated_abort_step_oom_recovery_and_hooks() -> None:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    base = LlamaForCausalLM(cfg)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, dropout=0.0, target_modules=["q_proj", "v_proj"])

    stage0 = load_pipeline_stage(
        spec, stage_index=0, num_stages=2, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=copy.deepcopy(base),
    )
    stage1 = load_pipeline_stage(
        spec, stage_index=1, num_stages=2, layer_start=2, layer_end=4,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=copy.deepcopy(base),
    )
    t0, t1 = _make_loopback_pair(fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw")
    try:
        ctrl0 = OomRecoveryController(
            global_batch_size=16, micro_batch_size=2, num_microbatches=8,
            grad_accum_steps=1, grad_checkpointing=False, max_seq_len=32,
            num_stages=2, parallelism_mode="pipeline_1f1b",
        )
        ctrl1 = OomRecoveryController(
            global_batch_size=16, micro_batch_size=2, num_microbatches=8,
            grad_accum_steps=1, grad_checkpointing=False, max_seq_len=32,
            num_stages=2, parallelism_mode="pipeline_1f1b",
        )
        eng0 = Asymmetric1F1BEngine(stage0, t0, lr=1e-3, oom_controller=ctrl0)
        eng1 = Asymmetric1F1BEngine(stage1, t1, lr=1e-3, oom_controller=ctrl1)

        mbs = [
            {
                "input_ids": torch.randint(1, 60, (2, 10)),
                "labels": torch.randint(1, 60, (2, 10)),
            }
            for _ in range(8)
        ]

        # Inject simulated OOM on Stage 1 microbatch 2 of attempt 0!
        def _oom_once(attempt: int, mb_idx: int) -> None:
            if attempt == 0 and mb_idx == 2:
                raise RuntimeError("CUDA out of memory (simulated)")

        r0, r1 = _run_two_threads(
            lambda: eng0.run_step(mbs, step_id=0),
            lambda: eng1.run_step(mbs, step_id=0, inject_oom_hook=_oom_once),
        )
        assert r0.aborted_retries == 1 and r1.aborted_retries == 1
        assert stage0.gradient_checkpointing is True and stage1.gradient_checkpointing is True
        assert r0.loss == pytest.approx(r1.loss, abs=1e-6)

        # Verify forward_only_no_grad(disable_adapters=True) matches untouched base model
        probe_batch = {"input_ids": torch.randint(1, 60, (2, 8))}
        with torch.no_grad():
            expected_logits = base(input_ids=probe_batch["input_ids"]).logits
        _, pipe_logits = _run_two_threads(
            lambda: eng0.forward_only_no_grad(probe_batch, disable_adapters=True),
            lambda: eng1.forward_only_no_grad(probe_batch, disable_adapters=True),
        )
        assert pipe_logits is not None
        assert torch.allclose(pipe_logits, expected_logits, atol=1e-5)

        # Verify stage-local DynamicCache pipelined decode_wave matches 1-GPU greedy decode!
        prompt = torch.randint(1, 60, (1, 5))
        with stage0.disable_adapters(), stage1.disable_adapters():
            roll0, roll1 = _run_two_threads(
                lambda: eng0.decode_wave(prompt, group_size=1, max_new_tokens=6, temperature=0.0, eos_token_id=63),
                lambda: eng1.decode_wave(prompt, group_size=1, max_new_tokens=6, temperature=0.0, eos_token_id=63),
            )
        assert torch.equal(roll0.completion_ids, roll1.completion_ids)

        # Compare token-for-token with greedy base model generation
        base.eval()
        cur = prompt.clone()
        expected_gen = []
        with torch.no_grad():
            for _ in range(roll0.completion_ids.shape[1]):
                nxt = base(input_ids=cur).logits[:, -1, :].argmax(dim=-1)
                expected_gen.append(nxt)
                cur = torch.cat([cur, nxt.unsqueeze(-1)], dim=1)
        assert torch.equal(roll0.completion_ids, torch.stack(expected_gen, dim=1))
    finally:
        t0.close()
        t1.close()


# ---------------------------------------------------------------------------
# 3. Equal-H_sync Throughput-Weighted DiLoCo (Outer Nesterov + Error-Feedback + External Hook)
# ---------------------------------------------------------------------------


def test_weighted_diloco_outer_nesterov_error_feedback_and_external_hook() -> None:
    t0, t1 = _make_loopback_pair(coll_codec="fp32_raw")
    try:
        # Exact closed-form verification of FP32 token-weighted outer Nesterov momentum
        e0 = WeightedDiLoCoEngine(None, t0, outer_lr=0.7, outer_momentum=0.9, coll_codec="fp32_raw")
        e1 = WeightedDiLoCoEngine(None, t1, outer_lr=0.7, outer_momentum=0.9, coll_codec="fp32_raw")

        anchor = {"w": torch.tensor([10.0, 20.0], dtype=torch.float32)}
        # Rank 0 processed 300 tokens -> moved weight by -1.0 (delta = anchor - updated = +1.0)
        upd0 = {"w": torch.tensor([9.0, 19.0], dtype=torch.float32)}
        # Rank 1 processed 100 tokens -> moved weight by -3.0 (delta = +3.0)
        upd1 = {"w": torch.tensor([7.0, 17.0], dtype=torch.float32)}

        # Expected token-weighted pseudo-gradient: g = (300/400)*1.0 + (100/400)*3.0 = 1.5
        # Round 0: v1 = g = 1.5, nesterov = 0.7 * (0.9 * 1.5 + 1.5) = 0.7 * 2.85 = 1.995
        # theta_1 = anchor - 1.995 = [8.005, 18.005]
        s0, s1 = _run_two_threads(
            lambda: e0.run_external_round(round_idx=0, anchor_state_dict=anchor, updated_state_dict=upd0, local_tokens=300),
            lambda: e1.run_external_round(round_idx=0, anchor_state_dict=anchor, updated_state_dict=upd1, local_tokens=100),
        )
        expected_r0 = torch.tensor([8.005, 18.005], dtype=torch.float32)
        assert torch.allclose(s0.synced_state_dict["w"], expected_r0, atol=1e-5)
        assert torch.allclose(s1.synced_state_dict["w"], expected_r0, atol=1e-5)
        assert s0.total_tokens == 400 and s1.total_tokens == 400
    finally:
        t0.close()
        t1.close()

    # Now test full native Equal-H_sync Weighted DiLoCo with int8_zstd error-feedback residual e_i!
    torch.manual_seed(99)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, dropout=0.0, target_modules=["q_proj", "v_proj"])

    m0 = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=copy.deepcopy(base),
    )
    m1 = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=copy.deepcopy(base),
    )

    t0_c, t1_c = _make_loopback_pair(coll_codec="int8_zstd")
    try:
        # Equal H_sync=3 inner steps, asymmetric local grad_accum (2 vs 1 -> B_0 = 2 * B_1)!
        d0 = WeightedDiLoCoEngine(
            m0, t0_c, h_sync=3, micro_batch_size=1, grad_accum_steps=2,
            inner_lr=2e-3, outer_lr=0.7, outer_momentum=0.9, coll_codec="int8_zstd",
        )
        d1 = WeightedDiLoCoEngine(
            m1, t1_c, h_sync=3, micro_batch_size=1, grad_accum_steps=1,
            inner_lr=2e-3, outer_lr=0.7, outer_momentum=0.9, coll_codec="int8_zstd",
        )

        # Broadcast initial weights so both start identically
        _run_two_threads(d0.broadcast_initial_weights, d1.broadcast_initial_weights)
        sd0_init = m0.adapter_state_dict(detach_cpu=True)
        sd1_init = m1.adapter_state_dict(detach_cpu=True)
        for k in sd0_init:
            assert torch.allclose(sd0_init[k], sd1_init[k], atol=1e-6)

        batches0 = [
            {"input_ids": torch.randint(1, 60, (1, 12)), "labels": torch.randint(1, 60, (1, 12))}
            for _ in range(6)
        ]
        batches1 = [
            {"input_ids": torch.randint(1, 60, (1, 12)), "labels": torch.randint(1, 60, (1, 12))}
            for _ in range(3)
        ]

        res0, res1 = _run_two_threads(
            lambda: d0.run_round(batches0, round_idx=0),
            lambda: d1.run_round(batches1, round_idx=0),
        )
        assert res0.inner_steps == 3 and res1.inner_steps == 3
        assert res0.outer_delta_norm > 0.0
        # Error-feedback residual e_i populated cleanly under int8_zstd quantization!
        assert len(d0.error_feedback) > 0 and res0.residual_norm >= 0.0
        # Both replicas synchronized to bit-identical weights after outer Nesterov broadcast!
        sd0_post = m0.adapter_state_dict(detach_cpu=True)
        sd1_post = m1.adapter_state_dict(detach_cpu=True)
        for k in sd0_post:
            assert torch.allclose(sd0_post[k], sd1_post[k], atol=1e-6)

        # Persistent inner AdamW state exists and survives checkpoint round-trip!
        ckpt0 = d0.checkpoint_state()
        assert ckpt0["inner_optimizer"] is not None
        assert len(ckpt0["inner_optimizer"]["state"]) > 0
        d0.load_checkpoint_state(ckpt0)
    finally:
        t0_c.close()
        t1_c.close()


def test_tied_embedding_gradient_sync_matches_1gpu() -> None:
    torch.manual_seed(314)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    base = LlamaForCausalLM(cfg)
    spec = inspect_hf_config(cfg)

    ref_stage = load_pipeline_stage(
        spec, stage_index=0, num_stages=1, layer_start=0, layer_end=2,
        device="cpu", compute_dtype="fp32", source_model=copy.deepcopy(base),
    )
    stage0 = load_pipeline_stage(
        spec, stage_index=0, num_stages=2, layer_start=0, layer_end=1,
        device="cpu", compute_dtype="fp32", source_model=copy.deepcopy(base),
    )
    stage1 = load_pipeline_stage(
        spec, stage_index=1, num_stages=2, layer_start=1, layer_end=2,
        device="cpu", compute_dtype="fp32", source_model=copy.deepcopy(base),
    )

    # Freeze everything EXCEPT tied embed_tokens / lm_head weights to verify exact grad sum sync!
    for st in (ref_stage, stage0, stage1):
        for p in st.parameters():
            p.requires_grad_(False)
    ref_stage.embed_module.weight.requires_grad_(True)  # type: ignore[union-attr]
    stage0.embed_module.weight.requires_grad_(True)  # type: ignore[union-attr]
    stage1.lm_head_module.weight.requires_grad_(True)  # type: ignore[union-attr]

    mbs = [
        {"input_ids": torch.randint(1, 60, (2, 10)), "labels": torch.randint(1, 60, (2, 10))}
        for _ in range(8)
    ]

    # 1-GPU reference step
    ref_opt = torch.optim.AdamW([ref_stage.embed_module.weight], lr=1e-2)  # type: ignore[union-attr]
    ref_opt.zero_grad(set_to_none=True)
    tot = sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in mbs)
    for mb in mbs:
        out = ref_stage(input_ids=mb["input_ids"], labels=mb["labels"], loss_reduction="sum")
        assert out.loss is not None
        (out.loss / float(tot)).backward()
    ref_grad = ref_stage.embed_module.weight.grad.detach().clone()  # type: ignore[union-attr]

    # 2-stage 1F1B with step_optimizer=False to inspect exact synced gradients
    t0, t1 = _make_loopback_pair(fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw")
    try:
        e0 = Asymmetric1F1BEngine(stage0, t0, lr=1e-2, max_grad_norm=0.0)
        e1 = Asymmetric1F1BEngine(stage1, t1, lr=1e-2, max_grad_norm=0.0)
        _run_two_threads(
            lambda: e0.run_step(mbs, step_id=0, step_optimizer=False),
            lambda: e1.run_step(mbs, step_id=0, step_optimizer=False),
        )
        g0 = stage0.embed_module.weight.grad  # type: ignore[union-attr]
        g1 = stage1.lm_head_module.weight.grad  # type: ignore[union-attr]
        assert g0 is not None and g1 is not None
        assert torch.allclose(g0, g1, atol=1e-6)
        assert torch.allclose(g0, ref_grad, atol=1e-5)
    finally:
        t0.close()
        t1.close()
