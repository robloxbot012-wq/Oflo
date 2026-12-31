"""Unit & loopback integration tests for crash-safe continuous looped training:
  - AtomicCheckpointStore (SHA-256 manifest, torn/corrupt rejection, best/ protection, resume)
  - NanGuard (pre-step rollback, LR backoff, quarantine, 2-stage 1F1B lockstep allreduce rollback)
  - PromotionGate (holdout torch.inference_mode eval, promotion, regression & NaN rollback)
  - Pause-for-query pause/resume + VRAM empty_cache + exact DataCursor continuity + stop-file
  - Schedule window gating (same-day and overnight wrap-around)
  - Circuit breaker (bounded exponential backoff, healthy-round reset, circuit_open loud error)
  - Live non-destructive training-inbox.jsonl refresh across rounds
  - CLI `oflo-train up --continuous` & 2-node `up`/`join --continuous` (1F1B & DiLoCo) + bridge/SSE
"""
from __future__ import annotations

import copy
import json
import os
import socket
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from oflo_train.backends.cpu import CpuBackend
from oflo_train.cli import main as cli_main
from oflo_train.engine.data import DataCursor
from oflo_train.engine.loop_supervisor import (
    AtomicCheckpointStore,
    CheckpointIntegrityError,
    ContinuousLoopSupervisor,
    LoopConfig,
    NanGuard,
    PromotionGate,
    RoundContext,
    RoundExecutionResult,
    is_within_schedule_window,
    read_pause_file_reason,
)
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from oflo_train.export import verify_peft_reload
from oflo_train.model.introspect import inspect_hf_config
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.oflo_bridge import MONITOR_TRAINING_STATUS_KEYS, OfloStatusBridge
from oflo_train.schemas import LoraConfigSpec, RunStateMachine, TelemetrySnapshot
from oflo_train.security import generate_cluster_token, write_token_env_file
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.transport.nat_tcp import NatTcpTransport


def _make_tiny_llama(seed: int = 42) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg)


def _sample_peft_weights(val: float) -> Dict[str, torch.Tensor]:
    return {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((4, 8), val, dtype=torch.float32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.full((8, 4), val * 2.0, dtype=torch.float32),
    }


def _sample_peft_config() -> Dict[str, Any]:
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 4,
        "lora_alpha": 8,
        "use_rslora": True,
        "target_modules": ["q_proj"],
        "bias": "none",
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SpyCpuBackend(CpuBackend):
    """CpuBackend wrapper that records empty_cache() invocations."""

    def __init__(self) -> None:
        super().__init__()
        self.empty_cache_calls = 0

    def empty_cache(self, device_index: int = 0) -> None:
        self.empty_cache_calls += 1
        super().empty_cache(device_index)


# ---------------------------------------------------------------------------
# 1. AtomicCheckpointStore: SHA-256 Manifest, Torn-Write Rejection & best/ Protection
# ---------------------------------------------------------------------------


def test_atomic_checkpoint_store_torn_write_rejection_and_best_protection(tmp_path: Path) -> None:
    store = AtomicCheckpointStore(tmp_path, keep_last_rounds=5)

    # Fresh launch --resume pointing to non-existent checkpoints/latest resolves cleanly to None
    assert AtomicCheckpointStore.resolve_resume(tmp_path / "checkpoints" / "latest") is None
    assert store.load_latest_valid() is None

    # Save round 1 and promote to best/ + <root>/peft
    w1 = _sample_peft_weights(1.0)
    cfg = _sample_peft_config()
    r1_dir = store.save_round(
        1,
        w1,
        cfg,
        {"round": 1, "completed_rounds": 1, "global_step": 10, "data_cursor": DataCursor(sample_offset=10).to_dict()},
        optimizer_state={"step": 10, "state": {}, "param_groups": []},
    )
    assert store.verify_checkpoint(r1_dir) is True
    best_dir, peft_dir = store.promote_to_best(
        round_num=1,
        adapter_state_dict=w1,
        adapter_config=cfg,
        loop_state={"round": 1, "completed_rounds": 1, "global_step": 10},
        eval_loss=1.20,
        export_peft_dir=tmp_path / "peft",
    )
    assert store.verify_checkpoint(best_dir) is True
    assert peft_dir is not None and (peft_dir / "adapter_model.safetensors").is_file()

    # Save round 2
    w2 = _sample_peft_weights(2.0)
    r2_dir = store.save_round(
        2,
        w2,
        cfg,
        {"round": 2, "completed_rounds": 2, "global_step": 20, "data_cursor": DataCursor(sample_offset=20).to_dict()},
    )
    assert store.verify_checkpoint(r2_dir) is True
    latest = store.load_latest_valid()
    assert latest is not None and latest.round == 2
    assert latest.data_cursor is not None and latest.data_cursor.sample_offset == 20

    # Refusing to checkpoint NaN/Inf weights must raise ValueError and leave latest/best intact
    nan_w = _sample_peft_weights(1.0)
    nan_w["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        store.save_round(3, nan_w, cfg, {"round": 3, "global_step": 30})
    assert not (store.checkpoints_dir / "round_3").exists()
    assert store.verify_checkpoint(best_dir) is True

    # Simulate torn partial write on round_3 (missing manifest.json) AND corrupted byte in round_2
    torn_r3 = store.checkpoints_dir / "round_3"
    torn_r3.mkdir()
    (torn_r3 / "adapter_model.safetensors").write_bytes(b"TRUNCATED_PARTIAL")
    assert store.verify_checkpoint(torn_r3) is False

    # Flip one byte inside round_2/adapter_model.safetensors -> SHA-256 verification MUST reject round_2
    r2_st = r2_dir / "adapter_model.safetensors"
    raw = bytearray(r2_st.read_bytes())
    raw[-1] ^= 0xFF
    r2_st.write_bytes(bytes(raw))
    assert store.verify_checkpoint(r2_dir) is False
    with pytest.raises(CheckpointIntegrityError):
        store.load_checkpoint(r2_dir)

    # load_latest_valid() and resolve_resume(.../checkpoints/latest) MUST skip torn round_3 & corrupt round_2
    # and cleanly fall back to intact round_1 without ever corrupting best/!
    fallback = store.load_latest_valid()
    assert fallback is not None and fallback.round == 1
    assert torch.allclose(
        fallback.adapter_state_dict["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"],
        torch.full((4, 8), 1.0),
    )
    resumed_via_alias = AtomicCheckpointStore.resolve_resume(tmp_path / "checkpoints" / "latest")
    assert resumed_via_alias is not None and resumed_via_alias.round == 1

    # best/ MUST remain completely untouched and valid
    best_loaded = store.load_best_valid()
    assert best_loaded is not None and best_loaded.round == 1
    assert best_loaded.loop_state["best_eval_loss"] == pytest.approx(1.20)


# ---------------------------------------------------------------------------
# 2. NanGuard: Pre-Step Rollback, LR Backoff, Quarantine & 2-Stage 1F1B Lockstep
# ---------------------------------------------------------------------------


def test_nanguard_solo_rollback_lr_backoff_and_quarantine() -> None:
    torch.manual_seed(11)
    model = torch.nn.Linear(8, 4, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    guard = NanGuard(lr_backoff_factor=0.5, min_lr=2e-4)

    # Capture clean pre-step snapshot
    guard.capture_pre_step_snapshot(model)
    w_before = model.weight.detach().clone()

    # Step 1: inject NaN gradient -> inspect_before_step MUST skip step, zero grads, restore weights, halve LR
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    res1 = guard.guarded_optimizer_step(
        model=model,
        optimizer=opt,
        loss=float("nan"),
        grad_norm=float("nan"),
        step_id=1,
    )
    assert res1.ok is False and res1.rolled_back is True
    assert model.weight.grad is None
    assert torch.equal(model.weight.detach(), w_before)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert guard.rollback_count == 1
    assert len(guard.quarantined_steps) == 1 and guard.quarantined_steps[0].step_id == 1

    # Step 2 & 3: Inf grad norm -> LR halves to 2.5e-4, then clamps strictly at min_lr = 2e-4
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    res2 = guard.guarded_optimizer_step(model=model, optimizer=opt, loss=0.5, grad_norm=float("inf"), step_id=2)
    assert res2.rolled_back is True and opt.param_groups[0]["lr"] == pytest.approx(2.5e-4)

    model.weight.grad = torch.full_like(model.weight, float("inf"))
    res3 = guard.guarded_optimizer_step(model=model, optimizer=opt, loss=0.5, grad_norm=float("inf"), step_id=3)
    assert res3.rolled_back is True and opt.param_groups[0]["lr"] == pytest.approx(2e-4)
    assert guard.rollback_count == 3

    # Step 4: healthy finite step succeeds cleanly and updates weights without further LR reduction
    guard.capture_pre_step_snapshot(model)
    x = torch.randn(2, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    res4 = guard.guarded_optimizer_step(model=model, optimizer=opt, loss=loss, grad_norm=1.0, step_id=4)
    assert res4.ok is True and res4.rolled_back is False
    assert not torch.equal(model.weight.detach(), w_before)
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-4)
    assert guard.consecutive_nonfinite == 0


def test_nanguard_pipeline_1f1b_lockstep_cross_stage_rollback() -> None:
    """Inject NaN gradient on stage 1 ONLY; verify BOTH stage 0 and stage 1 rollback in exact lockstep
    via transport.allreduce_scalar_f64 and halve LR identically without updating any weights."""
    base_model = _make_tiny_llama(seed=109)
    spec = inspect_hf_config(base_model.config)
    lora_spec = LoraConfigSpec(r=4, alpha=8, dropout=0.0, use_rslora=True, target_modules=["q_proj", "v_proj"])

    stage0 = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=2,
        layer_start=0,
        layer_end=1,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
        source_model=base_model,
    )
    stage1 = load_pipeline_stage(
        spec,
        stage_index=1,
        num_stages=2,
        layer_start=1,
        layer_end=2,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
        source_model=base_model,
    )
    w0_before = {k: v.detach().clone() for k, v in stage0.adapter_state_dict().items()}
    w1_before = {k: v.detach().clone() for k, v in stage1.adapter_state_dict().items()}

    tok = generate_cluster_token()
    t0 = NatTcpTransport(
        rank=0, world_size=2, token=tok, bind_host="127.0.0.1", data_port=0, listen=True,
        fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
    )
    t1 = NatTcpTransport(
        rank=1, world_size=2, token=tok, listen=False, peer_endpoints={0: ("127.0.0.1", t0.bound_port)},
        fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
    )
    try:
        t0.wait_until_connected(timeout_sec=10.0)
        t1.wait_until_connected(timeout_sec=10.0)

        ng0 = NanGuard(lr_backoff_factor=0.5, min_lr=1e-7)
        ng1 = NanGuard(lr_backoff_factor=0.5, min_lr=1e-7)
        eng0 = Asymmetric1F1BEngine(
            stage0, t0, lr=1e-3, enforce_min_microbatches=False, nan_guard=ng0, fwd_codec="fp32_raw", bwd_codec="fp32_raw"
        )
        eng1 = Asymmetric1F1BEngine(
            stage1, t1, lr=1e-3, enforce_min_microbatches=False, nan_guard=ng1, fwd_codec="fp32_raw", bwd_codec="fp32_raw"
        )

        torch.manual_seed(7)
        mbs = []
        for _ in range(4):
            ids = torch.randint(3, 60, (1, 8))
            mbs.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()})

        def _nan_loss_fn(logits: torch.Tensor, _mb: Any) -> tuple[torch.Tensor, int]:
            # Inject NaN loss strictly on last stage (stage 1)
            return logits.sum() * float("nan"), 8

        results: Dict[int, Any] = {}
        errs: List[BaseException] = []

        def _run(rank: int, eng: Asymmetric1F1BEngine) -> None:
            try:
                # Step 1: injected NaN -> lockstep rollback on BOTH stages
                r_bad = eng.run_step(mbs, step_id=1, custom_loss_fn=_nan_loss_fn)
                # Step 2: clean finite step -> succeeds and advances weights
                r_good = eng.run_step(mbs, step_id=2)
                results[rank] = (r_bad, r_good)
            except BaseException as exc:
                errs.append(exc)

        th0 = threading.Thread(target=_run, args=(0, eng0))
        th1 = threading.Thread(target=_run, args=(1, eng1))
        th0.start()
        th1.start()
        th0.join(timeout=20.0)
        th1.join(timeout=20.0)
        assert not errs, f"1F1B NanGuard thread errors: {errs}"

        r0_bad, r0_good = results[0]
        r1_bad, r1_good = results[1]
        assert r0_bad.rolled_back is True and r1_bad.rolled_back is True
        assert ng0.rollback_count == 1 and ng1.rollback_count == 1
        assert eng0.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
        assert eng1.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
        # Step 2 succeeded cleanly with finite weights
        assert r0_good.rolled_back is False and r1_good.rolled_back is False
        assert all(torch.isfinite(v).all() for v in stage0.adapter_state_dict().values())
        assert all(torch.isfinite(v).all() for v in stage1.adapter_state_dict().values())
        assert any(not torch.equal(stage0.adapter_state_dict()[k], w0_before[k]) for k in w0_before)
        assert any(not torch.equal(stage1.adapter_state_dict()[k], w1_before[k]) for k in w1_before)
    finally:
        t1.close()
        t0.close()


# ---------------------------------------------------------------------------
# 3. PromotionGate: Holdout Eval Promotion & Regression / NaN Rollback
# ---------------------------------------------------------------------------


def test_promotion_gate_promotes_improvement_and_rolls_back_regression_and_nan(tmp_path: Path) -> None:
    base = _make_tiny_llama(seed=19)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, use_rslora=True, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    # Run 1 real step so AdamW has populated exp_avg / exp_avg_sq state
    ids = torch.randint(3, 60, (2, 8))
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    store = AtomicCheckpointStore(tmp_path)
    gate = PromotionGate(store, output_dir=tmp_path, rollback_eval_tolerance=0.05)
    adapter_cfg = _sample_peft_config()

    # Round 1 (first round): eval_loss = 2.00 -> promoted to checkpoints/best/ + <output_dir>/peft
    w_r1 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    opt_r1 = copy.deepcopy(opt.state_dict())
    dec1 = gate.evaluate_and_decide(
        round_num=1,
        model=model,
        optimizer=opt,
        adapter_config=adapter_cfg,
        eval_fn=lambda: 2.00,
    )
    assert dec1.promoted is True and dec1.rolled_back is False
    assert dec1.best_eval_loss == pytest.approx(2.00)
    assert dec1.best_adapter_version == "round_1"
    assert (tmp_path / "checkpoints" / "best" / "manifest.json").is_file()
    assert (tmp_path / "peft" / "adapter_model.safetensors").is_file()

    # Mutate weights & optimizer state for Round 2 (better eval_loss = 1.60 -> promoted!)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.42)
    out2 = model(input_ids=ids, labels=ids)
    out2.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    w_r2_expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    opt_r2_step = next(iter(opt.state.values()))["step"].clone()

    dec2 = gate.evaluate_and_decide(
        round_num=2,
        model=model,
        optimizer=opt,
        adapter_config=adapter_cfg,
        eval_fn=lambda: 1.60,
    )
    assert dec2.promoted is True and dec2.best_eval_loss == pytest.approx(1.60)
    assert dec2.best_adapter_version == "round_2"
    peft_r2_bytes = (tmp_path / "peft" / "adapter_model.safetensors").read_bytes()

    # Mutate weights & optimizer aggressively for Round 3 (regression: 1.95 > 1.60 * 1.05 = 1.68 -> REJECT & ROLLBACK!)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(9.99)
    out3 = model(input_ids=ids, labels=ids)
    out3.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert not torch.equal(next(iter(opt.state.values()))["step"], opt_r2_step)

    dec3 = gate.evaluate_and_decide(
        round_num=3,
        model=model,
        optimizer=opt,
        adapter_config=adapter_cfg,
        eval_fn=lambda: 1.95,
    )
    assert dec3.promoted is False and dec3.rolled_back is True
    assert dec3.consecutive_rejections == 1 and dec3.rollback_count == 1
    assert dec3.best_adapter_version == "round_2"
    assert dec3.best_eval_loss == pytest.approx(1.60)
    # Promoted <output_dir>/peft MUST remain byte-for-byte identical to Round 2!
    assert (tmp_path / "peft" / "adapter_model.safetensors").read_bytes() == peft_r2_bytes
    # Live model weights AND optimizer state MUST be rolled back to Round 2!
    for k, expected_t in w_r2_expected.items():
        assert torch.allclose(model.state_dict()[k].cpu(), expected_t, atol=1e-6)
    assert torch.equal(next(iter(opt.state.values()))["step"], opt_r2_step)

    # Round 4: NaN eval loss -> also rejected & rolled back
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(-5.0)
    dec4 = gate.evaluate_and_decide(
        round_num=4,
        model=model,
        optimizer=opt,
        adapter_config=adapter_cfg,
        eval_fn=lambda: float("nan"),
    )
    assert dec4.promoted is False and dec4.rolled_back is True
    assert dec4.consecutive_rejections == 2 and dec4.rollback_count == 2
    for k, expected_t in w_r2_expected.items():
        assert torch.allclose(model.state_dict()[k].cpu(), expected_t, atol=1e-6)
    _ = w_r1, opt_r1


# ---------------------------------------------------------------------------
# 4. Pause-for-Query, Schedule Window Gating, Cursor Continuity & Stop-File
# ---------------------------------------------------------------------------


def test_pause_for_query_vram_release_sse_bridge_and_cursor_continuity(tmp_path: Path) -> None:
    pause_file = tmp_path / "pause-for-query.json"
    stop_file = tmp_path / "stop-requested.flag"
    state_dir = tmp_path / "oflo_state"
    spy_backend = _SpyCpuBackend()
    bridge = OfloStatusBridge(state_dir / "training-status.json", run_id="run-pause-1", host_pid=os.getpid())
    observed_states: List[Dict[str, Any]] = []

    def _on_status(snap: Dict[str, Any]) -> None:
        observed_states.append(dict(snap))
        bridge.write_snapshot(snap)

    hub = TelemetryHub(run_id="run-pause-1", auth_token=generate_cluster_token(), on_status_update=_on_status)

    cfg = LoopConfig(
        output_dir=tmp_path / "run_out",
        steps_per_round=4,
        max_rounds=3,
        pause_file=pause_file,
        stop_file=stop_file,
        poll_interval_sec=0.05,
    )
    sup = ContinuousLoopSupervisor(
        cfg,
        backend=spy_backend,
        adapter_config=_sample_peft_config(),
        telemetry_hub=hub,
    )

    seen_offsets: List[int] = []
    pause_triggered = threading.Event()

    def _round_runner(ctx: RoundContext) -> RoundExecutionResult:
        seen_offsets.append(ctx.data_cursor.sample_offset)
        if ctx.round_num == 2 and not pause_triggered.is_set():
            # Simulate live Oflo user query writing pause-for-query.json mid-round
            pause_triggered.set()
            pause_file.write_text(
                json.dumps({"reason": "user_chat_query", "pausedAtUtc": "2026-12-27T00:00:00Z"}),
                encoding="utf-8",
            )
            # Release pause asynchronously after supervisor enters paused state
            def _lift_pause() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if hub.get_status().get("state") == "paused":
                        time.sleep(0.08)
                        pause_file.unlink(missing_ok=True)
                        return
                    time.sleep(0.02)

            threading.Thread(target=_lift_pause, daemon=True).start()
            ctx.data_cursor.sample_offset += 2
            return RoundExecutionResult(
                steps_executed=2,
                loss=0.9,
                data_cursor=ctx.data_cursor,
                adapter_state_dict=_sample_peft_weights(float(ctx.round_num)),
                adapter_config=_sample_peft_config(),
                paused_mid_round=True,
                pause_reason=read_pause_file_reason(pause_file),
            )

        ctx.data_cursor.sample_offset += ctx.steps_per_round
        return RoundExecutionResult(
            steps_executed=ctx.steps_per_round,
            loss=1.0 / float(ctx.round_num),
            data_cursor=ctx.data_cursor,
            adapter_state_dict=_sample_peft_weights(float(ctx.round_num)),
            adapter_config=_sample_peft_config(),
        )

    res = sup.run(_round_runner, eval_fn=lambda ctx: 1.0 / float(ctx.round_num))
    assert res.ok is True and res.exit_code == 0
    assert res.rounds_completed == 3
    assert res.pause_count == 1
    assert spy_backend.empty_cache_calls >= 1

    # Verify exact DataCursor continuity across pause: round 1 (0->4), paused round 2 (4->6), resumed round 2 (6->10), round 3 (10->14)
    assert seen_offsets == [0, 4, 6, 10]
    assert res.data_cursor is not None and res.data_cursor.sample_offset == 14

    # Verify SSE hub emitted state="paused" with pause_reason="user_chat_query" and resumed cleanly
    # and every emitted status frame passes strict Pydantic TelemetrySnapshot validation (extra="forbid")!
    for snap in observed_states:
        validated = TelemetrySnapshot.model_validate(snap)
        assert validated.continuous_enabled is True
    final_validated = TelemetrySnapshot.model_validate(hub.get_status())
    assert final_validated.promoted_count == 3
    paused_snaps = [s for s in observed_states if s.get("state") == "paused"]
    assert len(paused_snaps) >= 1
    assert paused_snaps[0]["pause_reason"] == "user_chat_query"
    assert paused_snaps[0]["loop_health"] == "paused"

    # Verify training-status.json has all MonitorModels.cs keys + loop telemetry
    status_disk = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
    assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(status_disk.keys()))
    assert status_disk["continuousEnabled"] is True
    assert status_disk["completedRounds"] == 3
    assert status_disk["bestAdapterVersion"] == "round_3"
    assert status_disk["loopHealth"] == "healthy"
    assert status_disk["pauseReason"] == ""


def test_schedule_window_gating_and_stop_file(tmp_path: Path) -> None:
    # Pure window logic: same-day & overnight wrap-around
    assert is_within_schedule_window("09:00", "17:00", now=datetime(2026, 1, 1, 12, 30)) is True
    assert is_within_schedule_window("09:00", "17:00", now=datetime(2026, 1, 1, 18, 0)) is False
    assert is_within_schedule_window("22:00", "06:00", now=datetime(2026, 1, 1, 23, 15)) is True
    assert is_within_schedule_window("22:00", "06:00", now=datetime(2026, 1, 1, 3, 45)) is True
    assert is_within_schedule_window("22:00", "06:00", now=datetime(2026, 1, 1, 14, 0)) is False

    # Supervisor waits while outside 22:00-06:00 window, resumes once clock advances to 22:30,
    # then stops cleanly on --stop-file with exit code 0
    stop_file = tmp_path / "stop-requested.flag"
    fake_now = [datetime(2026, 1, 1, 15, 0)]  # outside window
    sleep_calls = [0]

    def _fake_sleep(_sec: float) -> None:
        sleep_calls[0] += 1
        if sleep_calls[0] >= 2:
            fake_now[0] = datetime(2026, 1, 1, 22, 30)  # inside window

    spy_backend = _SpyCpuBackend()
    hub = TelemetryHub(run_id="run-sched-1")
    sup = ContinuousLoopSupervisor(
        LoopConfig(
            output_dir=tmp_path / "sched_run",
            steps_per_round=2,
            max_rounds=0,  # infinite unless stopped
            schedule_start="22:00",
            schedule_end="06:00",
            stop_file=stop_file,
            poll_interval_sec=0.02,
        ),
        backend=spy_backend,
        adapter_config=_sample_peft_config(),
        telemetry_hub=hub,
        clock_fn=lambda: fake_now[0],
        sleep_fn=_fake_sleep,
    )

    def _runner(ctx: RoundContext) -> RoundExecutionResult:
        if ctx.round_num == 2:
            stop_file.write_text("stop\n", encoding="utf-8")
        return RoundExecutionResult(
            steps_executed=2,
            loss=0.5,
            adapter_state_dict=_sample_peft_weights(float(ctx.round_num)),
            adapter_config=_sample_peft_config(),
        )

    res = sup.run(_runner, eval_fn=lambda ctx: 0.5 / float(ctx.round_num))
    assert res.ok is True and res.exit_code == 0
    assert res.pause_count == 1
    assert res.rounds_completed == 2
    assert spy_backend.empty_cache_calls >= 1


# ---------------------------------------------------------------------------
# 5. Circuit Breaker: Exponential Backoff, Healthy-Round Reset & circuit_open Trip
# ---------------------------------------------------------------------------


def test_circuit_breaker_backoff_healthy_reset_and_trip(tmp_path: Path) -> None:
    state_dir = tmp_path / "cb_state"
    bridge = OfloStatusBridge(state_dir / "training-status.json", run_id="run-cb-1", host_pid=os.getpid())
    hub = TelemetryHub(run_id="run-cb-1", on_status_update=bridge.write_snapshot)
    spy_backend = _SpyCpuBackend()

    sup = ContinuousLoopSupervisor(
        LoopConfig(
            output_dir=tmp_path / "cb_run",
            steps_per_round=2,
            max_rounds=10,
            max_consecutive_failures=3,
            retry_base_sec=2.0,
            retry_max_sec=5.0,
            node_id="coord-cb",
        ),
        backend=spy_backend,
        adapter_config=_sample_peft_config(),
        telemetry_hub=hub,
        sleep_fn=lambda _s: None,
    )

    # Pattern:
    #   call 1: round 1 succeeds -> best saved!
    #   call 2, 3: 2 transient faults (backoff 2.0, 4.0) -> recovered!
    #   call 4: round 2 succeeds -> consecutive_failures MUST reset to 0!
    #   call 5, 6, 7: 3 consecutive permanent faults -> backoff 2.0, 4.0, then trip circuit_open on 3rd!
    attempts = [0]

    def _flaky_runner(ctx: RoundContext) -> RoundExecutionResult:
        attempts[0] += 1
        a = attempts[0]
        if a in (2, 3):
            raise ConnectionResetError(f"transient wifi drop #{a}")
        if a >= 5:
            raise RuntimeError(f"permanent worker loss #{a}")
        return RoundExecutionResult(
            steps_executed=2,
            loss=0.8 / float(ctx.round_num),
            adapter_state_dict=_sample_peft_weights(float(ctx.round_num)),
            adapter_config=_sample_peft_config(),
        )

    res = sup.run(_flaky_runner, eval_fn=lambda ctx: 0.8 / float(ctx.round_num))
    assert res.ok is False
    assert res.exit_code == 6
    assert res.circuit_open is True
    assert res.loop_health == "circuit_open"
    assert res.consecutive_failures == 3
    assert res.rounds_completed == 2
    assert res.cluster_error is not None and "CIRCUIT_BREAKER_OPEN" in res.cluster_error
    # Backoff sequence proves reset after healthy round 2: [2.0, 4.0] -> reset -> [2.0, 4.0] (3rd trips breaker)
    assert sup.backoff_history == [2.0, 4.0, 2.0, 4.0]
    assert spy_backend.empty_cache_calls >= 5

    # SSE hub & training-status.json must surface circuit_open loudly while checkpoints/best stays valid!
    st_sse = hub.get_status()
    assert st_sse["state"] == "failed"
    assert st_sse["loop_health"] == "circuit_open"
    assert st_sse["consecutive_failures"] == 3
    st_disk = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
    assert st_disk["state"] == "failed"
    assert st_disk["loopHealth"] == "circuit_open"
    assert "CIRCUIT_BREAKER_OPEN" in st_disk["clusterError"]
    assert sup.checkpoint_store.load_best_valid() is not None
    assert sup.checkpoint_store.load_best_valid().round == 2  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 6. Live Non-Destructive Inbox Refresh Across Rounds
# ---------------------------------------------------------------------------


def test_live_inbox_refresh_across_rounds_is_nondestructive_and_redacted(tmp_path: Path) -> None:
    inbox = tmp_path / "training-inbox.jsonl"
    row1 = {"prompt": "Round 1 secret sk-ant-api03-abcdefghijklmnopqrstuvwx", "response": "ok1"}
    initial_bytes = (json.dumps(row1) + "\n").encode("utf-8")
    inbox.write_bytes(initial_bytes)

    ingested_per_round: List[List[Dict[str, Any]]] = []
    sup = ContinuousLoopSupervisor(
        LoopConfig(
            output_dir=tmp_path / "inbox_run",
            steps_per_round=1,
            max_rounds=3,
            inbox_path=inbox,
        ),
        adapter_config=_sample_peft_config(),
    )

    def _runner(ctx: RoundContext) -> RoundExecutionResult:
        ingested_per_round.append(list(ctx.new_inbox_rows))
        if ctx.round_num == 1:
            # Append a new row while loop is running between round 1 and round 2
            row2 = {"prompt": "Round 2 AKIAIOSFODNN7EXAMPLE", "response": "ok2"}
            with inbox.open("ab") as fh:
                fh.write((json.dumps(row2) + "\n").encode("utf-8"))
        elif ctx.round_num == 2:
            row3 = {"prompt": "Round 3 clean", "response": "ok3"}
            with inbox.open("ab") as fh:
                fh.write((json.dumps(row3) + "\n").encode("utf-8"))
        return RoundExecutionResult(
            steps_executed=1,
            loss=0.4,
            adapter_state_dict=_sample_peft_weights(float(ctx.round_num)),
            adapter_config=_sample_peft_config(),
        )

    res = sup.run(_runner, eval_fn=lambda _ctx: 0.4)
    assert res.ok is True and res.rounds_completed == 3
    assert res.inbox_rows_ingested == 3
    assert [len(batch) for batch in ingested_per_round] == [1, 1, 1]
    assert "[REDACTED_ANTHROPIC_KEY]" in ingested_per_round[0][0]["prompt"]
    assert "[REDACTED_AWS_KEY]" in ingested_per_round[1][0]["prompt"]
    assert ingested_per_round[2][0]["prompt"] == "Round 3 clean"
    # Live inbox file was NEVER truncated or mutated (all 3 original lines remain intact)
    assert len(inbox.read_text(encoding="utf-8").splitlines()) == 3


# ---------------------------------------------------------------------------
# 7. RunStateMachine Paused/Recovering Transitions & CLI --continuous End-to-End
# ---------------------------------------------------------------------------


def test_run_state_machine_and_cli_continuous_solo_resume_and_2node_1f1b_diloco(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Verify new RunStateMachine transitions (paused, recovering)
    sm = RunStateMachine()
    sm.transition("starting")
    sm.transition("preflight")
    sm.transition("calibrating")
    sm.transition("ready")
    sm.transition("running")
    sm.transition("paused", reason="pause-for-query")
    sm.transition("running", reason="query cleared")
    sm.transition("recovering", reason="worker restart")
    sm.transition("running", reason="worker rejoined")
    sm.transition("evaluating")
    sm.transition("completed")
    assert sm.is_terminal

    # Build real tiny 2-layer Llama HF model on disk
    base = _make_tiny_llama(seed=616)
    model_dir = tmp_path / "hf_tiny"
    model_dir.mkdir()
    base.config.save_pretrained(model_dir)
    save_file({k: v.detach().cpu().contiguous() for k, v in base.state_dict().items()}, str(model_dir / "model.safetensors"))

    # --- A. Solo `oflo-train up --continuous` with fresh `--resume .../checkpoints/latest` then resume ---
    solo_out = tmp_path / "solo_cont"
    solo_state = tmp_path / "solo_state"
    rc1 = cli_main(
        [
            "up",
            "--model",
            str(model_dir),
            "--output-dir",
            str(solo_out),
            "--workload",
            "sft",
            "--parallelism",
            "solo",
            "--device",
            "cpu",
            "--expected-nodes",
            "1",
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "2",
            "--eval-every-rounds",
            "1",
            "--rollback-eval-tolerance",
            "0.25",
            "--resume",
            str(solo_out / "checkpoints" / "latest"),
            "--max-seq-len",
            "32",
            "--global-batch-size",
            "2",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--telemetry-port",
            "0",
            "--oflo-state-dir",
            str(solo_state),
            "--json",
        ]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is True and out1["continuous"] is True and out1["rounds_completed"] == 2
    assert (solo_out / "checkpoints" / "latest.json").is_file()
    assert (solo_out / "checkpoints" / "best" / "manifest.json").is_file()
    assert (solo_out / "peft" / "adapter_model.safetensors").is_file()

    # Second launch resuming from checkpoints/latest up to --max-rounds 3 executes exactly round 3!
    rc2 = cli_main(
        [
            "up",
            "--model",
            str(model_dir),
            "--output-dir",
            str(solo_out),
            "--workload",
            "sft",
            "--parallelism",
            "solo",
            "--device",
            "cpu",
            "--expected-nodes",
            "1",
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "3",
            "--resume",
            str(solo_out / "checkpoints" / "latest"),
            "--max-seq-len",
            "32",
            "--global-batch-size",
            "2",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--telemetry-port",
            "0",
            "--oflo-state-dir",
            str(solo_state),
            "--json",
        ]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["rounds_completed"] == 3 and out2["steps"] == 6
    loaded_solo, diff_solo = verify_peft_reload(copy.deepcopy(base), solo_out / "peft")
    assert loaded_solo > 0 and diff_solo <= 1e-6

    solo_st = json.loads((solo_state / "training-status.json").read_text(encoding="utf-8"))
    assert solo_st["continuousEnabled"] is True
    assert solo_st["completedRounds"] == 3
    assert solo_st["bestEvalLoss"] is not None
    assert solo_st["bestAdapterVersion"] != ""

    # --- B. 2-Node Continuous Lockstep `up --continuous` + `join --continuous` (1F1B & Weighted DiLoCo) ---
    for par_mode in ("pipeline_1f1b", "weighted_diloco"):
        token = generate_cluster_token()
        tok_file = write_token_env_file(tmp_path / f"{par_mode}.env", token)
        ctrl_port = _free_port()
        data_port = _free_port()
        telem_port = _free_port()
        coord_out = tmp_path / f"coord_{par_mode}"
        worker_out = tmp_path / f"worker_{par_mode}"
        coord_state = tmp_path / f"state_{par_mode}"
        rcs: Dict[str, int] = {}

        def _coord() -> None:
            rcs["coord"] = cli_main(
                [
                    "up",
                    "--model",
                    str(model_dir),
                    "--output-dir",
                    str(coord_out),
                    "--workload",
                    "sft",
                    "--parallelism",
                    par_mode,
                    "--device",
                    "cpu",
                    "--node-id",
                    "coord-0",
                    "--expected-nodes",
                    "2",
                    "--bind-host",
                    "127.0.0.1",
                    "--advertise-ip",
                    "127.0.0.1",
                    "--control-port",
                    str(ctrl_port),
                    "--tensor-port",
                    str(data_port),
                    "--telemetry-port",
                    str(telem_port),
                    "--continuous",
                    "--steps-per-round",
                    "2",
                    "--max-rounds",
                    "2",
                    "--eval-every-rounds",
                    "1",
                    "--rollback-eval-tolerance",
                    "0.25",
                    "--max-seq-len",
                    "32",
                    "--global-batch-size",
                    "8",
                    "--lora-r",
                    "4",
                    "--lora-alpha",
                    "8",
                    "--token-file",
                    str(tok_file),
                    "--oflo-state-dir",
                    str(coord_state),
                    "--join-timeout",
                    "20",
                    "--goodput-probe-bytes",
                    "16384",
                    "--json",
                ]
            )

        def _worker() -> None:
            time.sleep(0.35)
            rcs["worker"] = cli_main(
                [
                    "join",
                    "--coordinator",
                    f"127.0.0.1:{ctrl_port}",
                    "--coordinator-tensor-port",
                    str(data_port),
                    "--model",
                    str(model_dir),
                    "--output-dir",
                    str(worker_out),
                    "--device",
                    "cpu",
                    "--node-id",
                    "worker-1",
                    "--advertise-ip",
                    "127.0.0.1",
                    "--continuous",
                    "--steps-per-round",
                    "2",
                    "--max-rounds",
                    "2",
                    "--lora-r",
                    "4",
                    "--lora-alpha",
                    "8",
                    "--token-file",
                    str(tok_file),
                    "--join-timeout",
                    "20",
                    "--goodput-probe-bytes",
                    "16384",
                    "--json",
                ]
            )

        tc = threading.Thread(target=_coord)
        tw = threading.Thread(target=_worker)
        tc.start()
        tw.start()
        tc.join(timeout=45.0)
        tw.join(timeout=45.0)
        _ = capsys.readouterr()

        assert rcs.get("coord") == 0, f"{par_mode} coord failed: {rcs}"
        assert rcs.get("worker") == 0, f"{par_mode} worker failed: {rcs}"
        assert (coord_out / "checkpoints" / "latest.json").is_file()
        assert (coord_out / "checkpoints" / "best" / "manifest.json").is_file()
        assert (coord_out / "peft" / "adapter_model.safetensors").is_file()
        loaded_n, diff_n = verify_peft_reload(copy.deepcopy(base), coord_out / "peft")
        assert loaded_n > 0 and diff_n <= 1e-6

        st_2n = json.loads((coord_state / "training-status.json").read_text(encoding="utf-8"))
        assert st_2n["state"] == "completed"
        assert st_2n["continuousEnabled"] is True
        assert st_2n["completedRounds"] == 2
        assert st_2n["parallelismMode"] == par_mode
        assert st_2n["bestEvalLoss"] is not None


def test_rejoin_hook_intra_round_oom_rechunk_and_1f1b_mbs_broadcast_roundtrip() -> None:
    """Verify:
    1. ControlServer.set_on_worker_rejoin fires synchronously only on post-plan worker re-registration.
    2. Asymmetric1F1BEngine.run_step auto-rechunks pre-built mbs when oom_controller already stepped down.
    3. 1F1B SFT/DPO/GRPO batch broadcast pack/unpack preserves tensors & metadata bit-for-bit.
    """
    from oflo_train.cli import (
        _pack_1f1b_mbs_for_broadcast,
        _pack_grpo_prompts_for_broadcast,
        _unpack_1f1b_mbs_from_broadcast,
        _unpack_grpo_prompts_from_broadcast,
    )
    from oflo_train.control.server import ControlServer
    from oflo_train.model.calibrator import OomRecoveryController
    from oflo_train.schemas import (
        AdvertisedEndpoint,
        ClusterPlan,
        DeviceDescriptor,
        ModelParityDigest,
        NodeAssignment,
        NodeCapability,
        TransportConfig,
    )

    # 1. ControlServer post-plan worker rejoin hook
    tok = generate_cluster_token()
    srv = ControlServer(token=tok, run_id="run-rejoin-test", coordinator_node_id="coord-0", expected_nodes=2)
    events: List[tuple[str, int]] = []
    srv.set_on_worker_rejoin(lambda cap, r: events.append((cap.node_id, r)))

    dev = DeviceDescriptor(
        device_index=0,
        backend="cpu",
        device_name="CPU",
        device_uuid="cpu-0",
        arch_tag="cpu",
        mem_total_mb=4096,
        mem_free_mb=3072,
        supports_bf16=False,
        mem_ceiling_ratio=0.80,
    )
    ep = AdvertisedEndpoint(ip="127.0.0.1", port=29500, link_class="lan_ethernet", nic_name="lo", link_speed_mbps=1000.0)
    coord_cap = NodeCapability(
        node_id="coord-0", hostname="c", role="coordinator", os_family="linux", runtime_mode="native",
        devices=[dev], ram_total_mb=4096, ram_free_mb=3072, advertised_endpoints=[ep],
        container_image_digest="dev", torch_version="2.0",
    )
    worker_cap = NodeCapability(
        node_id="worker-1", hostname="w", role="worker", os_family="linux", runtime_mode="native",
        devices=[dev], ram_total_mb=4096, ram_free_mb=3072, advertised_endpoints=[ep],
        container_image_digest="dev", torch_version="2.0",
    )
    # Pre-plan registrations must NOT trigger rejoin callback
    srv.register_node(coord_cap)
    srv.register_node(worker_cap)
    assert events == []

    # Publish plan -> worker re-registration MUST synchronously invoke rejoin callback with assigned rank 1
    plan = ClusterPlan(
        plan_id="p-1",
        run_id="run-rejoin-test",
        parallelism_mode="pipeline_1f1b",
        transport=TransportConfig(replay_ring_min_frames=4),
        parity=ModelParityDigest(
            model_id="tiny", weights_manifest_sha256="a" * 64, config_sha256="b" * 64,
            tokenizer_sha256="c" * 64, chat_template_sha256="d" * 64,
            lora_config_sha256=LoraConfigSpec().canonical_sha256(),
            container_image_digest="dev", num_hidden_layers=2, hidden_size=32, vocab_size=64,
        ),
        device_assignments=[
            NodeAssignment(node_id="coord-0", device_index=0, backend="cpu", stage_index=0, layer_start=0, layer_end=1, has_embedding=True, has_lm_head=False, vram_budget_mb=2048),
            NodeAssignment(node_id="worker-1", device_index=0, backend="cpu", stage_index=1, layer_start=1, layer_end=2, has_embedding=False, has_lm_head=True, vram_budget_mb=2048),
        ],
        expected_nodes=2,
        global_batch_size=8,
        num_microbatches=8,
        max_seq_len=32,
    )
    srv.publish_plan(plan)
    srv.register_node(coord_cap)  # coordinator re-register never fires worker rejoin
    assert events == []
    srv.register_node(worker_cap)
    assert events == [("worker-1", 1)]

    # 2. 1F1B batch broadcast pack/unpack exactness
    raw_mbs = [
        {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[-100, 2, 3, 4]])},
        {"input_ids": torch.tensor([[5, 6, 7, 8]]), "labels": torch.tensor([[-100, 6, 7, 8]])},
    ]
    unpacked = _unpack_1f1b_mbs_from_broadcast(_pack_1f1b_mbs_for_broadcast(raw_mbs))
    assert len(unpacked) == 2
    for orig, rec in zip(raw_mbs, unpacked):
        assert torch.equal(orig["input_ids"], rec["input_ids"])
        assert torch.equal(orig["labels"], rec["labels"])

    p_ids = torch.tensor([[1, 5, 6], [1, 7, 8]])
    p_msk = torch.ones_like(p_ids)
    metas = [{"expected_answer": "4"}, {"expected_answer": "9"}]
    up_ids, up_msk, up_metas = _unpack_grpo_prompts_from_broadcast(
        _pack_grpo_prompts_for_broadcast(p_ids, p_msk, metas)
    )
    assert torch.equal(up_ids, p_ids) and torch.equal(up_msk, p_msk) and up_metas == metas

    # 3. Intra-round OOM auto-rechunking on pre-built microbatches in Asymmetric1F1BEngine.run_step
    base = _make_tiny_llama(seed=808)
    spec = inspect_hf_config(base.config)
    lora_spec = LoraConfigSpec(r=4, alpha=8, dropout=0.0, use_rslora=True, target_modules=["q_proj", "v_proj"])
    s0 = load_pipeline_stage(spec, stage_index=0, num_stages=2, layer_start=0, layer_end=1, device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=base)
    s1 = load_pipeline_stage(spec, stage_index=1, num_stages=2, layer_start=1, layer_end=2, device="cpu", compute_dtype="fp32", lora_config=lora_spec, source_model=base)

    t0 = NatTcpTransport(rank=0, world_size=2, token=tok, bind_host="127.0.0.1", data_port=0, listen=True, fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw")
    t1 = NatTcpTransport(rank=1, world_size=2, token=tok, listen=False, peer_endpoints={0: ("127.0.0.1", t0.bound_port)}, fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw")
    try:
        t0.wait_until_connected(timeout_sec=10.0)
        t1.wait_until_connected(timeout_sec=10.0)
        oom0 = OomRecoveryController(global_batch_size=8, micro_batch_size=2, num_microbatches=4, grad_accum_steps=1, grad_checkpointing=True, max_seq_len=32, num_stages=2, parallelism_mode="pipeline_1f1b")
        oom1 = OomRecoveryController(global_batch_size=8, micro_batch_size=2, num_microbatches=4, grad_accum_steps=1, grad_checkpointing=True, max_seq_len=32, num_stages=2, parallelism_mode="pipeline_1f1b")
        # Simulate prior step already stepped down micro_batch_size 2 -> 1
        oom0.on_oom(step=1)
        oom1.on_oom(step=1)
        assert oom0.micro_batch_size == 1 and oom1.micro_batch_size == 1

        eng0 = Asymmetric1F1BEngine(s0, t0, lr=1e-3, enforce_min_microbatches=False, oom_controller=oom0, fwd_codec="fp32_raw", bwd_codec="fp32_raw")
        eng1 = Asymmetric1F1BEngine(s1, t1, lr=1e-3, enforce_min_microbatches=False, oom_controller=oom1, fwd_codec="fp32_raw", bwd_codec="fp32_raw")
        # Pass pre-built microbatches with batch_size=2 -> run_step MUST auto-rechunk to micro_batch_size=1 (8 mbs)
        pre_built_mbs = [
            {"input_ids": torch.randint(3, 60, (2, 8)), "attention_mask": torch.ones((2, 8), dtype=torch.long), "labels": torch.randint(3, 60, (2, 8))}
            for _ in range(4)
        ]
        step_out: Dict[int, Any] = {}
        step_err: List[BaseException] = []

        def _exec(rank: int, eng: Asymmetric1F1BEngine) -> None:
            try:
                step_out[rank] = eng.run_step(pre_built_mbs, step_id=2)
            except BaseException as exc:
                step_err.append(exc)

        th0 = threading.Thread(target=_exec, args=(0, eng0))
        th1 = threading.Thread(target=_exec, args=(1, eng1))
        th0.start()
        th1.start()
        th0.join(timeout=20.0)
        th1.join(timeout=20.0)
        assert not step_err, f"Auto-rechunk errors: {step_err}"
        assert step_out[0].micro_batch_size == 1 and step_out[0].num_microbatches == 8
        assert step_out[1].micro_batch_size == 1 and step_out[1].num_microbatches == 8
    finally:
        t1.close()
        t0.close()

    # 4. Pair-aware DPO rechunk_microbatches preserves [chosen; rejected] pairing strictly
    from oflo_train.engine.pipeline_1f1b import rechunk_microbatches

    dpo_mb_pair1 = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),  # [chosen_0; rejected_0], pair_batch_size=1
        "labels": torch.tensor([[-100, 2, 3], [-100, 5, 6]]),
        "pair_batch_size": torch.tensor(1, dtype=torch.long),
        "ref_chosen_logps": torch.tensor([-1.0]),
        "ref_rejected_logps": torch.tensor([-2.0]),
    }
    kept = rechunk_microbatches([dpo_mb_pair1], new_micro_batch_size=1)
    assert len(kept) == 1 and int(kept[0]["input_ids"].shape[0]) == 2 and int(kept[0]["pair_batch_size"].item()) == 1

    dpo_mb_pair2 = {
        "input_ids": torch.tensor([[1, 1], [2, 2], [10, 10], [20, 20]]),  # [c0, c1, r0, r1]
        "labels": torch.tensor([[1, 1], [2, 2], [10, 10], [20, 20]]),
        "pair_batch_size": torch.tensor(2, dtype=torch.long),
        "ref_chosen_logps": torch.tensor([-1.0, -1.5]),
        "ref_rejected_logps": torch.tensor([-2.0, -2.5]),
    }
    split_pairs = rechunk_microbatches([dpo_mb_pair2], new_micro_batch_size=1)
    assert len(split_pairs) == 2
    assert torch.equal(split_pairs[0]["input_ids"], torch.tensor([[1, 1], [10, 10]]))
    assert torch.equal(split_pairs[1]["input_ids"], torch.tensor([[2, 2], [20, 20]]))
    assert int(split_pairs[0]["pair_batch_size"].item()) == 1
    assert torch.equal(split_pairs[0]["ref_chosen_logps"], torch.tensor([-1.0]))
    assert torch.equal(split_pairs[1]["ref_rejected_logps"], torch.tensor([-2.5]))


