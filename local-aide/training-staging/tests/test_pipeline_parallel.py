#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for Split-Layer 1F1B Pipeline Model Parallelism.

Proves:
1. `compute_proportional_layers_per_stage` splits layers asymmetrically by VRAM.
2. Backward-compatible 2-process raw-TCP 1F1B parity & LoRA gather (`layers=[1, 3]`).
3. Large-tensor (~16 MiB per micro-batch, M=4, P=2) real 2-process `TcpPipelineLink`
   deadlock-freedom test (proves async reader/writer never deadlocks where blocking
   `sendall()` hung) + fast `MSG_ERROR` propagation.
4. Full `PipelineStage0Coordinator` + `run_stage1_worker_loop` 2-process multi-step
   training parity (1F1B loss, global `MSG_GRAD_NORM` clipping, unprefixed
   `gather_full_peft_state()`, `broadcast_lora_state(reset_optimizer=True)` rollback,
   `run_eval_batches` forward-only eval loss, and `save_gathered_peft_adapter`) in BOTH
   fp32 (`< 1e-4`) and bf16 wire (`< 1e-3`) modes!
5. `PipelineStageWrapper` + `stage_sharded_gguf_loading` unit tests on multi-layer
   CausalLM stubs (standard `norm` AND Qwen4Exp-style `hyper_connection_mixer` +
   mock off-stage `FrozenTableStore` `ple` closure).
6. All Rust `worker_agent.rs` CLI flags + `--probe` remain accepted cleanly.
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import socket
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import pipeline_parallel_runner as ppr  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Synthetic CausalLM Test Stubs (Standard `norm` + Qwen4Exp `hyper_connection_mixer`)
# ---------------------------------------------------------------------------
def _make_stub_causal_lm(
    *,
    vocab_size: int = 32,
    hidden_size: int = 16,
    num_layers: int = 4,
    use_hc_mixer: bool = False,
    hc_count: int = 2,
    ple_layer_idx: Optional[int] = None,
    seed: int = 42,
):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class _MockFrozenStore:
        def __init__(self, layer_idx: int) -> None:
            self.layer_idx = layer_idx
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _StubDecoderLayer(nn.Module):
        def __init__(self, layer_idx: int, width: int, has_ple: bool = False) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.fc1 = nn.Linear(width, width)
            self.fc2 = nn.Linear(width, width)
            if has_ple:
                self.ple = nn.Module()
                self.ple.frozen_table_store = _MockFrozenStore(layer_idx)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            del attention_mask, position_ids, kwargs
            return hidden_states + 0.1 * self.fc2(torch.tanh(self.fc1(hidden_states)))

    class _StubHyperConnectionMixer(nn.Module):
        def __init__(self, hidden: int, count: int) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden * count, hidden, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.proj(hidden_states)

    class _StubDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            width = hidden_size * hc_count if use_hc_mixer else hidden_size
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList(
                [
                    _StubDecoderLayer(i, width, has_ple=(ple_layer_idx == i))
                    for i in range(num_layers)
                ]
            )
            if use_hc_mixer:
                self.hyper_connection_mixer = _StubHyperConnectionMixer(hidden_size, hc_count)
            else:
                self.norm = nn.LayerNorm(hidden_size)
            self._use_hc = use_hc_mixer
            self._hc_count = hc_count

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> Any:
            h = self.embed_tokens(input_ids)
            if self._use_hc:
                h = h.repeat(1, 1, self._hc_count)
            for layer in self.layers:
                h = layer(h, attention_mask=attention_mask, position_ids=position_ids, **kwargs)
            if self._use_hc:
                h = self.hyper_connection_mixer(h)
            else:
                h = self.norm(h)
            return types.SimpleNamespace(last_hidden_state=h)

    class _StubCausalLM(nn.Module):
        base_model_prefix = "model"

        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_hidden_layers=num_layers,
                tie_word_embeddings=False,
                hc_count=hc_count if use_hc_mixer else 1,
                model_type="qwen4_exp_text" if use_hc_mixer else "stub",
            )
            self.model = _StubDecoder()
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def get_decoder(self) -> nn.Module:
            return self.model

        def get_input_embeddings(self) -> nn.Module:
            return self.model.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            num_items_in_batch: Optional[int] = None,
        ) -> Any:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = self.lm_head(out.last_hidden_state)
            loss = None
            if labels is not None:
                sl = logits[..., :-1, :].contiguous()
                sy = labels[..., 1:].contiguous()
                if num_items_in_batch is not None and num_items_in_batch > 0:
                    loss = (
                        torch.nn.functional.cross_entropy(
                            sl.view(-1, sl.size(-1)).float(),
                            sy.view(-1).long(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        / float(num_items_in_batch)
                    )
                else:
                    loss = torch.nn.functional.cross_entropy(
                        sl.view(-1, sl.size(-1)).float(),
                        sy.view(-1).long(),
                        ignore_index=-100,
                        reduction="mean",
                    )
            return types.SimpleNamespace(logits=logits, loss=loss)

    model = _StubCausalLM()
    # Freeze embed_tokens, norm/hc_mixer, lm_head to mimic real LoRA training (only decoder layers train!)
    for p in model.model.embed_tokens.parameters():
        p.requires_grad_(False)
    for p in model.lm_head.parameters():
        p.requires_grad_(False)
    if use_hc_mixer:
        for p in model.model.hyper_connection_mixer.parameters():
            p.requires_grad_(False)
    else:
        for p in model.model.norm.parameters():
            p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Multiprocessing Worker Functions (Top-Level for Windows `spawn`)
# ---------------------------------------------------------------------------
def _stage_worker(
    stage_index: int,
    port: int,
    weights_by_layer: List[Dict[str, Any]],
    head_w: Dict[str, Any],
    inputs_list: List[List[List[float]]],
    targets_list: List[List[List[float]]],
    result_queue: Any,
) -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    if stage_index == 0:
        block = nn.Linear(8, 8)
        with torch.no_grad():
            block.weight.copy_(torch.tensor(weights_by_layer[0]["w"]))
            block.bias.copy_(torch.tensor(weights_by_layer[0]["b"]))
        stage_mod = nn.Sequential(block, nn.Tanh())
        next_link, _ = ppr.TcpPipelineLink.listen_and_accept("127.0.0.1", port, timeout_sec=15.0)
        try:
            mbs = [torch.tensor(mb, dtype=torch.float32) for mb in inputs_list]
            ppr.run_tcp_1f1b_stage_step(
                stage_mod,
                stage_index=0,
                total_stages=2,
                prev_link=None,
                next_link=next_link,
                microbatches_input=mbs,
                n_microbatches=len(mbs),
            )
            gathered = ppr.gather_lora_state_to_stage0(
                stage_mod,
                stage_index=0,
                total_stages=2,
                prev_link=None,
                next_link=next_link,
                stage_prefix="stage0",
            )
            stage0_grad_norm = float(block.weight.grad.norm().item()) if block.weight.grad is not None else -1.0
            result_queue.put(
                {
                    "stage": 0,
                    "gatheredKeys": sorted((gathered or {}).keys()),
                    "gradNorm": stage0_grad_norm,
                }
            )
        finally:
            next_link.close()
    else:
        layers: List[nn.Module] = []
        for l_idx in (1, 2, 3):
            lin = nn.Linear(8, 8)
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(weights_by_layer[l_idx]["w"]))
                lin.bias.copy_(torch.tensor(weights_by_layer[l_idx]["b"]))
            layers.append(lin)
            layers.append(nn.Tanh())
        head = nn.Linear(8, 4)
        with torch.no_grad():
            head.weight.copy_(torch.tensor(head_w["w"]))
            head.bias.copy_(torch.tensor(head_w["b"]))
        layers.append(head)
        stage_mod = nn.Sequential(*layers)

        prev_link = ppr.TcpPipelineLink.connect_retry("127.0.0.1", port, timeout_sec=15.0)
        try:
            tgts = [torch.tensor(mb, dtype=torch.float32) for mb in targets_list]
            step_res = ppr.run_tcp_1f1b_stage_step(
                stage_mod,
                stage_index=1,
                total_stages=2,
                prev_link=prev_link,
                next_link=None,
                microbatches_target=tgts,
                n_microbatches=len(tgts),
                loss_fn=lambda pred, tgt: torch.nn.functional.mse_loss(pred, tgt),
            )
            ppr.gather_lora_state_to_stage0(
                stage_mod,
                stage_index=1,
                total_stages=2,
                prev_link=prev_link,
                next_link=None,
                stage_prefix="stage1",
            )
            result_queue.put({"stage": 1, "loss": float(step_res["loss"])})
        finally:
            prev_link.close()


def _large_tensor_1f1b_worker(
    stage_index: int,
    port: int,
    n_microbatches: int,
    shape: Tuple[int, int, int],
    wire_bf16: bool,
    result_queue: Any,
) -> None:
    """Real 2-process large-tensor (~16 MiB/MB) 1F1B worker proving zero full-duplex TCP deadlock."""
    import torch
    import torch.nn as nn

    torch.manual_seed(999)

    class _ScaleShiftStage(nn.Module):
        def __init__(self, width: int, init_scale: float) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.full((1, 1, width), init_scale, dtype=torch.float32))
            self.bias = nn.Parameter(torch.full((1, 1, width), 0.05, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale + self.bias

    width = int(shape[2])
    # Deterministic inputs/targets generated identically without pickling 64 MB through mp.Queue
    g = torch.Generator().manual_seed(777)
    inputs = [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(n_microbatches)]
    targets = [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(n_microbatches)]

    if stage_index == 0:
        mod = _ScaleShiftStage(width, 0.75)
        link = ppr.TcpPipelineLink.listen_once("127.0.0.1", port, timeout_sec=20.0)
        try:
            res = ppr.run_tcp_1f1b_stage_step(
                mod,
                stage_index=0,
                total_stages=2,
                prev_link=None,
                next_link=link,
                microbatches_input=inputs,
                n_microbatches=n_microbatches,
                wire_bf16=wire_bf16,
            )
            result_queue.put(
                {
                    "stage": 0,
                    "scaleGradNorm": float(mod.scale.grad.norm().item()),
                    "biasGradNorm": float(mod.bias.grad.norm().item()),
                    "elapsedSec": res["elapsedSec"],
                }
            )
        finally:
            link.close()
    else:
        mod = _ScaleShiftStage(width, 0.65)
        link = ppr.TcpPipelineLink.connect_retry("127.0.0.1", port, timeout_sec=20.0)
        try:
            res = ppr.run_tcp_1f1b_stage_step(
                mod,
                stage_index=1,
                total_stages=2,
                prev_link=link,
                next_link=None,
                microbatches_target=targets,
                n_microbatches=n_microbatches,
                loss_fn=lambda pred, tgt: torch.nn.functional.mse_loss(pred, tgt),
                wire_bf16=wire_bf16,
            )
            result_queue.put(
                {
                    "stage": 1,
                    "loss": float(res["loss"]),
                    "scaleGradNorm": float(mod.scale.grad.norm().item()),
                    "elapsedSec": res["elapsedSec"],
                }
            )
        finally:
            link.close()


def _coordinator_session_worker(
    stage_index: int,
    port: int,
    wire_bf16: bool,
    max_grad_norm: float,
    lr: float,
    train_steps_data: List[List[Dict[str, Any]]],
    eval_data: List[Dict[str, Any]],
    save_dir: Optional[str],
    result_queue: Any,
) -> None:
    """Runs full Stage-0 `PipelineStage0Coordinator` or Stage-1 `run_stage1_worker_loop` in a real process."""
    import torch

    model = _make_stub_causal_lm(
        vocab_size=32,
        hidden_size=16,
        num_layers=4,
        use_hc_mixer=True,
        hc_count=2,
        ple_layer_idx=1,
        seed=2026,
    )
    if stage_index == 0:
        wrapper = ppr.PipelineStageWrapper.from_model(
            model,
            stage_index=0,
            total_stages=2,
            layer_start=0,
            layer_end=2,
            total_layers=4,
        )
        optimizer = torch.optim.AdamW(wrapper.trainable_parameters(), lr=lr, weight_decay=0.01)
        link = ppr.TcpPipelineLink.listen_once("127.0.0.1", port, timeout_sec=20.0)
        coord = ppr.PipelineStage0Coordinator(
            wrapper,
            link,
            optimizer,
            max_grad_norm=max_grad_norm,
            wire_bf16=wire_bf16,
        )
        try:
            init_ack = coord.init_remote_session({"lr": lr, "weightDecay": 0.01, "wireBf16": wire_bf16})
            # Snapshot initial full state BEFORE training for rollback test
            initial_full_state = coord.gather_full_peft_state()

            eval_mbs = [
                {
                    "input_ids": torch.tensor(mb["input_ids"], dtype=torch.long),
                    "attention_mask": torch.tensor(mb["attention_mask"], dtype=torch.long),
                    "labels": torch.tensor(mb["labels"], dtype=torch.long),
                }
                for mb in eval_data
            ]
            eval_before = coord.run_eval_batches(eval_mbs)

            step_results = []
            for s_idx, step_mbs_raw in enumerate(train_steps_data):
                mbs = [
                    {
                        "input_ids": torch.tensor(mb["input_ids"], dtype=torch.long),
                        "attention_mask": torch.tensor(mb["attention_mask"], dtype=torch.long),
                        "labels": torch.tensor(mb["labels"], dtype=torch.long),
                    }
                    for mb in step_mbs_raw
                ]
                step_lr = lr * (0.9 ** s_idx)
                step_results.append(coord.run_train_step(mbs, lr=step_lr, step_id=s_idx + 1))

            eval_after = coord.run_eval_batches(eval_mbs)
            gathered_after = coord.gather_full_peft_state()

            saved_files: List[str] = []
            if save_dir:
                out_p = ppr.save_gathered_peft_adapter(
                    model,
                    gathered_after,
                    Path(save_dir),
                    {"r": 8, "lora_alpha": 16, "use_rslora": True, "target_modules": ["fc1", "fc2"]},
                )
                saved_files = sorted(p.name for p in out_p.iterdir())

            # Rollback to initial_full_state with reset_optimizer=True and verify eval matches eval_before!
            coord.broadcast_lora_state(initial_full_state, reset_optimizer=True)
            eval_after_rollback = coord.run_eval_batches(eval_mbs)
            gathered_after_rollback = coord.gather_full_peft_state()

            result_queue.put(
                {
                    "stage": 0,
                    "initAck": init_ack,
                    "evalBefore": eval_before,
                    "stepResults": step_results,
                    "evalAfter": eval_after,
                    "evalAfterRollback": eval_after_rollback,
                    "gatheredKeys": sorted(gathered_after.keys()),
                    "gatheredValues": {k: v.tolist() for k, v in gathered_after.items()},
                    "rollbackValues": {k: v.tolist() for k, v in gathered_after_rollback.items()},
                    "initialValues": {k: v.tolist() for k, v in initial_full_state.items()},
                    "savedFiles": saved_files,
                }
            )
        finally:
            coord.shutdown()
    else:
        wrapper = ppr.PipelineStageWrapper.from_model(
            model,
            stage_index=1,
            total_stages=2,
            layer_start=2,
            layer_end=4,
            total_layers=4,
        )
        link = ppr.TcpPipelineLink.connect_retry("127.0.0.1", port, timeout_sec=20.0)
        try:
            summary = ppr.run_stage1_worker_loop(
                wrapper,
                link,
                lambda params, cfg: torch.optim.AdamW(
                    params,
                    lr=float(cfg.get("lr", lr)),
                    weight_decay=float(cfg.get("weightDecay", 0.01)),
                ),
                wire_bf16=wire_bf16,
            )
            result_queue.put({"stage": 1, "summary": summary})
        finally:
            link.close()


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class PipelineParallelTests(unittest.TestCase):
    def test_asymmetric_layers_per_stage_allocation(self) -> None:
        split = ppr.compute_proportional_layers_per_stage(40, [24000, 16000, 8000])
        self.assertEqual(sum(split), 40)
        self.assertEqual(len(split), 3)
        self.assertGreater(split[0], split[1])
        self.assertGreater(split[1], split[2])
        self.assertEqual(ppr.stage_layer_bounds(split, 0), (0, split[0]))
        self.assertEqual(ppr.stage_layer_bounds(split, 2), (split[0] + split[1], 40))

    def test_two_process_tcp_1f1b_numerical_parity_and_lora_gather(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        torch.manual_seed(123)
        weights_by_layer = []
        ref_layers: List[nn.Module] = []
        for _ in range(4):
            lin = nn.Linear(8, 8)
            weights_by_layer.append({"w": lin.weight.detach().tolist(), "b": lin.bias.detach().tolist()})
            ref_layers.append(lin)
            ref_layers.append(nn.Tanh())
        head = nn.Linear(8, 4)
        head_w = {"w": head.weight.detach().tolist(), "b": head.bias.detach().tolist()}
        ref_layers.append(head)
        ref_model = nn.Sequential(*ref_layers)

        inputs = [torch.randn(2, 8) for _ in range(4)]
        targets = [torch.randn(2, 4) for _ in range(4)]

        ref_loss = 0.0
        for x, y in zip(inputs, targets):
            pred = ref_model(x)
            l = torch.nn.functional.mse_loss(pred, y) / 4.0
            l.backward()
            ref_loss += float(l.detach().item())
        ref_layer0_grad_norm = float(ref_model[0].weight.grad.norm().item())

        port = _free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        inputs_l = [x.tolist() for x in inputs]
        targets_l = [y.tolist() for y in targets]
        p0 = ctx.Process(target=_stage_worker, args=(0, port, weights_by_layer, head_w, inputs_l, targets_l, q))
        p1 = ctx.Process(target=_stage_worker, args=(1, port, weights_by_layer, head_w, inputs_l, targets_l, q))
        p0.start()
        p1.start()
        results: Dict[int, Dict[str, Any]] = {}
        for _ in range(2):
            item = q.get(timeout=45)
            results[item["stage"]] = item
        p0.join(timeout=15)
        p1.join(timeout=15)
        self.assertEqual(p0.exitcode, 0, "Stage 0 failed")
        self.assertEqual(p1.exitcode, 0, "Stage 1 failed")

        self.assertIn(0, results)
        self.assertIn(1, results)
        self.assertAlmostEqual(results[1]["loss"], ref_loss, places=4)
        self.assertAlmostEqual(results[0]["gradNorm"], ref_layer0_grad_norm, places=4)

        gathered_keys = results[0]["gatheredKeys"]
        self.assertTrue(any(k.startswith("stage0.") for k in gathered_keys))
        self.assertTrue(any(k.startswith("stage1.") for k in gathered_keys))
        self.assertEqual(len(gathered_keys), 10)

    def test_large_tensor_16mb_two_process_1f1b_deadlock_freedom(self) -> None:
        """~16 MiB per micro-batch x M=4 across P=2 real OS processes must NEVER deadlock."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import torch.nn as nn

        shape = (1, 1024, 4096)  # 4,194,304 fp32 elems = exactly 16.0 MiB per tensor!
        n_mb = 4

        # Monolithic 1-process reference
        g = torch.Generator().manual_seed(777)
        inputs = [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(n_mb)]
        targets = [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(n_mb)]
        s0 = nn.Parameter(torch.full((1, 1, shape[2]), 0.75, dtype=torch.float32))
        b0 = nn.Parameter(torch.full((1, 1, shape[2]), 0.05, dtype=torch.float32))
        s1 = nn.Parameter(torch.full((1, 1, shape[2]), 0.65, dtype=torch.float32))
        b1 = nn.Parameter(torch.full((1, 1, shape[2]), 0.05, dtype=torch.float32))
        ref_loss = 0.0
        for x, y in zip(inputs, targets):
            h = x * s0 + b0
            pred = h * s1 + b1
            l = torch.nn.functional.mse_loss(pred, y) / float(n_mb)
            l.backward()
            ref_loss += float(l.detach().item())
        ref_s0_gn = float(s0.grad.norm().item())
        ref_b0_gn = float(b0.grad.norm().item())
        ref_s1_gn = float(s1.grad.norm().item())

        port = _free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p0 = ctx.Process(target=_large_tensor_1f1b_worker, args=(0, port, n_mb, shape, False, q))
        p1 = ctx.Process(target=_large_tensor_1f1b_worker, args=(1, port, n_mb, shape, False, q))
        t0 = time.monotonic()
        p0.start()
        p1.start()
        res: Dict[int, Dict[str, Any]] = {}
        for _ in range(2):
            item = q.get(timeout=45)
            res[item["stage"]] = item
        p0.join(timeout=15)
        p1.join(timeout=15)
        elapsed = time.monotonic() - t0
        self.assertFalse(p0.is_alive(), f"Stage 0 deadlocked on 16 MiB 1F1B after {elapsed:.1f}s")
        self.assertFalse(p1.is_alive(), f"Stage 1 deadlocked on 16 MiB 1F1B after {elapsed:.1f}s")
        self.assertEqual(p0.exitcode, 0, "Stage 0 failed on 16 MiB 1F1B")
        self.assertEqual(p1.exitcode, 0, "Stage 1 failed on 16 MiB 1F1B")

        self.assertAlmostEqual(res[1]["loss"], ref_loss, places=4)
        self.assertAlmostEqual(res[0]["scaleGradNorm"], ref_s0_gn, places=3)
        self.assertAlmostEqual(res[0]["biasGradNorm"], ref_b0_gn, places=3)
        self.assertAlmostEqual(res[1]["scaleGradNorm"], ref_s1_gn, places=3)

    def test_tcp_link_msg_error_wakes_receiver_immediately(self) -> None:
        """Sending `MSG_ERROR` must wake a blocked receiver with RuntimeError immediately (no hang)."""
        s_a, s_b = socket.socketpair() if hasattr(socket, "socketpair") else (None, None)
        if s_a is None:
            # Windows AF_INET loopback pair
            port = _free_port()
            accepted: List[ppr.TcpPipelineLink] = []

            import threading

            t = threading.Thread(
                target=lambda: accepted.append(ppr.TcpPipelineLink.listen_once("127.0.0.1", port, timeout_sec=5.0))
            )
            t.start()
            link_b = ppr.TcpPipelineLink.connect_retry("127.0.0.1", port, timeout_sec=5.0)
            t.join(timeout=5.0)
            link_a = accepted[0]
        else:
            link_a = ppr.TcpPipelineLink(s_a)
            link_b = ppr.TcpPipelineLink(s_b)
        try:
            link_b.send_error("simulated_stage1_oom")
            with self.assertRaises(RuntimeError) as ctx:
                link_a.recv_tensor(ppr.MSG_FWD_TENSOR, timeout=5.0)
            self.assertIn("simulated_stage1_oom", str(ctx.exception))
        finally:
            link_a.close()
            link_b.close()

    def _run_coordinator_parity_case(self, *, wire_bf16: bool, tol: float) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        g = torch.Generator().manual_seed(1337)
        num_steps = 3
        num_mbs = 4
        max_grad_norm = 0.5
        lr = 2e-3

        train_steps_data: List[List[Dict[str, Any]]] = []
        for _ in range(num_steps):
            step_mbs = []
            for _ in range(num_mbs):
                ids = torch.randint(0, 32, (1, 12), generator=g, dtype=torch.long)
                mask = torch.ones_like(ids)
                labels = ids.clone()
                # Mask prompt prefix tokens with -100 to verify exact num_items_in_batch weighting
                labels[:, :4] = -100
                step_mbs.append(
                    {
                        "input_ids": ids.tolist(),
                        "attention_mask": mask.tolist(),
                        "labels": labels.tolist(),
                    }
                )
            train_steps_data.append(step_mbs)

        eval_data = []
        for _ in range(3):
            ids = torch.randint(0, 32, (1, 10), generator=g, dtype=torch.long)
            labels = ids.clone()
            labels[:, :3] = -100
            eval_data.append(
                {
                    "input_ids": ids.tolist(),
                    "attention_mask": torch.ones_like(ids).tolist(),
                    "labels": labels.tolist(),
                }
            )

        # Monolithic 1-process reference run
        ref_model = _make_stub_causal_lm(
            vocab_size=32,
            hidden_size=16,
            num_layers=4,
            use_hc_mixer=True,
            hc_count=2,
            ple_layer_idx=1,
            seed=2026,
        )
        ref_params = [p for p in ref_model.parameters() if p.requires_grad]
        ref_opt = torch.optim.AdamW(ref_params, lr=lr, weight_decay=0.01)

        def _ref_eval() -> List[float]:
            ref_model.eval()
            losses = []
            with torch.no_grad():
                for mb in eval_data:
                    out = ref_model(
                        input_ids=torch.tensor(mb["input_ids"], dtype=torch.long),
                        attention_mask=torch.tensor(mb["attention_mask"], dtype=torch.long),
                        labels=torch.tensor(mb["labels"], dtype=torch.long),
                    )
                    losses.append(float(out.loss.item()))
            return losses

        ref_eval_before = _ref_eval()
        ref_step_losses: List[float] = []
        ref_step_gnorms: List[float] = []
        for s_idx, step_mbs in enumerate(train_steps_data):
            ref_model.train()
            step_lr = lr * (0.9 ** s_idx)
            for pg in ref_opt.param_groups:
                pg["lr"] = step_lr
            ref_opt.zero_grad(set_to_none=True)
            total_valid = sum(
                int((torch.tensor(mb["labels"])[:, 1:] != -100).sum().item()) for mb in step_mbs
            )
            step_loss = 0.0
            for mb in step_mbs:
                out = ref_model(
                    input_ids=torch.tensor(mb["input_ids"], dtype=torch.long),
                    attention_mask=torch.tensor(mb["attention_mask"], dtype=torch.long),
                    labels=torch.tensor(mb["labels"], dtype=torch.long),
                    num_items_in_batch=total_valid,
                )
                step_loss += float(out.loss.detach().item())
                out.loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(ref_params, max_grad_norm).item())
            ref_opt.step()
            ref_step_losses.append(step_loss)
            ref_step_gnorms.append(gn)
        ref_eval_after = _ref_eval()
        ref_trained_state = {
            name: p.detach().cpu().clone() for name, p in ref_model.named_parameters() if p.requires_grad
        }

        # 2-process PipelineStage0Coordinator + run_stage1_worker_loop
        port = _free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        with tempfile.TemporaryDirectory(prefix="oflo_pp_save_") as tmp_save:
            p0 = ctx.Process(
                target=_coordinator_session_worker,
                args=(0, port, wire_bf16, max_grad_norm, lr, train_steps_data, eval_data, tmp_save, q),
            )
            p1 = ctx.Process(
                target=_coordinator_session_worker,
                args=(1, port, wire_bf16, max_grad_norm, lr, train_steps_data, eval_data, None, q),
            )
            p0.start()
            p1.start()
            res: Dict[int, Dict[str, Any]] = {}
            for _ in range(2):
                item = q.get(timeout=45)
                res[item["stage"]] = item
            p0.join(timeout=15)
            p1.join(timeout=15)
            self.assertEqual(p0.exitcode, 0, f"Stage 0 coordinator failed (wire_bf16={wire_bf16})")
            self.assertEqual(p1.exitcode, 0, f"Stage 1 worker failed (wire_bf16={wire_bf16})")

            s0 = res[0]
            s1 = res[1]
            self.assertTrue(s0["initAck"]["ok"])
            self.assertEqual(s1["summary"]["stepsServed"], num_steps)
            self.assertEqual(s1["summary"]["evalBatchesServed"], 3 * len(eval_data))
            self.assertEqual(s1["summary"]["gathersServed"], 3)

            # Verify saved 1-GPU PEFT files
            self.assertIn("adapter_model.safetensors", s0["savedFiles"])
            self.assertIn("adapter_config.json", s0["savedFiles"])
            from safetensors.torch import load_file

            loaded_st = load_file(str(Path(tmp_save) / "adapter_model.safetensors"))
            self.assertEqual(sorted(loaded_st.keys()), sorted(ref_trained_state.keys()))
            saved_cfg = json.loads((Path(tmp_save) / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["r"], 8)
            self.assertEqual(saved_cfg["lora_alpha"], 16)
            self.assertTrue(saved_cfg["use_rslora"])

        # Verify NO `stage_0.` / `stage_1.` prefixes — exact 1-GPU key parity!
        self.assertEqual(s0["gatheredKeys"], sorted(ref_trained_state.keys()))
        for k in s0["gatheredKeys"]:
            self.assertFalse(k.startswith("stage_"), f"Unexpected stage prefix on gathered key {k}")

        # Verify per-step loss & global gradNorm parity
        for i, sr in enumerate(s0["stepResults"]):
            self.assertIn("loss", sr)
            self.assertIn("gradNorm", sr)
            self.assertIn("tokens", sr)
            self.assertIn("elapsedSec", sr)
            self.assertLess(
                abs(sr["loss"] - ref_step_losses[i]),
                tol,
                f"Step {i} loss mismatch (wire_bf16={wire_bf16}): pp={sr['loss']} vs ref={ref_step_losses[i]}",
            )
            self.assertLess(
                abs(sr["gradNorm"] - ref_step_gnorms[i]),
                tol * 5.0,
                f"Step {i} gradNorm mismatch (wire_bf16={wire_bf16}): pp={sr['gradNorm']} vs ref={ref_step_gnorms[i]}",
            )

        # Verify forward-only eval losses before & after training
        for b_idx, (pp_l, ref_l) in enumerate(zip(s0["evalBefore"], ref_eval_before)):
            self.assertLess(abs(pp_l - ref_l), tol, f"evalBefore[{b_idx}] mismatch")
        for b_idx, (pp_l, ref_l) in enumerate(zip(s0["evalAfter"], ref_eval_after)):
            self.assertLess(abs(pp_l - ref_l), tol, f"evalAfter[{b_idx}] mismatch")

        # Verify gathered trained weights match 1-process reference
        for k, ref_t in ref_trained_state.items():
            pp_t = torch.tensor(s0["gatheredValues"][k], dtype=ref_t.dtype)
            diff = (pp_t - ref_t).abs()
            max_diff = float(diff.max().item())
            mean_diff = float(diff.mean().item())
            if wire_bf16:
                # Under AdamW, a 1-ULP bf16 rounding on a near-zero gradient can flip a single
                # element's sign by ~2*lr while mean weight error & all losses stay < 1e-3.
                self.assertLess(
                    mean_diff, tol, f"Mean weight mismatch on {k} (wire_bf16=True): mean_diff={mean_diff}"
                )
                self.assertLess(
                    max_diff, max(tol, 3.0 * lr), f"Max weight mismatch on {k} (wire_bf16=True): max_diff={max_diff}"
                )
            else:
                self.assertLess(max_diff, tol, f"Weight mismatch on {k} (wire_bf16=False): max_diff={max_diff}")

        # Verify rollback restored exact initial weights & pre-training eval loss!
        for b_idx, (rb_l, before_l) in enumerate(zip(s0["evalAfterRollback"], s0["evalBefore"])):
            self.assertAlmostEqual(rb_l, before_l, places=5)
        for k in s0["gatheredKeys"]:
            rb_t = torch.tensor(s0["rollbackValues"][k])
            init_t = torch.tensor(s0["initialValues"][k])
            self.assertTrue(torch.allclose(rb_t, init_t, atol=1e-6), f"Rollback failed on key {k}")

    def test_coordinator_and_stage1_worker_full_session_parity_fp32(self) -> None:
        self._run_coordinator_parity_case(wire_bf16=False, tol=1e-4)

    def test_coordinator_and_stage1_worker_full_session_parity_bf16(self) -> None:
        self._run_coordinator_parity_case(wire_bf16=True, tol=1e-3)

    def test_stage_wrapper_and_sharded_gguf_loading_norm_and_hc_mixer(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        # 1. Verify env restoration + set_param_for_module + _dequantize_gguf_rows hooks
        prev_auto = os.environ.get("UNSLOTH_GGUF_AUTO_OFFLOAD")
        prev_disk = os.environ.get("UNSLOTH_OFFLOAD_DISK")
        os.environ["UNSLOTH_GGUF_AUTO_OFFLOAD"] = "sentinel_keep"
        os.environ.pop("UNSLOTH_OFFLOAD_DISK", None)

        stub_model = _make_stub_causal_lm(
            vocab_size=32, hidden_size=16, num_layers=4, use_hc_mixer=False, seed=7
        )
        try:
            with ppr.stage_sharded_gguf_loading(0, 2, 4, True, False) as stats:
                self.assertEqual(os.environ.get("UNSLOTH_GGUF_AUTO_OFFLOAD"), "0")
                self.assertEqual(os.environ.get("UNSLOTH_OFFLOAD_DISK"), "0")

                # Exercise transformers 5.x `set_param_for_module` + `GgufHfQuantizer.get_state_dict` hooks if installed
                try:
                    from transformers import core_model_loading as cml

                    if callable(getattr(cml, "set_param_for_module", None)):
                        li = cml.LoadStateDictInfo(set(), set(), set(), [], {}, set())
                        cml.set_param_for_module(
                            stub_model, "model.layers.0.fc1.weight", torch.ones(16, 16), li, None
                        )
                        cml.set_param_for_module(
                            stub_model, "model.layers.3.fc1.weight", torch.ones(16, 16), li, None
                        )
                        cml.set_param_for_module(
                            stub_model, "lm_head.weight", torch.ones(32, 16), li, None
                        )
                        # On-stage layer 0 kept full storage; off-stage layer 3 & lm_head became 1-elem placeholders!
                        p_on = stub_model.model.layers[0].fc1.weight
                        p_off = stub_model.model.layers[3].fc1.weight
                        p_head = stub_model.lm_head.weight
                        self.assertFalse(ppr._is_zero_stride(p_on))
                        self.assertEqual(p_on.untyped_storage().nbytes(), 16 * 16 * 4)
                        self.assertTrue(ppr._is_zero_stride(p_off))
                        self.assertEqual(p_off.untyped_storage().nbytes(), p_off.element_size())
                        self.assertTrue(getattr(p_off, "_unsloth_pp_placeholder", False))
                        self.assertTrue(ppr._is_zero_stride(p_head))
                        self.assertEqual(p_head.untyped_storage().nbytes(), p_head.element_size())
                        self.assertGreaterEqual(stats["placeholder_tensors"], 2)
                except ImportError:
                    pass

                # Exercise `_dequantize_gguf_rows` zero-stride shortcut if Unsloth is installed
                try:
                    from unsloth.models import gguf_packed as gp

                    zero_packed = torch.zeros((), dtype=torch.uint8).expand(32, 16)
                    deq = gp._dequantize_gguf_rows(zero_packed, 0, 32, 16, torch.bfloat16)
                    self.assertEqual(tuple(deq.shape), (32, 16))
                    self.assertEqual(deq.dtype, torch.bfloat16)
                    self.assertEqual(deq.untyped_storage().nbytes(), deq.element_size())
                except ImportError:
                    pass
        finally:
            # Verify env restoration
            self.assertEqual(os.environ.get("UNSLOTH_GGUF_AUTO_OFFLOAD"), "sentinel_keep")
            self.assertNotIn("UNSLOTH_OFFLOAD_DISK", os.environ)
            if prev_auto is None:
                os.environ.pop("UNSLOTH_GGUF_AUTO_OFFLOAD", None)
            else:
                os.environ["UNSLOTH_GGUF_AUTO_OFFLOAD"] = prev_auto
            if prev_disk is not None:
                os.environ["UNSLOTH_OFFLOAD_DISK"] = prev_disk

        # 2. Verify PipelineStageWrapper on BOTH standard `norm` and Qwen4Exp `hyper_connection_mixer` + PLE store!
        for use_hc in (False, True):
            ref = _make_stub_causal_lm(
                vocab_size=32,
                hidden_size=16,
                num_layers=4,
                use_hc_mixer=use_hc,
                hc_count=2,
                ple_layer_idx=1,
                seed=55,
            )
            m0 = copy.deepcopy(ref)
            m1 = copy.deepcopy(ref)
            ple_store_on_m0 = m0.model.layers[1].ple.frozen_table_store
            ple_store_on_m1 = m1.model.layers[1].ple.frozen_table_store

            w0 = ppr.PipelineStageWrapper.from_model(
                m0, stage_index=0, total_stages=2, layer_start=0, layer_end=2, total_layers=4
            )
            w1 = ppr.PipelineStageWrapper.from_model(
                m1, stage_index=1, total_stages=2, layer_start=2, layer_end=4, total_layers=4
            )

            # Layer 1 PLE belongs to Stage 0 (kept open) and is off-stage on Stage 1 (MUST be closed!)
            self.assertFalse(ple_store_on_m0.closed)
            self.assertTrue(ple_store_on_m1.closed)

            # Owned PEFT state dicts are strictly disjoint, unprefixed, and cover all 4 layers!
            sd0 = w0.extract_owned_peft_state()
            sd1 = w1.extract_owned_peft_state()
            self.assertEqual(set(sd0.keys()) & set(sd1.keys()), set())
            self.assertTrue(all(".layers.0." in k or ".layers.1." in k for k in sd0.keys()))
            self.assertTrue(all(".layers.2." in k or ".layers.3." in k for k in sd1.keys()))
            if use_hc:
                self.assertTrue(any("hyper_connection_mixer" in p for p in w0.foreign_prefixes))
            else:
                self.assertTrue(any("norm" in p for p in w0.foreign_prefixes))

            # Exact forward/loss parity across Stage 0 -> Stage 1 vs monolithic ref!
            ids = torch.randint(0, 32, (2, 8), dtype=torch.long)
            mask = torch.ones_like(ids)
            labels = ids.clone()
            labels[:, :2] = -100
            ref_out = ref(input_ids=ids, attention_mask=mask, labels=labels)
            h0 = w0.forward_stage0(ids, attention_mask=mask)
            expected_width = 16 * 2 if use_hc else 16
            self.assertEqual(tuple(h0.shape), (2, 8, expected_width))
            pp_loss = w1.forward_downstream(h0, ids, attention_mask=mask, labels=labels)
            self.assertAlmostEqual(float(pp_loss.item()), float(ref_out.loss.item()), places=5)

            # Verify load_owned_peft_state only mutates owned parameters
            zeroed = {k: torch.zeros_like(v) for k, v in {**sd0, **sd1}.items()}
            loaded_n = w0.load_owned_peft_state(zeroed)
            self.assertEqual(loaded_n, len(sd0))
            for v in w0.extract_owned_peft_state().values():
                self.assertEqual(float(v.abs().max().item()), 0.0)

    def test_pipeline_runner_cli_accepts_all_rust_worker_agent_flags(self) -> None:
        pp_argv = [
            "--coordinator-url", "http://192.168.137.1:11438",
            "--node-id", "node-desktop-ug77e1i",
            "--session-id", "sess-pp",
            "--round", "13",
            "--workspace", r"C:\OfloClusterWorker",
            "--model-cache-dir", r"C:\OfloClusterWorker\model-cache",
            "--local-agent-url", "http://127.0.0.1:11438",
            "--stage-index", "1",
            "--total-stages", "2",
            "--layer-start", "24",
            "--layer-end", "40",
            "--master-addr", "192.168.137.1",
            "--master-port", "29500",
            "--peer-rank", "1",
            "--world-size", "2",
            "--schedule", "1f1b",
            "--transport", "gloo",
            "--base-model-tag", "qwen4-35b-a3b:iq4xs",
            "--base-model-digest", "sha256:7ba9983ad09ee",
            "--lora-r", "32",
            "--lora-alpha", "16",
            "--target-modules", "q_proj,k_proj,v_proj",
            "--batch-size", "1",
            "--grad-accum", "8",
            "--max-seq-len", "1536",
            "--base-checkpoint-round", "0",
            "--base-checkpoint-sha256", "6b6efd26",
            "--gpu-device-index", "0",
        ]
        args, unknown = ppr.build_parser().parse_known_args(pp_argv)
        self.assertEqual(unknown, [])
        self.assertEqual(args.workspace, r"C:\OfloClusterWorker")
        self.assertEqual(args.model_cache_dir, r"C:\OfloClusterWorker\model-cache")
        self.assertEqual(args.local_agent_url, "http://127.0.0.1:11438")
        self.assertEqual(args.peer_rank, 1)
        self.assertEqual(args.world_size, 2)
        self.assertEqual(args.transport, "gloo")
        self.assertEqual(args.base_model_tag, "qwen4-35b-a3b:iq4xs")
        self.assertEqual(args.base_model_digest, "sha256:7ba9983ad09ee")
        self.assertEqual(args.lora_r, 32)
        self.assertEqual(args.lora_alpha, 16)
        self.assertEqual(args.target_modules, "q_proj,k_proj,v_proj")
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.grad_accum, 8)
        self.assertEqual(args.max_seq_len, 1536)
        self.assertEqual(args.base_checkpoint_round, 0)
        self.assertEqual(args.base_checkpoint_sha256, "6b6efd26")
        self.assertEqual(args.gpu_device_index, 0)

        rc = ppr.main(pp_argv + ["--probe", "--future-unknown-flag", "123"])
        self.assertEqual(rc, 0)

    def test_train_lora_stage_slice_forces_zero_offload_and_sharded_context(self) -> None:
        """Verify `train_lora.load_model_unsloth_gguf(..., stage_slice=...)` enters sharded context and disables offload."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed")
        import unittest.mock as mock
        import train_lora

        captured: Dict[str, Any] = {}

        def _fake_from_pretrained(**kw: Any) -> Tuple[Any, Any]:
            captured["kwargs"] = dict(kw)
            captured["env_auto_offload"] = os.environ.get("UNSLOTH_GGUF_AUTO_OFFLOAD")
            captured["env_disk_offload"] = os.environ.get("UNSLOTH_OFFLOAD_DISK")
            return _make_stub_causal_lm(num_layers=4), types.SimpleNamespace(pad_token="<pad>", eos_token="<eos>")

        with tempfile.TemporaryDirectory(prefix="oflo_pp_tl_") as tmp_dir:
            fake_gguf = Path(tmp_dir) / "model-00001-of-00002.gguf"
            fake_gguf.write_bytes(b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
            cfg = {"local_gguf_shard1": str(fake_gguf), "max_seq_len": 1536, "gguf_packed": True}
            fake_unsloth = types.SimpleNamespace(
                FastLanguageModel=types.SimpleNamespace(from_pretrained=_fake_from_pretrained)
            )
            with mock.patch.dict(sys.modules, {"unsloth": fake_unsloth}):
                model, tok, label = train_lora.load_model_unsloth_gguf(
                    cfg=cfg,
                    hf_home=Path(tmp_dir),
                    status_path=Path(tmp_dir) / "status.json",
                    run_start_ts=time.time(),
                    offload_layers_override="auto",
                    offload_embedding_override=True,
                    disable_hf_fallback=True,
                    stage_slice=(0, 2, 4, True, False),
                )
            self.assertIsNotNone(model)
            self.assertIsNotNone(tok)
            self.assertIn("model-00001-of-00002.gguf", label)
            self.assertEqual(captured["kwargs"]["offload_layers"], 0)
            self.assertIs(captured["kwargs"]["offload_embedding"], False)
            self.assertIn("device_map", captured["kwargs"])
            self.assertEqual(captured["env_auto_offload"], "0")
            self.assertEqual(captured["env_disk_offload"], "0")


if __name__ == "__main__":
    unittest.main()
