"""Asymmetric 1F1B Pipeline Parallelism with token-exact scaling, global FP32 grad clip, OOM abort,
zero-VRAM no_grad reference sweeps, and microbatched stage-local KV decode waves for GRPO."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from oflo_train.backends.base import DeviceBackend
from oflo_train.model.calibrator import OomRecoveryController
from oflo_train.model.stage_loader import PipelineStageModule, StageForwardOutput
from oflo_train.model.strata_experts import build_stage_optimizer
from oflo_train.schemas import WireCodec
from oflo_train.transport.base import TensorTransport
from oflo_train.transport.nat_tcp import StepAbortedError


@dataclass
class PipelineStepResult:
    """Result of one synchronized Asymmetric 1F1B optimizer step."""

    step_id: int
    loss: float
    grad_norm: float
    tokens_processed: int
    num_microbatches: int
    micro_batch_size: int
    step_time_sec: float
    aborted_retries: int = 0
    oom_stepdowns: int = 0
    grad_checkpointing: bool = False
    rolled_back: bool = False
    rollback_reason: str = ""

    def get(self, key: str, default: Any = None) -> Any:
        mapping: dict[str, Any] = {
            "step_id": self.step_id,
            "loss": self.loss,
            "grad_norm": self.grad_norm,
            "tokens": self.tokens_processed,
            "tokens_processed": self.tokens_processed,
            "num_microbatches": self.num_microbatches,
            "micro_batch_size": self.micro_batch_size,
            "step_time_sec": self.step_time_sec,
            "aborted_retries": self.aborted_retries,
            "oom_stepdowns": self.oom_stepdowns,
            "grad_checkpointing": self.grad_checkpointing,
            "rolled_back": self.rolled_back,
            "rollback_reason": self.rollback_reason,
        }
        return mapping.get(key, default)


@dataclass
class PipelineRolloutResult:
    """Pipelined stage-local DynamicCache decode result matching GRPO `RolloutBatch`."""

    full_input_ids: torch.Tensor
    full_attention_mask: torch.Tensor
    prompt_len: int
    completion_ids: torch.Tensor
    completion_mask: torch.Tensor
    old_logps: torch.Tensor
    steps_decoded: int
    stopped_early: bool


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return (
            "out of memory" in msg
            or "cuda error: out of memory" in msg
            or "hip out of memory" in msg
            or "mps backend out of memory" in msg
        )
    return False


def rechunk_microbatches(
    microbatches: Sequence[Mapping[str, Any]],
    new_micro_batch_size: int,
) -> list[dict[str, Any]]:
    """Re-slice microbatches along dim 0 to `new_micro_batch_size` preserving global batch size.

    Pair-aware for DPO `[chosen; rejected]` batches carrying `pair_batch_size`: keeps
    chosen/rejected halves strictly paired and never splits a single preference pair.
    """
    if not microbatches:
        return []
    new_m = max(1, int(new_micro_batch_size))
    out: list[dict[str, Any]] = []
    for mb in microbatches:
        # Pair-aware DPO rechunking when `[chosen; rejected]` is concatenated along dim 0
        raw_pair_b = mb.get("pair_batch_size")
        if raw_pair_b is not None:
            pair_b = int(raw_pair_b.item()) if isinstance(raw_pair_b, torch.Tensor) else int(raw_pair_b)
            if pair_b <= new_m or pair_b <= 1:
                out.append(dict(mb))
                continue
            doubled_b = 2 * pair_b
            for start in range(0, pair_b, new_m):
                end = min(start + new_m, pair_b)
                sub_pair_b = end - start
                sub: dict[str, Any] = {}
                for k, v in mb.items():
                    if k == "pair_batch_size":
                        sub[k] = (
                            torch.tensor(sub_pair_b, dtype=v.dtype, device=v.device)
                            if isinstance(v, torch.Tensor)
                            else sub_pair_b
                        )
                    elif isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == doubled_b:
                        sub[k] = torch.cat([v[start:end], v[pair_b + start : pair_b + end]], dim=0)
                    elif isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == pair_b:
                        sub[k] = v[start:end]
                    else:
                        sub[k] = v
                out.append(sub)
            continue

        # Determine batch dimension from first tensor with ndim >= 1
        cur_b = 0
        for v in mb.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                cur_b = int(v.shape[0])
                break
        if cur_b <= new_m or cur_b == 0:
            out.append(dict(mb))
            continue
        for start in range(0, cur_b, new_m):
            end = min(start + new_m, cur_b)
            sub = {}
            for k, v in mb.items():
                if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == cur_b:
                    sub[k] = v[start:end]
                else:
                    sub[k] = v
            out.append(sub)
    return out


def _build_eos_mask(
    completion_ids: torch.Tensor,
    eos_token_id: int | None,
    *,
    include_eos: bool = True,
) -> torch.Tensor:
    n, seq_len = completion_ids.shape
    if eos_token_id is None or seq_len == 0:
        return torch.ones((n, seq_len), dtype=torch.float32, device=completion_ids.device)
    is_eos = completion_ids == int(eos_token_id)
    eos_cumsum = is_eos.to(torch.int64).cumsum(dim=-1)
    if include_eos:
        mask = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)
    else:
        mask = eos_cumsum == 0
    return mask.to(torch.float32)


class Asymmetric1F1BEngine:
    """Asymmetric 1F1B Pipeline Parallelism engine over `TensorTransport`.

    Guarantees:
      - Exact 1F1B schedule (`num_warmup(s) = P - s - 1`, peak in-flight activations `<= P - s`).
      - `M >= 4 * P` microbatch floor (<= 11.1% bubble on 2 stages) enforced by default.
      - Token-exact global loss scaling (`sum_m loss_sum_m / sum_m valid_tokens_m`) matching 1-GPU.
      - Exact cross-stage IEEE-754 FP64/FP32 global gradient-norm clipping via `allreduce_scalar_f64`.
      - Coordinated `ABORT_STEP` OOM recovery preserving `global_batch_size` + 25-step step-up.
      - Persistent `AdamW` optimizer allocated once across steps.
      - Forward-only `no_grad` reference sweep (`disable_adapters()`) and stage-local KV decode wave.
    """

    def __init__(
        self,
        stage: PipelineStageModule,
        transport: TensorTransport,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        backend: DeviceBackend | None = None,
        lr: float = 2e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        chunk_size: int = 512,
        enforce_min_microbatches: bool = True,
        oom_controller: OomRecoveryController | None = None,
        nan_guard: Any | None = None,
        fwd_codec: WireCodec | None = None,
        bwd_codec: WireCodec | None = None,
        max_oom_retries: int = 4,
    ) -> None:
        self.stage = stage
        self.transport = transport
        self.backend = backend
        self.device = stage.device
        self.stage_index = stage.stage_index
        self.num_stages = stage.num_stages
        if transport.rank != stage.stage_index or transport.world_size != stage.num_stages:
            raise ValueError(
                f"Transport rank/world_size ({transport.rank}/{transport.world_size}) "
                f"must match stage ({stage.stage_index}/{stage.num_stages})."
            )

        self.max_grad_norm = float(max_grad_norm)
        self.chunk_size = int(chunk_size)
        self.enforce_min_microbatches = bool(enforce_min_microbatches)
        self.oom_controller = oom_controller
        self.nan_guard = nan_guard
        self.fwd_codec = fwd_codec
        self.bwd_codec = bwd_codec
        self.max_oom_retries = max(1, int(max_oom_retries))

        # Persistent AdamW optimizer across steps (never re-created per step)
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            self.optimizer = build_stage_optimizer(
                self.stage, lr=float(lr), weight_decay=float(weight_decay)
            )
        self.scheduler = scheduler

        # Strictly monotonic wire step counter (prevents collisions with NatTcpTransport._aborted_steps)
        self._wire_step_seq = 0
        self._total_oom_stepdowns = 0
        self._completed_steps = 0

    def _next_wire_step(self) -> int:
        fence = int(getattr(self.transport, "_min_step_id", 0))
        self._wire_step_seq = max(self._wire_step_seq, fence) + 1
        self.transport.advance_step(self._wire_step_seq)
        return self._wire_step_seq

    def _empty_device_cache(self) -> None:
        if self.backend is not None:
            self.backend.empty_cache(self.device.index or 0)
        elif self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _current_mem_ratio(self) -> float | None:
        if self.backend is None:
            return None
        used_mb, _free_mb, total_mb = self.backend.memory_stats_mb(self.device.index or 0)
        return float(used_mb) / max(1.0, float(total_mb))

    def _count_total_valid_tokens(
        self,
        microbatches: Sequence[Mapping[str, Any]],
        ignore_index: int = -100,
    ) -> int:
        total = 0
        for mb in microbatches:
            labels = mb.get("labels")
            if isinstance(labels, torch.Tensor) and labels.ndim == 2 and labels.shape[1] >= 2:
                total += int((labels[:, 1:] != ignore_index).sum().item())
        return total

    def _get_microbatch_size(self, microbatches: Sequence[Mapping[str, Any]]) -> int:
        if not microbatches:
            return 1
        raw_pair_b = microbatches[0].get("pair_batch_size")
        if raw_pair_b is not None:
            return int(raw_pair_b.item()) if isinstance(raw_pair_b, torch.Tensor) else int(raw_pair_b)
        for key in ("input_ids", "labels", "attention_mask"):
            val = microbatches[0].get(key)
            if isinstance(val, torch.Tensor) and val.ndim >= 1:
                return int(val.shape[0])
        return 1

    def _sync_global_grad_norm_and_clip(
        self,
        *,
        wire_step: int,
        max_grad_norm: float,
    ) -> float:
        """Exact IEEE-754 FP64 cross-stage global grad-norm computation and clipping (GPU + CPU routed LoRA)."""
        local_sq_sum = self.stage.global_grad_norm_sq_local()

        global_sq_sum = self.transport.allreduce_scalar_f64(
            local_sq_sum,
            op="sum",
            step_id=wire_step,
            tag="grad_norm_sq",
        )
        if math.isnan(global_sq_sum):
            return float("nan")
        if math.isinf(global_sq_sum):
            return float("inf")
        global_norm = math.sqrt(max(0.0, global_sq_sum))

        if max_grad_norm > 0.0 and global_norm > max_grad_norm:
            clip_coef = max_grad_norm / (global_norm + 1e-6)
            self.stage.scale_all_grads(clip_coef)

        return global_norm

    def run_step(
        self,
        microbatches: Sequence[Mapping[str, Any]],
        *,
        step_id: int = 0,
        custom_loss_fn: Callable[[torch.Tensor, Mapping[str, Any]], tuple[torch.Tensor, int]] | None = None,
        max_grad_norm: float | None = None,
        step_optimizer: bool = True,
        inject_oom_hook: Callable[[int, int], None] | None = None,
        nan_guard: Any | None = None,
    ) -> PipelineStepResult:
        """Execute one synchronized Asymmetric 1F1B step with coordinated ABORT_STEP OOM recovery."""
        t0 = time.perf_counter()
        active_mbs = list(microbatches)
        if not active_mbs:
            raise ValueError("run_step requires at least 1 microbatch.")

        active_nan_guard = nan_guard if nan_guard is not None else self.nan_guard
        if active_nan_guard is not None:
            active_nan_guard.capture_pre_step_snapshot(self.stage)

        # Honor prior intra-round OOM step-downs so subsequent steps on pre-built mbs never re-OOM
        if self.oom_controller is not None:
            if self.oom_controller.grad_checkpointing and not self.stage.gradient_checkpointing:
                self.stage.set_gradient_checkpointing(True)
            if self.oom_controller.total_stepdowns > 0:
                init_m = self._get_microbatch_size(active_mbs)
                if init_m > self.oom_controller.micro_batch_size:
                    active_mbs = rechunk_microbatches(active_mbs, self.oom_controller.micro_batch_size)

        P = self.num_stages
        s = self.stage_index
        clip_norm = self.max_grad_norm if max_grad_norm is None else float(max_grad_norm)

        if self.enforce_min_microbatches and P >= 2 and len(active_mbs) < 4 * P:
            raise ValueError(
                f"Asymmetric 1F1B requires M >= 4 * P ({4 * P}) microbatches to keep bubble <= 11.1%, "
                f"got M={len(active_mbs)}."
            )

        retries = 0
        for attempt in range(self.max_oom_retries + 1):
            wire_step = self._next_wire_step()
            M = len(active_mbs)
            cur_m = self._get_microbatch_size(active_mbs)

            self.stage.train()
            self.optimizer.zero_grad(set_to_none=True)

            # Pre-compute token-exact global denominator on the last stage before mb 0
            total_valid_tokens = (
                self._count_total_valid_tokens(active_mbs)
                if (self.stage.is_last_stage and custom_loss_fn is None)
                else 0
            )
            step_loss_sum = 0.0
            custom_tokens_acc = 0

            # 1F1B schedule: warmup = P - s - 1, steady = M - warmup, cooldown = warmup
            num_warmup = min(M, P - s - 1)
            num_steady = M - num_warmup
            in_flight: deque[tuple[int, torch.Tensor | None, StageForwardOutput]] = deque()
            local_aborted = False

            def _forward_one(mb_idx: int) -> None:
                if inject_oom_hook is not None:
                    inject_oom_hook(attempt, mb_idx)

                mb = active_mbs[mb_idx]
                h_in: torch.Tensor | None = None
                if not self.stage.is_first_stage:
                    h_in = self.transport.recv_tensor(
                        s - 1,
                        tag="act",
                        step_id=wire_step,
                        microbatch_id=mb_idx,
                        channel="FWD",
                        device=self.device,
                        dtype=self.stage.torch_dtype,
                    )
                    h_in.requires_grad_(True)

                need_hash_ids = bool(
                    self.stage.spec.has_hash_moe or self.stage.spec.layer_call_spec.accepts_input_ids
                )
                input_ids: torch.Tensor | None = None
                if self.stage.is_first_stage:
                    raw_ids = mb.get("input_ids")
                    if isinstance(raw_ids, torch.Tensor):
                        input_ids = raw_ids.to(device=self.device, non_blocking=(self.device.type == "cuda"))
                elif need_hash_ids:
                    raw_ids = self.transport.recv_tensor(
                        s - 1,
                        tag="hash_ids",
                        step_id=wire_step,
                        microbatch_id=mb_idx,
                        channel="FWD",
                        device=self.device,
                    )
                    input_ids = raw_ids.to(device=self.device, dtype=torch.long)

                attn_mask = mb.get("attention_mask")
                pos_ids = mb.get("position_ids")
                labels = (
                    mb.get("labels")
                    if (self.stage.is_last_stage and custom_loss_fn is None)
                    else None
                )

                out = self.stage(
                    hidden_states=h_in,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                    return_logits=(self.stage.is_last_stage and custom_loss_fn is not None),
                    labels=labels,
                    chunk_size=self.chunk_size,
                    loss_reduction="sum",
                )

                if not self.stage.is_last_stage:
                    self.transport.send_tensor(
                        s + 1,
                        out.hidden_states.detach(),
                        tag="act",
                        step_id=wire_step,
                        microbatch_id=mb_idx,
                        channel="FWD",
                        codec=self.fwd_codec,
                    )
                    if need_hash_ids and input_ids is not None:
                        self.transport.send_tensor(
                            s + 1,
                            input_ids.detach().to(torch.int32),
                            tag="hash_ids",
                            step_id=wire_step,
                            microbatch_id=mb_idx,
                            channel="FWD",
                            codec="fp32_raw",
                        )

                in_flight.append((mb_idx, h_in, out))

            def _backward_one() -> None:
                nonlocal step_loss_sum, custom_tokens_acc
                mb_idx, h_in, out = in_flight.popleft()
                mb = active_mbs[mb_idx]

                if self.stage.is_last_stage:
                    if custom_loss_fn is not None:
                        assert out.logits is not None
                        mb_loss, mb_toks = custom_loss_fn(out.logits, mb)
                        step_loss_sum += float(mb_loss.detach().item())
                        custom_tokens_acc += int(mb_toks)
                        scaled_loss = mb_loss / float(M)
                        scaled_loss.backward()
                    else:
                        assert out.loss is not None
                        step_loss_sum += float(out.loss.detach().item())
                        if total_valid_tokens > 0:
                            scaled_loss = out.loss / float(total_valid_tokens)
                            scaled_loss.backward()
                        else:
                            (out.hidden_states.sum() * 0.0).backward()
                else:
                    grad_out = self.transport.recv_tensor(
                        s + 1,
                        tag="grad",
                        step_id=wire_step,
                        microbatch_id=mb_idx,
                        channel="BWD",
                        device=self.device,
                        dtype=out.hidden_states.dtype,
                    )
                    out.hidden_states.backward(grad_out)

                if not self.stage.is_first_stage:
                    assert h_in is not None and h_in.grad is not None
                    self.transport.send_tensor(
                        s - 1,
                        h_in.grad.detach(),
                        tag="grad",
                        step_id=wire_step,
                        microbatch_id=mb_idx,
                        channel="BWD",
                        codec=self.bwd_codec,
                    )

                # Explicitly release saved activation graph immediately
                del out, h_in

            try:
                # Phase 1: Warmup forwards
                for mb_idx in range(num_warmup):
                    _forward_one(mb_idx)

                # Phase 2: 1F1B steady state
                for step_k in range(num_steady):
                    fwd_mb = num_warmup + step_k
                    _forward_one(fwd_mb)
                    _backward_one()

                # Phase 3: Cooldown backwards
                for _ in range(num_warmup):
                    _backward_one()

            except StepAbortedError:
                local_aborted = True
            except BaseException as exc:
                if _is_oom_error(exc):
                    local_aborted = True
                    self.transport.abort_step(wire_step, reason=f"oom on stage {s}: {exc}")
                else:
                    raise

            # Coordinated abort barrier across all stages (allreduce_scalar_f64 completes even after abort_step)
            any_aborted = self.transport.allreduce_scalar_f64(
                1.0 if local_aborted else 0.0,
                op="max",
                step_id=wire_step,
                tag="step_abort_check",
            )
            if any_aborted > 0.0:
                in_flight.clear()
                self.optimizer.zero_grad(set_to_none=True)
                self._empty_device_cache()
                retries += 1
                self._total_oom_stepdowns += 1

                if attempt >= self.max_oom_retries:
                    raise RuntimeError(
                        f"Coordinated ABORT_STEP exhausted after {retries} OOM recovery attempts on step {step_id}."
                    )

                # Apply synchronized OOM step-down preserving global_batch_size
                local_unrecoverable = 0.0
                local_oom_err: str | None = None
                local_target_m = cur_m
                if self.oom_controller is not None:
                    try:
                        decision = self.oom_controller.on_oom(step_id)
                        self.stage.set_gradient_checkpointing(decision.grad_checkpointing)
                        local_target_m = int(decision.micro_batch_size)
                    except RuntimeError as exc:
                        local_unrecoverable = 1.0
                        local_oom_err = str(exc)
                        local_target_m = 1
                else:
                    if (
                        self.stage.strata_store is not None
                        and self.stage.strata_store.shrink_vram_cache(0.5)
                    ):
                        pass
                    elif not self.stage.gradient_checkpointing:
                        self.stage.set_gradient_checkpointing(True)
                    elif cur_m > 1:
                        local_target_m = max(1, cur_m // 2)

                any_unrecoverable = self.transport.allreduce_scalar_f64(
                    local_unrecoverable,
                    op="max",
                    step_id=wire_step,
                    tag="oom_unrecoverable",
                )
                if any_unrecoverable > 0.0:
                    raise RuntimeError(
                        local_oom_err
                        or f"Unrecoverable OOM on peer stage during coordinated ABORT_STEP at step {step_id}."
                    )

                global_new_m = max(
                    1,
                    int(
                        round(
                            self.transport.allreduce_scalar_f64(
                                float(local_target_m),
                                op="min",
                                step_id=wire_step,
                                tag="oom_sync_m",
                            )
                        )
                    ),
                )
                if self.oom_controller is not None and global_new_m < self.oom_controller.micro_batch_size:
                    self.oom_controller.micro_batch_size = global_new_m
                    (
                        self.oom_controller.num_microbatches,
                        self.oom_controller.grad_accum_steps,
                    ) = self.oom_controller._recompute_counts_preserving_global_batch(global_new_m)
                if global_new_m < cur_m:
                    active_mbs = rechunk_microbatches(active_mbs, global_new_m)
                continue

            # Synchronize tied embedding gradients if trainable
            self.stage.sync_tied_embedding_grads(self.transport, step_id=wire_step)

            # Exact cross-stage FP32 global grad norm & clipping
            global_grad_norm = self._sync_global_grad_norm_and_clip(
                wire_step=wire_step,
                max_grad_norm=clip_norm,
            )

            # Broadcast scalar loss and valid token count so coordinator telemetry has exact metrics
            if self.stage.is_last_stage:
                if custom_loss_fn is not None:
                    local_mean_loss = step_loss_sum / float(M)
                    local_tokens = float(custom_tokens_acc)
                else:
                    local_mean_loss = step_loss_sum / float(max(1, total_valid_tokens))
                    local_tokens = float(total_valid_tokens)
            else:
                local_mean_loss = 0.0
                local_tokens = 0.0

            global_loss = self.transport.allreduce_scalar_f64(
                local_mean_loss,
                op="sum",
                step_id=wire_step,
                tag="step_loss",
            )
            global_tokens = int(
                round(
                    self.transport.allreduce_scalar_f64(
                        local_tokens,
                        op="sum",
                        step_id=wire_step,
                        tag="step_tokens",
                    )
                )
            )

            rolled_back = False
            rollback_reason = ""
            if active_nan_guard is not None:
                ng_res = active_nan_guard.inspect_before_step(
                    model=self.stage,
                    optimizer=self.optimizer,
                    loss=global_loss,
                    grad_norm=global_grad_norm,
                    step_id=step_id,
                    transport=self.transport,
                    wire_step=wire_step,
                )
                if not ng_res.ok:
                    rolled_back = True
                    rollback_reason = ng_res.reason

            if step_optimizer and not rolled_back:
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            self._completed_steps += 1

            # Check 25-step clean step-up recovery (synchronized across stages via min mem headroom)
            if self.oom_controller is not None and not rolled_back:
                mem_ratio = self._current_mem_ratio()
                max_mem_ratio = self.transport.allreduce_scalar_f64(
                    mem_ratio if mem_ratio is not None else 0.0,
                    op="max",
                    step_id=wire_step,
                    tag="step_mem_ratio",
                )
                up_decision = self.oom_controller.on_step_success(
                    step_id,
                    peak_mem_ratio=max_mem_ratio if max_mem_ratio > 0.0 else None,
                )
                if up_decision.action == "step_up":
                    self.stage.set_gradient_checkpointing(up_decision.grad_checkpointing)

            return PipelineStepResult(
                step_id=step_id,
                loss=global_loss,
                grad_norm=global_grad_norm,
                tokens_processed=global_tokens,
                num_microbatches=len(active_mbs),
                micro_batch_size=self._get_microbatch_size(active_mbs),
                step_time_sec=time.perf_counter() - t0,
                aborted_retries=retries,
                oom_stepdowns=self._total_oom_stepdowns,
                grad_checkpointing=self.stage.gradient_checkpointing,
                rolled_back=rolled_back,
                rollback_reason=rollback_reason,
            )

        raise RuntimeError(f"Unreachable retry exit on step {step_id}.")

    @torch.no_grad()
    def forward_only_no_grad(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        disable_adapters: bool = False,
        return_logits: bool = True,
    ) -> torch.Tensor | None:
        """Forward-only `no_grad` pipeline sweep (with optional zero-VRAM `disable_adapters()`)."""
        wire_step = self._next_wire_step()
        was_training = self.stage.training
        self.stage.eval()
        s = self.stage_index

        try:
            ctx = self.stage.disable_adapters() if disable_adapters else _NullContext()
            with ctx:
                h_in: torch.Tensor | None = None
                if not self.stage.is_first_stage:
                    h_in = self.transport.recv_tensor(
                        s - 1,
                        tag="ref_act",
                        step_id=wire_step,
                        microbatch_id=0,
                        channel="FWD",
                        device=self.device,
                        dtype=self.stage.torch_dtype,
                    )

                input_ids = batch["input_ids"].to(self.device) if self.stage.is_first_stage else None
                attn_mask = batch.get("attention_mask")
                pos_ids = batch.get("position_ids")

                out = self.stage(
                    hidden_states=h_in,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                    return_logits=(self.stage.is_last_stage and return_logits),
                )

                if not self.stage.is_last_stage:
                    self.transport.send_tensor(
                        s + 1,
                        out.hidden_states,
                        tag="ref_act",
                        step_id=wire_step,
                        microbatch_id=0,
                        channel="FWD",
                        codec=self.fwd_codec,
                    )
                    return None

                return out.logits if return_logits else out.hidden_states
        finally:
            if was_training:
                self.stage.train()

    @torch.no_grad()
    def decode_wave(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor | None = None,
        *,
        group_size: int = 1,
        max_new_tokens: int = 64,
        microbatch_size: int = 2,
        temperature: float = 0.8,
        top_p: float = 0.95,
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
    ) -> PipelineRolloutResult:
        """Microbatched pipelined GRPO decode wave using strictly stage-local `StageLocalDynamicCache`."""
        was_training = self.stage.training
        self.stage.eval()
        s = self.stage_index
        P = self.num_stages
        last_rank = P - 1

        try:
            g = max(1, int(group_size))
            max_new = max(1, int(max_new_tokens))
            mb_size = max(1, int(microbatch_size))

            if prompt_attention_mask is None:
                prompt_attention_mask = torch.ones_like(prompt_input_ids)

            rep_ids = prompt_input_ids.repeat_interleave(g, dim=0).to(self.device)
            rep_mask = prompt_attention_mask.repeat_interleave(g, dim=0).to(self.device)
            total_n, prompt_len = int(rep_ids.shape[0]), int(rep_ids.shape[1])

            all_comp_ids: list[torch.Tensor] = []
            all_old_logps: list[torch.Tensor] = []
            max_steps_used = 0
            any_early_stop = False

            for mb_idx, start in enumerate(range(0, total_n, mb_size)):
                end = min(start + mb_size, total_n)
                mb_ids = rep_ids[start:end]
                mb_mask = rep_mask[start:end]
                cur_b = int(mb_ids.shape[0])

                # Stage-local DynamicCache (KV tensors NEVER shipped over network!)
                kv_cache = self.stage.create_kv_cache()
                finished = torch.zeros(cur_b, dtype=torch.bool, device=self.device)
                gen_tokens: list[torch.Tensor] = []
                gen_logps: list[torch.Tensor] = []
                cur_mask = mb_mask

                # ---- Prefill pass through stages 0..P-1 ----
                prefill_wire = self._next_wire_step()
                h_in: torch.Tensor | None = None
                if not self.stage.is_first_stage:
                    h_in = self.transport.recv_tensor(
                        s - 1,
                        tag="dec_prefill",
                        step_id=prefill_wire,
                        microbatch_id=mb_idx,
                        channel="FWD",
                        device=self.device,
                        dtype=self.stage.torch_dtype,
                    )

                out = self.stage(
                    hidden_states=h_in,
                    input_ids=mb_ids if self.stage.is_first_stage else None,
                    attention_mask=cur_mask,
                    past_key_values=kv_cache,
                    use_cache=True,
                    return_logits=self.stage.is_last_stage,
                )
                if not self.stage.is_last_stage:
                    self.transport.send_tensor(
                        s + 1,
                        out.hidden_states,
                        tag="dec_prefill",
                        step_id=prefill_wire,
                        microbatch_id=mb_idx,
                        channel="FWD",
                        codec=self.fwd_codec,
                    )
                    next_logits = None
                else:
                    assert out.logits is not None
                    next_logits = out.logits[:, -1, :].float()

                # ---- Autoregressive token decode steps ----
                for step_i in range(max_new):
                    tok_wire = self._next_wire_step()
                    if self.stage.is_last_stage:
                        assert next_logits is not None
                        next_logits = torch.nan_to_num(
                            next_logits, nan=0.0, posinf=1e4, neginf=-1e4
                        )
                        if temperature > 0.0:
                            scaled = torch.nan_to_num(
                                next_logits / float(temperature),
                                nan=0.0,
                                posinf=1e4,
                                neginf=-1e4,
                            )
                            probs = F.softmax(scaled, dim=-1)
                            if 0.0 < top_p < 1.0:
                                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                                remove = cum_probs > float(top_p)
                                remove[..., 1:] = remove[..., :-1].clone()
                                remove[..., 0] = False
                                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                                sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                                next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
                            else:
                                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                        else:
                            next_tok = next_logits.argmax(dim=-1)

                        step_log_probs = F.log_softmax(next_logits, dim=-1)
                        tok_logp = step_log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

                        next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
                        tok_logp = torch.where(finished, torch.zeros_like(tok_logp), tok_logp)

                        if eos_token_id is not None:
                            finished = finished | (next_tok == int(eos_token_id))
                        all_done = 1.0 if bool(finished.all()) else 0.0

                        # Broadcast sampled token & logp from last stage to all stages
                        tok_pkg = {
                            "next_tok": next_tok.to(torch.int64),
                            "tok_logp": tok_logp.to(torch.float32),
                            "finished": finished.to(torch.uint8),
                        }
                        self.transport.broadcast_state_dict(
                            tok_pkg,
                            src_rank=last_rank,
                            step_id=tok_wire,
                            codec="fp32_raw",
                            device=self.device,
                        )
                    else:
                        tok_pkg = self.transport.broadcast_state_dict(
                            None,
                            src_rank=last_rank,
                            step_id=tok_wire,
                            codec="fp32_raw",
                            device=self.device,
                        )
                        next_tok = tok_pkg["next_tok"].to(self.device, dtype=torch.long)
                        tok_logp = tok_pkg["tok_logp"].to(self.device, dtype=torch.float32)
                        finished = tok_pkg["finished"].to(self.device, dtype=torch.bool)
                        all_done = 1.0 if bool(finished.all()) else 0.0

                    gen_tokens.append(next_tok)
                    gen_logps.append(tok_logp)

                    if all_done > 0.5 and eos_token_id is not None:
                        any_early_stop = True
                        break

                    if step_i + 1 < max_new:
                        cur_mask = torch.cat(
                            [cur_mask, (~finished).to(cur_mask.dtype).unsqueeze(-1)],
                            dim=-1,
                        )
                        dec_wire = self._next_wire_step()
                        pos_step = torch.full(
                            (cur_b, 1),
                            prompt_len + step_i,
                            dtype=torch.long,
                            device=self.device,
                        )
                        dec_h_in: torch.Tensor | None = None
                        if not self.stage.is_first_stage:
                            dec_h_in = self.transport.recv_tensor(
                                s - 1,
                                tag="dec_step",
                                step_id=dec_wire,
                                microbatch_id=mb_idx,
                                channel="FWD",
                                device=self.device,
                                dtype=self.stage.torch_dtype,
                            )

                        dec_out = self.stage(
                            hidden_states=dec_h_in,
                            input_ids=next_tok.unsqueeze(-1) if self.stage.is_first_stage else None,
                            attention_mask=cur_mask,
                            position_ids=pos_step,
                            past_key_values=kv_cache,
                            use_cache=True,
                            return_logits=self.stage.is_last_stage,
                        )
                        if not self.stage.is_last_stage:
                            self.transport.send_tensor(
                                s + 1,
                                dec_out.hidden_states,
                                tag="dec_step",
                                step_id=dec_wire,
                                microbatch_id=mb_idx,
                                channel="FWD",
                                codec=self.fwd_codec,
                            )
                        else:
                            assert dec_out.logits is not None
                            next_logits = dec_out.logits[:, -1, :].float()

                del kv_cache
                mb_comp = torch.stack(gen_tokens, dim=1)
                mb_lps = torch.stack(gen_logps, dim=1)
                max_steps_used = max(max_steps_used, int(mb_comp.shape[1]))
                all_comp_ids.append(mb_comp)
                all_old_logps.append(mb_lps)

            padded_comp = [F.pad(t, (0, max_steps_used - t.shape[1]), value=pad_token_id) for t in all_comp_ids]
            padded_lps = [F.pad(t, (0, max_steps_used - t.shape[1]), value=0.0) for t in all_old_logps]
            comp_ids = torch.cat(padded_comp, dim=0)
            old_logps = torch.cat(padded_lps, dim=0)
            comp_mask = _build_eos_mask(comp_ids, eos_token_id, include_eos=True)
            full_ids = torch.cat([rep_ids, comp_ids], dim=1)
            full_mask = torch.cat([rep_mask, comp_mask.to(rep_mask.dtype)], dim=1)

            return PipelineRolloutResult(
                full_input_ids=full_ids,
                full_attention_mask=full_mask,
                prompt_len=prompt_len,
                completion_ids=comp_ids,
                completion_mask=comp_mask,
                old_logps=old_logps,
                steps_decoded=max_steps_used,
                stopped_early=any_early_stop and (max_steps_used < max_new),
            )
        finally:
            if was_training:
                self.stage.train()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, _et: Any, _ev: Any, _tb: Any) -> None:
        return None


__all__ = [
    "PipelineStepResult",
    "PipelineRolloutResult",
    "rechunk_microbatches",
    "Asymmetric1F1BEngine",
]
