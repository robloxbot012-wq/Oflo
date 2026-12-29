"""Equal-H_sync Throughput-Weighted DiLoCo with local error-feedback residual e_i,
FP32 token-weighted outer Nesterov momentum, persistent inner AdamW, and external PEFT hook."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from oflo_train.backends.base import DeviceBackend
from oflo_train.model.calibrator import OomRecoveryController
from oflo_train.model.stage_loader import PipelineStageModule, chunked_causal_lm_loss
from oflo_train.model.strata_experts import build_stage_optimizer
from oflo_train.schemas import WireCodec
from oflo_train.transport.base import TensorTransport, decode_tensor, encode_tensor


@dataclass
class DiLoCoSyncResult:
    """Output of a single Equal-H_sync outer Nesterov synchronization across nodes."""

    round_idx: int
    synced_state_dict: dict[str, torch.Tensor]
    total_tokens: int
    outer_delta_norm: float
    residual_norm: float
    sync_time_ms: float


@dataclass
class DiLoCoRoundResult:
    """Output of one complete DiLoCo round (`H_sync` inner steps + outer sync)."""

    round_idx: int
    inner_steps: int
    loss: float
    grad_norm: float
    tokens_processed: int
    outer_delta_norm: float
    residual_norm: float
    round_time_sec: float
    sync_time_ms: float
    workload_metrics: dict[str, float] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        mapping: dict[str, Any] = {
            "round_idx": self.round_idx,
            "inner_steps": self.inner_steps,
            "loss": self.loss,
            "grad_norm": self.grad_norm,
            "tokens": self.tokens_processed,
            "tokens_processed": self.tokens_processed,
            "outer_delta_norm": self.outer_delta_norm,
            "residual_norm": self.residual_norm,
            "round_time_sec": self.round_time_sec,
            "sync_time_ms": self.sync_time_ms,
            "workload_metrics": self.workload_metrics,
        }
        return mapping.get(key, default)


def _extract_trainable_state_f32(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract all trainable parameters (e.g., LoRA weights) as detached FP32 CPU tensors."""
    if isinstance(model, PipelineStageModule):
        return {
            k: v.to(dtype=torch.float32)
            for k, v in model.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True).items()
        }
    return {
        name: param.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, param in sorted(model.named_parameters())
        if param.requires_grad
    }


def _load_trainable_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    if isinstance(model, PipelineStageModule):
        model.load_adapter_state_dict(dict(state), strict=False)
        return
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in state.items():
            param = named.get(name)
            if param is not None:
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))


class WeightedDiLoCoEngine:
    """Equal-`H_sync` Throughput-Weighted DiLoCo engine.

    Design invariants:
      - Every rank performs IDENTICAL `h_sync` inner optimizer steps (fixes `(H_fast / H_slow)^2` drift).
      - Each rank's local effective batch `B_i = micro_batch_size * grad_accum_steps` scales
        proportional to calibrated `tps_i`, so heterogeneous nodes arrive at sync together.
      - Persistent inner `AdamW` across rounds.
      - Local error-feedback residual `e_i` eliminates quantization bias under `int8_zstd` / `fp8_zstd`.
      - Coordinator (rank 0) performs exact FP32 token-weighted outer Nesterov momentum merge and
        broadcasts updated trainable weights to all ranks.
      - `run_external_round(...)` allows pluggable open-source trainers (HF TRL, Unsloth,
        LLaMA-Factory, Axolotl, TorchTune) to sync standard PEFT deltas identically.
    """

    def __init__(
        self,
        model: nn.Module | None,
        transport: TensorTransport,
        *,
        h_sync: int = 20,
        micro_batch_size: int = 1,
        grad_accum_steps: int = 1,
        inner_lr: float = 2e-4,
        inner_weight_decay: float = 0.01,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        max_grad_norm: float = 1.0,
        coll_codec: WireCodec = "int8_zstd",
        chunk_size: int = 512,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        backend: DeviceBackend | None = None,
        oom_controller: OomRecoveryController | None = None,
        nan_guard: Any | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.transport = transport
        self.backend = backend
        self.oom_controller = oom_controller
        self.nan_guard = nan_guard
        self.h_sync = max(1, int(h_sync))
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.max_grad_norm = float(max_grad_norm)
        self.coll_codec: WireCodec = coll_codec
        self.chunk_size = int(chunk_size)

        if device is not None:
            self.device = torch.device(device)
        elif model is not None:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        # Persistent inner AdamW (or CompositeStrataOptimizer) across sync rounds
        if optimizer is not None:
            self.optimizer: Any = optimizer
        elif model is not None:
            if isinstance(model, PipelineStageModule):
                self.optimizer = build_stage_optimizer(
                    model, lr=float(inner_lr), weight_decay=float(inner_weight_decay)
                )
            else:
                trainable = [p for p in model.parameters() if p.requires_grad]
                self.optimizer = (
                    torch.optim.AdamW(trainable, lr=float(inner_lr), weight_decay=float(inner_weight_decay))
                    if trainable
                    else None
                )
        else:
            self.optimizer = None
        self.scheduler = scheduler

        # Anchor weights theta^(r) in FP32, local error-feedback residual e_i, and rank-0 Nesterov velocity v
        self._anchor_state: dict[str, torch.Tensor] = (
            _extract_trainable_state_f32(model) if model is not None else {}
        )
        self._error_feedback: dict[str, torch.Tensor] = {}
        self._outer_velocity: dict[str, torch.Tensor] = {}
        self._wire_step_seq = 0
        self._rounds_completed = 0

    @property
    def effective_local_batch(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    @property
    def error_feedback(self) -> dict[str, torch.Tensor]:
        return self._error_feedback

    @property
    def outer_velocity(self) -> dict[str, torch.Tensor]:
        return self._outer_velocity

    def _next_wire_step(self) -> int:
        fence = int(getattr(self.transport, "_min_step_id", 0))
        self._wire_step_seq = max(self._wire_step_seq, fence) + 1
        self.transport.advance_step(self._wire_step_seq)
        return self._wire_step_seq

    def broadcast_initial_weights(self) -> dict[str, torch.Tensor]:
        """Broadcast rank 0's initial trainable weights so all replicas start from identical theta^(0)."""
        wire_step = self._next_wire_step()
        src_sd = (
            _extract_trainable_state_f32(self.model)
            if (self.transport.rank == 0 and self.model is not None)
            else (dict(self._anchor_state) if self.transport.rank == 0 else None)
        )
        synced = self.transport.broadcast_state_dict(
            src_sd,
            src_rank=0,
            step_id=wire_step,
            codec="fp32_raw",
            device="cpu",
        )
        self._anchor_state = {
            k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in synced.items()
        }
        if self.model is not None:
            _load_trainable_state(self.model, self._anchor_state)
        return dict(self._anchor_state)

    def _apply_codec_with_error_feedback(
        self,
        raw_deltas: Mapping[str, torch.Tensor],
        *,
        dst_rank: int = 0,
    ) -> tuple[dict[str, torch.Tensor], float]:
        """Compute `delta_corr = delta_raw + e_i`, quantize via `coll_codec`, update `e_i = delta_corr - hat_delta`."""
        quantized_for_wire: dict[str, torch.Tensor] = {}
        residual_sq_sum = 0.0
        # dst_rank never crosses the wire in gather_state_dict; skip lossy quantization to prevent bias/double-counting
        skip_wire_quant = self.coll_codec == "fp32_raw" or self.transport.rank == dst_rank

        for key in sorted(raw_deltas.keys()):
            raw_d = raw_deltas[key].detach().to(device="cpu", dtype=torch.float32)
            prev_e = self._error_feedback.get(key)
            corr = raw_d + prev_e if prev_e is not None else raw_d

            if skip_wire_quant:
                new_e = torch.zeros_like(corr)
            else:
                enc = encode_tensor(corr, self.coll_codec)
                hat_d = decode_tensor(enc.meta, enc.payload, device="cpu", target_dtype=torch.float32)
                new_e = corr - hat_d

            self._error_feedback[key] = new_e
            residual_sq_sum += float(new_e.pow(2).sum().item())
            quantized_for_wire[key] = corr

        return quantized_for_wire, math.sqrt(max(0.0, residual_sq_sum))

    def _outer_sync_deltas(
        self,
        *,
        round_idx: int,
        anchor_state: Mapping[str, torch.Tensor],
        updated_state: Mapping[str, torch.Tensor],
        local_tokens: int,
    ) -> DiLoCoSyncResult:
        """Execute error-feedback delta gather + FP32 token-weighted outer Nesterov + broadcast."""
        t_sync = time.perf_counter()
        wire_step = self._next_wire_step()

        # Pseudo-gradient Delta_i = theta_anchor - theta_local (downhill direction like grad)
        sparse_routed_keys: set[str] | None = None
        if isinstance(self.model, PipelineStageModule):
            st_store = getattr(self.model, "strata_store", None)
            if st_store is not None and st_store.lora_bank is not None:
                if st_store.sparse_optimizer is not None:
                    st_store.sparse_optimizer.flush_lazy_weight_decay()
                    dirty_sd = st_store.sparse_optimizer.dirty_adapter_state_dict_f32(
                        canonical_peft_keys=True
                    )
                    sparse_routed_keys = set(dirty_sd.keys())

        raw_deltas: dict[str, torch.Tensor] = {}
        all_local_keys = sorted(set(anchor_state.keys()) | set(updated_state.keys()))
        for key in all_local_keys:
            u_t = updated_state.get(key)
            if u_t is None:
                continue
            a_t = anchor_state.get(key)
            u_f32 = u_t.detach().to(device="cpu", dtype=torch.float32)
            a_f32 = a_t.detach().to(device="cpu", dtype=torch.float32) if a_t is not None else torch.zeros_like(u_f32)
            delta = a_f32 - u_f32
            if sparse_routed_keys is not None and ".experts." in key:
                if key not in sparse_routed_keys and float(delta.abs().max().item()) == 0.0:
                    continue
            raw_deltas[key] = delta

        # Local error-feedback residual e_i
        corrected_deltas, residual_norm = self._apply_codec_with_error_feedback(
            raw_deltas, dst_rank=0
        )

        # Pack local token weight as a scalar metadata tensor inside the gathered state dict
        token_weight = float(max(1, int(local_tokens)))
        payload_to_gather = dict(corrected_deltas)
        payload_to_gather["__oflo_local_tokens__"] = torch.tensor([token_weight], dtype=torch.float32)

        gathered = self.transport.gather_state_dict(
            payload_to_gather,
            dst_rank=0,
            step_id=wire_step,
            codec=self.coll_codec,
            device="cpu",
        )

        outer_delta_norm = 0.0
        total_tokens = int(max(1, local_tokens))

        if self.transport.rank == 0:
            assert gathered is not None
            rank_tokens: dict[int, float] = {}
            for r_id, r_sd in gathered.items():
                tok_t = r_sd.pop("__oflo_local_tokens__", None)
                rank_tokens[r_id] = max(1.0, float(tok_t.item())) if tok_t is not None else 1.0
            total_tok_f = math.fsum(rank_tokens.values())
            total_tokens = int(round(total_tok_f))

            # Token-weighted FP32 outer Nesterov momentum update:
            #   g_outer = sum_i (tokens_i / sum_tokens) * hat_Delta_i
            #   v_{r+1} = mu * v_r + g_outer
            #   theta_{r+1} = theta_r - outer_lr * (mu * v_{r+1} + g_outer)
            new_global: dict[str, torch.Tensor] = {}
            delta_sq_sum = 0.0
            union_keys = sorted(
                set(raw_deltas.keys()).union(*(set(r_sd.keys()) for r_sd in gathered.values()))
            )
            for key in union_keys:
                sample_t = raw_deltas.get(key)
                if sample_t is None:
                    for r_sd in gathered.values():
                        if key in r_sd:
                            sample_t = r_sd[key]
                            break
                assert sample_t is not None
                g_outer = torch.zeros_like(sample_t, dtype=torch.float32)
                for r_id, r_sd in gathered.items():
                    if key not in r_sd:
                        continue
                    w_i = rank_tokens[r_id] / total_tok_f
                    g_outer.add_(r_sd[key].to(torch.float32), alpha=w_i)

                v_prev = self._outer_velocity.get(key)
                if v_prev is None:
                    v_new = g_outer
                else:
                    v_new = self.outer_momentum * v_prev + g_outer
                self._outer_velocity[key] = v_new

                nesterov_step = self.outer_lr * (self.outer_momentum * v_new + g_outer)
                delta_sq_sum += float(nesterov_step.pow(2).sum().item())
                anchor_t = anchor_state.get(key)
                base_a = (
                    anchor_t.detach().to(device="cpu", dtype=torch.float32)
                    if anchor_t is not None
                    else torch.zeros_like(nesterov_step)
                )
                new_global[key] = base_a - nesterov_step

            outer_delta_norm = math.sqrt(max(0.0, delta_sq_sum))
        else:
            new_global = None  # type: ignore[assignment]

        if isinstance(self.model, PipelineStageModule):
            st_store = getattr(self.model, "strata_store", None)
            if st_store is not None and st_store.sparse_optimizer is not None:
                st_store.sparse_optimizer.reset_diloco_dirty()

        # Broadcast synced theta^(r+1) back to all ranks losslessly in FP32
        bcast_wire = self._next_wire_step()
        synced_state = self.transport.broadcast_state_dict(
            new_global,
            src_rank=0,
            step_id=bcast_wire,
            codec="fp32_raw",
            device="cpu",
        )
        total_tokens = int(
            round(
                self.transport.allreduce_scalar_f64(
                    float(max(1, local_tokens)),
                    op="sum",
                    step_id=bcast_wire,
                    tag="diloco_round_tokens",
                )
            )
        )
        outer_delta_norm = self.transport.allreduce_scalar_f64(
            outer_delta_norm if self.transport.rank == 0 else 0.0,
            op="sum",
            step_id=bcast_wire,
            tag="diloco_outer_norm",
        )

        self._anchor_state = {
            k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in synced_state.items()
        }
        self._rounds_completed += 1
        sync_ms = (time.perf_counter() - t_sync) * 1000.0
        return DiLoCoSyncResult(
            round_idx=round_idx,
            synced_state_dict=dict(self._anchor_state),
            total_tokens=total_tokens,
            outer_delta_norm=outer_delta_norm,
            residual_norm=residual_norm,
            sync_time_ms=sync_ms,
        )

    def run_external_round(
        self,
        *,
        round_idx: int,
        anchor_state_dict: Mapping[str, torch.Tensor],
        updated_state_dict: Mapping[str, torch.Tensor],
        local_tokens: int,
    ) -> DiLoCoSyncResult:
        """Pluggable outer-sync hook for external trainers (TRL, Unsloth, LLaMA-Factory, Axolotl, TorchTune)."""
        return self._outer_sync_deltas(
            round_idx=round_idx,
            anchor_state=anchor_state_dict,
            updated_state=updated_state_dict,
            local_tokens=local_tokens,
        )

    def _run_default_inner_step(
        self,
        microbatches: Sequence[Mapping[str, Any]],
        *,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, int]] | None = None,
    ) -> tuple[float, float, int]:
        assert self.model is not None and self.optimizer is not None
        if self.nan_guard is not None:
            self.nan_guard.capture_pre_step_snapshot(self.model)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_tokens = 0
        for mb in microbatches:
            labels = mb.get("labels")
            if isinstance(labels, torch.Tensor) and labels.ndim == 2 and labels.shape[1] >= 2:
                total_tokens += int((labels[:, 1:] != -100).sum().item())

        loss_acc = 0.0
        toks_acc = 0
        denom = max(1, total_tokens)

        for mb in microbatches:
            input_ids = mb["input_ids"].to(self.device)
            labels = mb["labels"].to(self.device)
            attn_mask = mb.get("attention_mask")
            if isinstance(attn_mask, torch.Tensor):
                attn_mask = attn_mask.to(self.device)
            pos_ids = mb.get("position_ids")
            if isinstance(pos_ids, torch.Tensor):
                pos_ids = pos_ids.to(self.device)

            if isinstance(self.model, PipelineStageModule):
                if loss_fn is None:
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        labels=labels,
                        chunk_size=self.chunk_size,
                        return_logits=False,
                        loss_reduction="sum",
                    )
                    assert out.loss is not None
                    loss_acc += float(out.loss.detach().item())
                    toks_acc += int(out.valid_tokens)
                    (out.loss / float(denom)).backward()
                else:
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        return_logits=True,
                    )
                    assert out.logits is not None
                    mb_loss, mb_toks = loss_fn(out.logits, labels)
                    loss_acc += float(mb_loss.detach().item()) * max(1, mb_toks)
                    toks_acc += int(mb_toks)
                    (mb_loss * (float(mb_toks) / float(denom))).backward()
            else:
                fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attn_mask is not None:
                    fwd_kwargs["attention_mask"] = attn_mask
                if pos_ids is not None:
                    fwd_kwargs["position_ids"] = pos_ids
                out = self.model(**fwd_kwargs)
                logits = out.logits if hasattr(out, "logits") else out
                if loss_fn is not None:
                    mb_loss, mb_toks = loss_fn(logits, labels)
                    loss_acc += float(mb_loss.detach().item()) * max(1, mb_toks)
                    toks_acc += int(mb_toks)
                    (mb_loss * (float(mb_toks) / float(denom))).backward()
                else:
                    lm_head = getattr(self.model, "lm_head", None)
                    if lm_head is not None and hasattr(out, "last_hidden_state"):
                        mb_loss, mb_toks = chunked_causal_lm_loss(
                            out.last_hidden_state,
                            lm_head,
                            labels,
                            chunk_size=self.chunk_size,
                            reduction="sum",
                        )
                        loss_acc += float(mb_loss.detach().item())
                        toks_acc += int(mb_toks)
                        (mb_loss / float(denom)).backward()
                    else:
                        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
                        shift_labels = labels[:, 1:].reshape(-1)
                        mb_toks = int((shift_labels != -100).sum().item())
                        mb_loss_sum = torch.nn.functional.cross_entropy(
                            shift_logits,
                            shift_labels,
                            ignore_index=-100,
                            reduction="sum",
                        )
                        loss_acc += float(mb_loss_sum.detach().item())
                        toks_acc += mb_toks
                        (mb_loss_sum / float(denom)).backward()

        if isinstance(self.model, PipelineStageModule):
            sq_sum = self.model.global_grad_norm_sq_local()
            grad_norm = math.sqrt(max(0.0, sq_sum)) if math.isfinite(sq_sum) else sq_sum
            if self.max_grad_norm > 0.0 and math.isfinite(grad_norm) and grad_norm > self.max_grad_norm:
                self.model.scale_all_grads(self.max_grad_norm / (grad_norm + 1e-6))
        else:
            trainable = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm).item()
                if trainable
                else 0.0
            )
        mean_loss = loss_acc / float(max(1, toks_acc))
        if self.nan_guard is not None:
            ng_res = self.nan_guard.inspect_before_step(
                model=self.model,
                optimizer=self.optimizer,
                loss=mean_loss,
                grad_norm=grad_norm,
                step_id=self._rounds_completed,
            )
            if not ng_res.ok:
                return mean_loss, grad_norm, toks_acc
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        return mean_loss, grad_norm, toks_acc

    def run_round(
        self,
        batches: Sequence[Any],
        *,
        round_idx: int = 0,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, int]] | None = None,
        step_fn: Callable[[nn.Module, Any, torch.optim.Optimizer], Mapping[str, Any]] | None = None,
    ) -> DiLoCoRoundResult:
        """Execute `H_sync` local inner optimizer steps (with `grad_accum_steps`), then outer Nesterov sync."""
        if self.model is None or self.optimizer is None:
            raise RuntimeError("WeightedDiLoCoEngine.run_round requires a local model and optimizer.")
        if not batches:
            raise ValueError("WeightedDiLoCoEngine.run_round received an empty batch sequence.")

        t0 = time.perf_counter()
        if not self._anchor_state:
            self._anchor_state = _extract_trainable_state_f32(self.model)

        losses: list[float] = []
        grad_norms: list[float] = []
        local_tokens = 0
        workload_metrics: dict[str, float] = {}

        # Run exactly H_sync inner optimizer steps (cycling through batches if fewer supplied)
        batch_cursor = 0
        n_batches = len(batches)
        for _step_i in range(self.h_sync):
            if step_fn is not None:
                batch = batches[batch_cursor % n_batches]
                batch_cursor += 1
                res = step_fn(self.model, batch, self.optimizer)
                s_loss = float(res.get("loss", 0.0))
                s_gn = float(res.get("grad_norm", 0.0))
                if math.isfinite(s_loss):
                    losses.append(s_loss)
                if math.isfinite(s_gn):
                    grad_norms.append(s_gn)
                local_tokens += int(res.get("tokens", 0))
                wm = res.get("workload_metrics")
                if isinstance(wm, Mapping):
                    for k, v in wm.items():
                        workload_metrics[k] = float(v)
            else:
                ga = self.grad_accum_steps
                mbs = [batches[(batch_cursor + j) % n_batches] for j in range(ga)]
                batch_cursor += ga
                prev_rb = self.nan_guard.rollback_count if self.nan_guard is not None else 0
                step_loss, step_gn, step_toks = self._run_default_inner_step(mbs, loss_fn=loss_fn)
                rolled_back = self.nan_guard is not None and self.nan_guard.rollback_count > prev_rb
                if not rolled_back and math.isfinite(step_loss):
                    losses.append(step_loss)
                if not rolled_back and math.isfinite(step_gn):
                    grad_norms.append(step_gn)
                local_tokens += step_toks

        updated_state = _extract_trainable_state_f32(self.model)
        sync_res = self._outer_sync_deltas(
            round_idx=round_idx,
            anchor_state=self._anchor_state,
            updated_state=updated_state,
            local_tokens=local_tokens,
        )
        _load_trainable_state(self.model, sync_res.synced_state_dict)

        return DiLoCoRoundResult(
            round_idx=round_idx,
            inner_steps=self.h_sync,
            loss=sum(losses) / len(losses) if losses else 0.0,
            grad_norm=sum(grad_norms) / len(grad_norms) if grad_norms else 0.0,
            tokens_processed=sync_res.total_tokens,
            outer_delta_norm=sync_res.outer_delta_norm,
            residual_norm=sync_res.residual_norm,
            round_time_sec=time.perf_counter() - t0,
            sync_time_ms=sync_res.sync_time_ms,
            workload_metrics=workload_metrics,
        )

    def checkpoint_state(self) -> dict[str, Any]:
        """Serialize persistent inner AdamW, error-feedback residual e_i, and outer Nesterov velocity."""
        return {
            "rounds_completed": self._rounds_completed,
            "wire_step_seq": self._wire_step_seq,
            "anchor_state": {k: v.cpu() for k, v in self._anchor_state.items()},
            "error_feedback": {k: v.cpu() for k, v in self._error_feedback.items()},
            "outer_velocity": {k: v.cpu() for k, v in self._outer_velocity.items()},
            "inner_optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
        }

    def load_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        self._rounds_completed = int(state.get("rounds_completed", 0))
        self._wire_step_seq = int(state.get("wire_step_seq", 0))
        self._anchor_state = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in (state.get("anchor_state") or {}).items()
        }
        self._error_feedback = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in (state.get("error_feedback") or {}).items()
        }
        self._outer_velocity = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in (state.get("outer_velocity") or {}).items()
        }
        if self.model is not None and self._anchor_state:
            _load_trainable_state(self.model, self._anchor_state)
        if self.optimizer is not None and state.get("inner_optimizer") is not None:
            self.optimizer.load_state_dict(state["inner_optimizer"])


__all__ = [
    "DiLoCoSyncResult",
    "DiLoCoRoundResult",
    "WeightedDiLoCoEngine",
]
