"""Distributed SFT, DPO, and GRPO workload execution across Solo, 1F1B, and Weighted DiLoCo.

Workloads implemented:
  - **SFT** (``SFTWorkload``): token-exact causal LM cross-entropy over assistant
    tokens (512-token chunked logits projection/loss to bound peak VRAM).
  - **DPO** (``DPOWorkload`` + ``RefLogProbCache``): paired ``[chosen; rejected]``
    batching for both Solo and 1F1B pipeline execution, zero-VRAM PEFT reference
    sweeps via ``disable_adapters()``, and SQLite reference log-prob cache strictly
    keyed by ``(weights_manifest_sha256, tokenizer_sha256, chat_template_sha256)``.
  - **GRPO** (``GRPOWorkload``): microbatched stage-local ``DynamicCache`` rollout
    decode with EOS early-stop masking, sandboxed verifiable rewards (``rewards.py``),
    group advantage normalization, and Schulman k3 unbiased non-negative KL penalty
    across Solo, ``pipeline_1f1b``, and ``weighted_diloco``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from oflo_train.engine.rewards import PluginSpec, RewardBatchResult, RewardVerifier

try:
    from transformers.cache_utils import DynamicCache
except Exception:  # pragma: no cover - fallback for stripped environments
    DynamicCache = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Shared Adapter Disabling & Memory-Bounded Chunked Log-Prob Primitives
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def disable_adapters_context(model: nn.Module) -> Iterator[None]:
    """Zero-VRAM PEFT adapter disable context supporting PeftModel, PipelineStageModule,
    and models patched via ``peft.inject_adapter_in_model()``.

    Note: ``transformers.PreTrainedModel`` defines a plural ``disable_adapters()``
    method (not a context manager) that raises ``ValueError`` unless adapters were
    loaded via ``PreTrainedModel.load_adapter()``. By contrast, ``peft.PeftModel``
    provides ``disable_adapter()`` (singular context manager) and
    ``PipelineStageModule`` provides ``disable_adapters()`` (context manager).
    """
    # 1. PipelineStageModule / custom context-manager disable_adapters() (never PreTrainedModel's method)
    cls_name = type(model).__name__
    if cls_name == "PipelineStageModule" and callable(getattr(model, "disable_adapters", None)):
        with model.disable_adapters():
            yield
        return

    # 2. peft.PeftModel exposes singular disable_adapter() context manager
    disable_single = getattr(model, "disable_adapter", None)
    if callable(disable_single):
        with disable_single():
            yield
        return

    # 3. peft.inject_adapter_in_model() / BaseTunerLayer submodules.
    #    Note: Check isinstance(..., bool) on `disable_adapters` so transformers.PreTrainedModel
    #    (where `disable_adapters` and `enable_adapters` are methods) is never matched!
    saved_states: List[Tuple[Any, str, Any]] = []
    for mod in model.modules():
        disable_flag = getattr(mod, "disable_adapters", None)
        if not isinstance(disable_flag, bool):
            continue
        if hasattr(mod, "enable_adapters") and callable(getattr(mod, "enable_adapters")):
            saved_states.append((mod, "enable_adapters", disable_flag))
            mod.enable_adapters(False)
        else:
            saved_states.append((mod, "attr", disable_flag))
            setattr(mod, "disable_adapters", True)
    try:
        yield
    finally:
        for mod, kind, prev_disabled in reversed(saved_states):
            if kind == "enable_adapters":
                mod.enable_adapters(not bool(prev_disabled))
            else:
                setattr(mod, "disable_adapters", prev_disabled)


def chunked_causal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, int]:
    """Shifted causal LM cross-entropy computed in 512-token chunks to bound peak memory.

    Returns ``(mean_loss, valid_token_count)``.
    """
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    total_tokens = int((shift_labels != ignore_index).sum().item())
    if total_tokens == 0:
        return shift_logits.sum() * 0.0, 0

    loss_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
    n = shift_labels.numel()
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(start + step, n)
        c_labels = shift_labels[start:end]
        if not bool((c_labels != ignore_index).any()):
            continue
        c_logits = shift_logits[start:end].float()
        loss_sum = loss_sum + F.cross_entropy(
            c_logits,
            c_labels,
            ignore_index=ignore_index,
            reduction="sum",
        )
    return loss_sum / float(total_tokens), total_tokens


def compute_per_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted per-token log-probabilities ``[B, T-1]`` and valid mask ``[B, T-1]``.

    Processes flattened tokens in chunks of ``chunk_size`` so large-vocabulary
    ``log_softmax`` never spikes peak GPU memory.
    """
    bsz, seq_len, vocab = logits.shape
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != ignore_index
    safe_labels = shift_labels.clamp(min=0)

    flat_logits = shift_logits.reshape(-1, vocab)
    flat_labels = safe_labels.reshape(-1)
    n = flat_labels.numel()
    chunks: List[torch.Tensor] = []
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(start + step, n)
        c_logits = flat_logits[start:end].float()
        c_log_probs = F.log_softmax(c_logits, dim=-1)
        c_gathered = c_log_probs.gather(-1, flat_labels[start:end].unsqueeze(-1)).squeeze(-1)
        chunks.append(c_gathered)

    token_logps = torch.cat(chunks, dim=0).view(bsz, seq_len - 1)
    token_logps = token_logps * valid_mask.to(token_logps.dtype)
    return token_logps, valid_mask


def compute_sequence_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
    disable_adapters: bool = False,
    average_log_prob: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute summed (or averaged) sequence log-probs and valid token counts per sample."""
    ctx_grad = torch.no_grad() if disable_adapters else contextlib.nullcontext()
    ctx_adp = disable_adapters_context(model) if disable_adapters else contextlib.nullcontext()
    is_stage = hasattr(model, "is_last_stage")
    with ctx_grad, ctx_adp:
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if is_stage:
            kwargs["return_logits"] = True
        out = model(**kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        tok_logps, mask = compute_per_token_logprobs(logits, labels, chunk_size=chunk_size)
        tok_counts = mask.sum(dim=-1)
        seq_logps = tok_logps.sum(dim=-1)
        if average_log_prob:
            seq_logps = seq_logps / tok_counts.clamp(min=1).to(seq_logps.dtype)
        return seq_logps, tok_counts


# ---------------------------------------------------------------------------
# Workload Metrics Container
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class WorkloadStepResult:
    """Unified step outcome emitted by SFT, DPO, and GRPO workloads."""

    workload: str
    loss: float
    grad_norm: float
    tokens_processed: int
    step_time_sec: float
    workload_metrics: Dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def tokens_per_sec(self) -> float:
        return self.tokens_processed / max(self.step_time_sec, 1e-6)


# ---------------------------------------------------------------------------
# 1. SFT Workload
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SFTWorkloadConfig:
    max_grad_norm: float = 1.0
    chunk_size: int = 512


def _clip_model_grads(model: nn.Module, max_grad_norm: float) -> float:
    """Exact FP64 grad-norm & clipping spanning both GPU dense LoRA and CPU routed-expert LoRA."""
    if hasattr(model, "global_grad_norm_sq_local") and callable(getattr(model, "global_grad_norm_sq_local")):
        sq = float(model.global_grad_norm_sq_local())
        gn = math.sqrt(max(0.0, sq)) if math.isfinite(sq) else sq
        if max_grad_norm > 0.0 and math.isfinite(gn) and gn > max_grad_norm:
            model.scale_all_grads(max_grad_norm / (gn + 1e-6))
        return gn
    trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    return float(
        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm).item() if trainable else 0.0
    )


class SFTWorkload:
    """Supervised Fine-Tuning workload across Solo, 1F1B, and Weighted DiLoCo."""

    def __init__(self, config: Optional[SFTWorkloadConfig] = None) -> None:
        self.config = config or SFTWorkloadConfig()

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, int]:
        return chunked_causal_cross_entropy(logits, labels, chunk_size=self.config.chunk_size)

    def step_solo(
        self,
        model: nn.Module,
        batch: Mapping[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> WorkloadStepResult:
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch["labels"]
        if hasattr(model, "is_last_stage"):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
                return_logits=False,
                chunk_size=self.config.chunk_size,
                loss_reduction="mean",
            )
            assert out.loss is not None
            loss = out.loss
            valid_tokens = int(out.valid_tokens)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out
            loss, valid_tokens = self.compute_loss(logits, labels)
        if valid_tokens > 0 and loss.requires_grad:
            loss.backward()
        grad_norm = _clip_model_grads(model, self.config.max_grad_norm)
        optimizer.step()
        return WorkloadStepResult(
            workload="sft",
            loss=float(loss.detach().item()),
            grad_norm=grad_norm,
            tokens_processed=valid_tokens,
            step_time_sec=time.perf_counter() - t0,
        )

    def step_pipeline_1f1b(
        self,
        pipeline_engine: Any,
        microbatches: Sequence[Mapping[str, torch.Tensor]],
        step_id: int,
    ) -> WorkloadStepResult:
        t0 = time.perf_counter()
        res = pipeline_engine.run_step(microbatches, step_id=step_id)
        loss_val = float(res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0))
        gn_val = float(res.get("grad_norm", 0.0) if isinstance(res, Mapping) else getattr(res, "grad_norm", 0.0))
        toks = int(res.get("tokens", 0) if isinstance(res, Mapping) else getattr(res, "tokens_processed", 0))
        return WorkloadStepResult(
            workload="sft",
            loss=loss_val,
            grad_norm=gn_val,
            tokens_processed=toks,
            step_time_sec=time.perf_counter() - t0,
        )

    def step_weighted_diloco(
        self,
        diloco_engine: Any,
        batches: Sequence[Mapping[str, torch.Tensor]],
        round_idx: int,
    ) -> WorkloadStepResult:
        t0 = time.perf_counter()
        use_chunked = hasattr(getattr(diloco_engine, "model", None), "is_last_stage")
        res = diloco_engine.run_round(
            batches,
            round_idx=round_idx,
            loss_fn=None if use_chunked else self.compute_loss,
        )
        loss_val = float(res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0))
        gn_val = float(res.get("grad_norm", 0.0) if isinstance(res, Mapping) else getattr(res, "grad_norm", 0.0))
        toks = int(res.get("tokens", 0) if isinstance(res, Mapping) else getattr(res, "tokens_processed", 0))
        return WorkloadStepResult(
            workload="sft",
            loss=loss_val,
            grad_norm=gn_val,
            tokens_processed=toks,
            step_time_sec=time.perf_counter() - t0,
        )


# ---------------------------------------------------------------------------
# 2. DPO Workload + SQLite Reference Log-Prob Cache
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RefCacheKey:
    """Strict 3-digest cache key preventing stale reference log-probs across model/template changes."""

    weights_manifest_sha256: str
    tokenizer_sha256: str
    chat_template_sha256: str

    @classmethod
    def from_parity(cls, parity: Any) -> "RefCacheKey":
        return cls(
            weights_manifest_sha256=str(getattr(parity, "weights_manifest_sha256")),
            tokenizer_sha256=str(getattr(parity, "tokenizer_sha256")),
            chat_template_sha256=str(getattr(parity, "chat_template_sha256")),
        )


class RefLogProbCache:
    """SQLite cache for DPO reference log-probs keyed by
    ``(weights_manifest_sha256, tokenizer_sha256, chat_template_sha256, sample_hash)``.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dpo_ref_logprobs (
                weights_manifest_sha256 TEXT NOT NULL,
                tokenizer_sha256 TEXT NOT NULL,
                chat_template_sha256 TEXT NOT NULL,
                sample_hash TEXT NOT NULL,
                chosen_ref_logp REAL NOT NULL,
                rejected_ref_logp REAL NOT NULL,
                chosen_tokens INTEGER NOT NULL DEFAULT 0,
                rejected_tokens INTEGER NOT NULL DEFAULT 0,
                created_utc TEXT NOT NULL,
                PRIMARY KEY (
                    weights_manifest_sha256,
                    tokenizer_sha256,
                    chat_template_sha256,
                    sample_hash
                )
            )
            """
        )
        self._conn.commit()

    def get(self, key: RefCacheKey, sample_hash: str) -> Optional[Tuple[float, float]]:
        cur = self._conn.execute(
            """
            SELECT chosen_ref_logp, rejected_ref_logp
            FROM dpo_ref_logprobs
            WHERE weights_manifest_sha256 = ?
              AND tokenizer_sha256 = ?
              AND chat_template_sha256 = ?
              AND sample_hash = ?
            """,
            (
                key.weights_manifest_sha256,
                key.tokenizer_sha256,
                key.chat_template_sha256,
                sample_hash,
            ),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return float(row[0]), float(row[1])

    def get_many(self, key: RefCacheKey, sample_hashes: Sequence[str]) -> Dict[str, Tuple[float, float]]:
        out: Dict[str, Tuple[float, float]] = {}
        for sh in sample_hashes:
            hit = self.get(key, sh)
            if hit is not None:
                out[sh] = hit
        return out

    def put_many(
        self,
        key: RefCacheKey,
        entries: Sequence[Tuple[str, float, float, int, int]],
    ) -> None:
        if not entries:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO dpo_ref_logprobs (
                    weights_manifest_sha256,
                    tokenizer_sha256,
                    chat_template_sha256,
                    sample_hash,
                    chosen_ref_logp,
                    rejected_ref_logp,
                    chosen_tokens,
                    rejected_tokens,
                    created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        key.weights_manifest_sha256,
                        key.tokenizer_sha256,
                        key.chat_template_sha256,
                        sh,
                        float(c_lp),
                        float(r_lp),
                        int(c_tok),
                        int(r_tok),
                        now,
                    )
                    for (sh, c_lp, r_lp, c_tok, r_tok) in entries
                ],
            )

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM dpo_ref_logprobs")
        return int(cur.fetchone()[0])

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RefLogProbCache":
        return self

    def __exit__(self, _et: Any, _ev: Any, _tb: Any) -> None:
        self.close()


def hash_dpo_sample(
    chosen_ids: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_labels: torch.Tensor,
) -> str:
    """Deterministic SHA-256 fingerprint for a single preference pair."""
    h = hashlib.sha256()
    for t in (chosen_ids, chosen_labels, rejected_ids, rejected_labels):
        h.update(t.detach().cpu().to(torch.int64).contiguous().numpy().tobytes())
        h.update(b"|")
    return h.hexdigest()


def pack_dpo_paired_batch(
    chosen_input_ids: torch.Tensor,
    chosen_attention_mask: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_input_ids: torch.Tensor,
    rejected_attention_mask: torch.Tensor,
    rejected_labels: torch.Tensor,
    *,
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Concatenate ``[chosen; rejected]`` along batch dim ``[2*B, T_max]`` for unified 1F1B/Solo sweeps."""
    max_len = max(chosen_input_ids.size(1), rejected_input_ids.size(1))

    def _pad_right(t: torch.Tensor, pad_val: int) -> torch.Tensor:
        diff = max_len - t.size(1)
        if diff <= 0:
            return t
        return F.pad(t, (0, diff), value=pad_val)

    input_ids = torch.cat(
        [_pad_right(chosen_input_ids, pad_token_id), _pad_right(rejected_input_ids, pad_token_id)],
        dim=0,
    )
    attention_mask = torch.cat(
        [_pad_right(chosen_attention_mask, 0), _pad_right(rejected_attention_mask, 0)],
        dim=0,
    )
    labels = torch.cat(
        [_pad_right(chosen_labels, -100), _pad_right(rejected_labels, -100)],
        dim=0,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pair_batch_size": torch.tensor(chosen_input_ids.size(0), dtype=torch.long),
    }


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Direct Preference Optimization loss & reward-margin metrics."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = float(beta) * (pi_logratios - ref_logratios)

    if label_smoothing > 0.0:
        losses = (
            -F.logsigmoid(logits) * (1.0 - label_smoothing)
            - F.logsigmoid(-logits) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(logits)

    loss = losses.mean()
    with torch.no_grad():
        chosen_rewards = float(beta) * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = float(beta) * (policy_rejected_logps - ref_rejected_logps)
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        win_acc = (chosen_rewards > rejected_rewards).float().mean()

    metrics = {
        "dpo_reward_margin": float(reward_margin.item()),
        "dpo_win_accuracy": float(win_acc.item()),
        "dpo_chosen_reward": float(chosen_rewards.mean().item()),
        "dpo_rejected_reward": float(rejected_rewards.mean().item()),
    }
    return loss, metrics


@dataclasses.dataclass(frozen=True)
class DPOWorkloadConfig:
    beta: float = 0.1
    label_smoothing: float = 0.0
    max_grad_norm: float = 1.0
    pad_token_id: int = 0
    chunk_size: int = 512
    average_log_prob: bool = False


class DPOWorkload:
    """DPO trainer using paired ``[chosen; rejected]`` sweeps, zero-VRAM ``disable_adapters()``,
    and SQLite reference log-prob caching across Solo, 1F1B, and Weighted DiLoCo.
    """

    def __init__(
        self,
        config: Optional[DPOWorkloadConfig] = None,
        *,
        ref_cache: Optional[RefLogProbCache] = None,
        cache_key: Optional[RefCacheKey] = None,
    ) -> None:
        self.config = config or DPOWorkloadConfig()
        self.ref_cache = ref_cache
        self.cache_key = cache_key

    def compute_paired_logprobs(
        self,
        model: nn.Module,
        batch: Mapping[str, torch.Tensor],
        *,
        disable_adapters: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ONE concatenated ``[chosen; rejected]`` pass and split log-probs cleanly."""
        paired = pack_dpo_paired_batch(
            batch["chosen_input_ids"],
            batch["chosen_attention_mask"],
            batch["chosen_labels"],
            batch["rejected_input_ids"],
            batch["rejected_attention_mask"],
            batch["rejected_labels"],
            pad_token_id=self.config.pad_token_id,
        )
        bsz = int(batch["chosen_input_ids"].size(0))
        seq_logps, tok_counts = compute_sequence_logprobs(
            model,
            paired["input_ids"],
            paired["attention_mask"],
            paired["labels"],
            chunk_size=self.config.chunk_size,
            disable_adapters=disable_adapters,
            average_log_prob=self.config.average_log_prob,
        )
        return (
            seq_logps[:bsz],
            seq_logps[bsz:],
            tok_counts[:bsz],
            tok_counts[bsz:],
        )

    def get_reference_logprobs(
        self,
        model: Optional[nn.Module],
        batch: Mapping[str, torch.Tensor],
        *,
        ref_forward_fn: Optional[Callable[[Mapping[str, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Fetch reference log-probs from SQLite cache or compute zero-VRAM via ``disable_adapters()``.

        Returns ``(ref_chosen_logps, ref_rejected_logps, cache_hits, cache_misses)``.
        """
        device = batch["chosen_input_ids"].device
        bsz = int(batch["chosen_input_ids"].size(0))
        sample_hashes = [
            hash_dpo_sample(
                batch["chosen_input_ids"][i],
                batch["chosen_labels"][i],
                batch["rejected_input_ids"][i],
                batch["rejected_labels"][i],
            )
            for i in range(bsz)
        ]

        cached: Dict[str, Tuple[float, float]] = {}
        if self.ref_cache is not None and self.cache_key is not None:
            cached = self.ref_cache.get_many(self.cache_key, sample_hashes)

        miss_indices = [i for i, sh in enumerate(sample_hashes) if sh not in cached]
        cache_hits = bsz - len(miss_indices)
        cache_misses = len(miss_indices)

        ref_chosen = torch.zeros(bsz, dtype=torch.float32, device=device)
        ref_rejected = torch.zeros(bsz, dtype=torch.float32, device=device)
        for i, sh in enumerate(sample_hashes):
            if sh in cached:
                ref_chosen[i], ref_rejected[i] = cached[sh]

        if miss_indices:
            idx_t = torch.tensor(miss_indices, dtype=torch.long, device=device)
            sub_batch = {
                "chosen_input_ids": batch["chosen_input_ids"].index_select(0, idx_t),
                "chosen_attention_mask": batch["chosen_attention_mask"].index_select(0, idx_t),
                "chosen_labels": batch["chosen_labels"].index_select(0, idx_t),
                "rejected_input_ids": batch["rejected_input_ids"].index_select(0, idx_t),
                "rejected_attention_mask": batch["rejected_attention_mask"].index_select(0, idx_t),
                "rejected_labels": batch["rejected_labels"].index_select(0, idx_t),
            }
            if ref_forward_fn is not None:
                c_lp, r_lp, c_tok, r_tok = ref_forward_fn(sub_batch)
            else:
                if model is None:
                    raise RuntimeError("model or ref_forward_fn is required on DPO ref cache miss")
                c_lp, r_lp, c_tok, r_tok = self.compute_paired_logprobs(
                    model, sub_batch, disable_adapters=True
                )
            new_entries: List[Tuple[str, float, float, int, int]] = []
            for local_pos, global_i in enumerate(miss_indices):
                cv = float(c_lp[local_pos].item())
                rv = float(r_lp[local_pos].item())
                ref_chosen[global_i] = cv
                ref_rejected[global_i] = rv
                new_entries.append(
                    (
                        sample_hashes[global_i],
                        cv,
                        rv,
                        int(c_tok[local_pos].item()),
                        int(r_tok[local_pos].item()),
                    )
                )
            if self.ref_cache is not None and self.cache_key is not None:
                self.ref_cache.put_many(self.cache_key, new_entries)

        return ref_chosen, ref_rejected, cache_hits, cache_misses

    def step_solo(
        self,
        model: nn.Module,
        batch: Mapping[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> WorkloadStepResult:
        t0 = time.perf_counter()
        model.train()
        ref_chosen, ref_rejected, hits, misses = self.get_reference_logprobs(model, batch)

        optimizer.zero_grad(set_to_none=True)
        pol_chosen, pol_rejected, c_tok, r_tok = self.compute_paired_logprobs(
            model, batch, disable_adapters=False
        )
        loss, metrics = compute_dpo_loss(
            pol_chosen,
            pol_rejected,
            ref_chosen,
            ref_rejected,
            beta=self.config.beta,
            label_smoothing=self.config.label_smoothing,
        )
        loss.backward()
        grad_norm = _clip_model_grads(model, self.config.max_grad_norm)
        optimizer.step()
        metrics["ref_cache_hits"] = float(hits)
        metrics["ref_cache_misses"] = float(misses)
        tokens = int((c_tok.sum() + r_tok.sum()).item())
        return WorkloadStepResult(
            workload="dpo",
            loss=float(loss.detach().item()),
            grad_norm=grad_norm,
            tokens_processed=tokens,
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=metrics,
        )

    def step_pipeline_1f1b(
        self,
        pipeline_engine: Any,
        microbatches: Sequence[Mapping[str, torch.Tensor]],
        step_id: int,
    ) -> WorkloadStepResult:
        """Execute paired ``[chosen; rejected]`` DPO over 1F1B pipeline stages with lockstep ref caching."""
        t0 = time.perf_counter()
        stage = getattr(pipeline_engine, "stage", None)
        is_last = bool(getattr(stage, "is_last_stage", True))
        transport = getattr(pipeline_engine, "transport", None)

        paired_mbs: List[Dict[str, torch.Tensor]] = []
        total_hits = 0
        total_misses = 0

        for mb_i, mb in enumerate(microbatches):
            paired = pack_dpo_paired_batch(
                mb["chosen_input_ids"],
                mb["chosen_attention_mask"],
                mb["chosen_labels"],
                mb["rejected_input_ids"],
                mb["rejected_attention_mask"],
                mb["rejected_labels"],
                pad_token_id=self.config.pad_token_id,
            )
            bsz = int(mb["chosen_input_ids"].size(0))
            device = mb["chosen_input_ids"].device

            # Lockstep check across stages so all stages either run or skip the ref sweep together
            local_miss = 0.0
            sample_hashes: List[str] = []
            cached: Dict[str, Tuple[float, float]] = {}
            if is_last:
                sample_hashes = [
                    hash_dpo_sample(
                        mb["chosen_input_ids"][i],
                        mb["chosen_labels"][i],
                        mb["rejected_input_ids"][i],
                        mb["rejected_labels"][i],
                    )
                    for i in range(bsz)
                ]
                if self.ref_cache is not None and self.cache_key is not None:
                    cached = self.ref_cache.get_many(self.cache_key, sample_hashes)
                if len(cached) < bsz:
                    local_miss = 1.0

            if transport is not None and getattr(transport, "world_size", 1) > 1:
                miss_step = (
                    pipeline_engine._next_wire_step()
                    if hasattr(pipeline_engine, "_next_wire_step")
                    else (step_id * 1000 + mb_i)
                )
                any_miss = transport.allreduce_scalar_f64(
                    local_miss,
                    op="max",
                    step_id=miss_step,
                    tag="dpo_ref_miss",
                )
            else:
                any_miss = local_miss

            if any_miss > 0.5:
                logits = pipeline_engine.forward_only_no_grad(paired, disable_adapters=True)
                if is_last and logits is not None:
                    tok_lp, mask = compute_per_token_logprobs(
                        logits, paired["labels"].to(logits.device), chunk_size=self.config.chunk_size
                    )
                    tok_cnt = mask.sum(dim=-1)
                    seq_lp = tok_lp.sum(dim=-1)
                    if self.config.average_log_prob:
                        seq_lp = seq_lp / tok_cnt.clamp(min=1).to(seq_lp.dtype)
                    rc = seq_lp[:bsz].detach().to(device)
                    rr = seq_lp[bsz:].detach().to(device)
                    new_entries = [
                        (
                            sample_hashes[i],
                            float(rc[i].item()),
                            float(rr[i].item()),
                            int(tok_cnt[i].item()),
                            int(tok_cnt[bsz + i].item()),
                        )
                        for i in range(bsz)
                        if sample_hashes[i] not in cached
                    ]
                    total_hits += len(cached)
                    total_misses += len(new_entries)
                    if self.ref_cache is not None and self.cache_key is not None and new_entries:
                        self.ref_cache.put_many(self.cache_key, new_entries)
                else:
                    rc = torch.zeros(bsz, dtype=torch.float32, device=device)
                    rr = torch.zeros(bsz, dtype=torch.float32, device=device)
            else:
                if is_last:
                    total_hits += bsz
                    rc = torch.tensor([cached[sh][0] for sh in sample_hashes], dtype=torch.float32, device=device)
                    rr = torch.tensor([cached[sh][1] for sh in sample_hashes], dtype=torch.float32, device=device)
                else:
                    rc = torch.zeros(bsz, dtype=torch.float32, device=device)
                    rr = torch.zeros(bsz, dtype=torch.float32, device=device)

            paired["ref_chosen_logps"] = rc
            paired["ref_rejected_logps"] = rr
            paired_mbs.append(paired)

        collected_metrics: List[Dict[str, float]] = []

        def _dpo_stage_loss(logits: torch.Tensor, mb_ctx: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, int]:
            bsz = int(mb_ctx["pair_batch_size"].item())
            tok_lp, mask = compute_per_token_logprobs(
                logits, mb_ctx["labels"].to(logits.device), chunk_size=self.config.chunk_size
            )
            tok_cnt = mask.sum(dim=-1)
            seq_lp = tok_lp.sum(dim=-1)
            if self.config.average_log_prob:
                seq_lp = seq_lp / tok_cnt.clamp(min=1).to(seq_lp.dtype)
            loss_t, m_dict = compute_dpo_loss(
                seq_lp[:bsz],
                seq_lp[bsz:],
                mb_ctx["ref_chosen_logps"].to(seq_lp.device),
                mb_ctx["ref_rejected_logps"].to(seq_lp.device),
                beta=self.config.beta,
                label_smoothing=self.config.label_smoothing,
            )
            collected_metrics.append(m_dict)
            return loss_t, int(tok_cnt.sum().item())

        res = pipeline_engine.run_step(paired_mbs, step_id=step_id, custom_loss_fn=_dpo_stage_loss)
        agg_metrics: Dict[str, float] = {
            "ref_cache_hits": float(total_hits),
            "ref_cache_misses": float(total_misses),
        }
        dpo_keys = ("dpo_reward_margin", "dpo_win_accuracy", "dpo_chosen_reward", "dpo_rejected_reward")
        if collected_metrics:
            for k in dpo_keys:
                agg_metrics[k] = sum(d[k] for d in collected_metrics) / len(collected_metrics)

        # Reduce last-stage DPO metrics to all ranks so Stage 0 (Coordinator :29520 SSE & bridge)
        # always publishes exact DPO reward margin, win accuracy, and ref cache stats.
        if transport is not None and getattr(transport, "world_size", 1) > 1:
            metric_step = (
                pipeline_engine._next_wire_step()
                if hasattr(pipeline_engine, "_next_wire_step")
                else (step_id * 1000 + 900)
            )
            for k in (*dpo_keys, "ref_cache_hits", "ref_cache_misses"):
                local_val = float(agg_metrics.get(k, 0.0)) if is_last else 0.0
                agg_metrics[k] = float(
                    transport.allreduce_scalar_f64(
                        local_val,
                        op="sum",
                        step_id=metric_step,
                        tag=f"dpo_metric_{k}",
                    )
                )
        loss_val = float(res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0))
        gn_val = float(res.get("grad_norm", 0.0) if isinstance(res, Mapping) else getattr(res, "grad_norm", 0.0))
        toks = int(res.get("tokens", 0) if isinstance(res, Mapping) else getattr(res, "tokens_processed", 0))
        return WorkloadStepResult(
            workload="dpo",
            loss=loss_val,
            grad_norm=gn_val,
            tokens_processed=toks,
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=agg_metrics,
        )

    def step_weighted_diloco(
        self,
        diloco_engine: Any,
        batches: Sequence[Mapping[str, torch.Tensor]],
        round_idx: int,
    ) -> WorkloadStepResult:
        """Run local DPO steps inside ``WeightedDiLoCo`` and outer-sync PEFT deltas."""
        t0 = time.perf_counter()
        metrics_acc: List[WorkloadStepResult] = []

        def _inner_step(model: nn.Module, batch: Mapping[str, torch.Tensor], opt: torch.optim.Optimizer) -> Dict[str, Any]:
            r = self.step_solo(model, batch, opt)
            metrics_acc.append(r)
            return {
                "loss": r.loss,
                "grad_norm": r.grad_norm,
                "tokens": r.tokens_processed,
                "workload_metrics": r.workload_metrics,
            }

        res = diloco_engine.run_round(batches, round_idx=round_idx, step_fn=_inner_step)
        mean_loss = sum(r.loss for r in metrics_acc) / len(metrics_acc) if metrics_acc else float(
            res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0)
        )
        mean_gn = sum(r.grad_norm for r in metrics_acc) / len(metrics_acc) if metrics_acc else 0.0
        total_toks = sum(r.tokens_processed for r in metrics_acc)
        wm: Dict[str, float] = {}
        if metrics_acc:
            for k in ("dpo_reward_margin", "dpo_win_accuracy"):
                vals = [r.workload_metrics[k] for r in metrics_acc if k in r.workload_metrics]
                if vals:
                    wm[k] = sum(vals) / len(vals)
        return WorkloadStepResult(
            workload="dpo",
            loss=mean_loss,
            grad_norm=mean_gn,
            tokens_processed=total_toks,
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=wm,
        )


# ---------------------------------------------------------------------------
# 3. GRPO Workload (Microbatched Stage-Local DynamicCache Decode + EOS Mask + k3 KL)
# ---------------------------------------------------------------------------


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Group-relative advantage normalization ``(r - mean) / (std + eps)`` per prompt group.

    Zero-variance groups cleanly yield ``0.0`` advantage (never NaN or Inf).
    """
    g = max(1, int(group_size))
    r = torch.nan_to_num(
        rewards.to(torch.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if r.numel() % g != 0:
        raise ValueError(f"rewards length ({r.numel()}) must be divisible by group_size ({g})")
    grouped = r.view(-1, g)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    centered = grouped - mean
    zero_var = (~torch.isfinite(std)) | (std < eps)
    adv = torch.where(zero_var, torch.zeros_like(centered), centered / (std + eps))
    return torch.nan_to_num(adv.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)


def schulman_k3_kl(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    *,
    max_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Schulman k3 unbiased non-negative KL divergence estimator: ``exp(r) - r - 1``
    where ``r = ref_logp - policy_logp = log(pi_ref / pi_theta)``.
    """
    log_r = (ref_logps.float() - policy_logps.float()).clamp(-max_log_ratio, max_log_ratio)
    kl = torch.exp(log_r) - log_r - 1.0
    # Guard against tiny FP32 cancellation noise (e.g. -1e-7 when log_r == 0)
    return torch.clamp(kl, min=0.0)


def build_eos_completion_mask(
    completion_ids: torch.Tensor,
    eos_token_id: Optional[int],
    *,
    include_eos: bool = True,
) -> torch.Tensor:
    """Build binary mask ``[N, L]`` that zeroes out ALL tokens strictly after the first EOS."""
    n, seq_len = completion_ids.shape
    if eos_token_id is None or seq_len == 0:
        return torch.ones((n, seq_len), dtype=torch.float32, device=completion_ids.device)
    is_eos = completion_ids == int(eos_token_id)
    eos_cumsum = is_eos.to(torch.int64).cumsum(dim=-1)
    if include_eos:
        # Tokens before first EOS have cumsum==0; the first EOS itself has cumsum==1 and is_eos==True.
        mask = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)
    else:
        mask = eos_cumsum == 0
    return mask.to(torch.float32)


def compute_grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Clipped surrogate GRPO objective with Schulman k3 KL penalty & strict EOS masking."""
    mask = completion_mask.to(dtype=torch.float32, device=policy_logps.device)
    denom = mask.sum().clamp(min=1.0)

    adv = advantages.to(dtype=torch.float32, device=policy_logps.device).unsqueeze(-1)
    log_ratio = (policy_logps.float() - old_logps.float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    policy_obj = torch.minimum(surr1, surr2)

    kl_per_token = schulman_k3_kl(policy_logps, ref_logps)
    per_token_loss = -(policy_obj - float(kl_beta) * kl_per_token)
    loss = (per_token_loss * mask).sum() / denom

    with torch.no_grad():
        mean_kl = float(((kl_per_token * mask).sum() / denom).item())
        clip_frac = float((((ratio - clipped_ratio).abs() > 1e-7).float() * mask).sum().item() / denom.item())
        mean_ratio = float(((ratio * mask).sum() / denom).item())

    return loss, {
        "grpo_kl_divergence": mean_kl,
        "grpo_clip_fraction": clip_frac,
        "grpo_mean_ratio": mean_ratio,
    }


@dataclasses.dataclass
class RolloutBatch:
    """Generated group rollouts with stage-local KV cache decode metadata."""

    full_input_ids: torch.Tensor  # [N, P + L]
    full_attention_mask: torch.Tensor  # [N, P + L]
    prompt_len: int
    completion_ids: torch.Tensor  # [N, L]
    completion_mask: torch.Tensor  # [N, L]
    old_logps: torch.Tensor  # [N, L]
    steps_decoded: int
    stopped_early: bool


@dataclasses.dataclass(frozen=True)
class GRPOWorkloadConfig:
    group_size: int = 4
    max_new_tokens: int = 128
    decode_microbatch_size: int = 4
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    max_grad_norm: float = 1.0
    eos_token_id: Optional[int] = None
    pad_token_id: int = 0
    chunk_size: int = 512


class GRPOWorkload:
    """GRPO trainer with microbatched stage-local ``DynamicCache`` decode, EOS early-stop
    masking, sandboxed verifiable rewards, group advantages, and Schulman k3 KL.
    """

    def __init__(
        self,
        config: Optional[GRPOWorkloadConfig] = None,
        *,
        reward_verifier: Optional[RewardVerifier] = None,
    ) -> None:
        self.config = config or GRPOWorkloadConfig()
        self.reward_verifier = reward_verifier or RewardVerifier([PluginSpec("math_exact")])

    @torch.no_grad()
    def generate_group_completions(
        self,
        model: nn.Module,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        *,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> RolloutBatch:
        """Microbatched autoregressive decode using stage-local ``DynamicCache`` + EOS early stop."""
        was_training = model.training
        model.eval()
        try:
            device = prompt_input_ids.device
            g = max(1, int(self.config.group_size))
            eos_id = eos_token_id if eos_token_id is not None else self.config.eos_token_id
            pad_id = pad_token_id if pad_token_id is not None else self.config.pad_token_id
            max_new = max(1, int(self.config.max_new_tokens))
            mb_size = max(1, int(self.config.decode_microbatch_size))

            if prompt_attention_mask is None:
                prompt_attention_mask = torch.ones_like(prompt_input_ids)

            rep_ids = prompt_input_ids.repeat_interleave(g, dim=0)
            rep_mask = prompt_attention_mask.repeat_interleave(g, dim=0)
            total_n, prompt_len = rep_ids.shape

            all_comp_ids: List[torch.Tensor] = []
            all_old_logps: List[torch.Tensor] = []
            max_steps_used = 0
            any_early_stop = False

            # Detect PipelineStageModule vs HF CausalLM cache/logits calling convention
            is_stage = hasattr(model, "is_last_stage")
            if is_stage:
                cache_kw = "past_key_values"
            else:
                target_fwd = model.get_base_model().forward if hasattr(model, "get_base_model") else model.forward
                try:
                    fwd_params = inspect.signature(target_fwd).parameters
                    cache_kw = "cache" if "cache" in fwd_params else "past_key_values"
                except Exception:
                    cache_kw = "past_key_values"

            for start in range(0, total_n, mb_size):
                end = min(start + mb_size, total_n)
                mb_ids = rep_ids[start:end]
                mb_mask = rep_mask[start:end]
                cur_b = mb_ids.size(0)

                # Fresh stage-local DynamicCache per microbatch (bounds KV memory cleanly)
                if is_stage and hasattr(model, "create_kv_cache"):
                    past_kv: Any = model.create_kv_cache()
                else:
                    past_kv = DynamicCache() if DynamicCache is not None else None
                finished = torch.zeros(cur_b, dtype=torch.bool, device=device)
                gen_tokens: List[torch.Tensor] = []
                gen_logps: List[torch.Tensor] = []

                # Prefill pass
                prefill_kwargs: Dict[str, Any] = {
                    "input_ids": mb_ids,
                    "attention_mask": mb_mask,
                    "use_cache": True,
                }
                if is_stage:
                    prefill_kwargs["return_logits"] = True
                if past_kv is not None:
                    prefill_kwargs[cache_kw] = past_kv
                out = model(**prefill_kwargs)
                past_kv = getattr(out, "past_key_values", past_kv)
                next_logits = out.logits[:, -1, :].float()
                cur_mask = mb_mask

                for step_i in range(max_new):
                    next_logits = torch.nan_to_num(
                        next_logits, nan=0.0, posinf=1e4, neginf=-1e4
                    )
                    if self.config.temperature > 0.0:
                        scaled = torch.nan_to_num(
                            next_logits / float(self.config.temperature),
                            nan=0.0,
                            posinf=1e4,
                            neginf=-1e4,
                        )
                        probs = F.softmax(scaled, dim=-1)
                        if 0.0 < self.config.top_p < 1.0:
                            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                            cum_probs = torch.cumsum(sorted_probs, dim=-1)
                            remove = cum_probs > float(self.config.top_p)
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

                    log_probs_step = F.log_softmax(next_logits, dim=-1)
                    tok_logp = log_probs_step.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

                    # Force pad token & zero logp for already-finished trajectories
                    next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                    tok_logp = torch.where(finished, torch.zeros_like(tok_logp), tok_logp)

                    gen_tokens.append(next_tok)
                    gen_logps.append(tok_logp)

                    if eos_id is not None:
                        finished = finished | (next_tok == int(eos_id))
                        if bool(finished.all()):
                            any_early_stop = True
                            break

                    if step_i + 1 < max_new:
                        cur_mask = torch.cat(
                            [cur_mask, (~finished).to(cur_mask.dtype).unsqueeze(-1)],
                            dim=-1,
                        )
                        dec_kwargs: Dict[str, Any] = {
                            "input_ids": next_tok.unsqueeze(-1),
                            "attention_mask": cur_mask,
                            "use_cache": True,
                        }
                        if is_stage:
                            dec_kwargs["return_logits"] = True
                            dec_kwargs["position_ids"] = torch.full(
                                (cur_b, 1), prompt_len + step_i, dtype=torch.long, device=device
                            )
                        if past_kv is not None:
                            dec_kwargs[cache_kw] = past_kv
                        dec_out = model(**dec_kwargs)
                        past_kv = getattr(dec_out, "past_key_values", past_kv)
                        next_logits = dec_out.logits[:, -1, :].float()

                del past_kv
                mb_comp = torch.stack(gen_tokens, dim=1)
                mb_lps = torch.stack(gen_logps, dim=1)
                max_steps_used = max(max_steps_used, mb_comp.size(1))
                all_comp_ids.append(mb_comp)
                all_old_logps.append(mb_lps)

            # Right-pad microbatches to common max_steps_used
            padded_comp = [
                F.pad(t, (0, max_steps_used - t.size(1)), value=pad_id) for t in all_comp_ids
            ]
            padded_lps = [
                F.pad(t, (0, max_steps_used - t.size(1)), value=0.0) for t in all_old_logps
            ]
            comp_ids = torch.cat(padded_comp, dim=0)
            old_logps = torch.cat(padded_lps, dim=0)
            comp_mask = build_eos_completion_mask(comp_ids, eos_id, include_eos=True)

            full_ids = torch.cat([rep_ids, comp_ids], dim=1)
            full_mask = torch.cat([rep_mask, comp_mask.to(rep_mask.dtype)], dim=1)

            return RolloutBatch(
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
                model.train()

    def _completion_logprobs(
        self,
        model: nn.Module,
        rollout: RolloutBatch,
        *,
        disable_adapters: bool = False,
    ) -> torch.Tensor:
        """Compute per-token logprobs strictly aligned to completion positions ``[N, L]``."""
        labels = rollout.full_input_ids.clone()
        labels[:, : rollout.prompt_len] = -100
        ctx_g = torch.no_grad() if disable_adapters else contextlib.nullcontext()
        ctx_a = disable_adapters_context(model) if disable_adapters else contextlib.nullcontext()
        fwd_kw: Dict[str, Any] = {
            "input_ids": rollout.full_input_ids,
            "attention_mask": rollout.full_attention_mask,
            "use_cache": False,
        }
        if hasattr(model, "is_last_stage"):
            fwd_kw["return_logits"] = True
        with ctx_g, ctx_a:
            out = model(**fwd_kw)
            logits = out.logits if hasattr(out, "logits") else out
            tok_lps, _mask = compute_per_token_logprobs(
                logits, labels, chunk_size=self.config.chunk_size
            )
            # Shifted logits align index (prompt_len - 1) to first completion token
            comp_lps = tok_lps[:, rollout.prompt_len - 1 : rollout.prompt_len - 1 + rollout.completion_ids.size(1)]
            return comp_lps

    def step_solo(
        self,
        model: nn.Module,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: Optional[torch.Tensor],
        tokenizer: Any,
        metadatas: Sequence[Dict[str, Any]],
        optimizer: torch.optim.Optimizer,
    ) -> WorkloadStepResult:
        t0 = time.perf_counter()
        eos_id = self.config.eos_token_id
        if eos_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = self.config.pad_token_id

        rollout = self.generate_group_completions(
            model,
            prompt_input_ids,
            prompt_attention_mask,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )

        # Decode completions (masked cleanly at EOS) and score in sandboxed ProcessPoolExecutor
        decoded: List[str] = []
        expanded_meta: List[Dict[str, Any]] = []
        g = max(1, int(self.config.group_size))
        for i in range(rollout.completion_ids.size(0)):
            valid_len = int(rollout.completion_mask[i].sum().item())
            tok_slice = rollout.completion_ids[i, :valid_len].detach().cpu().tolist()
            if hasattr(tokenizer, "decode"):
                decoded.append(str(tokenizer.decode(tok_slice, skip_special_tokens=True)))
            else:
                decoded.append(" ".join(str(t) for t in tok_slice))
            expanded_meta.append(dict(metadatas[i // g]))

        reward_res: RewardBatchResult = self.reward_verifier.evaluate(decoded, expanded_meta)
        rewards_t = torch.tensor(reward_res.scores, dtype=torch.float32, device=prompt_input_ids.device)
        advantages = compute_group_advantages(rewards_t, group_size=g)

        ref_logps = self._completion_logprobs(model, rollout, disable_adapters=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        policy_logps = self._completion_logprobs(model, rollout, disable_adapters=False)
        loss, kl_metrics = compute_grpo_loss(
            policy_logps,
            rollout.old_logps.detach(),
            ref_logps.detach(),
            advantages,
            rollout.completion_mask,
            clip_eps=self.config.clip_eps,
            kl_beta=self.config.kl_beta,
        )
        loss.backward()
        grad_norm = _clip_model_grads(model, self.config.max_grad_norm)
        optimizer.step()

        valid_tokens = int(rollout.completion_mask.sum().item())
        wm = {
            "grpo_mean_reward": float(reward_res.mean_reward),
            "grpo_pass_rate": float(reward_res.pass_rate),
            "grpo_timed_out_count": float(len(reward_res.timed_out_indices)),
            **kl_metrics,
        }
        return WorkloadStepResult(
            workload="grpo",
            loss=float(loss.detach().item()),
            grad_norm=grad_norm,
            tokens_processed=valid_tokens,
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=wm,
        )

    def step_pipeline_1f1b(
        self,
        pipeline_engine: Any,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: Optional[torch.Tensor],
        tokenizer: Any,
        metadatas: Sequence[Dict[str, Any]],
        step_id: int,
    ) -> WorkloadStepResult:
        """GRPO across 1F1B stages: stage-local KV decode wave -> sandboxed rewards ->
        zero-VRAM ``disable_adapters()`` ref sweep -> clipped 1F1B backward.
        """
        t0 = time.perf_counter()
        g = max(1, int(self.config.group_size))
        eos_id = self.config.eos_token_id if self.config.eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None) or self.config.pad_token_id

        rollout: RolloutBatch = pipeline_engine.decode_wave(
            prompt_input_ids,
            prompt_attention_mask,
            group_size=g,
            max_new_tokens=self.config.max_new_tokens,
            microbatch_size=self.config.decode_microbatch_size,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )

        stage = getattr(pipeline_engine, "stage", None)
        is_last = bool(getattr(stage, "is_last_stage", True))
        total_n = int(rollout.completion_ids.size(0))
        comp_len = int(rollout.completion_ids.size(1))

        if is_last:
            decoded: List[str] = []
            expanded_meta: List[Dict[str, Any]] = []
            for i in range(total_n):
                valid_len = int(rollout.completion_mask[i].sum().item())
                tok_slice = rollout.completion_ids[i, :valid_len].detach().cpu().tolist()
                decoded.append(
                    str(tokenizer.decode(tok_slice, skip_special_tokens=True))
                    if hasattr(tokenizer, "decode")
                    else " ".join(str(t) for t in tok_slice)
                )
                expanded_meta.append(dict(metadatas[i // g]))
            reward_res: Optional[RewardBatchResult] = self.reward_verifier.evaluate(decoded, expanded_meta)
            advantages = compute_group_advantages(
                torch.tensor(reward_res.scores, dtype=torch.float32, device=prompt_input_ids.device),
                group_size=g,
            )
        else:
            reward_res = None
            advantages = torch.zeros(total_n, dtype=torch.float32, device=prompt_input_ids.device)

        labels = rollout.full_input_ids.clone()
        labels[:, : rollout.prompt_len] = -100
        ref_mb_size = max(1, int(self.config.decode_microbatch_size))
        ref_chunks: List[torch.Tensor] = []
        for start in range(0, total_n, ref_mb_size):
            end = min(start + ref_mb_size, total_n)
            ref_logits = pipeline_engine.forward_only_no_grad(
                {
                    "input_ids": rollout.full_input_ids[start:end],
                    "attention_mask": rollout.full_attention_mask[start:end],
                },
                disable_adapters=True,
            )
            if is_last and ref_logits is not None:
                chunk_lps, _ = compute_per_token_logprobs(
                    ref_logits,
                    labels[start:end].to(ref_logits.device),
                    chunk_size=self.config.chunk_size,
                )
                ref_chunks.append(
                    chunk_lps[:, rollout.prompt_len - 1 : rollout.prompt_len - 1 + comp_len]
                )
                del ref_logits, chunk_lps
        if is_last and ref_chunks:
            ref_comp_lps = torch.cat(ref_chunks, dim=0)
        else:
            ref_comp_lps = torch.zeros((total_n, comp_len), dtype=torch.float32, device=prompt_input_ids.device)

        num_stages = int(getattr(pipeline_engine, "num_stages", 1))
        enforce_min = bool(getattr(pipeline_engine, "enforce_min_microbatches", False))
        mb_size = max(1, int(self.config.decode_microbatch_size))
        if enforce_min and num_stages >= 2 and total_n >= 4 * num_stages:
            mb_size = max(1, min(mb_size, total_n // (4 * num_stages)))
        mbs: List[Dict[str, Any]] = []
        for start in range(0, total_n, mb_size):
            end = min(start + mb_size, total_n)
            mbs.append(
                {
                    "input_ids": rollout.full_input_ids[start:end],
                    "attention_mask": rollout.full_attention_mask[start:end],
                    "labels": labels[start:end],
                    "old_logps": rollout.old_logps[start:end],
                    "ref_logps": ref_comp_lps[start:end],
                    "advantages": advantages[start:end],
                    "completion_mask": rollout.completion_mask[start:end],
                    "prompt_len": rollout.prompt_len,
                    "comp_len": comp_len,
                }
            )

        kl_collect: List[Dict[str, float]] = []

        def _grpo_stage_loss(logits: torch.Tensor, mb_ctx: Mapping[str, Any]) -> Tuple[torch.Tensor, int]:
            tok_lps, _ = compute_per_token_logprobs(
                logits, mb_ctx["labels"].to(logits.device), chunk_size=self.config.chunk_size
            )
            p_len = int(mb_ctx["prompt_len"])
            c_len = int(mb_ctx["comp_len"])
            pol_lps = tok_lps[:, p_len - 1 : p_len - 1 + c_len]
            loss_t, m_dict = compute_grpo_loss(
                pol_lps,
                mb_ctx["old_logps"].to(pol_lps.device),
                mb_ctx["ref_logps"].to(pol_lps.device),
                mb_ctx["advantages"].to(pol_lps.device),
                mb_ctx["completion_mask"].to(pol_lps.device),
                clip_eps=self.config.clip_eps,
                kl_beta=self.config.kl_beta,
            )
            kl_collect.append(m_dict)
            return loss_t, int(mb_ctx["completion_mask"].sum().item())

        res = pipeline_engine.run_step(mbs, step_id=step_id, custom_loss_fn=_grpo_stage_loss)
        wm: Dict[str, float] = {}
        if reward_res is not None:
            wm["grpo_mean_reward"] = float(reward_res.mean_reward)
            wm["grpo_pass_rate"] = float(reward_res.pass_rate)
            wm["grpo_timed_out_count"] = float(len(reward_res.timed_out_indices))
        if kl_collect:
            for k in ("grpo_kl_divergence", "grpo_clip_fraction", "grpo_mean_ratio"):
                wm[k] = sum(d[k] for d in kl_collect) / len(kl_collect)

        # Reduce last-stage GRPO metrics across stages so Stage 0 (Coordinator :29520 SSE & bridge)
        # always publishes exact reward, pass rate, and Schulman k3 KL divergence.
        transport = getattr(pipeline_engine, "transport", None)
        if transport is not None and getattr(transport, "world_size", 1) > 1:
            metric_step = (
                pipeline_engine._next_wire_step()
                if hasattr(pipeline_engine, "_next_wire_step")
                else (step_id * 1000 + 900)
            )
            for k in (
                "grpo_mean_reward",
                "grpo_pass_rate",
                "grpo_kl_divergence",
                "grpo_clip_fraction",
                "grpo_mean_ratio",
                "grpo_timed_out_count",
            ):
                local_val = float(wm.get(k, 0.0)) if is_last else 0.0
                wm[k] = float(
                    transport.allreduce_scalar_f64(
                        local_val,
                        op="sum",
                        step_id=metric_step,
                        tag=f"grpo_metric_{k}",
                    )
                )
        loss_val = float(res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0))
        gn_val = float(res.get("grad_norm", 0.0) if isinstance(res, Mapping) else getattr(res, "grad_norm", 0.0))
        toks = int(rollout.completion_mask.sum().item())
        return WorkloadStepResult(
            workload="grpo",
            loss=loss_val,
            grad_norm=gn_val,
            tokens_processed=toks,
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=wm,
        )

    def step_weighted_diloco(
        self,
        diloco_engine: Any,
        prompt_batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], Sequence[Dict[str, Any]]]],
        tokenizer: Any,
        round_idx: int,
    ) -> WorkloadStepResult:
        """Run local GRPO inner steps inside ``WeightedDiLoCo`` and outer-sync PEFT deltas."""
        t0 = time.perf_counter()
        results: List[WorkloadStepResult] = []

        def _inner_step(model: nn.Module, item: Any, opt: torch.optim.Optimizer) -> Dict[str, Any]:
            p_ids, p_mask, metas = item
            r = self.step_solo(model, p_ids, p_mask, tokenizer, metas, opt)
            results.append(r)
            return {
                "loss": r.loss,
                "grad_norm": r.grad_norm,
                "tokens": r.tokens_processed,
                "workload_metrics": r.workload_metrics,
            }

        res = diloco_engine.run_round(prompt_batches, round_idx=round_idx, step_fn=_inner_step)
        mean_loss = sum(r.loss for r in results) / len(results) if results else float(
            res.get("loss", 0.0) if isinstance(res, Mapping) else getattr(res, "loss", 0.0)
        )
        wm: Dict[str, float] = {}
        if results:
            for k in ("grpo_mean_reward", "grpo_pass_rate", "grpo_kl_divergence"):
                vals = [r.workload_metrics[k] for r in results if k in r.workload_metrics]
                if vals:
                    wm[k] = sum(vals) / len(vals)
        return WorkloadStepResult(
            workload="grpo",
            loss=mean_loss,
            grad_norm=sum(r.grad_norm for r in results) / len(results) if results else 0.0,
            tokens_processed=sum(r.tokens_processed for r in results),
            step_time_sec=time.perf_counter() - t0,
            workload_metrics=wm,
        )
