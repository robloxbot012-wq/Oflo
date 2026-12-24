#!/usr/bin/env python3
"""
Persistent warm-model cluster worker runner invoked by Rust `worker_agent` (:11438).

Supports all 3 heterogeneous worker tiers with zero silent failures:
  - Tier 1 (`full_gpu`): Keeps base model warm in VRAM across rounds (`load_model_and_tokenizer`
    called once), pulls per-round shards from `:11438`, runs `run_lora_round_in_process`,
    and uploads SHA-256-verified deltas.
  - Tier 2 (`cpu_offload`): Keeps base model warm via native Unsloth `offload_layers`,
    `offload_embedding`, `unsloth_tiled_mlp`, and `UNSLOTH_OFFLOAD_DISK=0` (or HF
    `max_memory`/`device_map` fallback when Unsloth is absent), enforcing identical
    unified `lora_r`, `lora_alpha`, and `target_modules` (Invariant 2).
  - Tier 3 (`eval_offload`): Claims and executes parallel compute work units
    (`grpo_rollout`, `blind_audit_eval`, `dataset_scoring`) from `:11438`.

All phase transitions, throughput metrics, and explicit errors are reported live to
local `POST http://127.0.0.1:11438/oflo/cluster/worker/phase`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import socket
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import train_lora  # noqa: E402

DEFAULT_EVAL_TASK_KINDS: Tuple[str, ...] = (
    "grpo_rollout",
    "blind_audit_eval",
    "dataset_scoring",
)


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [cluster_worker_runner] {msg}", flush=True)


def _tensor_shape(val: Any) -> Tuple[int, ...]:
    if hasattr(val, "shape"):
        return tuple(int(d) for d in val.shape)
    shape: List[int] = []
    cur = val
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return tuple(shape)


def assert_unified_lora_shape(
    adapter_config: Mapping[str, Any],
    *,
    expected_lora_r: Optional[int] = None,
    expected_lora_alpha: Optional[int] = None,
    expected_target_modules: Optional[Sequence[str]] = None,
    weights: Optional[Mapping[str, Any]] = None,
) -> None:
    """Enforce Invariant 2: identical LoRA rank, alpha, target modules, and tensor ranks."""
    if expected_lora_r is not None:
        actual_r = adapter_config.get("r", adapter_config.get("lora_r"))
        if actual_r is None or int(actual_r) != int(expected_lora_r):
            raise ValueError(
                f"Unified LoRA rank mismatch: expected lora_r={expected_lora_r}, got {actual_r!r}"
            )
    if expected_lora_alpha is not None:
        actual_alpha = adapter_config.get("lora_alpha", adapter_config.get("loraAlpha"))
        if actual_alpha is None or int(actual_alpha) != int(expected_lora_alpha):
            raise ValueError(
                f"Unified LoRA alpha mismatch: expected lora_alpha={expected_lora_alpha}, got {actual_alpha!r}"
            )
    if expected_target_modules:
        raw_targets = adapter_config.get("target_modules", adapter_config.get("targetModules"))
        exp_set = {str(m).strip() for m in expected_target_modules if str(m).strip()}
        if isinstance(raw_targets, (list, tuple, set)):
            act_set = {str(m).strip() for m in raw_targets if str(m).strip()}
            if act_set != exp_set:
                raise ValueError(
                    f"Unified LoRA target_modules mismatch: expected {sorted(exp_set)}, got {sorted(act_set)}"
                )
        elif raw_targets is None:
            raise ValueError(
                f"Unified LoRA target_modules missing in adapter_config (expected {sorted(exp_set)})"
            )

    if weights and expected_lora_r is not None:
        exp_r = int(expected_lora_r)
        for key, tensor in weights.items():
            shape = _tensor_shape(tensor)
            if len(shape) < 2:
                continue
            low = str(key).lower()
            if "lora_a" in low and shape[0] != exp_r:
                raise ValueError(
                    f"Unified LoRA tensor shape mismatch on {key}: expected dim0={exp_r}, got {shape}"
                )
            if "lora_b" in low and shape[1] != exp_r:
                raise ValueError(
                    f"Unified LoRA tensor shape mismatch on {key}: expected dim1={exp_r}, got {shape}"
                )


def _ollama_generate_text(ollama_url: str, model: str, prompt: str, timeout_sec: float = 60.0) -> str:
    url = ollama_url.rstrip("/") + "/api/generate"
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response") or "")


def execute_eval_workunit(
    work_unit: Mapping[str, Any],
    *,
    local_ollama_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a Tier-3 (`eval_offload`) work unit cleanly without cloud APIs.

    Supports:
      - `grpo_rollout`: score candidate completions (or generate via local Ollama if specified)
      - `blind_audit_eval`: grade prompt/response audit items against reference expectations
      - `dataset_scoring`: score/rank JSONL dataset samples for training quality
    """
    t0 = time.monotonic()
    kind = str(work_unit.get("kind") or work_unit.get("taskKind") or "").strip().lower()
    payload = work_unit.get("payload") if isinstance(work_unit.get("payload"), Mapping) else {}
    items = list(payload.get("items") or payload.get("tasks") or payload.get("rows") or [])
    ollama_url = str(payload.get("ollamaUrl") or local_ollama_url or "").strip()
    model_tag = str(payload.get("modelTag") or payload.get("baseModelTag") or "").strip()

    if kind == "grpo_rollout":
        rollouts: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            prompt = str(item.get("prompt") or "")
            expected = str(item.get("expected") or item.get("answer") or "").strip()
            completions = list(item.get("completions") or [])
            if not completions and ollama_url and model_tag and prompt:
                completions = [_ollama_generate_text(ollama_url, model_tag, prompt)]
            if not completions:
                completions = [str(item.get("completion") or item.get("response") or "")]
            scored_group: List[Dict[str, Any]] = []
            for comp in completions:
                comp_s = str(comp)
                if expected:
                    exact = 1.0 if expected.lower() in comp_s.lower() else 0.0
                    overlap = len(set(expected.lower().split()) & set(comp_s.lower().split())) / max(
                        1, len(set(expected.lower().split()))
                    )
                    reward = round(0.7 * exact + 0.3 * overlap, 4)
                else:
                    words = len(comp_s.split())
                    reward = round(min(1.0, words / 32.0), 4) if words > 0 else 0.0
                scored_group.append({"completion": comp_s, "reward": reward})
            mean_reward = (
                round(sum(x["reward"] for x in scored_group) / len(scored_group), 4)
                if scored_group
                else 0.0
            )
            rollouts.append(
                {
                    "index": idx,
                    "id": item.get("id", f"rollout-{idx}"),
                    "meanReward": mean_reward,
                    "completions": scored_group,
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "grpo_rollout",
            "itemCount": len(rollouts),
            "rollouts": rollouts,
            "meanReward": round(
                sum(r["meanReward"] for r in rollouts) / max(1, len(rollouts)), 4
            ),
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(rollouts) / elapsed, 3),
        }

    if kind == "blind_audit_eval":
        graded: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            prompt = str(item.get("prompt") or "")
            response = str(item.get("response") or "")
            if not response and ollama_url and model_tag and prompt:
                response = _ollama_generate_text(ollama_url, model_tag, prompt)
            expected = str(item.get("expected") or item.get("reference") or "").strip()
            keywords = [str(k).strip().lower() for k in (item.get("keywords") or []) if str(k).strip()]
            score = 0.0
            reason = "no_reference"
            if expected:
                if expected.lower() in response.lower():
                    score = 1.0
                    reason = "exact_match"
                else:
                    exp_toks = set(re.findall(r"[a-z0-9_]+", expected.lower()))
                    resp_toks = set(re.findall(r"[a-z0-9_]+", response.lower()))
                    score = round(len(exp_toks & resp_toks) / max(1, len(exp_toks)), 4)
                    reason = "token_overlap"
            elif keywords:
                hits = sum(1 for kw in keywords if kw in response.lower())
                score = round(hits / len(keywords), 4)
                reason = "keyword_recall"
            elif response.strip():
                score = 1.0
                reason = "non_empty"
            graded.append(
                {
                    "index": idx,
                    "id": item.get("id", f"audit-{idx}"),
                    "score": score,
                    "reason": reason,
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        macro_score = round(sum(g["score"] for g in graded) / max(1, len(graded)), 4)
        return {
            "kind": "blind_audit_eval",
            "itemCount": len(graded),
            "macroScore": macro_score,
            "results": graded,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(graded) / elapsed, 3),
        }

    if kind == "dataset_scoring":
        scored: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if isinstance(item, Mapping):
                text = str(item.get("text") or "")
                if not text and isinstance(item.get("messages"), list):
                    text = "\n".join(str(m.get("content") or "") for m in item["messages"] if isinstance(m, Mapping))
                item_id = item.get("id", f"row-{idx}")
            else:
                text = str(item)
                item_id = f"row-{idx}"
            words = re.findall(r"\S+", text)
            uniq_ratio = len(set(w.lower() for w in words)) / max(1, len(words))
            len_score = min(1.0, len(words) / 40.0)
            quality = round(0.6 * len_score + 0.4 * uniq_ratio, 4) if words else 0.0
            scored.append(
                {
                    "index": idx,
                    "id": item_id,
                    "wordCount": len(words),
                    "qualityScore": quality,
                    "keep": quality >= float(payload.get("minQuality", 0.25)),
                }
            )
        elapsed = max(1e-4, time.monotonic() - t0)
        return {
            "kind": "dataset_scoring",
            "itemCount": len(scored),
            "keptCount": sum(1 for s in scored if s["keep"]),
            "scores": scored,
            "elapsedSec": round(elapsed, 4),
            "itemsPerSec": round(len(scored) / elapsed, 3),
        }

    raise ValueError(f"Unsupported Tier-3 eval_offload work unit kind: {kind!r}")


class PersistentClusterWorker:
    """Warm-model persistent cluster worker supporting Tier 1, Tier 2, and Tier 3."""

    def __init__(
        self,
        client: cc.ClusterControlClient,
        *,
        node_id: str,
        tier: str = cc.TRAINING_TIER_FULL_GPU,
        cfg: Optional[Mapping[str, Any]] = None,
        work_dir: Optional[Path] = None,
        base_model: Optional[str] = None,
        gguf_file: Optional[str] = None,
        lora_r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
        offload_layers: Any = None,
        offload_embedding: Optional[bool] = None,
        unsloth_tiled_mlp: Optional[bool] = None,
        batch_size: Optional[int] = None,
        grad_accum: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        sync_every_steps: int = 8,
        task_kinds: Optional[Sequence[str]] = None,
        local_ollama_url: Optional[str] = None,
        model_loader: Optional[Callable[..., Dict[str, Any]]] = None,
        round_runner: Optional[Callable[..., Dict[str, Any]]] = None,
        eval_executor: Optional[Callable[[Mapping[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.client = client
        self.node_id = str(node_id or socket.gethostname()).strip()
        self.tier = cc.normalize_training_tier(tier)
        self.cfg: Dict[str, Any] = dict(cfg or {})
        self.work_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="oflo_worker_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.base_model = base_model
        self.gguf_file = gguf_file
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.target_modules = list(target_modules) if target_modules else None
        self.offload_layers = offload_layers
        self.offload_embedding = offload_embedding
        self.unsloth_tiled_mlp = unsloth_tiled_mlp
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.max_seq_len = max_seq_len
        self.sync_every_steps = max(1, int(sync_every_steps))
        self.task_kinds = list(task_kinds) if task_kinds else list(DEFAULT_EVAL_TASK_KINDS)
        self.local_ollama_url = local_ollama_url

        self._model_loader = model_loader or train_lora.load_model_and_tokenizer
        self._round_runner = round_runner or train_lora.run_lora_round_in_process
        self._eval_executor = eval_executor or (
            lambda wu: execute_eval_workunit(wu, local_ollama_url=self.local_ollama_url)
        )

        self._loaded_bundle: Optional[Dict[str, Any]] = None
        self._loaded_signature: Optional[Tuple[Any, ...]] = None
        self.model_load_count: int = 0
        self.last_synced_checkpoint_round: int = 0

    def _report_phase(
        self,
        phase: str,
        *,
        worker_error: Optional[str] = None,
        throughput_metric: Optional[float] = None,
    ) -> None:
        self.client.report_worker_phase(
            phase,
            worker_error=worker_error,
            throughput_metric=throughput_metric,
        )

    def _resolve_round_hyperparams(self, round_spec: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        spec = dict(round_spec or {})
        eff_tier = cc.normalize_training_tier(spec.get("tier", self.tier), default=self.tier)
        eff_lora_r = int(spec.get("loraR", spec.get("lora_r", self.lora_r or self.cfg.get("lora_r", 16))))
        eff_lora_alpha = int(
            spec.get("loraAlpha", spec.get("lora_alpha", self.lora_alpha or self.cfg.get("lora_alpha", 16)))
        )
        raw_targets = spec.get("targetModules", spec.get("target_modules"))
        if isinstance(raw_targets, (list, tuple)) and raw_targets:
            eff_targets = [str(m) for m in raw_targets]
        elif self.target_modules:
            eff_targets = list(self.target_modules)
        else:
            eff_targets = list(self.cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]))

        eff_offload_layers = spec.get("offloadLayers", spec.get("offload_layers", self.offload_layers))
        eff_offload_emb = spec.get("offloadEmbedding", spec.get("offload_embedding", self.offload_embedding))
        eff_tiled_mlp = spec.get("unslothTiledMlp", spec.get("unsloth_tiled_mlp", self.unsloth_tiled_mlp))
        eff_bs = int(spec.get("batchSize", spec.get("batch_size", self.batch_size or self.cfg.get("batch_size", 1))))
        eff_ga = int(
            spec.get(
                "gradAccumSteps",
                spec.get("grad_accum_steps", self.grad_accum or self.cfg.get("gradient_accumulation_steps", 4)),
            )
        )
        eff_seq = int(spec.get("maxSeqLen", spec.get("max_seq_len", self.max_seq_len or self.cfg.get("max_seq_len", 1024))))
        eff_steps = int(spec.get("syncEverySteps", spec.get("sync_every_steps", self.sync_every_steps)))
        eff_base = spec.get("baseModel", spec.get("baseModelTag", self.base_model))
        eff_gguf = spec.get("ggufFile", self.gguf_file)
        return {
            "tier": eff_tier,
            "lora_r": eff_lora_r,
            "lora_alpha": eff_lora_alpha,
            "target_modules": eff_targets,
            "offload_layers": eff_offload_layers,
            "offload_embedding": eff_offload_emb,
            "unsloth_tiled_mlp": eff_tiled_mlp,
            "batch_size": eff_bs,
            "grad_accum": eff_ga,
            "max_seq_len": eff_seq,
            "sync_every_steps": max(1, eff_steps),
            "base_model": eff_base,
            "gguf_file": eff_gguf,
        }

    def _ensure_warm_model(self, hp: Mapping[str, Any]) -> Dict[str, Any]:
        sig = (
            str(hp.get("base_model") or self.cfg.get("local_gguf_shard1") or self.cfg.get("base_model") or ""),
            str(hp.get("gguf_file") or ""),
            str(hp["tier"]),
            int(hp["lora_r"]),
            int(hp["lora_alpha"]),
            tuple(sorted(str(m) for m in hp["target_modules"])),
            str(hp.get("offload_layers")),
        )
        if self._loaded_bundle is not None and self._loaded_signature == sig:
            return self._loaded_bundle

        if self._loaded_bundle is not None:
            log("Warm model signature changed; releasing previous base model before reload.")
            self.release_model()

        self._report_phase("syncing_model")
        log(
            f"Loading warm model ONCE for node={self.node_id} tier={hp['tier']} "
            f"lora_r={hp['lora_r']} lora_alpha={hp['lora_alpha']} "
            f"offload_layers={hp['offload_layers']!r}"
        )
        bundle = self._model_loader(
            self.cfg,
            override_base_model=hp.get("base_model"),
            override_gguf_file=hp.get("gguf_file"),
            tier=hp["tier"],
            offload_layers=hp.get("offload_layers"),
            offload_embedding=hp.get("offload_embedding"),
            unsloth_tiled_mlp=hp.get("unsloth_tiled_mlp"),
            lora_r=int(hp["lora_r"]),
            lora_alpha=int(hp["lora_alpha"]),
            target_modules=list(hp["target_modules"]),
            max_seq_len=int(hp["max_seq_len"]),
            batch_size=int(hp["batch_size"]),
            grad_accum=int(hp["grad_accum"]),
            attach_peft=True,
        )
        self._loaded_bundle = bundle
        self._loaded_signature = sig
        self.model_load_count += 1
        self._report_phase("ready")
        return bundle

    def release_model(self) -> None:
        self._loaded_bundle = None
        self._loaded_signature = None
        gc.collect()
        try:
            train_lora.cleanup_cuda_memory()
        except Exception:
            pass

    def _sync_previous_checkpoint(self, prev_round: int) -> Optional[Dict[str, Any]]:
        if prev_round <= 0 or prev_round <= self.last_synced_checkpoint_round:
            return None
        try:
            ckpt = self.client.download_checkpoint(prev_round)
            weights, _ = ct.deserialize_weights_payload(
                ckpt["bytes"],
                expected_sha256=ckpt["sha256"],
                fmt=ckpt.get("format") or "safetensors",
            )
            self.last_synced_checkpoint_round = prev_round
            return weights
        except cc.ClusterHttpError as exc:
            if exc.status == 404:
                return None
            raise

    def run_train_round(
        self,
        round_num: int,
        *,
        round_spec: Optional[Mapping[str, Any]] = None,
        sync_prev_checkpoint: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        delta_format: str = "safetensors",
    ) -> Dict[str, Any]:
        """Run a single DiLoCo training round on the warm model and upload the verified delta."""
        hp = self._resolve_round_hyperparams(round_spec)
        if hp["tier"] in (cc.TRAINING_TIER_EVAL_OFFLOAD, cc.TRAINING_TIER_SOLO_EXCLUDED):
            raise ValueError(f"run_train_round called on non-training tier={hp['tier']!r}")

        try:
            bundle = self._ensure_warm_model(hp)

            self._report_phase("pulling_shard")
            shard_file = self.work_dir / f"round_{int(round_num)}_{self.node_id}.jsonl"
            shard_info = self.client.download_shard(int(round_num), self.node_id, dest_path=shard_file)

            initial_weights: Optional[Dict[str, Any]] = None
            if sync_prev_checkpoint and int(round_num) > 1:
                initial_weights = self._sync_previous_checkpoint(int(round_num) - 1)

            self._report_phase("training")
            round_res = self._round_runner(
                model=bundle["model"],
                tokenizer=bundle["tokenizer"],
                cfg=self.cfg,
                dataset_path=shard_file,
                max_steps=int(hp["sync_every_steps"]),
                batch_size=int(hp["batch_size"]),
                grad_accum=int(hp["grad_accum"]),
                max_seq_len=int(hp["max_seq_len"]),
                lora_r=int(hp["lora_r"]),
                lora_alpha=int(hp["lora_alpha"]),
                target_modules=list(hp["target_modules"]),
                version=f"r{int(round_num)}_{self.node_id}",
                base_label=str(bundle.get("base_label") or ""),
                has_unsloth=bool(bundle.get("has_unsloth", False)),
                initial_weights=initial_weights,
                stop_check=stop_check,
                seed=3407 + int(round_num),
                update_dashboard_status=False,
            )

            weights = round_res.get("weights") or {}
            adapter_cfg = dict(round_res.get("adapterConfig") or {})
            assert_unified_lora_shape(
                adapter_cfg,
                expected_lora_r=int(hp["lora_r"]),
                expected_lora_alpha=int(hp["lora_alpha"]),
                expected_target_modules=hp["target_modules"],
                weights=weights,
            )

            self._report_phase("uploading_delta")
            raw_bytes, digest_hex, norm_fmt = ct.serialize_weights_payload(
                weights,
                adapter_config=adapter_cfg,
                fmt=delta_format,
                metadata={
                    "node_id": self.node_id,
                    "round": str(int(round_num)),
                    "tier": hp["tier"],
                },
            )
            steps_done = int(round_res.get("stepsCompleted") or hp["sync_every_steps"])
            sample_count = int(round_res.get("sampleCount") or shard_info.get("sampleCount") or 1)
            steps_per_sec = float(round_res.get("stepsPerSec") or 0.0)

            upload_resp = self.client.upload_delta(
                int(round_num),
                node_id=self.node_id,
                payload_bytes=raw_bytes,
                sample_count=sample_count,
                steps_completed=steps_done,
                steps_per_sec=steps_per_sec,
                fmt=norm_fmt,
                sha256_hex=digest_hex,
            )
            self._report_phase("ready", throughput_metric=steps_per_sec)
            try:
                shard_file.unlink(missing_ok=True)
            except Exception:
                pass
            return {
                "ok": True,
                "round": int(round_num),
                "nodeId": self.node_id,
                "tier": hp["tier"],
                "sampleCount": sample_count,
                "stepsCompleted": steps_done,
                "stepsPerSec": steps_per_sec,
                "sha256": digest_hex,
                "format": norm_fmt,
                "modelLoadCount": self.model_load_count,
                "uploadResponse": upload_resp,
                "adapterConfig": adapter_cfg,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in train round {round_num} (node={self.node_id}, tier={hp['tier']}): {err_msg}")
            self._report_phase("error", worker_error=err_msg)
            raise

    def run_eval_workunit_once(self) -> Optional[Dict[str, Any]]:
        """Claim, execute, and complete a single Tier-3 `eval_offload` work unit."""
        self._report_phase("eval_offload")
        wu = self.client.claim_workunit(
            self.node_id,
            task_kinds=self.task_kinds,
            capabilities={"tier": cc.TRAINING_TIER_EVAL_OFFLOAD, "taskKinds": self.task_kinds},
        )
        if not wu:
            return None
        wu_id = str(wu.get("id") or wu.get("workUnitId") or "").strip()
        if not wu_id:
            raise ValueError(f"Claimed work unit missing id: {wu!r}")
        try:
            res = self._eval_executor(wu)
            throughput = float(res.get("itemsPerSec") or 0.0)
            self._report_phase("eval_offload", throughput_metric=throughput)
            comp = self.client.complete_workunit(
                wu_id,
                node_id=self.node_id,
                ok=True,
                result=res,
                metrics={
                    "itemsPerSec": throughput,
                    "elapsedSec": float(res.get("elapsedSec") or 0.0),
                    "itemCount": int(res.get("itemCount") or 0),
                },
            )
            return {
                "ok": True,
                "workUnitId": wu_id,
                "kind": wu.get("kind") or wu.get("taskKind"),
                "result": res,
                "completeResponse": comp,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in eval_offload work unit {wu_id}: {err_msg}")
            self._report_phase("error", worker_error=err_msg)
            try:
                self.client.complete_workunit(
                    wu_id,
                    node_id=self.node_id,
                    ok=False,
                    error=err_msg,
                )
            except Exception:
                pass
            raise

    def run_loop(
        self,
        *,
        start_round: int = 1,
        max_rounds: int = 0,
        poll_interval_sec: float = 1.0,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """Persistent loop for Tier 1/2 warm training or Tier 3 eval_offload."""
        results: List[Dict[str, Any]] = []
        completed = 0
        cur_round = max(1, int(start_round))
        self._report_phase("probing")
        try:
            while True:
                if stop_check is not None and stop_check():
                    break
                if max_rounds > 0 and completed >= max_rounds:
                    break

                if self.tier == cc.TRAINING_TIER_EVAL_OFFLOAD:
                    wu_res = self.run_eval_workunit_once()
                    if wu_res is None:
                        time.sleep(max(0.05, float(poll_interval_sec)))
                        continue
                    results.append(wu_res)
                    completed += 1
                    continue

                try:
                    r_res = self.run_train_round(cur_round, stop_check=stop_check)
                    results.append(r_res)
                    completed += 1
                    cur_round += 1
                except cc.ClusterHttpError as exc:
                    if exc.status in (404, 409):
                        # Next round shard not published yet — stay warm and poll gently.
                        self._report_phase("ready")
                        time.sleep(max(0.1, float(poll_interval_sec)))
                        continue
                    raise
        finally:
            self._report_phase("draining")
            self.release_model()
            self._report_phase("idle")
        return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Persistent warm-model Oflo Cluster Worker Runner (Tier 1 FullGpu / Tier 2 Unsloth CpuOffload / Tier 3 EvalOffload)."
    )
    p.add_argument("--coordinator-url", default=None, help="Coordinator :11438 URL (env OFLO_CLUSTER_COORDINATOR_URL)")
    p.add_argument("--token", default=None, help="Bearer token (env OFLO_CLUSTER_TOKEN)")
    p.add_argument("--local-agent-url", default=None, help="Local worker :11438 URL for phase reports")
    p.add_argument("--node-id", default=socket.gethostname(), help="Stable cluster nodeId")
    p.add_argument("--session-id", default=None, help="Cluster training sessionId (passed by Rust worker_agent)")
    p.add_argument("--tier", default="full_gpu", choices=list(cc.TRAINING_TIERS), help="Assigned training tier")
    p.add_argument("--eval-offload", action="store_true", help="Shorthand for --tier eval_offload (used by Rust worker_agent)")
    p.add_argument("--config", default=None, help="Optional path to training config.json")
    p.add_argument("--work-dir", "--workspace", dest="work_dir", default=None, help="Scratch/workspace directory for shards/checkpoints")
    p.add_argument("--base-model", default=None, help="Base model path (.gguf or HF id)")
    p.add_argument("--gguf-file", default=None, help="Optional GGUF filename inside HF repo")
    p.add_argument("--lora-r", type=int, default=None, help="Unified LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=None, help="Unified LoRA alpha")
    p.add_argument("--target-modules", default=None, help="Comma-separated unified target modules")
    p.add_argument("--offload-layers", default=None, help="Tier-2 Unsloth offload_layers (int or 'auto')")
    p.add_argument("--offload-embedding", dest="offload_embedding", action="store_true", default=None)
    p.add_argument("--no-offload-embedding", dest="offload_embedding", action="store_false")
    p.add_argument("--unsloth-tiled-mlp", dest="unsloth_tiled_mlp", action="store_true", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--sync-every-steps", type=int, default=8)
    p.add_argument("--start-round", "--round", dest="start_round", type=int, default=1)
    p.add_argument("--max-rounds", type=int, default=0, help="0 = persistent until stopped")
    p.add_argument("--task-kinds", default=None, help="Comma-separated Tier-3 work unit kinds")
    p.add_argument("--ollama-url", default=None, help="Optional local Ollama URL for Tier-3 eval_offload")
    p.add_argument("--poll-interval-sec", type=float, default=1.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg: Dict[str, Any] = {}
    if args.config and Path(args.config).is_file():
        cfg = train_lora.load_config(Path(args.config))

    offload_layers: Any = args.offload_layers
    if isinstance(offload_layers, str) and offload_layers.strip().isdigit():
        offload_layers = int(offload_layers.strip())

    target_modules = (
        [m.strip() for m in args.target_modules.split(",") if m.strip()]
        if args.target_modules
        else None
    )
    task_kinds = (
        [k.strip() for k in args.task_kinds.split(",") if k.strip()]
        if args.task_kinds
        else None
    )

    client = cc.ClusterControlClient(
        coordinator_url=args.coordinator_url,
        auth_token=args.token,
        local_worker_url=args.local_agent_url,
    )
    effective_tier = cc.TRAINING_TIER_EVAL_OFFLOAD if getattr(args, "eval_offload", False) else args.tier
    worker = PersistentClusterWorker(
        client,
        node_id=args.node_id,
        tier=effective_tier,
        cfg=cfg,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        base_model=args.base_model,
        gguf_file=args.gguf_file,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        offload_layers=offload_layers,
        offload_embedding=args.offload_embedding,
        unsloth_tiled_mlp=args.unsloth_tiled_mlp,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        sync_every_steps=args.sync_every_steps,
        task_kinds=task_kinds,
        local_ollama_url=args.ollama_url,
    )
    worker.run_loop(
        start_round=args.start_round,
        max_rounds=args.max_rounds,
        poll_interval_sec=args.poll_interval_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

