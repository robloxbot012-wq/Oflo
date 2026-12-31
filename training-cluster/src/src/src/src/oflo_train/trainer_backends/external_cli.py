"""External CLI TrainerBackend adapters for LLaMA-Factory, Axolotl, and TorchTune.

Executes local ``H_sync``-step inner rounds via each framework's native CLI
without monkey-patching framework internals, reads the emitted standard PEFT
``adapter_model.safetensors``, computes exact parameter deltas
``delta = theta_after - theta_before``, and feeds them into ``WeightedDiLoCo``
for cross-node outer Nesterov synchronization.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file, save_file

from oflo_train.export import canonicalize_peft_key
from oflo_train.schemas import TrainerBackendName
from oflo_train.trainer_backends.base import (
    TrainerBackend,
    TrainerBackendCapabilities,
    TrainerRoundConfig,
    TrainerRoundResult,
)


def _dump_simple_yaml(obj: Any, indent: int = 0) -> str:
    """Zero-dependency deterministic YAML serializer for framework configs."""
    pad = " " * indent
    if isinstance(obj, dict):
        lines: List[str] = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:")
                lines.append(_dump_simple_yaml(v, indent + 2))
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        lines = []
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}-")
                lines.append(_dump_simple_yaml(item, indent + 2))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_yaml_scalar(obj)}"


def _yaml_scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return json.dumps(str(v))


def _write_adapter_checkpoint(
    adapter_dir: Path,
    state_dict: Mapping[str, torch.Tensor],
    config: TrainerRoundConfig,
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    clean = {
        (canonicalize_peft_key(k) or k): v.detach().cpu().contiguous()
        for k, v in state_dict.items()
    }
    save_file(clean, str(adapter_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(config.lora_r),
        "lora_alpha": float(config.lora_alpha),
        "use_rslora": bool(config.use_rslora),
        "target_modules": list(config.lora_target_modules),
        "bias": "none",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    return adapter_dir


def _read_canonical_adapter(adapter_dir: Path) -> Dict[str, torch.Tensor]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(
            f"External trainer did not produce expected PEFT file: {st_path}"
        )
    raw = load_file(str(st_path))
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        ck = canonicalize_peft_key(k) or k
        out[ck] = v.detach().cpu().contiguous()
    return out


class ExternalCliTrainerBackend(TrainerBackend):
    """Base adapter for external open-source CLI trainers synced via Weighted DiLoCo."""

    cli_binary: str = ""

    def __init__(
        self,
        *,
        subprocess_runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        self._subprocess_runner = subprocess_runner

    def is_available(self) -> Tuple[bool, str]:
        path = shutil.which(self.cli_binary)
        if path:
            return True, f"{self.cli_binary} ({path})"
        return False, f"CLI binary {self.cli_binary!r} not found on PATH."

    def build_yaml_dict(
        self,
        config: TrainerRoundConfig,
        adapter_in_dir: Optional[Path],
        adapter_out_dir: Path,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def build_command(self, config_path: Path) -> List[str]:
        raise NotImplementedError

    def generate_config(
        self,
        config: TrainerRoundConfig,
        round_dir: Path,
        adapter_in_dir: Optional[Path],
        adapter_out_dir: Path,
    ) -> Path:
        round_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict = self.build_yaml_dict(config, adapter_in_dir, adapter_out_dir)
        cfg_path = round_dir / f"{self.name}_round_{config.round_index}.yaml"
        cfg_path.write_text(_dump_simple_yaml(cfg_dict) + "\n", encoding="utf-8")
        return cfg_path

    def run_round(
        self,
        config: TrainerRoundConfig,
        *,
        initial_adapter_state: Optional[Mapping[str, torch.Tensor]] = None,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[Any] = None,
        batches: Optional[Sequence[Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> TrainerRoundResult:
        self.validate_plan(config.workload, config.parallelism_mode, config.device_backend)

        round_dir = Path(config.output_dir) / f"{self.name}_round_{config.round_index}"
        adapter_in_dir: Optional[Path] = None
        before_canon: Dict[str, torch.Tensor] = {}
        if initial_adapter_state is not None:
            adapter_in_dir = round_dir / "adapter_in"
            _write_adapter_checkpoint(adapter_in_dir, initial_adapter_state, config)
            before_canon = {
                (canonicalize_peft_key(k) or k): v.detach().cpu().float()
                for k, v in initial_adapter_state.items()
            }

        adapter_out_dir = round_dir / "adapter_out"
        adapter_out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.generate_config(config, round_dir, adapter_in_dir, adapter_out_dir)
        cmd = self.build_command(cfg_path)

        runner = config.extra.get("subprocess_runner") or self._subprocess_runner or subprocess.run
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
            raise RuntimeError(
                f"{self.name} CLI round {config.round_index} failed (rc={proc.returncode}): {detail[:400]}"
            )

        after_state = _read_canonical_adapter(adapter_out_dir)
        if before_canon:
            deltas = {
                k: (after_state[k].float() - before_canon[k])
                for k in after_state
                if k in before_canon
            }
        else:
            deltas = {k: v.float().clone() for k, v in after_state.items()}

        metrics_file = adapter_out_dir / "trainer_state.json"
        loss_val = 0.0
        if metrics_file.is_file():
            try:
                st = json.loads(metrics_file.read_text(encoding="utf-8-sig"))
                hist = st.get("log_history") or []
                for entry in reversed(hist):
                    if "loss" in entry:
                        loss_val = float(entry["loss"])
                        break
            except Exception:
                pass

        return TrainerRoundResult(
            backend_name=self.name,
            steps_completed=int(config.steps),
            loss=loss_val,
            tokens_processed=int(config.steps * config.micro_batch_size * config.grad_accum_steps * config.max_seq_len),
            adapter_dir=adapter_out_dir,
            adapter_state_dict=after_state,
            delta_state_dict=deltas,
            command_executed=cmd,
            config_path=cfg_path,
        )


class LlamaFactoryBackend(ExternalCliTrainerBackend):
    """LLaMA-Factory CLI adapter syncing standard PEFT deltas through Weighted DiLoCo."""

    name: TrainerBackendName = "llama_factory"
    cli_binary = "llamafactory-cli"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="llama_factory",
            workloads=frozenset({"sft", "dpo"}),
            parallelism_modes=frozenset({"solo", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm", "xpu", "mps", "cpu"}),
            requires_external_cli=True,
            description="LLaMA-Factory CLI trainer synced across nodes via Weighted DiLoCo PEFT deltas.",
        )

    def build_yaml_dict(
        self,
        config: TrainerRoundConfig,
        adapter_in_dir: Optional[Path],
        adapter_out_dir: Path,
    ) -> Dict[str, Any]:
        stage = "dpo" if config.workload == "dpo" else "sft"
        d: Dict[str, Any] = {
            "model_name_or_path": config.model_id_or_path,
            "stage": stage,
            "do_train": True,
            "finetuning_type": "lora",
            "lora_rank": int(config.lora_r),
            "lora_alpha": float(config.lora_alpha),
            "use_rslora": bool(config.use_rslora),
            "lora_target": ",".join(config.lora_target_modules),
            "dataset": config.dataset_path,
            "cutoff_len": int(config.max_seq_len),
            "per_device_train_batch_size": int(config.micro_batch_size),
            "gradient_accumulation_steps": int(config.grad_accum_steps),
            "learning_rate": float(config.learning_rate),
            "max_steps": int(config.steps),
            "output_dir": str(adapter_out_dir),
            "overwrite_output_dir": True,
            "save_only_model": True,
        }
        if stage == "dpo":
            d["pref_beta"] = float(config.dpo_beta)
        if adapter_in_dir is not None:
            d["adapter_name_or_path"] = str(adapter_in_dir)
        return d

    def build_command(self, config_path: Path) -> List[str]:
        return [self.cli_binary, "train", str(config_path)]


class AxolotlBackend(ExternalCliTrainerBackend):
    """Axolotl CLI adapter syncing standard PEFT deltas through Weighted DiLoCo."""

    name: TrainerBackendName = "axolotl"
    cli_binary = "accelerate"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="axolotl",
            workloads=frozenset({"sft", "dpo", "grpo"}),
            parallelism_modes=frozenset({"solo", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm", "cpu"}),
            requires_external_cli=True,
            description="Axolotl CLI trainer synced across nodes via Weighted DiLoCo PEFT deltas.",
        )

    def build_yaml_dict(
        self,
        config: TrainerRoundConfig,
        adapter_in_dir: Optional[Path],
        adapter_out_dir: Path,
    ) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "base_model": config.model_id_or_path,
            "adapter": "lora",
            "lora_r": int(config.lora_r),
            "lora_alpha": float(config.lora_alpha),
            "peft_use_rslora": bool(config.use_rslora),
            "lora_target_modules": list(config.lora_target_modules),
            "datasets": [{"path": config.dataset_path, "type": "alpaca"}],
            "sequence_len": int(config.max_seq_len),
            "micro_batch_size": int(config.micro_batch_size),
            "gradient_accumulation_steps": int(config.grad_accum_steps),
            "learning_rate": float(config.learning_rate),
            "max_steps": int(config.steps),
            "output_dir": str(adapter_out_dir),
        }
        if config.workload in ("dpo", "grpo"):
            d["rl"] = config.workload
        if adapter_in_dir is not None:
            d["lora_model_dir"] = str(adapter_in_dir)
        return d

    def build_command(self, config_path: Path) -> List[str]:
        return [self.cli_binary, "launch", "-m", "axolotl.cli.train", str(config_path)]


class TorchTuneBackend(ExternalCliTrainerBackend):
    """TorchTune CLI adapter syncing standard PEFT deltas through Weighted DiLoCo."""

    name: TrainerBackendName = "torchtune"
    cli_binary = "tune"

    def capabilities(self) -> TrainerBackendCapabilities:
        return TrainerBackendCapabilities(
            name="torchtune",
            workloads=frozenset({"sft", "dpo"}),
            parallelism_modes=frozenset({"solo", "weighted_diloco"}),
            device_backends=frozenset({"cuda", "rocm", "xpu", "mps", "cpu"}),
            requires_external_cli=True,
            description="PyTorch TorchTune CLI trainer synced across nodes via Weighted DiLoCo PEFT deltas.",
        )

    def build_yaml_dict(
        self,
        config: TrainerRoundConfig,
        adapter_in_dir: Optional[Path],
        adapter_out_dir: Path,
    ) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "model_path": config.model_id_or_path,
            "dataset_path": config.dataset_path,
            "output_dir": str(adapter_out_dir),
            "max_steps_per_epoch": int(config.steps),
            "epochs": 1,
            "batch_size": int(config.micro_batch_size),
            "gradient_accumulation_steps": int(config.grad_accum_steps),
            "max_seq_len": int(config.max_seq_len),
            "optimizer": {"lr": float(config.learning_rate)},
            "lora_rank": int(config.lora_r),
            "lora_alpha": float(config.lora_alpha),
            "save_adapter_weights_only": True,
        }
        if adapter_in_dir is not None:
            d["resume_from_checkpoint"] = True
            d["adapter_checkpoint"] = str(adapter_in_dir / "adapter_model.safetensors")
        return d

    def build_command(self, config_path: Path) -> List[str]:
        recipe = "lora_dpo_single_device" if "dpo" in config_path.name else "lora_finetune_single_device"
        return [self.cli_binary, "run", recipe, "--config", str(config_path)]


def sync_external_cli_diloco_round(
    backend: ExternalCliTrainerBackend,
    worker_configs: Sequence[TrainerRoundConfig],
    global_adapter_state: Mapping[str, torch.Tensor],
    worker_weights: Sequence[float],
    *,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    momentum_buf: Optional[Dict[str, torch.Tensor]] = None,
    error_feedback: Optional[List[Dict[str, torch.Tensor]]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[TrainerRoundResult]]:
    """Run one Equal-H_sync Weighted DiLoCo outer round over an external CLI backend.

    Applies local error-feedback residual ``e_i`` + token/throughput-weighted
    outer Nesterov momentum merge directly on canonical PEFT deltas.
    """
    if len(worker_configs) != len(worker_weights) or not worker_configs:
        raise ValueError("worker_configs and worker_weights must be non-empty and equal length")

    w_sum = sum(float(w) for w in worker_weights)
    norm_w = [float(w) / w_sum for w in worker_weights]
    results: List[TrainerRoundResult] = []
    ef = error_feedback if error_feedback is not None else [{} for _ in worker_configs]
    mom = dict(momentum_buf) if momentum_buf is not None else {}

    for cfg in worker_configs:
        results.append(backend.run_round(cfg, initial_adapter_state=global_adapter_state))

    # Aggregate weighted pseudo-gradient delta_global = sum_i w_i * (delta_i + e_i)
    keys = list(global_adapter_state.keys())
    weighted_delta: Dict[str, torch.Tensor] = {}
    for k in keys:
        ck = canonicalize_peft_key(k) or k
        acc = torch.zeros_like(global_adapter_state[k], dtype=torch.float32)
        for i, res in enumerate(results):
            d_map = res.delta_state_dict or {}
            raw_d = d_map.get(ck, d_map.get(k))
            if raw_d is None:
                continue
            prev_e = ef[i].get(ck)
            eff_d = raw_d.float() + (prev_e.float() if prev_e is not None else 0.0)
            # Clear consumed error feedback residual (in lossless FP32 sync residual is 0)
            ef[i][ck] = torch.zeros_like(eff_d)
            acc = acc + norm_w[i] * eff_d
        weighted_delta[ck] = acc

    # FP32 outer Nesterov momentum update:
    #   v_{t+1} = mu * v_t + g_t
    #   theta_{t+1} = theta_t + outer_lr * (mu * v_{t+1} + g_t)
    next_global: Dict[str, torch.Tensor] = {}
    for k in keys:
        ck = canonicalize_peft_key(k) or k
        g = weighted_delta[ck]
        v_prev = mom.get(ck, torch.zeros_like(g))
        v_new = float(outer_momentum) * v_prev + g
        mom[ck] = v_new
        step = float(outer_lr) * (float(outer_momentum) * v_new + g)
        next_global[ck] = (global_adapter_state[k].float() + step).to(global_adapter_state[k].dtype)

    return next_global, mom, ef, results


def run_external_cli_with_diloco_engine(
    backend: ExternalCliTrainerBackend,
    config: TrainerRoundConfig,
    diloco_engine: Any,
    anchor_adapter_state: Mapping[str, torch.Tensor],
) -> Tuple[Any, TrainerRoundResult]:
    """Execute one external-CLI inner round and sync PEFT deltas via ``WeightedDiLoCoEngine.run_external_round``."""
    round_res = backend.run_round(config, initial_adapter_state=anchor_adapter_state)
    updated = round_res.adapter_state_dict or {}
    sync_res = diloco_engine.run_external_round(
        round_idx=int(config.round_index),
        anchor_state_dict=anchor_adapter_state,
        updated_state_dict=updated,
        local_tokens=max(1, int(round_res.tokens_processed)),
    )
    return sync_res, round_res

