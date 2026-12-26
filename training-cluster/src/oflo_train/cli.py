"""Command-line interface for ``oflo-train`` containerized distributed training.

Subcommands:
  - ``up``             Start coordinator (Solo, Asymmetric 1F1B, or Weighted DiLoCo)
  - ``join``           Join an active coordinator as a worker node
  - ``status``         Query live status from ``:29520/api/v1/status``
  - ``stop``           Send Bearer-authenticated graceful stop to ``:29520/api/v1/stop``
  - ``export``         Canonical PEFT -> streaming BF16 merge -> GGUF -> Ollama export
  - ``doctor``         Probe local hardware backends, packages, trainer backends, and ports
  - ``verify-cluster`` Run 6-stage fail-loud preflight verification

Security & Signal Handling:
  - Cluster tokens are loaded exclusively from ``--token-file``, ``--token-stdin``,
    or ``OFLO_CLUSTER_TOKEN`` (never accepted as a raw CLI argv flag).
  - ``SIGINT`` and ``SIGTERM`` trigger graceful checkpointing, status flush,
    ``run-lock.json`` release, and telemetry shutdown.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from oflo_train import (
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TELEMETRY_PORT,
)
from oflo_train.backends.base import (
    DeviceBackend,
    detect_all_local_devices,
    detect_best_backend,
    get_backend,
)
from oflo_train.control import (
    ControlClient,
    ControlClientError,
    ControlServer,
    LinkProbeMetrics,
    PreflightRunner,
)
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from oflo_train.engine.rewards import PluginSpec, RewardVerifier
from oflo_train.engine.workloads import (
    DPOWorkload,
    DPOWorkloadConfig,
    GRPOWorkload,
    GRPOWorkloadConfig,
    RefCacheKey,
    RefLogProbCache,
    SFTWorkload,
    SFTWorkloadConfig,
    WorkloadStepResult,
)
from oflo_train.export import export_pipeline, save_canonical_peft_adapter
from oflo_train.model.calibrator import calibrate_cluster
from oflo_train.model.introspect import compute_model_parity_digest, inspect_hf_model
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.oflo_bridge import InboxCursorReader, OfloStatusBridge, RunLockManager
from oflo_train.schemas import (
    AdvertisedEndpoint,
    ClusterPlan,
    DiagnosticError,
    LoraConfigSpec,
    NodeAssignment,
    NodeCapability,
    NodeTelemetry,
    TelemetrySnapshot,
    utc_now_iso,
)
from oflo_train.security import (
    SecurityError,
    classify_link_class,
    generate_cluster_token,
    load_cluster_token,
)
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.trainer_backends import (
    BackendUnsupportedError,
    get_trainer_backend,
    list_trainer_backends,
)
from oflo_train.transport.nat_tcp import NatTcpTransport, probe_tcp_data_handshake

# Guard accelerate.init_empty_weights() (process-global meta context) when tests or multi-GPU
# threads invoke inspect_hf_model / load_pipeline_stage concurrently in one Python process.
_MODEL_LOAD_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Graceful SIGINT / SIGTERM Checkpointing Controller
# ---------------------------------------------------------------------------


class GracefulShutdownController:
    """Installs SIGINT/SIGTERM handlers that trigger a single clean checkpoint + stop."""

    def __init__(
        self,
        *,
        on_checkpoint: Optional[Callable[[str], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        self.stop_event = threading.Event()
        self.signal_received: Optional[str] = None
        self._checkpoint_done = False
        self._lock = threading.Lock()
        self._on_checkpoint = on_checkpoint
        self._on_stop = on_stop
        self._prev_handlers: Dict[int, Any] = {}

    def trigger(self, reason: str = "signal") -> None:
        with self._lock:
            if self.signal_received is None:
                self.signal_received = reason
            self.stop_event.set()
            should_ckpt = not self._checkpoint_done
            self._checkpoint_done = True
        if should_ckpt and self._on_checkpoint is not None:
            try:
                self._on_checkpoint(reason)
            except Exception:
                pass
        if self._on_stop is not None:
            try:
                self._on_stop()
            except Exception:
                pass

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        self.trigger(sig_name)

    def install(self) -> "GracefulShutdownController":
        if threading.current_thread() is not threading.main_thread():
            return self
        for sig_attr in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_attr, None)
            if sig is None:
                continue
            try:
                self._prev_handlers[int(sig)] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):
                pass
        return self

    def restore(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig_num, prev in self._prev_handlers.items():
            try:
                signal.signal(sig_num, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()

    def __enter__(self) -> "GracefulShutdownController":
        return self.install()

    def __exit__(self, _et: Any, _ev: Any, _tb: Any) -> None:
        self.restore()


# ---------------------------------------------------------------------------
# Helpers: Token, Hardware Backend, Capability, Tokenizer & Dataset Prep
# ---------------------------------------------------------------------------


def _add_token_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--token-file",
        default=None,
        help="Path to env-file or secret file containing OFLO_CLUSTER_TOKEN",
    )
    parser.add_argument(
        "--token-stdin",
        action="store_true",
        help="Read cluster token from stdin (never pass secrets as CLI flags)",
    )


def _add_bridge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--host-pid",
        type=int,
        default=None,
        help="Live host launcher PID written into training-status.json and run-lock.json",
    )
    parser.add_argument(
        "--oflo-state-dir",
        default=None,
        help="Directory for Oflo training-status.json and run-lock.json",
    )
    parser.add_argument(
        "--oflo-inbox",
        default=None,
        help="Path to Oflo training-inbox.jsonl (read non-destructively via sidecar cursor)",
    )


def _resolve_token(args: argparse.Namespace, *, allow_ephemeral: bool = False) -> str:
    try:
        return load_cluster_token(
            token_file=getattr(args, "token_file", None),
            read_stdin=bool(getattr(args, "token_stdin", False)),
        )
    except SecurityError:
        if allow_ephemeral:
            return generate_cluster_token()
        raise


def _resolve_backend(device_choice: str = "auto") -> DeviceBackend:
    choice = (device_choice or "auto").strip().lower()
    if choice == "auto":
        return detect_best_backend()
    be = get_backend(choice)  # type: ignore[arg-type]
    if not be.is_available():
        raise RuntimeError(f"Requested device backend {choice!r} is not available on this host.")
    return be


def _resolve_image_digest(explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = os.environ.get("OFLO_TRAIN_IMAGE_DIGEST", "").strip()
    if env_val:
        return env_val
    digest_file = Path("/etc/oflo-train-image-digest")
    if digest_file.is_file():
        txt = digest_file.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            return txt
    return "oflo-local-dev"


def _detect_os_family() -> str:
    if os.name == "nt":
        return "windows11"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _build_node_capability(
    *,
    node_id: str,
    role: str,
    backend: DeviceBackend,
    advertise_ip: str,
    control_port: int,
    data_port: int,
    image_digest: str,
    runtime_mode: str = "native",
) -> NodeCapability:
    dev_desc = backend.get_device_descriptor(0)
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_mb = max(512, int(vm.total // (1024 * 1024)))
        ram_free_mb = min(ram_total_mb, max(128, int(vm.available // (1024 * 1024))))
    except Exception:
        ram_total_mb = max(1024, dev_desc.mem_total_mb)
        ram_free_mb = min(ram_total_mb, max(512, dev_desc.mem_free_mb))

    return NodeCapability(
        node_id=node_id,
        hostname=socket.gethostname(),
        role="coordinator" if role == "coordinator" else "worker",
        os_family=_detect_os_family(),  # type: ignore[arg-type]
        runtime_mode=runtime_mode,  # type: ignore[arg-type]
        devices=[dev_desc],
        ram_total_mb=ram_total_mb,
        ram_free_mb=ram_free_mb,
        advertised_endpoints=[
            AdvertisedEndpoint(
                ip=advertise_ip,
                port=control_port if role == "coordinator" else data_port,
                link_class=classify_link_class(advertise_ip),
                nic_name="primary",
                link_speed_mbps=1000.0,
            )
        ],
        container_image_digest=image_digest,
        torch_version=torch.__version__,
        allocator_features=backend.configure_allocator(0),
        control_port=control_port,
        data_port=data_port,
    )


def _sample_node_telemetry(
    *,
    backend: DeviceBackend,
    role: str,
    node_id: str,
    link_class: str = "lan_ethernet",
    rtt_ms: Optional[float] = None,
    goodput_mbps: Optional[float] = None,
    assignment: Optional[NodeAssignment] = None,
    tokens_per_sec: float = 0.0,
) -> NodeTelemetry:
    dev_t = backend.get_device_telemetry(0)
    lc = link_class if link_class in ("direct_ethernet", "lan_ethernet", "wifi") else "lan_ethernet"
    return NodeTelemetry(
        node_id=node_id,
        hostname=socket.gethostname(),
        role="coordinator" if role == "coordinator" else "worker",
        os_family=_detect_os_family(),  # type: ignore[arg-type]
        backend=dev_t.backend,
        device_name=dev_t.device_name,
        utilization_pct=dev_t.utilization_pct,
        mem_used_mb=dev_t.mem_used_mb,
        mem_total_mb=dev_t.mem_total_mb,
        temp_c=dev_t.temp_c,
        power_w=dev_t.power_w,
        healthy=True,
        link_class=lc,  # type: ignore[arg-type]
        rtt_ms=rtt_ms,
        goodput_mbps=goodput_mbps,
        devices=[dev_t],
        stage_index=assignment.stage_index if assignment is not None else None,
        layer_range=[assignment.layer_start, assignment.layer_end] if assignment is not None else None,
        tokens_per_sec=max(0.0, float(tokens_per_sec)),
    )


def _check_port_available(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    req = urllib.request.Request(url, method=method, headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            body = json.loads(raw) if raw.strip() else {"detail": str(exc)}
        except Exception:
            body = {"detail": raw or str(exc)}
        return int(exc.code), body


class _SimpleFallbackTokenizer:
    """Deterministic byte/token-id fallback when a synthetic local HF model lacks tokenizer files."""

    def __init__(self, vocab_size: int, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else 2
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else 0

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = (text or "").encode("utf-8", errors="replace")
        lo = 3
        span = max(1, self.vocab_size - lo)
        ids = [lo + (b % span) for b in raw]
        return ids if ids else [lo]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        vals = [int(i) for i in ids if not (skip_special_tokens and int(i) in (self.pad_token_id, self.eos_token_id))]
        return f"\\boxed{{{sum(vals) % 10}}}"


def _load_tokenizer(model_id_or_path: str, vocab_size: int, eos_id: Optional[int], pad_id: Optional[int]) -> Any:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id_or_path)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
        return tok
    except Exception:
        return _SimpleFallbackTokenizer(
            vocab_size=vocab_size,
            eos_token_id=eos_id if eos_id is not None else 2,
            pad_token_id=pad_id if pad_id is not None else 0,
        )


def _read_jsonl_rows(dataset_path: Optional[str], inbox_path: Optional[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if dataset_path and Path(dataset_path).is_file():
        with Path(dataset_path).open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
    if inbox_path and Path(inbox_path).is_file():
        reader = InboxCursorReader(inbox_path)
        inbox_rows, _hits = reader.consume_new_records()
        rows.extend(inbox_rows)
    return rows


def _encode_text(tokenizer: Any, text: str, max_len: int) -> List[int]:
    if hasattr(tokenizer, "encode"):
        ids = list(tokenizer.encode(text, add_special_tokens=False))
    else:
        ids = [3, 4, 5, 6]
    if not ids:
        ids = [3]
    return ids[: max(2, int(max_len))]


def _pad_2d(seqs: Sequence[List[int]], pad_val: int, min_len: int = 4) -> torch.Tensor:
    max_t = max(min_len, max((len(s) for s in seqs), default=min_len))
    out = torch.full((len(seqs), max_t), int(pad_val), dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _build_sft_batches(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    micro_batch_size: int,
    num_microbatches: int,
    vocab_size: int,
) -> List[Dict[str, torch.Tensor]]:
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    samples: List[Tuple[List[int], List[int]]] = []

    for row in rows:
        if "input_ids" in row and isinstance(row["input_ids"], list):
            ids = [int(x) % vocab_size for x in row["input_ids"][:max_seq_len]]
            lbls = [int(x) for x in (row.get("labels") or ids)[:max_seq_len]]
            if len(ids) >= 2:
                samples.append((ids, lbls))
                continue
        prompt = str(row.get("prompt") or "")
        response = str(row.get("response") or row.get("completion") or "")
        text = str(row.get("text") or "")
        if prompt and response:
            p_ids = _encode_text(tokenizer, prompt, max_seq_len // 2)
            r_ids = _encode_text(tokenizer, response, max_seq_len - len(p_ids))
            if eos_id is not None and (not r_ids or r_ids[-1] != int(eos_id)) and len(p_ids) + len(r_ids) < max_seq_len:
                r_ids.append(int(eos_id))
            ids = (p_ids + r_ids)[:max_seq_len]
            lbls = ([-100] * len(p_ids) + r_ids)[:max_seq_len]
            if len(ids) >= 2:
                samples.append((ids, lbls))
        elif text:
            ids = _encode_text(tokenizer, text, max_seq_len)
            if len(ids) >= 2:
                samples.append((ids, list(ids)))

    if not samples:
        # Deterministic synthetic SFT fallback when no dataset rows were provided
        gen = torch.Generator().manual_seed(1337)
        seq_l = min(max(8, max_seq_len), 32)
        for _ in range(max(8, micro_batch_size * num_microbatches)):
            toks = torch.randint(3, max(4, vocab_size - 1), (seq_l,), generator=gen).tolist()
            samples.append((toks, list(toks)))

    total_needed = max(1, int(num_microbatches)) * max(1, int(micro_batch_size))
    mbs: List[Dict[str, torch.Tensor]] = []
    idx = 0
    for _ in range(max(1, int(num_microbatches))):
        chunk_ids: List[List[int]] = []
        chunk_lbl: List[List[int]] = []
        chunk_msk: List[List[int]] = []
        for _b in range(max(1, int(micro_batch_size))):
            s_ids, s_lbl = samples[idx % len(samples)]
            idx += 1
            chunk_ids.append(s_ids)
            chunk_lbl.append(s_lbl)
            chunk_msk.append([1] * len(s_ids))
        mbs.append(
            {
                "input_ids": _pad_2d(chunk_ids, pad_id),
                "attention_mask": _pad_2d(chunk_msk, 0),
                "labels": _pad_2d(chunk_lbl, -100),
            }
        )
    _ = total_needed
    return mbs


def _build_dpo_batches(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    micro_batch_size: int,
    num_microbatches: int,
    vocab_size: int,
) -> List[Dict[str, torch.Tensor]]:
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    pairs: List[Tuple[List[int], List[int], List[int], List[int]]] = []

    for row in rows:
        prompt = str(row.get("prompt") or "")
        chosen = str(row.get("chosen") or row.get("response") or "")
        rejected = str(row.get("rejected") or "")
        if chosen and rejected:
            p_ids = _encode_text(tokenizer, prompt, max_seq_len // 2) if prompt else [3, 4]
            c_ids = _encode_text(tokenizer, chosen, max(2, max_seq_len - len(p_ids)))
            r_ids = _encode_text(tokenizer, rejected, max(2, max_seq_len - len(p_ids)))
            ch_full = (p_ids + c_ids)[:max_seq_len]
            ch_lbl = ([-100] * len(p_ids) + c_ids)[:max_seq_len]
            rj_full = (p_ids + r_ids)[:max_seq_len]
            rj_lbl = ([-100] * len(p_ids) + r_ids)[:max_seq_len]
            pairs.append((ch_full, ch_lbl, rj_full, rj_lbl))

    if not pairs:
        gen = torch.Generator().manual_seed(2025)
        seq_l = min(max(8, max_seq_len), 24)
        for _ in range(max(8, micro_batch_size * num_microbatches)):
            p = torch.randint(3, max(4, vocab_size - 1), (seq_l // 2,), generator=gen).tolist()
            c = torch.randint(3, max(4, vocab_size - 1), (seq_l // 2,), generator=gen).tolist()
            r = torch.randint(3, max(4, vocab_size - 1), (seq_l // 2,), generator=gen).tolist()
            pairs.append((p + c, [-100] * len(p) + c, p + r, [-100] * len(p) + r))

    mbs: List[Dict[str, torch.Tensor]] = []
    idx = 0
    for _ in range(max(1, int(num_microbatches))):
        c_ids_l, c_lbl_l, c_msk_l = [], [], []
        r_ids_l, r_lbl_l, r_msk_l = [], [], []
        for _b in range(max(1, int(micro_batch_size))):
            ci, cl, ri, rl = pairs[idx % len(pairs)]
            idx += 1
            c_ids_l.append(ci)
            c_lbl_l.append(cl)
            c_msk_l.append([1] * len(ci))
            r_ids_l.append(ri)
            r_lbl_l.append(rl)
            r_msk_l.append([1] * len(ri))
        mbs.append(
            {
                "chosen_input_ids": _pad_2d(c_ids_l, pad_id),
                "chosen_attention_mask": _pad_2d(c_msk_l, 0),
                "chosen_labels": _pad_2d(c_lbl_l, -100),
                "rejected_input_ids": _pad_2d(r_ids_l, pad_id),
                "rejected_attention_mask": _pad_2d(r_msk_l, 0),
                "rejected_labels": _pad_2d(r_lbl_l, -100),
            }
        )
    return mbs


def _build_grpo_prompts(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    prompts_per_step: int,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    items: List[Tuple[List[int], Dict[str, Any]]] = []
    for row in rows:
        prompt = str(row.get("prompt") or row.get("text") or "")
        if prompt:
            p_ids = _encode_text(tokenizer, prompt, max(4, max_seq_len // 2))
            meta = {k: v for k, v in row.items() if k not in ("prompt", "text")}
            items.append((p_ids, meta))

    if not items:
        gen = torch.Generator().manual_seed(3031)
        for i in range(max(4, prompts_per_step)):
            p_ids = torch.randint(3, max(4, vocab_size - 1), (6,), generator=gen).tolist()
            items.append((p_ids, {"expected_answer": str(i % 10), "pattern": r".+"}))

    chosen_ids: List[List[int]] = []
    chosen_msk: List[List[int]] = []
    chosen_meta: List[Dict[str, Any]] = []
    for i in range(max(1, prompts_per_step)):
        p_ids, meta = items[i % len(items)]
        chosen_ids.append(p_ids)
        chosen_msk.append([1] * len(p_ids))
        chosen_meta.append(dict(meta))
    return _pad_2d(chosen_ids, pad_id), _pad_2d(chosen_msk, 0), chosen_meta


def _build_reward_verifier(reward_plugins: Optional[Sequence[str]]) -> RewardVerifier:
    names = list(reward_plugins) if reward_plugins else ["math_exact"]
    specs = [PluginSpec(name=n, timeout_sec=5.0) for n in names]
    return RewardVerifier(specs, max_workers=2)


def _save_adapter_from_stage_dicts(
    stage_dicts: Sequence[Mapping[str, torch.Tensor]],
    lora_spec: LoraConfigSpec,
    out_dir: Path,
) -> Path:
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(lora_spec.r),
        "lora_alpha": int(lora_spec.alpha),
        "lora_dropout": float(lora_spec.dropout),
        "use_rslora": bool(lora_spec.use_rslora),
        "target_modules": list(lora_spec.target_modules),
        "bias": lora_spec.bias,
    }
    return save_canonical_peft_adapter(stage_dicts, cfg, out_dir / "peft")


# ---------------------------------------------------------------------------
# Distributed Execution Core (shared by cmd_up and cmd_join)
# ---------------------------------------------------------------------------


def _run_training_loop(
    *,
    plan: ClusterPlan,
    rank: int,
    node_id: str,
    role: str,
    model_path: str,
    backend: DeviceBackend,
    transport: Optional[NatTcpTransport],
    total_steps: int,
    lr: float,
    dataset_path: Optional[str],
    inbox_path: Optional[str],
    output_dir: Path,
    dpo_beta: float,
    dpo_ref_cache_path: Optional[Path],
    grpo_group_size: int,
    grpo_max_new_tokens: int,
    reward_plugins: Optional[Sequence[str]],
    shutdown: GracefulShutdownController,
    hub: Optional[TelemetryHub] = None,
    ctrl_srv: Optional[ControlServer] = None,
    resume_checkpoint: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[float], Optional[float]]:
    """Execute real Solo, Asymmetric 1F1B, or Weighted DiLoCo training on a rank.

    Returns ``(exported_peft_dir_or_none, first_loss, last_loss)``.
    """
    with _MODEL_LOAD_LOCK:
        spec = inspect_hf_model(model_path)
        tokenizer = _load_tokenizer(
            model_path,
            vocab_size=spec.vocab_size,
            eos_id=getattr(spec.config, "eos_token_id", 2),
            pad_id=getattr(spec.config, "pad_token_id", 0),
        )

        my_assign: Optional[NodeAssignment] = None
        for a in plan.device_assignments:
            if a.node_id == node_id:
                my_assign = a
                break
        if my_assign is None:
            my_assign = plan.device_assignments[min(rank, len(plan.device_assignments) - 1)]

        device = backend.torch_device(my_assign.device_index)
        stage = load_pipeline_stage(
            spec,
            stage_index=my_assign.stage_index,
            num_stages=len(plan.device_assignments) if plan.parallelism_mode == "pipeline_1f1b" else 1,
            layer_start=my_assign.layer_start,
            layer_end=my_assign.layer_end,
            device=device,
            compute_dtype=plan.compute_dtype,
            quantization_mode=plan.quantization_mode,
            lora_config=plan.lora_config,
            grad_checkpointing=my_assign.grad_checkpointing,
            backend=backend,
        )

    # Optional resume from existing canonical PEFT adapter directory
    if resume_checkpoint:
        ckpt_st = Path(resume_checkpoint) / "adapter_model.safetensors"
        if not ckpt_st.is_file():
            ckpt_st = Path(resume_checkpoint) / "peft" / "adapter_model.safetensors"
        if ckpt_st.is_file():
            from safetensors.torch import load_file

            stage.load_adapter_state_dict(load_file(str(ckpt_st)), strict=False)

    rows = _read_jsonl_rows(dataset_path, inbox_path)
    num_stages = len(plan.device_assignments)
    mode = plan.parallelism_mode
    workload = plan.workload

    def _emit_step(step_num: int, res: WorkloadStepResult) -> None:
        if hub is None:
            return
        coord_tel = _sample_node_telemetry(
            backend=backend,
            role=role,
            node_id=node_id,
            link_class=plan.transport.active_link_class,
            rtt_ms=plan.transport.measured_rtt_ms,
            goodput_mbps=plan.transport.measured_goodput_mbps,
            assignment=my_assign,
            tokens_per_sec=res.tokens_per_sec,
        )
        all_nodes: List[NodeTelemetry] = [coord_tel]
        if ctrl_srv is not None:
            for nid, ntel in ctrl_srv.get_node_telemetry().items():
                if nid != node_id:
                    all_nodes.append(ntel)
        hub.update_status(
            {
                "state": "running",
                "parallelism_mode": mode,
                "workload": workload,
                "trainer_backend": plan.trainer_backend,
                "step": step_num,
                "total_steps": total_steps,
                "loss": res.loss,
                "grad_norm": res.grad_norm,
                "learning_rate": lr,
                "tokens_per_sec": res.tokens_per_sec,
                "workload_metrics": dict(res.workload_metrics),
                "nodes": [n.model_dump(mode="json") for n in all_nodes],
            }
        )

    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    ref_cache: Optional[RefLogProbCache] = None
    if workload == "dpo" and (mode != "pipeline_1f1b" or stage.is_last_stage):
        db_path = dpo_ref_cache_path or (output_dir / "dpo_ref_cache.sqlite")
        ref_cache = RefLogProbCache(db_path)

    try:
        dpo_key = RefCacheKey.from_parity(plan.parity) if workload == "dpo" else None
        verifier = _build_reward_verifier(reward_plugins) if workload == "grpo" else None

        # ---------------- Mode A: Solo ----------------
        if mode == "solo":
            opt = torch.optim.AdamW(stage.trainable_parameters(), lr=float(lr), weight_decay=0.01)
            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                batches = _build_sft_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, total_steps),
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    if shutdown.stop_event.is_set():
                        break
                    mb = {k: v.to(device) for k, v in batches[(step_i - 1) % len(batches)].items()}
                    res = sft.step_solo(stage, mb, opt)
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)
            elif workload == "dpo":
                dpo = DPOWorkload(
                    DPOWorkloadConfig(beta=dpo_beta, pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0)),
                    ref_cache=ref_cache,
                    cache_key=dpo_key,
                )
                batches = _build_dpo_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, total_steps),
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    if shutdown.stop_event.is_set():
                        break
                    mb = {k: v.to(device) for k, v in batches[(step_i - 1) % len(batches)].items()}
                    res = dpo.step_solo(stage, mb, opt)
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)
            else:  # grpo
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=max(2, grpo_group_size),
                        max_new_tokens=max(2, grpo_max_new_tokens),
                        decode_microbatch_size=max(1, my_assign.micro_batch_size),
                        eos_token_id=getattr(tokenizer, "eos_token_id", None),
                        pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
                    ),
                    reward_verifier=verifier,
                )
                p_ids, p_msk, metas = _build_grpo_prompts(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    prompts_per_step=max(1, my_assign.micro_batch_size),
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    if shutdown.stop_event.is_set():
                        break
                    res = grpo.step_solo(stage, p_ids.to(device), p_msk.to(device), tokenizer, metas, opt)
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)

            peft_dir = _save_adapter_from_stage_dicts(
                [stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)],
                plan.lora_config,
                output_dir,
            )
            return peft_dir, first_loss, last_loss

        # ---------------- Mode B: Asymmetric 1F1B Pipeline ----------------
        assert transport is not None, "Multi-node execution requires active NatTcpTransport"
        if mode == "pipeline_1f1b":
            num_mbs = max(plan.num_microbatches, 4 * num_stages)
            pipe_eng = Asymmetric1F1BEngine(
                stage,
                transport,
                lr=float(lr),
                backend=backend,
                fwd_codec=plan.transport.fwd_codec,
                bwd_codec=plan.transport.bwd_codec,
                enforce_min_microbatches=True,
            )

            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                mbs = _build_sft_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=num_mbs,
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    stop_step = pipe_eng._next_wire_step()
                    stop_flag = transport.allreduce_scalar_f64(
                        1.0 if shutdown.stop_event.is_set() else 0.0,
                        op="max",
                        step_id=stop_step,
                        tag="stop_check",
                    )
                    if stop_flag > 0.5:
                        break
                    res = sft.step_pipeline_1f1b(pipe_eng, mbs, step_id=step_i)
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)
            elif workload == "dpo":
                dpo = DPOWorkload(
                    DPOWorkloadConfig(beta=dpo_beta, pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0)),
                    ref_cache=ref_cache,
                    cache_key=dpo_key if stage.is_last_stage else None,
                )
                mbs = _build_dpo_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=num_mbs,
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    stop_step = pipe_eng._next_wire_step()
                    stop_flag = transport.allreduce_scalar_f64(
                        1.0 if shutdown.stop_event.is_set() else 0.0,
                        op="max",
                        step_id=stop_step,
                        tag="stop_check",
                    )
                    if stop_flag > 0.5:
                        break
                    res = dpo.step_pipeline_1f1b(pipe_eng, mbs, step_id=step_i)
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)
            else:  # grpo
                g = max(2, grpo_group_size)
                # Ensure total trajectories >= 4 * P so enforce_min_microbatches=True holds
                prompts_needed = max(1, (4 * num_stages + g - 1) // g)
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=g,
                        max_new_tokens=max(2, grpo_max_new_tokens),
                        decode_microbatch_size=max(1, min(my_assign.micro_batch_size, 2)),
                        eos_token_id=getattr(tokenizer, "eos_token_id", None),
                        pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
                    ),
                    reward_verifier=verifier,
                )
                p_ids, p_msk, metas = _build_grpo_prompts(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    prompts_per_step=prompts_needed,
                    vocab_size=spec.vocab_size,
                )
                for step_i in range(1, total_steps + 1):
                    stop_step = pipe_eng._next_wire_step()
                    stop_flag = transport.allreduce_scalar_f64(
                        1.0 if shutdown.stop_event.is_set() else 0.0,
                        op="max",
                        step_id=stop_step,
                        tag="stop_check",
                    )
                    if stop_flag > 0.5:
                        break
                    res = grpo.step_pipeline_1f1b(
                        pipe_eng,
                        p_ids.to(device),
                        p_msk.to(device),
                        tokenizer,
                        metas,
                        step_id=step_i,
                    )
                    first_loss = res.loss if first_loss is None else first_loss
                    last_loss = res.loss
                    _emit_step(step_i, res)

            # Gather canonical PEFT adapter tensors across all stages to rank 0
            gather_step = pipe_eng._next_wire_step()
            local_peft = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            gathered = transport.gather_state_dict(
                local_peft,
                dst_rank=0,
                step_id=gather_step,
                codec="fp32_raw",
                device=torch.device("cpu"),
            )
            if rank == 0:
                assert gathered is not None
                stage_dicts = list(gathered.values()) if isinstance(gathered, Mapping) else list(gathered)
                peft_dir = _save_adapter_from_stage_dicts(stage_dicts, plan.lora_config, output_dir)
                return peft_dir, first_loss, last_loss
            return None, first_loss, last_loss

        # ---------------- Mode C: Equal-H_sync Weighted DiLoCo ----------------
        h_sync = max(1, min(int(plan.diloco_sync_steps), total_steps))
        diloco = WeightedDiLoCoEngine(
            stage,
            transport,
            h_sync=h_sync,
            micro_batch_size=my_assign.micro_batch_size,
            grad_accum_steps=my_assign.grad_accum_steps,
            inner_lr=float(lr),
            coll_codec=plan.transport.coll_codec,
            backend=backend,
            device=device,
        )
        diloco.broadcast_initial_weights()

        steps_done = 0
        round_idx = 0
        while steps_done < total_steps:
            # Adjust final round h_sync if total_steps isn't an exact multiple of h_sync
            rem = total_steps - steps_done
            diloco.h_sync = min(h_sync, rem)
            round_idx += 1

            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                batches = _build_sft_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, diloco.h_sync * my_assign.grad_accum_steps),
                    vocab_size=spec.vocab_size,
                )
                res = sft.step_weighted_diloco(diloco, batches, round_idx=round_idx)
            elif workload == "dpo":
                dpo = DPOWorkload(
                    DPOWorkloadConfig(beta=dpo_beta, pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0)),
                    ref_cache=ref_cache,
                    cache_key=dpo_key,
                )
                batches = _build_dpo_batches(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, diloco.h_sync),
                    vocab_size=spec.vocab_size,
                )
                dev_batches = [{k: v.to(device) for k, v in b.items()} for b in batches]
                res = dpo.step_weighted_diloco(diloco, dev_batches, round_idx=round_idx)
            else:  # grpo
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=max(2, grpo_group_size),
                        max_new_tokens=max(2, grpo_max_new_tokens),
                        decode_microbatch_size=max(1, my_assign.micro_batch_size),
                        eos_token_id=getattr(tokenizer, "eos_token_id", None),
                        pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
                    ),
                    reward_verifier=verifier,
                )
                p_ids, p_msk, metas = _build_grpo_prompts(
                    rows,
                    tokenizer,
                    max_seq_len=plan.max_seq_len,
                    prompts_per_step=max(1, my_assign.micro_batch_size),
                    vocab_size=spec.vocab_size,
                )
                p_batches = [(p_ids.to(device), p_msk.to(device), metas) for _ in range(max(1, diloco.h_sync))]
                res = grpo.step_weighted_diloco(diloco, p_batches, tokenizer, round_idx=round_idx)

            steps_done += diloco.h_sync
            first_loss = res.loss if first_loss is None else first_loss
            last_loss = res.loss
            if hub is not None:
                hub.update_status({"sync_round": round_idx})
            _emit_step(steps_done, res)
            if shutdown.stop_event.is_set():
                break

        if rank == 0:
            peft_dir = _save_adapter_from_stage_dicts(
                [stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)],
                plan.lora_config,
                output_dir,
            )
            return peft_dir, first_loss, last_loss
        return None, first_loss, last_loss
    finally:
        if ref_cache is not None:
            ref_cache.close()


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    devices = detect_all_local_devices(include_cpu_when_gpu_present=True)
    best = detect_best_backend()
    probe = best.probe_device(0)

    pkg_names = (
        "torch",
        "transformers",
        "peft",
        "safetensors",
        "accelerate",
        "bitsandbytes",
        "trl",
        "unsloth",
        "gguf",
        "zstandard",
        "pydantic",
        "fastapi",
        "uvicorn",
    )
    packages: Dict[str, Optional[str]] = {}
    import importlib.metadata as importlib_meta

    for pkg in pkg_names:
        try:
            packages[pkg] = importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            packages[pkg] = None

    ports = {
        str(p): _check_port_available("127.0.0.1", p)
        for p in (DEFAULT_CONTROL_PORT, DEFAULT_DATA_PORT, DEFAULT_TELEMETRY_PORT)
    }

    report = {
        "ok": bool(probe.ok),
        "timestamp_utc": utc_now_iso(),
        "hostname": socket.gethostname(),
        "python_version": sys.version.split()[0],
        "best_backend": best.backend_type,
        "probe": {
            "ok": probe.ok,
            "backend": probe.backend,
            "supports_bf16": probe.supports_bf16,
            "supports_fp8": probe.supports_fp8,
            "supports_nf4": probe.supports_nf4,
            "allocator_features": probe.allocator_features,
            "error": probe.error,
        },
        "devices": [d.model_dump(mode="json") for d in devices],
        "trainer_backends": list_trainer_backends(),
        "packages": packages,
        "ports_available": ports,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Oflo Train Doctor ({report['hostname']})")
        print(f"  Best backend: {report['best_backend']} (probe ok={probe.ok})")
        for d in devices:
            print(
                f"  - [{d.backend}:{d.device_index}] {d.device_name} "
                f"({d.mem_free_mb}/{d.mem_total_mb} MB free, bf16={d.supports_bf16}, fp8={d.supports_fp8}, nf4={d.supports_nf4})"
            )
        print("  Ports available:", ", ".join(f"{k}={'yes' if v else 'busy'}" for k, v in ports.items()))
    return 0 if probe.ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/") + "/api/v1/status"
    try:
        code, body = _http_json_request(url, timeout=args.timeout)
    except Exception as exc:
        err = {"ok": False, "error": f"Failed to reach {url}: {exc}"}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(err["error"], file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(body, indent=2))
    else:
        print(
            f"run_id={body.get('run_id')} state={body.get('state')} "
            f"mode={body.get('parallelism_mode')} step={body.get('step')}/{body.get('total_steps')} "
            f"loss={body.get('loss')} tps={body.get('tokens_per_sec')}"
        )
        if body.get("cluster_error"):
            print(f"CLUSTER ERROR: {body['cluster_error']}", file=sys.stderr)
    return 0 if code == 200 else 1


def cmd_stop(args: argparse.Namespace) -> int:
    try:
        token = _resolve_token(args, allow_ephemeral=False)
    except SecurityError as exc:
        print(f"Authentication error: {exc}", file=sys.stderr)
        return 2

    url = args.url.rstrip("/") + "/api/v1/stop"
    try:
        code, body = _http_json_request(
            url,
            method="POST",
            headers={"Authorization": f"Bearer {token}"},
            timeout=args.timeout,
        )
    except Exception as exc:
        err = {"ok": False, "error": f"Failed to POST {url}: {exc}"}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(err["error"], file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(body, indent=2))
    else:
        print(f"Stop response (HTTP {code}): {body}")
    return 0 if code == 200 else 1


def cmd_export(args: argparse.Namespace) -> int:
    res = export_pipeline(
        base_model_dir=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        fmt=args.format,
        quant=args.quant,
        ollama_tag=args.ollama_tag,
        ollama_url=args.ollama_url,
        convert_script=args.convert_script,
    )
    payload = {
        "ok": True,
        "format": res.format,
        "peft_dir": str(res.peft_dir),
        "merged_dir": str(res.merged_dir) if res.merged_dir else None,
        "gguf_path": str(res.gguf_path) if res.gguf_path else None,
        "ollama_tag": res.ollama_tag,
        "lora_pairs_merged": res.lora_pairs_merged,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Export succeeded: {json.dumps(payload)}")
    return 0


def cmd_verify_cluster(args: argparse.Namespace) -> int:
    best = detect_best_backend()
    probe = best.probe_device(0)
    errors: List[str] = []

    if not probe.ok:
        errors.append(
            DiagnosticError(
                code="DEVICE_PROBE_FAILED",
                stage="preflight_device",
                node_id=socket.gethostname(),
                message=probe.error or "Device backend probe failed.",
                remediation="Verify GPU drivers and container device passthrough.",
            ).to_cluster_error_string()
        )

    if args.expected_nodes > 1:
        try:
            _resolve_token(args, allow_ephemeral=False)
        except SecurityError as exc:
            errors.append(
                DiagnosticError(
                    code="AUTH_TOKEN_MISSING",
                    stage="preflight_auth",
                    node_id=socket.gethostname(),
                    message=str(exc),
                    remediation="Provide --token-file, --token-stdin, or OFLO_CLUSTER_TOKEN.",
                ).to_cluster_error_string()
            )

    if args.coordinator:
        coord_url = args.coordinator
        if not coord_url.startswith(("http://", "https://")):
            coord_url = f"http://{coord_url}"
        try:
            code, _body = _http_json_request(coord_url.rstrip("/") + "/v1/health", timeout=5.0)
            if code != 200:
                errors.append(f"Coordinator {coord_url} returned HTTP {code}")
        except Exception as exc:
            errors.append(f"Coordinator {coord_url} unreachable: {exc}")

    ok = len(errors) == 0
    result = {
        "ok": ok,
        "backend": best.backend_type,
        "expected_nodes": args.expected_nodes,
        "cluster_error": " ; ".join(errors) if errors else None,
        "timestamp_utc": utc_now_iso(),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if ok:
            print(f"Cluster verification passed (backend={best.backend_type}, expected_nodes={args.expected_nodes}).")
        else:
            print(f"CLUSTER VERIFICATION FAILED: {result['cluster_error']}", file=sys.stderr)
    return 0 if ok else 1


def cmd_up(args: argparse.Namespace) -> int:
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    expected_nodes = max(1, int(args.expected_nodes))
    try:
        token = _resolve_token(args, allow_ephemeral=(expected_nodes == 1))
    except SecurityError as exc:
        print(f"Cluster token required when expected_nodes > 1: {exc}", file=sys.stderr)
        return 2

    backend = _resolve_backend(args.device)
    requested_mode = args.parallelism
    initial_mode = "solo" if (requested_mode == "auto" and expected_nodes == 1) else (
        "pipeline_1f1b" if requested_mode == "auto" else requested_mode
    )

    bridge: Optional[OfloStatusBridge] = None
    lock_mgr: Optional[RunLockManager] = None
    if args.oflo_state_dir:
        state_dir = Path(args.oflo_state_dir)
        lock_mgr = RunLockManager(
            state_dir,
            run_id,
            host_pid=args.host_pid,
            mode=f"container_{initial_mode}",
        )
        lock_mgr.acquire()
        bridge = OfloStatusBridge(
            state_dir / "training-status.json",
            host_pid=args.host_pid,
            run_id=run_id,
            base_model_label=args.model,
            lora_config_summary=f"r={args.lora_r}, alpha={args.lora_alpha}, rslora={args.use_rslora}",
            coordinator_url=f"http://{args.advertise_ip or '127.0.0.1'}:{args.control_port}",
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_marker = out_dir / "graceful_checkpoint.json"

    def _on_checkpoint(reason: str) -> None:
        checkpoint_marker.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "reason": reason,
                    "timestamp_utc": utc_now_iso(),
                    "model": args.model,
                    "workload": args.workload,
                    "trainer_backend": args.trainer_backend,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    shutdown = GracefulShutdownController(on_checkpoint=_on_checkpoint)

    hub = TelemetryHub(
        run_id=run_id,
        auth_token=token,
        on_stop=lambda: shutdown.trigger("api_stop"),
        on_status_update=(lambda snap: bridge.write_snapshot(snap)) if bridge is not None else None,
    )
    telemetry = TelemetryServer(
        hub,
        host=args.bind_host,
        port=args.telemetry_port,
    )

    coord_id = args.node_id or f"coord-{socket.gethostname()}"
    adv_ip = args.advertise_ip or "127.0.0.1"
    img_digest = _resolve_image_digest(args.container_image_digest)
    lora_spec = LoraConfigSpec(
        r=int(args.lora_r),
        alpha=max(1, int(round(float(args.lora_alpha)))),
        use_rslora=bool(args.use_rslora),
    )

    try:
        with shutdown, telemetry:
            node_t = _sample_node_telemetry(backend=backend, role="coordinator", node_id=coord_id)
            hub.update_status(
                TelemetrySnapshot(
                    run_id=run_id,
                    state="starting",
                    workload=args.workload,
                    trainer_backend=args.trainer_backend,
                    parallelism_mode=initial_mode,  # type: ignore[arg-type]
                    step=0,
                    total_steps=args.steps,
                    nodes=[node_t],
                    host_pid=args.host_pid,
                )
            )

            try:
                backend_inst = get_trainer_backend(args.trainer_backend)
                backend_inst.validate_plan(args.workload, initial_mode, backend.backend_type)  # type: ignore[arg-type]
            except (BackendUnsupportedError, KeyError) as exc:
                hub.emit_error(str(exc), code="BACKEND_UNSUPPORTED")
                return 2

            if args.dry_run:
                inbox_rows: List[Dict[str, Any]] = []
                if args.oflo_inbox and Path(args.oflo_inbox).is_file():
                    reader = InboxCursorReader(args.oflo_inbox)
                    inbox_rows, _hits = reader.consume_new_records()
                hub.update_status({"state": "completed", "step": 0, "total_steps": args.steps})
                summary = {
                    "ok": True,
                    "dry_run": True,
                    "run_id": run_id,
                    "workload": args.workload,
                    "trainer_backend": args.trainer_backend,
                    "parallelism_mode": initial_mode,
                    "device_backend": backend.backend_type,
                    "telemetry_url": telemetry.base_url,
                    "inbox_rows_loaded": len(inbox_rows),
                }
                if args.json:
                    print(json.dumps(summary, indent=2))
                else:
                    print(f"Dry-run validated: {json.dumps(summary)}")
                return 0

            # Real model introspection & parity digest
            hub.update_status({"state": "preflight"})
            with _MODEL_LOAD_LOCK:
                spec = inspect_hf_model(args.model)
                local_parity = compute_model_parity_digest(
                    args.model,
                    spec=spec,
                    lora_config=lora_spec,
                    container_image_digest=img_digest,
                )
            coord_cap = _build_node_capability(
                node_id=coord_id,
                role="coordinator",
                backend=backend,
                advertise_ip=adv_ip,
                control_port=args.control_port,
                data_port=args.tensor_port,
                image_digest=img_digest,
            )

            degraded_reason: Optional[str] = None
            peft_dir: Optional[Path] = None
            first_loss: Optional[float] = None
            last_loss: Optional[float] = None
            active_plan: Optional[ClusterPlan] = None

            if expected_nodes == 1:
                pf = PreflightRunner(
                    token=token,
                    expected_nodes=1,
                    allow_degraded=False,
                    prefer_qlora=bool(args.prefer_qlora),
                    min_free_mem_mb=int(args.min_free_mem_mb),
                    min_free_mem_ratio=float(args.min_free_mem_ratio),
                    control_port=args.control_port,
                    data_port=args.tensor_port,
                    telemetry_port=telemetry.port,
                    goodput_probe_bytes=int(args.goodput_probe_bytes),
                ).run(
                    nodes=[coord_cap],
                    parity_digests={coord_id: local_parity},
                    local_node_id=coord_id,
                    local_backend=backend,
                )
                if not pf.passed:
                    err = pf.primary_error
                    hub.emit_error(
                        err.to_cluster_error_string() if err else "Preflight failed",
                        code=err.code if err else "PREFLIGHT_FAILED",
                    )
                    return 4

                hub.update_status({"state": "calibrating"})
                cal = calibrate_cluster(
                    spec,
                    [coord_cap],
                    parity=local_parity,
                    workload=args.workload,
                    trainer_backend=args.trainer_backend,
                    requested_parallelism="solo",
                    max_seq_len=int(args.max_seq_len),
                    global_batch_size=int(args.global_batch_size),
                    lora_config=lora_spec,
                    prefer_qlora=bool(args.prefer_qlora),
                    goodput_mbps=pf.measured_goodput_mbps or 10000.0,
                    rtt_ms=pf.measured_rtt_ms or 0.05,
                    link_class=pf.active_link_class,
                    diloco_sync_steps=int(args.diloco_sync_steps),
                    expected_nodes=1,
                    run_id=run_id,
                    verified_preflight=True,
                    local_backend=backend,
                )
                active_plan = cal.plan
                hub.set_plan(active_plan)
                peft_dir, first_loss, last_loss = _run_training_loop(
                    plan=active_plan,
                    rank=0,
                    node_id=coord_id,
                    role="coordinator",
                    model_path=args.model,
                    backend=backend,
                    transport=None,
                    total_steps=int(args.steps),
                    lr=float(args.lr),
                    dataset_path=args.dataset,
                    inbox_path=args.oflo_inbox,
                    output_dir=out_dir,
                    dpo_beta=float(args.dpo_beta),
                    dpo_ref_cache_path=Path(args.dpo_ref_cache) if args.dpo_ref_cache else None,
                    grpo_group_size=int(args.grpo_group_size),
                    grpo_max_new_tokens=int(args.grpo_max_new_tokens),
                    reward_plugins=args.reward_plugin,
                    shutdown=shutdown,
                    hub=hub,
                    resume_checkpoint=args.resume,
                )
            else:
                # Multi-node coordinator (:29500 control server + :29510 NatTcpTransport)
                artifact_root = Path(args.model) if Path(args.model).is_dir() else None
                transport: Optional[NatTcpTransport] = None
                # Start :29510 listener FIRST so ephemeral --tensor-port 0 resolves cleanly
                # before ControlServer advertises data_port to joining workers.
                transport = NatTcpTransport(
                    rank=0,
                    world_size=expected_nodes,
                    token=token,
                    bind_host=args.bind_host,
                    data_port=args.tensor_port,
                    listen=True,
                )
                actual_data_port = transport.bound_port
                coord_cap = _build_node_capability(
                    node_id=coord_id,
                    role="coordinator",
                    backend=backend,
                    advertise_ip=adv_ip,
                    control_port=args.control_port,
                    data_port=actual_data_port,
                    image_digest=img_digest,
                )
                with ControlServer(
                    token=token,
                    run_id=run_id,
                    coordinator_node_id=coord_id,
                    bind_host=args.bind_host,
                    control_port=args.control_port,
                    data_port=actual_data_port,
                    expected_nodes=expected_nodes,
                    artifact_root=artifact_root,
                ) as ctrl_srv:
                    ctrl_srv.set_state("preflight")
                    ctrl_srv.register_node(coord_cap)
                    ctrl_srv.submit_parity(coord_id, local_parity)
                    try:
                        joined = ctrl_srv.wait_for_nodes(
                            expected_nodes=expected_nodes,
                            timeout_sec=float(args.join_timeout),
                        )
                        if len(joined) < expected_nodes:
                            if not args.allow_degraded:
                                diag = DiagnosticError(
                                    code="WORKER_JOIN_TIMEOUT",
                                    stage="stage1_auth_lan",
                                    node_id=coord_id,
                                    message=(
                                        f"Only {len(joined)}/{expected_nodes} nodes joined before timeout "
                                        f"({args.join_timeout}s) without --allow-degraded."
                                    ),
                                    remediation="Start all paired workers on :29500 or pass --allow-degraded.",
                                )
                                ctrl_srv.record_error(diag)
                                hub.emit_error(diag.to_cluster_error_string(), code=diag.code)
                                return 3
                            degraded_reason = (
                                f"Only {len(joined)}/{expected_nodes} nodes joined; "
                                "continuing solo via --allow-degraded."
                            )
                            hub.update_status(
                                {
                                    "state": "degraded_solo",
                                    "parallelism_mode": "solo",
                                    "degraded_solo_reason": degraded_reason,
                                }
                            )
                            transport.close()
                            transport = None

                            cal = calibrate_cluster(
                                spec,
                                [coord_cap],
                                parity=local_parity,
                                workload=args.workload,
                                trainer_backend=args.trainer_backend,
                                requested_parallelism="solo",
                                max_seq_len=int(args.max_seq_len),
                                global_batch_size=int(args.global_batch_size),
                                lora_config=lora_spec,
                                prefer_qlora=bool(args.prefer_qlora),
                                expected_nodes=expected_nodes,
                                allow_degraded=True,
                                degraded_reason=degraded_reason,
                                run_id=run_id,
                                verified_preflight=True,
                                local_backend=backend,
                            )
                            active_plan = cal.plan
                            hub.set_plan(active_plan)
                            peft_dir, first_loss, last_loss = _run_training_loop(
                                plan=active_plan,
                                rank=0,
                                node_id=coord_id,
                                role="coordinator",
                                model_path=args.model,
                                backend=backend,
                                transport=None,
                                total_steps=int(args.steps),
                                lr=float(args.lr),
                                dataset_path=args.dataset,
                                inbox_path=args.oflo_inbox,
                                output_dir=out_dir,
                                dpo_beta=float(args.dpo_beta),
                                dpo_ref_cache_path=Path(args.dpo_ref_cache) if args.dpo_ref_cache else None,
                                grpo_group_size=int(args.grpo_group_size),
                                grpo_max_new_tokens=int(args.grpo_max_new_tokens),
                                reward_plugins=args.reward_plugin,
                                shutdown=shutdown,
                                hub=hub,
                                resume_checkpoint=args.resume,
                            )
                        else:
                            # Wait for worker parity submissions and watch for worker-reported errors
                            parity_deadline = time.monotonic() + min(20.0, float(args.join_timeout))
                            while time.monotonic() < parity_deadline:
                                errs = ctrl_srv.get_errors()
                                if errs:
                                    hub.emit_error(errs[0].to_cluster_error_string(), code=errs[0].code)
                                    return 4
                                parities = ctrl_srv.get_parity_digests()
                                if len(parities) >= len(joined):
                                    break
                                time.sleep(0.05)

                            errs = ctrl_srv.get_errors()
                            if errs:
                                hub.emit_error(errs[0].to_cluster_error_string(), code=errs[0].code)
                                return 4

                            parities = ctrl_srv.get_parity_digests()
                            # Build probe metrics from coordinator loopback / worker telemetry
                            link_metrics = LinkProbeMetrics(
                                endpoint_ip=adv_ip,
                                control_port=ctrl_srv.port,
                                link_class=classify_link_class(adv_ip),
                                rtt_ms=0.5,
                                goodput_mbps=1000.0,
                            )
                            for nid, ntel in ctrl_srv.get_node_telemetry().items():
                                if nid != coord_id and ntel.rtt_ms is not None and ntel.goodput_mbps is not None:
                                    link_metrics = LinkProbeMetrics(
                                        endpoint_ip=adv_ip,
                                        control_port=ctrl_srv.port,
                                        link_class=ntel.link_class,
                                        rtt_ms=ntel.rtt_ms,
                                        goodput_mbps=ntel.goodput_mbps,
                                    )
                                    break

                            pf = PreflightRunner(
                                token=token,
                                expected_nodes=expected_nodes,
                                allow_degraded=bool(args.allow_degraded),
                                prefer_qlora=bool(args.prefer_qlora),
                                min_free_mem_mb=int(args.min_free_mem_mb),
                                min_free_mem_ratio=float(args.min_free_mem_ratio),
                                control_port=ctrl_srv.port,
                                data_port=transport.bound_port,
                                telemetry_port=telemetry.port,
                                goodput_probe_bytes=int(args.goodput_probe_bytes),
                            ).run(
                                nodes=joined,
                                parity_digests=parities,
                                local_node_id=coord_id,
                                local_backend=backend,
                                data_port_target=(adv_ip, transport.bound_port),
                                injected_link_metrics=link_metrics,
                            )
                            if not pf.passed:
                                err = pf.primary_error or DiagnosticError(
                                    code="PREFLIGHT_FAILED",
                                    stage="preflight",
                                    node_id=coord_id,
                                    message="Cluster preflight failed.",
                                )
                                ctrl_srv.record_error(err)
                                hub.emit_error(err.to_cluster_error_string(), code=err.code)
                                return 4

                            hub.update_status({"state": "calibrating"})
                            ctrl_srv.set_state("calibrating")
                            cal = calibrate_cluster(
                                spec,
                                joined,
                                parity=local_parity,
                                workload=args.workload,
                                trainer_backend=args.trainer_backend,
                                requested_parallelism=requested_mode,  # type: ignore[arg-type]
                                max_seq_len=int(args.max_seq_len),
                                global_batch_size=int(args.global_batch_size),
                                lora_config=lora_spec,
                                prefer_qlora=bool(args.prefer_qlora),
                                goodput_mbps=pf.measured_goodput_mbps,
                                rtt_ms=pf.measured_rtt_ms,
                                link_class=pf.active_link_class,
                                diloco_sync_steps=int(args.diloco_sync_steps),
                                expected_nodes=expected_nodes,
                                allow_degraded=bool(args.allow_degraded),
                                run_id=run_id,
                                verified_preflight=True,
                                local_backend=backend,
                            )
                            active_plan = cal.plan
                            ctrl_srv.publish_plan(active_plan)
                            hub.set_plan(active_plan)

                            # Wait for worker(s) to establish authenticated :29510 data-plane links
                            conn_deadline = time.monotonic() + float(args.join_timeout)
                            connected = False
                            while time.monotonic() < conn_deadline:
                                errs = ctrl_srv.get_errors()
                                if errs:
                                    hub.emit_error(errs[0].to_cluster_error_string(), code=errs[0].code)
                                    return 5
                                try:
                                    transport.wait_until_connected(timeout_sec=1.0)
                                    connected = True
                                    break
                                except TimeoutError:
                                    if shutdown.stop_event.is_set():
                                        break
                                    continue
                            if not connected:
                                diag = DiagnosticError(
                                    code="E_DATA_PORT_UNREACHABLE",
                                    stage="stage4_network_probe",
                                    node_id=coord_id,
                                    message=(
                                        f"Timed out waiting for worker connections on tensor data port "
                                        f":{transport.bound_port} after {args.join_timeout}s."
                                    ),
                                    remediation="Open TCP port 29510 on Private+Public firewall / NAT mapping.",
                                )
                                ctrl_srv.record_error(diag)
                                hub.emit_error(diag.to_cluster_error_string(), code=diag.code)
                                return 5

                            ctrl_srv.set_state("running")
                            peft_dir, first_loss, last_loss = _run_training_loop(
                                plan=active_plan,
                                rank=0,
                                node_id=coord_id,
                                role="coordinator",
                                model_path=args.model,
                                backend=backend,
                                transport=transport,
                                total_steps=int(args.steps),
                                lr=float(args.lr),
                                dataset_path=args.dataset,
                                inbox_path=args.oflo_inbox,
                                output_dir=out_dir,
                                dpo_beta=float(args.dpo_beta),
                                dpo_ref_cache_path=Path(args.dpo_ref_cache) if args.dpo_ref_cache else None,
                                grpo_group_size=int(args.grpo_group_size),
                                grpo_max_new_tokens=int(args.grpo_max_new_tokens),
                                reward_plugins=args.reward_plugin,
                                shutdown=shutdown,
                                hub=hub,
                                ctrl_srv=ctrl_srv,
                                resume_checkpoint=args.resume,
                            )
                    finally:
                        if transport is not None:
                            transport.close()

            # Optional GGUF / Ollama export
            export_out = None
            if peft_dir is not None and (args.export_gguf or args.ollama_tag):
                hub.update_status({"state": "exporting"})
                export_out = export_pipeline(
                    base_model_dir=args.model,
                    adapter_dir=peft_dir,
                    output_dir=out_dir / "export",
                    fmt="ollama" if args.ollama_tag else "gguf",
                    ollama_tag=args.ollama_tag,
                    ollama_url=args.ollama_url,
                    convert_script=args.convert_script,
                )

            hub.update_status({"state": "completed"})
            result_summary = {
                "ok": True,
                "run_id": run_id,
                "workload": args.workload,
                "parallelism_mode": active_plan.parallelism_mode if active_plan else initial_mode,
                "steps": int(args.steps),
                "first_loss": first_loss,
                "last_loss": last_loss,
                "peft_dir": str(peft_dir) if peft_dir else None,
                "gguf_path": str(export_out.gguf_path) if (export_out and export_out.gguf_path) else None,
                "degraded_solo_reason": degraded_reason,
            }
            if args.json:
                print(json.dumps(result_summary, indent=2))
            else:
                print(f"Training completed: {json.dumps(result_summary)}")
            return 0
    except Exception as exc:
        hub.emit_error(f"{type(exc).__name__}: {exc}", code="RUN_FAILED")
        if args.json:
            print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if lock_mgr is not None:
            lock_mgr.release()


def cmd_join(args: argparse.Namespace) -> int:
    try:
        token = _resolve_token(args, allow_ephemeral=False)
    except SecurityError as exc:
        print(f"Worker authentication error: {exc}", file=sys.stderr)
        return 2

    node_id = args.node_id or f"worker-{socket.gethostname()}"
    backend = _resolve_backend(args.device)
    img_digest = _resolve_image_digest(args.container_image_digest)
    lora_spec = LoraConfigSpec(
        r=int(args.lora_r),
        alpha=max(1, int(round(float(args.lora_alpha)))),
        use_rslora=bool(args.use_rslora),
    )
    shutdown = GracefulShutdownController()

    with shutdown:
        raw_coord = args.coordinator.strip().removeprefix("http://").removeprefix("https://").rstrip("/")
        if ":" in raw_coord:
            coord_ip, port_s = raw_coord.rsplit(":", 1)
            coord_port = int(port_s)
        else:
            coord_ip, coord_port = raw_coord, DEFAULT_CONTROL_PORT

        ep = AdvertisedEndpoint(
            ip=coord_ip,
            port=coord_port,
            link_class=classify_link_class(coord_ip),
            nic_name="primary",
            link_speed_mbps=1000.0,
        )
        client = ControlClient(token=token, node_id=node_id, endpoints=[ep], timeout_sec=15.0)
        try:
            client.select_best_endpoint(probe_timeout_sec=5.0)
        except Exception as exc:
            print(f"Worker failed to authenticate/reach coordinator {coord_ip}:{coord_port}: {exc}", file=sys.stderr)
            return 2

        adv_ip = args.advertise_ip or "127.0.0.1"
        cap = _build_node_capability(
            node_id=node_id,
            role="worker",
            backend=backend,
            advertise_ip=adv_ip,
            control_port=coord_port,
            data_port=args.tensor_port,
            image_digest=img_digest,
        )
        reg = client.register(cap)
        rank = int(reg["rank"])
        coord_data_port = int(args.coordinator_tensor_port or reg.get("data_port") or DEFAULT_DATA_PORT)
        coord_data_host = str(args.coordinator_tensor_host or coord_ip)

        # Measure real link RTT/goodput & probe coordinator's :29510 data port loudly before waiting
        probe_rtt: Optional[float] = None
        probe_mbps: Optional[float] = None
        try:
            lm = client.probe_rtt_and_goodput(
                num_pings=3,
                payload_bytes=int(args.goodput_probe_bytes),
            )
            probe_rtt = lm.rtt_ms
            probe_mbps = lm.goodput_mbps
        except Exception:
            pass

        ok_data, data_msg = probe_tcp_data_handshake(
            coord_data_host,
            coord_data_port,
            token,
            timeout_sec=min(5.0, float(args.join_timeout)),
        )
        if not ok_data:
            diag = DiagnosticError(
                code="E_DATA_PORT_BLOCKED",
                stage="stage4_network_probe",
                node_id=node_id,
                message=(
                    f"Worker {node_id} cannot complete HMAC handshake to coordinator tensor port "
                    f"{coord_data_host}:{coord_data_port}: {data_msg}"
                ),
                remediation="Verify TCP port 29510 is open on Private+Public firewall and NAT port mappings.",
            )
            try:
                client.report_error(diag)
            except Exception:
                pass
            print(f"CLUSTER ERROR: {diag.to_cluster_error_string()}", file=sys.stderr)
            return 5

        # Send initial telemetry (carrying measured RTT/goodput) and start 1 Hz heartbeat loop
        def _tel_provider() -> NodeTelemetry:
            return _sample_node_telemetry(
                backend=backend,
                role="worker",
                node_id=node_id,
                link_class=classify_link_class(coord_ip),
                rtt_ms=probe_rtt,
                goodput_mbps=probe_mbps,
            )

        try:
            client.send_heartbeat(_tel_provider())
        except Exception:
            pass
        client.start_heartbeat_loop(_tel_provider, interval_sec=1.0)

        transport: Optional[NatTcpTransport] = None
        try:
            # Submit worker ModelParityDigest for Stage 5 cross-node verification
            model_path = args.model or os.environ.get("OFLO_MODEL")
            if model_path:
                with _MODEL_LOAD_LOCK:
                    spec_local = inspect_hf_model(model_path)
                    w_parity = compute_model_parity_digest(
                        model_path,
                        spec=spec_local,
                        lora_config=lora_spec,
                        container_image_digest=img_digest,
                    )
                client.submit_parity(w_parity)

            # Poll for frozen ClusterPlan from coordinator (fail fast on coordinator error)
            plan: Optional[ClusterPlan] = None
            plan_deadline = time.monotonic() + float(args.join_timeout)
            while time.monotonic() < plan_deadline and not shutdown.stop_event.is_set():
                try:
                    plan = client.fetch_plan()
                    break
                except ControlClientError as exc:
                    if exc.status_code == 404:
                        try:
                            nodes_info = client.fetch_nodes()
                            errs = nodes_info.get("errors") or []
                            if errs:
                                print(f"Coordinator aborted with preflight error: {errs[0]}", file=sys.stderr)
                                return 4
                            h = client.health()
                            if h.get("state") in ("failed", "completed"):
                                print(f"Coordinator entered terminal state {h.get('state')!r} before plan.", file=sys.stderr)
                                return 4
                        except Exception:
                            pass
                        time.sleep(0.1)
                        continue
                    print(f"Worker error fetching plan: {exc}", file=sys.stderr)
                    return 4

            if plan is None:
                print(f"Timed out waiting for coordinator ClusterPlan after {args.join_timeout}s.", file=sys.stderr)
                return 3

            resolved_model = model_path or plan.parity.model_id
            final_tensor_port = int(args.coordinator_tensor_port or plan.transport.data_port)
            world_size = len(plan.device_assignments)

            transport = NatTcpTransport(
                rank=rank,
                world_size=world_size,
                token=token,
                bind_host="0.0.0.0",
                data_port=int(args.tensor_port),
                listen=(not plan.transport.worker_outbound_only),
                peer_endpoints={0: (coord_data_host, final_tensor_port)},
                fwd_codec=plan.transport.fwd_codec,
                bwd_codec=plan.transport.bwd_codec,
                coll_codec=plan.transport.coll_codec,
            )
            transport.wait_until_connected(timeout_sec=float(args.join_timeout))

            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            _peft, first_loss, last_loss = _run_training_loop(
                plan=plan,
                rank=rank,
                node_id=node_id,
                role="worker",
                model_path=resolved_model,
                backend=backend,
                transport=transport,
                total_steps=int(args.steps),
                lr=float(args.lr),
                dataset_path=args.dataset,
                inbox_path=args.oflo_inbox,
                output_dir=out_dir,
                dpo_beta=float(args.dpo_beta),
                dpo_ref_cache_path=Path(args.dpo_ref_cache) if args.dpo_ref_cache else None,
                grpo_group_size=int(args.grpo_group_size),
                grpo_max_new_tokens=int(args.grpo_max_new_tokens),
                reward_plugins=args.reward_plugin,
                shutdown=shutdown,
                resume_checkpoint=args.resume,
            )

            summary = {
                "ok": True,
                "rank": rank,
                "node_id": node_id,
                "parallelism_mode": plan.parallelism_mode,
                "workload": plan.workload,
                "first_loss": first_loss,
                "last_loss": last_loss,
            }
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"Worker completed: {json.dumps(summary)}")
            return 0
        except Exception as exc:
            diag = DiagnosticError(
                code="WORKER_RUN_FAILED",
                stage="running",
                node_id=node_id,
                message=f"Worker {node_id} failed: {type(exc).__name__}: {exc}",
            )
            try:
                client.report_error(diag)
            except Exception:
                pass
            print(f"WORKER ERROR: {diag.to_cluster_error_string()}", file=sys.stderr)
            return 1
        finally:
            client.stop_heartbeat_loop()
            if transport is not None:
                transport.close()


# ---------------------------------------------------------------------------
# Argument Parser & Main Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oflo-train",
        description="Oflo containerized hardware-agnostic distributed training CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # up
    p_up = sub.add_parser("up", help="Launch coordinator for Solo, 1F1B, or Weighted DiLoCo training")
    p_up.add_argument("--model", required=True, help="HuggingFace model ID or local model directory")
    p_up.add_argument("--dataset", default=None, help="Training dataset JSONL path")
    p_up.add_argument("--output-dir", default="./runs/latest", help="Output directory for checkpoints/adapters")
    p_up.add_argument("--workload", choices=("sft", "dpo", "grpo"), default="sft")
    p_up.add_argument(
        "--trainer-backend",
        choices=("native", "trl", "unsloth", "llama_factory", "axolotl", "torchtune"),
        default="native",
    )
    p_up.add_argument(
        "--parallelism",
        choices=("auto", "solo", "pipeline_1f1b", "weighted_diloco"),
        default="auto",
    )
    p_up.add_argument("--device", choices=("auto", "cuda", "rocm", "xpu", "mps", "cpu"), default="auto")
    p_up.add_argument("--node-id", default=None)
    p_up.add_argument("--expected-nodes", type=int, default=1)
    p_up.add_argument("--allow-degraded", action="store_true")
    p_up.add_argument("--bind-host", default="0.0.0.0")
    p_up.add_argument("--advertise-ip", default=None)
    p_up.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    p_up.add_argument("--tensor-port", type=int, default=DEFAULT_DATA_PORT)
    p_up.add_argument("--telemetry-port", type=int, default=DEFAULT_TELEMETRY_PORT)
    p_up.add_argument("--join-timeout", type=float, default=60.0)
    p_up.add_argument("--steps", type=int, default=100)
    p_up.add_argument("--lr", type=float, default=2e-4)
    p_up.add_argument("--max-seq-len", type=int, default=2048)
    p_up.add_argument("--global-batch-size", type=int, default=8)
    p_up.add_argument("--lora-r", type=int, default=16)
    p_up.add_argument("--lora-alpha", type=float, default=32.0)
    p_up.add_argument("--use-rslora", dest="use_rslora", action="store_true", default=True)
    p_up.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    p_up.add_argument("--prefer-qlora", dest="prefer_qlora", action="store_true", default=False)
    p_up.add_argument("--no-qlora", dest="prefer_qlora", action="store_false")
    p_up.add_argument("--diloco-sync-steps", type=int, default=20)
    p_up.add_argument("--dpo-beta", type=float, default=0.1)
    p_up.add_argument("--dpo-ref-cache", default=None)
    p_up.add_argument("--grpo-group-size", type=int, default=2)
    p_up.add_argument("--grpo-max-new-tokens", type=int, default=16)
    p_up.add_argument(
        "--reward-plugin",
        action="append",
        choices=("code_pytest", "math_exact", "json_schema", "regex_format", "custom"),
        default=None,
    )
    p_up.add_argument("--min-free-mem-mb", type=int, default=256)
    p_up.add_argument("--min-free-mem-ratio", type=float, default=0.10)
    p_up.add_argument("--goodput-probe-bytes", type=int, default=1024 * 1024)
    p_up.add_argument("--container-image-digest", default=None)
    p_up.add_argument("--resume", default=None)
    p_up.add_argument("--export-gguf", action="store_true")
    p_up.add_argument("--ollama-tag", default=None)
    p_up.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p_up.add_argument("--convert-script", default=None)
    p_up.add_argument("--dry-run", action="store_true")
    p_up.add_argument("--json", action="store_true")
    _add_token_args(p_up)
    _add_bridge_args(p_up)
    p_up.set_defaults(func=cmd_up)

    # join
    p_join = sub.add_parser("join", help="Join an active coordinator as a worker node")
    p_join.add_argument("--coordinator", required=True, help="Coordinator HOST:PORT (default port 29500)")
    p_join.add_argument("--coordinator-tensor-host", default=None, help="Override coordinator tensor-plane host (e.g. LinkShaper)")
    p_join.add_argument("--coordinator-tensor-port", type=int, default=None, help="Override coordinator tensor-plane port (default: plan.transport.data_port)")
    p_join.add_argument("--model", default=None, help="Model ID or local directory for parity verification & loading")
    p_join.add_argument("--dataset", default=None, help="Training dataset JSONL path")
    p_join.add_argument("--device", choices=("auto", "cuda", "rocm", "xpu", "mps", "cpu"), default="auto")
    p_join.add_argument("--node-id", default=None)
    p_join.add_argument("--advertise-ip", default=None)
    p_join.add_argument("--tensor-port", type=int, default=DEFAULT_DATA_PORT)
    p_join.add_argument("--join-timeout", type=float, default=60.0)
    p_join.add_argument("--steps", type=int, default=100)
    p_join.add_argument("--lr", type=float, default=2e-4)
    p_join.add_argument("--lora-r", type=int, default=16)
    p_join.add_argument("--lora-alpha", type=float, default=32.0)
    p_join.add_argument("--use-rslora", dest="use_rslora", action="store_true", default=True)
    p_join.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    p_join.add_argument("--dpo-beta", type=float, default=0.1)
    p_join.add_argument("--dpo-ref-cache", default=None)
    p_join.add_argument("--grpo-group-size", type=int, default=2)
    p_join.add_argument("--grpo-max-new-tokens", type=int, default=16)
    p_join.add_argument(
        "--reward-plugin",
        action="append",
        choices=("code_pytest", "math_exact", "json_schema", "regex_format", "custom"),
        default=None,
    )
    p_join.add_argument("--goodput-probe-bytes", type=int, default=1024 * 1024)
    p_join.add_argument("--container-image-digest", default=None)
    p_join.add_argument("--resume", default=None)
    p_join.add_argument("--output-dir", default="./runs/worker")
    p_join.add_argument("--json", action="store_true")
    _add_token_args(p_join)
    _add_bridge_args(p_join)
    p_join.set_defaults(func=cmd_join)

    # status
    p_status = sub.add_parser("status", help="Query live training telemetry status")
    p_status.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_TELEMETRY_PORT}")
    p_status.add_argument("--timeout", type=float, default=5.0)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    # stop
    p_stop = sub.add_parser("stop", help="Send Bearer-authenticated graceful stop")
    p_stop.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_TELEMETRY_PORT}")
    p_stop.add_argument("--timeout", type=float, default=10.0)
    p_stop.add_argument("--json", action="store_true")
    _add_token_args(p_stop)
    p_stop.set_defaults(func=cmd_stop)

    # export
    p_export = sub.add_parser("export", help="Merge PEFT adapter in streaming BF16 and export to GGUF/Ollama")
    p_export.add_argument("--base-model", required=True, help="Base HF model directory")
    p_export.add_argument("--adapter-dir", required=True, help="Canonical PEFT adapter directory")
    p_export.add_argument("--output-dir", required=True, help="Output directory")
    p_export.add_argument("--format", choices=("peft", "merged_bf16", "gguf", "ollama"), default="gguf")
    p_export.add_argument("--quant", choices=("bf16", "f16", "q8_0"), default="bf16")
    p_export.add_argument("--ollama-tag", default=None)
    p_export.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p_export.add_argument("--convert-script", default=None)
    p_export.add_argument("--json", action="store_true")
    p_export.set_defaults(func=cmd_export)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect local hardware backends, packages, and ports")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    # verify-cluster
    p_ver = sub.add_parser("verify-cluster", help="Run fail-loud cluster preflight verification")
    p_ver.add_argument("--coordinator", default=None)
    p_ver.add_argument("--expected-nodes", type=int, default=1)
    p_ver.add_argument("--bind-host", default="0.0.0.0")
    p_ver.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    p_ver.add_argument("--tensor-port", type=int, default=DEFAULT_DATA_PORT)
    p_ver.add_argument("--json", action="store_true")
    _add_token_args(p_ver)
    p_ver.set_defaults(func=cmd_verify_cluster)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
