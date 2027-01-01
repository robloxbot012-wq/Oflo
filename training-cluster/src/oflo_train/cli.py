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
    negotiate_cluster_precision,
)
from oflo_train.control import (
    ControlClient,
    ControlClientError,
    ControlServer,
    LinkProbeMetrics,
    PreflightRunner,
)
from oflo_train.engine.data import DataCursor
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.loop_supervisor import (
    AtomicCheckpointStore,
    ContinuousLoopSupervisor,
    LoadedCheckpoint,
    LoopConfig,
    LoopRunResult,
    NanGuard,
    PromotionGate,
    RoundContext,
    RoundExecutionResult,
    evaluate_holdout_pipeline_1f1b,
    evaluate_holdout_solo,
    read_pause_file_reason,
)
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine, _is_oom_error, rechunk_microbatches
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
from oflo_train.export import export_pipeline, gather_peft_state_dict, save_canonical_peft_adapter
from oflo_train.model.calibrator import (
    DeviceProbeProfile,
    DeviceSlot,
    OomRecoveryController,
    calibrate_cluster,
    estimate_probe_from_device_spec,
    run_pass1_two_layer_probe,
)
from oflo_train.model.introspect import (
    compute_model_parity_digest,
    inspect_hf_model,
    resolve_model_source,
)
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.model.strata_experts import build_stage_optimizer
from oflo_train.oflo_bridge import InboxCursorReader, OfloStatusBridge, RunLockError, RunLockManager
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
    InvalidEndpointError,
    SecurityError,
    classify_link_class,
    generate_cluster_token,
    is_container_bridge_ip,
    is_container_bridge_nic,
    is_private_lan_ip,
    load_cluster_token,
    parse_http_endpoint,
)
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.trainer_backends import (
    BackendUnsupportedError,
    get_trainer_backend,
    list_trainer_backends,
)
from oflo_train.transport.nat_tcp import NatTcpTransport, TransportError, probe_tcp_data_handshake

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

    def set_on_stop(self, on_stop: Optional[Callable[[], None]]) -> None:
        already_stopped = False
        with self._lock:
            self._on_stop = on_stop
            already_stopped = self.stop_event.is_set()
        if already_stopped and on_stop is not None:
            try:
                on_stop()
            except Exception:
                pass

    def trigger(self, reason: str = "signal") -> None:
        with self._lock:
            if self.signal_received is None:
                self.signal_received = reason
            self.stop_event.set()
            should_ckpt = not self._checkpoint_done
            self._checkpoint_done = True
            on_stop_cb = self._on_stop
        if should_ckpt and self._on_checkpoint is not None:
            try:
                self._on_checkpoint(reason)
            except Exception:
                pass
        if on_stop_cb is not None:
            try:
                on_stop_cb()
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


def _add_continuous_loop_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--continuous",
        action="store_true",
        default=False,
        help="Run crash-safe continuous outer round loop instead of finite --steps",
    )
    parser.add_argument(
        "--steps-per-round",
        type=int,
        default=20,
        help="Optimizer steps executed per continuous round",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=0,
        help="Maximum continuous rounds to run (0 = infinite until stopped)",
    )
    parser.add_argument(
        "--eval-every-rounds",
        type=int,
        default=1,
        help="Run holdout evaluation and PromotionGate every N rounds",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=5,
        help="Consecutive round/worker failures before opening the circuit breaker",
    )
    parser.add_argument(
        "--rollback-eval-tolerance",
        type=float,
        default=0.05,
        help="Allow promotion when eval_loss <= best_eval_loss * (1 + tolerance)",
    )
    parser.add_argument(
        "--retry-base-sec",
        type=float,
        default=2.0,
        help="Base seconds for bounded exponential backoff retry on transient faults",
    )
    parser.add_argument(
        "--retry-max-sec",
        type=float,
        default=30.0,
        help="Maximum seconds for bounded exponential backoff retry",
    )
    parser.add_argument(
        "--pause-file",
        default=None,
        help="Path to pause-for-query.json; when present, checkpoint, empty VRAM cache, and pause",
    )
    parser.add_argument(
        "--stop-file",
        default=None,
        help="Path to stop-requested.flag; when present, checkpoint cleanly and exit 0",
    )
    parser.add_argument(
        "--schedule-start",
        default=None,
        help="Optional training window start HH:MM (24h clock, supports overnight wrap)",
    )
    parser.add_argument(
        "--schedule-end",
        default=None,
        help="Optional training window end HH:MM (24h clock, supports overnight wrap)",
    )
    parser.add_argument(
        "--worker-heartbeat-timeout",
        type=float,
        default=8.0,
        help="Seconds of stale worker heartbeat + closed data socket before triggering recovery",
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


def _detect_local_nic_info(ip_str: str) -> Tuple[str, float, str]:
    """Resolve `(nic_name, link_speed_mbps, link_class)` for a local or same-subnet IPv4 endpoint."""
    import ipaddress

    default_cls = classify_link_class(ip_str)
    try:
        target_ip = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return "primary", 1000.0, default_cls
    if not isinstance(target_ip, ipaddress.IPv4Address) or target_ip.is_loopback:
        return "primary", 1000.0, default_cls

    try:
        import psutil

        addrs = psutil.net_if_addrs()
        stats = psutil.net_if_stats()
    except Exception:
        return "primary", 1000.0, default_cls

    subnet_match: Optional[Tuple[str, float, str]] = None
    for nic_name, snics in addrs.items():
        if is_container_bridge_nic(nic_name):
            continue
        st = stats.get(nic_name)
        speed = float(st.speed) if (st is not None and st.speed and st.speed > 0) else 1000.0
        for snic in snics:
            if snic.family != socket.AF_INET:
                continue
            try:
                local_ip = ipaddress.ip_address(snic.address)
            except ValueError:
                continue
            if not isinstance(local_ip, ipaddress.IPv4Address) or local_ip.is_loopback:
                continue
            if local_ip == target_ip:
                return nic_name, speed, classify_link_class(ip_str, nic_name=nic_name, link_speed_mbps=speed)
            if subnet_match is None and snic.netmask:
                try:
                    iface = ipaddress.IPv4Interface(f"{snic.address}/{snic.netmask}")
                    if target_ip in iface.network:
                        subnet_match = (
                            nic_name,
                            speed,
                            classify_link_class(ip_str, nic_name=nic_name, link_speed_mbps=speed),
                        )
                except ValueError:
                    pass
    if subnet_match is not None:
        return subnet_match
    return "primary", 1000.0, default_cls


_LINK_CLASS_RANK: Dict[str, int] = {
    "direct_ethernet": 3,
    "lan_ethernet": 2,
    "wifi": 1,
}


def _discover_ranked_local_endpoints(
    port: int,
    *,
    preferred_ip: Optional[str] = None,
) -> List[AdvertisedEndpoint]:
    """Enumerate all private physical IPv4 NICs ordered strictly fastest-connectivity-first:
    `direct_ethernet > lan_ethernet > wifi`, then highest link speed descending.
    """
    import ipaddress

    endpoints: List[AdvertisedEndpoint] = []
    seen: set[str] = set()
    try:
        import psutil

        addrs = psutil.net_if_addrs()
        stats = psutil.net_if_stats()
    except Exception:
        addrs = {}
        stats = {}

    for nic_name, snics in addrs.items():
        if is_container_bridge_nic(nic_name):
            continue
        st = stats.get(nic_name)
        if st is not None and not st.isup:
            continue
        # Skip L3 virtual tunnels (WireGuard/OpenVPN/Wintun) that have no L2 hardware MAC
        # or report the Windows u32::MAX/1e6 (4294 Mbps) virtual adapter speed sentinel.
        link_family = getattr(psutil, "AF_LINK", None)
        if link_family is not None:
            has_real_mac = any(
                sn.family == link_family
                and bool(sn.address)
                and sn.address.replace("-", ":").lower() not in ("00:00:00:00:00:00", "00:00:00:00:00:00:00:e0")
                for sn in snics
            )
            if not has_real_mac:
                continue
        raw_speed = float(st.speed) if (st is not None and st.speed and st.speed > 0) else 1000.0
        if raw_speed == 4294.0:
            continue
        speed = raw_speed
        for snic in snics:
            if snic.family != socket.AF_INET:
                continue
            ip_str = snic.address.strip()
            if ip_str in seen:
                continue
            try:
                addr = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if not isinstance(addr, ipaddress.IPv4Address) or addr.is_loopback or addr.is_unspecified or addr.is_multicast:
                continue
            if not is_private_lan_ip(ip_str) or is_container_bridge_ip(ip_str, nic_name):
                continue
            lc = classify_link_class(ip_str, nic_name=nic_name, link_speed_mbps=speed)
            endpoints.append(
                AdvertisedEndpoint(
                    ip=ip_str,
                    port=port,
                    link_class=lc,  # type: ignore[arg-type]
                    nic_name=nic_name,
                    link_speed_mbps=speed,
                )
            )
            seen.add(ip_str)

    if preferred_ip:
        pref = preferred_ip.strip()
        if pref and pref not in seen:
            nic_name, speed, lc = _detect_local_nic_info(pref)
            endpoints.append(
                AdvertisedEndpoint(
                    ip=pref,
                    port=port,
                    link_class=lc,  # type: ignore[arg-type]
                    nic_name=nic_name,
                    link_speed_mbps=speed,
                )
            )

    endpoints.sort(
        key=lambda ep: (
            _LINK_CLASS_RANK.get(ep.link_class, 0),
            float(ep.link_speed_mbps or 0.0),
            1 if (preferred_ip and ep.ip == preferred_ip.strip()) else 0,
        ),
        reverse=True,
    )
    return endpoints


def _select_fastest_advertise_ip(
    explicit_ip: Optional[str],
    *,
    expected_nodes: int = 1,
    bind_host: Optional[str] = None,
) -> str:
    """Select the fastest local physical Ethernet IP unless an explicit non-loopback IP
    was supplied or the coordinator is explicitly bound to loopback (``127.0.0.1``)."""
    cleaned = (explicit_ip or "").strip()
    cleaned_bind = (bind_host or "").strip().lower()
    if cleaned_bind in ("127.0.0.1", "localhost", "::1"):
        return cleaned or "127.0.0.1"
    if cleaned and cleaned != "127.0.0.1":
        return cleaned
    if expected_nodes > 1:
        ranked = _discover_ranked_local_endpoints(DEFAULT_CONTROL_PORT)
        if ranked:
            return ranked[0].ip
    return cleaned or "127.0.0.1"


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

    ep_port = control_port if role == "coordinator" else data_port
    nic_name, link_speed_mbps, link_cls = _detect_local_nic_info(advertise_ip)
    primary_ep = AdvertisedEndpoint(
        ip=advertise_ip,
        port=ep_port,
        link_class=link_cls,  # type: ignore[arg-type]
        nic_name=nic_name,
        link_speed_mbps=link_speed_mbps,
    )
    if advertise_ip == "127.0.0.1":
        advertised_eps = [primary_ep]
    else:
        advertised_eps = _discover_ranked_local_endpoints(ep_port, preferred_ip=advertise_ip)
        if not advertised_eps:
            advertised_eps = [primary_ep]

    return NodeCapability(
        node_id=node_id,
        hostname=socket.gethostname(),
        role="coordinator" if role == "coordinator" else "worker",
        os_family=_detect_os_family(),  # type: ignore[arg-type]
        runtime_mode=runtime_mode,  # type: ignore[arg-type]
        devices=[dev_desc],
        ram_total_mb=ram_total_mb,
        ram_free_mb=ram_free_mb,
        advertised_endpoints=advertised_eps,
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
        eff_stage_idx = my_assign.stage_index if plan.parallelism_mode == "pipeline_1f1b" else 0
        eff_num_stages = len(plan.device_assignments) if plan.parallelism_mode == "pipeline_1f1b" else 1
        stage = load_pipeline_stage(
            spec,
            stage_index=eff_stage_idx,
            num_stages=eff_num_stages,
            layer_start=my_assign.layer_start,
            layer_end=my_assign.layer_end,
            device=device,
            compute_dtype=plan.compute_dtype,
            quantization_mode=plan.quantization_mode,
            lora_config=plan.lora_config,
            grad_checkpointing=my_assign.grad_checkpointing,
            backend=backend,
            strata_config=plan.strata_offload if plan.strata_offload.active else None,
            strata_vram_cache_mb=my_assign.strata_vram_cache_mb if my_assign.strata_active else None,
            strata_ram_cache_mb=my_assign.strata_ram_cache_mb if my_assign.strata_active else None,
            strata_nvme_cache_dir=my_assign.strata_nvme_cache_dir if my_assign.strata_active else None,
        )

    # Optional resume from atomic checkpoint or legacy canonical PEFT adapter directory
    if resume_checkpoint:
        loaded_resume = AtomicCheckpointStore.resolve_resume(resume_checkpoint)
        if loaded_resume is not None and loaded_resume.adapter_state_dict:
            stage.load_adapter_state_dict(loaded_resume.adapter_state_dict, strict=False)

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
        strata_snap = (
            stage.strata_store.telemetry_snapshot()
            if getattr(stage, "strata_store", None) is not None
            else None
        )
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
                **({"strata_training": strata_snap} if strata_snap is not None else {}),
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
            opt = build_stage_optimizer(stage, lr=float(lr), weight_decay=0.01)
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
            # Synchronize completion before any worker closes its TCP socket (prevents tail truncation on Wi-Fi)
            done_step = pipe_eng._next_wire_step()
            transport.allreduce_scalar_f64(
                1.0,
                op="sum",
                step_id=done_step,
                tag="peft_gather_done",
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

        # Shard dataset ordering across DiLoCo replicas so each node contributes distinct examples
        rank_rows = (
            _rotate_rows_by_cursor(rows, rank * max(1, len(rows) // max(1, num_stages)))
            if len(rows) >= 2 * max(1, num_stages)
            else rows
        )

        steps_done = 0
        round_idx = 0
        while steps_done < total_steps:
            stop_step = diloco._next_wire_step()
            stop_flag = transport.allreduce_scalar_f64(
                1.0 if shutdown.stop_event.is_set() else 0.0,
                op="max",
                step_id=stop_step,
                tag="stop_check",
            )
            if stop_flag > 0.5:
                break
            # Adjust final round h_sync if total_steps isn't an exact multiple of h_sync
            rem = total_steps - steps_done
            diloco.h_sync = min(h_sync, rem)
            round_idx += 1

            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                batches = _build_sft_batches(
                    rank_rows,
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
# Continuous Looped Execution Core (Solo, 1F1B & Weighted DiLoCo Coordinator/Worker)
# ---------------------------------------------------------------------------


def _lora_spec_to_peft_dict(lora_spec: LoraConfigSpec) -> Dict[str, Any]:
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(lora_spec.r),
        "lora_alpha": int(lora_spec.alpha),
        "lora_dropout": float(lora_spec.dropout),
        "use_rslora": bool(lora_spec.use_rslora),
        "target_modules": list(lora_spec.target_modules),
        "bias": lora_spec.bias,
    }


def _read_static_dataset_rows(dataset_path: Optional[str]) -> List[Dict[str, Any]]:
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
    return rows


def _split_train_and_holdout(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_rows = list(rows)
    if len(all_rows) >= 8:
        n_holdout = min(64, max(2, len(all_rows) // 7))
        return all_rows[:-n_holdout], all_rows[-n_holdout:]
    return all_rows, list(all_rows)


def _rotate_rows_by_cursor(
    rows: Sequence[Dict[str, Any]],
    offset: int,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    n = len(rows)
    start = int(offset) % n
    return list(rows[start:]) + list(rows[:start])


def _pack_1f1b_mbs_for_broadcast(
    mbs: Sequence[Mapping[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Pack a list of microbatch tensor dicts into a flat state_dict for lossless lockstep broadcast."""
    packed: Dict[str, torch.Tensor] = {
        "__n_mbs__": torch.tensor([len(mbs)], dtype=torch.int64),
    }
    for i, mb in enumerate(mbs):
        for k, v in mb.items():
            if isinstance(v, torch.Tensor):
                packed[f"mb.{i}.{k}"] = v.detach().cpu().contiguous()
    return packed


def _unpack_1f1b_mbs_from_broadcast(
    packed: Mapping[str, torch.Tensor],
) -> List[Dict[str, torch.Tensor]]:
    n_mbs = int(packed["__n_mbs__"].item())
    mbs: List[Dict[str, torch.Tensor]] = [{} for _ in range(max(0, n_mbs))]
    for full_k, tensor in packed.items():
        if not full_k.startswith("mb."):
            continue
        parts = full_k.split(".", 2)
        if len(parts) == 3:
            idx = int(parts[1])
            if 0 <= idx < len(mbs):
                mbs[idx][parts[2]] = tensor
    return mbs


def _pack_grpo_prompts_for_broadcast(
    p_ids: torch.Tensor,
    p_msk: torch.Tensor,
    metas: Sequence[Mapping[str, Any]],
) -> Dict[str, torch.Tensor]:
    meta_bytes = json.dumps(list(metas), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {
        "p_ids": p_ids.detach().cpu().contiguous(),
        "p_msk": p_msk.detach().cpu().contiguous(),
        "metas_utf8": torch.tensor(list(meta_bytes), dtype=torch.uint8),
    }


def _unpack_grpo_prompts_from_broadcast(
    packed: Mapping[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    p_ids = packed["p_ids"]
    p_msk = packed["p_msk"]
    meta_bytes = bytes(packed["metas_utf8"].tolist())
    metas = json.loads(meta_bytes.decode("utf-8")) if meta_bytes else []
    return p_ids, p_msk, metas


class _WorkerLivenessWatchdog:
    """Monitors worker TCP sockets + 1 Hz heartbeats on Coordinator to detect dead peers quickly."""

    def __init__(
        self,
        *,
        ctrl_srv: ControlServer,
        get_transport: Callable[[], Optional[NatTcpTransport]],
        coord_node_id: str,
        heartbeat_timeout_sec: float,
        is_paused: Callable[[], bool],
    ) -> None:
        self._ctrl_srv = ctrl_srv
        self._get_transport = get_transport
        self._coord_node_id = coord_node_id
        self._timeout = max(2.0, float(heartbeat_timeout_sec))
        self._is_paused = is_paused
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._armed_mono = time.monotonic()

    def reset_timer(self) -> None:
        self._armed_mono = time.monotonic()

    def start(self) -> "_WorkerLivenessWatchdog":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._armed_mono = time.monotonic()

        def _watch() -> None:
            while not self._stop.is_set():
                self._stop.wait(0.5)
                if self._stop.is_set() or self._is_paused():
                    self._armed_mono = time.monotonic()
                    continue
                transport = self._get_transport()
                if transport is None or getattr(transport, "_closed", True):
                    self._armed_mono = time.monotonic()
                    continue
                ranks = self._ctrl_srv.get_ranks()
                rank_to_node = {r: nid for nid, r in ranks.items()}
                with self._ctrl_srv._lock:
                    hb_map = dict(getattr(self._ctrl_srv, "_heartbeat_monotonic", {}))
                now = time.monotonic()
                for peer_rank, peer in list(getattr(transport, "_peers", {}).items()):
                    if peer.sock is not None:
                        continue
                    nid = rank_to_node.get(peer_rank)
                    if not nid or nid == self._coord_node_id:
                        continue
                    last_hb = max(self._armed_mono, float(hb_map.get(nid, 0.0)))
                    if (now - last_hb) > self._timeout:
                        try:
                            transport.close()
                        except Exception:
                            pass
                        break

        self._thread = threading.Thread(
            target=_watch,
            name="oflo-worker-liveness-watchdog",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "_WorkerLivenessWatchdog":
        return self.start()

    def __exit__(self, *_a: Any) -> None:
        self.stop()


def _run_solo_guarded_step(
    *,
    workload: str,
    stage: Any,
    device: torch.device,
    opt: torch.optim.Optimizer,
    nan_guard: NanGuard,
    oom_controller: OomRecoveryController,
    backend: DeviceBackend,
    step_id: int,
    sft: Optional[SFTWorkload],
    dpo: Optional[DPOWorkload],
    grpo: Optional[GRPOWorkload],
    batch: Any,
    tokenizer: Any,
) -> Tuple[WorkloadStepResult, bool]:
    """Execute one Solo step with OOM step-down/step-up and pre-step NanGuard protection."""
    import math as _math

    for attempt in range(4):
        nan_guard.capture_pre_step_snapshot(stage)
        t0 = time.perf_counter()
        try:
            stage.train()
            opt.zero_grad(set_to_none=True)
            if workload == "sft":
                assert sft is not None
                mb = {k: v.to(device) for k, v in batch.items()}
                if hasattr(stage, "is_last_stage"):
                    out = stage(
                        input_ids=mb["input_ids"],
                        attention_mask=mb.get("attention_mask"),
                        labels=mb["labels"],
                        use_cache=False,
                        return_logits=False,
                        chunk_size=sft.config.chunk_size,
                        loss_reduction="mean",
                    )
                    assert out.loss is not None
                    loss_t = out.loss
                    valid_tokens = int(out.valid_tokens)
                else:
                    out = stage(
                        input_ids=mb["input_ids"],
                        attention_mask=mb.get("attention_mask"),
                        use_cache=False,
                        return_logits=True,
                    )
                    logits = out.logits if hasattr(out, "logits") else out
                    loss_t, valid_tokens = sft.compute_loss(logits, mb["labels"])
                loss_t.backward()
                if hasattr(stage, "global_grad_norm_sq_local"):
                    sq = float(stage.global_grad_norm_sq_local())
                    gn = _math.sqrt(max(0.0, sq)) if _math.isfinite(sq) else sq
                    if sft.config.max_grad_norm > 0.0 and _math.isfinite(gn) and gn > sft.config.max_grad_norm:
                        stage.scale_all_grads(sft.config.max_grad_norm / (gn + 1e-6))
                else:
                    trainable = [p for p in stage.parameters() if p.requires_grad and p.grad is not None]
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(trainable, sft.config.max_grad_norm).item()
                        if trainable
                        else 0.0
                    )
                loss_val = float(loss_t.detach().item())
                ng_res = nan_guard.guarded_optimizer_step(
                    model=stage,
                    optimizer=opt,
                    loss=loss_val,
                    grad_norm=gn,
                    step_id=step_id,
                )
                res = WorkloadStepResult(
                    workload="sft",
                    loss=loss_val,
                    grad_norm=gn,
                    tokens_processed=valid_tokens,
                    step_time_sec=time.perf_counter() - t0,
                )
            elif workload == "dpo":
                assert dpo is not None
                mb = {k: v.to(device) for k, v in batch.items()}
                ref_c, ref_r, hits, misses = dpo.get_reference_logprobs(stage, mb)
                pol_c, pol_r, c_tok, r_tok = dpo.compute_paired_logprobs(stage, mb, disable_adapters=False)
                from oflo_train.engine.workloads import compute_dpo_loss

                loss_t, metrics = compute_dpo_loss(
                    pol_c,
                    pol_r,
                    ref_c,
                    ref_r,
                    beta=dpo.config.beta,
                    label_smoothing=dpo.config.label_smoothing,
                )
                loss_t.backward()
                if hasattr(stage, "global_grad_norm_sq_local"):
                    sq = float(stage.global_grad_norm_sq_local())
                    gn = _math.sqrt(max(0.0, sq)) if _math.isfinite(sq) else sq
                    if dpo.config.max_grad_norm > 0.0 and _math.isfinite(gn) and gn > dpo.config.max_grad_norm:
                        stage.scale_all_grads(dpo.config.max_grad_norm / (gn + 1e-6))
                else:
                    trainable = [p for p in stage.parameters() if p.requires_grad and p.grad is not None]
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(trainable, dpo.config.max_grad_norm).item()
                        if trainable
                        else 0.0
                    )
                loss_val = float(loss_t.detach().item())
                ng_res = nan_guard.guarded_optimizer_step(
                    model=stage,
                    optimizer=opt,
                    loss=loss_val,
                    grad_norm=gn,
                    step_id=step_id,
                )
                metrics["ref_cache_hits"] = float(hits)
                metrics["ref_cache_misses"] = float(misses)
                res = WorkloadStepResult(
                    workload="dpo",
                    loss=loss_val,
                    grad_norm=gn,
                    tokens_processed=int((c_tok.sum() + r_tok.sum()).item()),
                    step_time_sec=time.perf_counter() - t0,
                    workload_metrics=metrics,
                )
            else:
                assert grpo is not None
                p_ids, p_msk, metas = batch
                # Capture pre-step snapshot and run GRPO step; verify finiteness post-step fallback
                res = grpo.step_solo(stage, p_ids.to(device), p_msk.to(device), tokenizer, metas, opt)
                ng_res = nan_guard.inspect_before_step(
                    model=stage,
                    optimizer=opt,
                    loss=res.loss,
                    grad_norm=res.grad_norm,
                    step_id=step_id,
                )

            if ng_res.ok and _math.isfinite(res.loss):
                used_mb, _free_mb, total_mb = backend.memory_stats_mb(device.index or 0)
                up_dec = oom_controller.on_step_success(
                    step_id,
                    peak_mem_ratio=float(used_mb) / max(1.0, float(total_mb)),
                )
                if up_dec.action == "step_up":
                    stage.set_gradient_checkpointing(up_dec.grad_checkpointing)
            return res, (not ng_res.ok)
        except BaseException as exc:
            if not _is_oom_error(exc) or attempt >= 3:
                raise
            opt.zero_grad(set_to_none=True)
            backend.empty_cache(device.index or 0)
            dec = oom_controller.on_oom(step_id)
            stage.set_gradient_checkpointing(dec.grad_checkpointing)
            if isinstance(batch, Mapping):
                rechunked = rechunk_microbatches([batch], dec.micro_batch_size)
                if rechunked:
                    batch = rechunked[0]
    raise RuntimeError(f"Unrecoverable OOM in solo step {step_id}")


def _run_continuous_coordinator_loop(
    *,
    plan: ClusterPlan,
    node_id: str,
    model_path: str,
    backend: DeviceBackend,
    transport: Optional[NatTcpTransport],
    token: str,
    bind_host: str,
    actual_data_port: int,
    join_timeout: float,
    args: argparse.Namespace,
    output_dir: Path,
    shutdown: GracefulShutdownController,
    hub: TelemetryHub,
    ctrl_srv: Optional[ControlServer] = None,
) -> LoopRunResult:
    """Run crash-safe continuous looped training on the Coordinator (Solo, 1F1B, or DiLoCo)."""
    with _MODEL_LOAD_LOCK:
        spec = inspect_hf_model(model_path)
        tokenizer = _load_tokenizer(
            model_path,
            vocab_size=spec.vocab_size,
            eos_id=getattr(spec.config, "eos_token_id", 2),
            pad_id=getattr(spec.config, "pad_token_id", 0),
        )
        my_assign = next(
            (a for a in plan.device_assignments if a.node_id == node_id),
            plan.device_assignments[0],
        )
        device = backend.torch_device(my_assign.device_index)
        eff_stage_idx = my_assign.stage_index if plan.parallelism_mode == "pipeline_1f1b" else 0
        eff_num_stages = len(plan.device_assignments) if plan.parallelism_mode == "pipeline_1f1b" else 1
        stage = load_pipeline_stage(
            spec,
            stage_index=eff_stage_idx,
            num_stages=eff_num_stages,
            layer_start=my_assign.layer_start,
            layer_end=my_assign.layer_end,
            device=device,
            compute_dtype=plan.compute_dtype,
            quantization_mode=plan.quantization_mode,
            lora_config=plan.lora_config,
            grad_checkpointing=my_assign.grad_checkpointing,
            backend=backend,
            strata_config=plan.strata_offload if plan.strata_offload.active else None,
            strata_vram_cache_mb=my_assign.strata_vram_cache_mb if my_assign.strata_active else None,
            strata_ram_cache_mb=my_assign.strata_ram_cache_mb if my_assign.strata_active else None,
            strata_nvme_cache_dir=my_assign.strata_nvme_cache_dir if my_assign.strata_active else None,
        )

    adapter_cfg = _lora_spec_to_peft_dict(plan.lora_config)
    mode = plan.parallelism_mode
    workload = plan.workload
    num_stages = len(plan.device_assignments)
    static_rows = _read_static_dataset_rows(args.dataset)
    train_rows, holdout_rows = _split_train_and_holdout(static_rows)
    live_rows: List[Dict[str, Any]] = list(train_rows)

    holdout_batches = _build_sft_batches(
        holdout_rows,
        tokenizer,
        max_seq_len=plan.max_seq_len,
        micro_batch_size=max(1, min(my_assign.micro_batch_size, 2)),
        num_microbatches=2,
        vocab_size=spec.vocab_size,
    )

    oom_ctrl = OomRecoveryController(
        global_batch_size=plan.global_batch_size,
        micro_batch_size=my_assign.micro_batch_size,
        num_microbatches=plan.num_microbatches,
        grad_accum_steps=my_assign.grad_accum_steps,
        grad_checkpointing=my_assign.grad_checkpointing,
        max_seq_len=plan.max_seq_len,
        num_stages=num_stages if mode == "pipeline_1f1b" else 1,
        parallelism_mode=mode,
    )
    nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-7)
    ckpt_store = AtomicCheckpointStore(output_dir)
    promo_gate = PromotionGate(
        ckpt_store,
        output_dir=output_dir,
        rollback_eval_tolerance=float(args.rollback_eval_tolerance),
    )

    opt = torch.optim.AdamW(stage.trainable_parameters(), lr=float(args.lr), weight_decay=0.01)
    transport_ref: List[Optional[NatTcpTransport]] = [transport]
    pipe_eng: Optional[Asymmetric1F1BEngine] = None
    diloco_eng: Optional[WeightedDiLoCoEngine] = None
    if mode == "pipeline_1f1b":
        assert transport is not None
        pipe_eng = Asymmetric1F1BEngine(
            stage,
            transport,
            optimizer=opt,
            backend=backend,
            oom_controller=oom_ctrl,
            nan_guard=nan_guard,
            fwd_codec=plan.transport.fwd_codec,
            bwd_codec=plan.transport.bwd_codec,
            enforce_min_microbatches=True,
        )
    elif mode == "weighted_diloco":
        assert transport is not None
        diloco_eng = WeightedDiLoCoEngine(
            stage,
            transport,
            h_sync=max(1, min(int(plan.diloco_sync_steps), int(args.steps_per_round))),
            micro_batch_size=my_assign.micro_batch_size,
            grad_accum_steps=my_assign.grad_accum_steps,
            optimizer=opt,
            coll_codec=plan.transport.coll_codec,
            backend=backend,
            oom_controller=oom_ctrl,
            nan_guard=nan_guard,
            device=device,
        )

    def _next_wire_step() -> int:
        if pipe_eng is not None:
            return pipe_eng._next_wire_step()
        if diloco_eng is not None:
            return diloco_eng._next_wire_step()
        return 0

    ref_cache: Optional[RefLogProbCache] = None
    if workload == "dpo" and (mode != "pipeline_1f1b" or stage.is_last_stage):
        db_path = Path(args.dpo_ref_cache) if args.dpo_ref_cache else (output_dir / "dpo_ref_cache.sqlite")
        ref_cache = RefLogProbCache(db_path)

    dpo_key = RefCacheKey.from_parity(plan.parity) if workload == "dpo" else None
    verifier = _build_reward_verifier(args.reward_plugin) if workload == "grpo" else None
    sft_wl = SFTWorkload(SFTWorkloadConfig()) if workload == "sft" else None
    dpo_wl = (
        DPOWorkload(
            DPOWorkloadConfig(beta=float(args.dpo_beta), pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0)),
            ref_cache=ref_cache,
            cache_key=dpo_key if (mode != "pipeline_1f1b" or stage.is_last_stage) else None,
        )
        if workload == "dpo"
        else None
    )
    grpo_wl = (
        GRPOWorkload(
            GRPOWorkloadConfig(
                group_size=max(2, int(args.grpo_group_size)),
                max_new_tokens=max(2, int(args.grpo_max_new_tokens)),
                decode_microbatch_size=max(1, min(my_assign.micro_batch_size, 2)),
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
            ),
            reward_verifier=verifier,
        )
        if workload == "grpo"
        else None
    )

    needs_resync = [mode in ("pipeline_1f1b", "weighted_diloco")]
    last_known_full_adapter: List[Optional[Dict[str, torch.Tensor]]] = [None]
    last_promo_rollbacks = [0]
    paused_mid_round_notified = [False]
    is_currently_paused = [False]

    def _emit_step_telemetry(
        *,
        step_num: int,
        round_num: int,
        completed_rounds: int,
        res: WorkloadStepResult,
        supervisor_ref: ContinuousLoopSupervisor,
    ) -> None:
        coord_tel = _sample_node_telemetry(
            backend=backend,
            role="coordinator",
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
        cur_lr = float(opt.param_groups[0]["lr"]) if opt.param_groups else float(args.lr)
        hub.update_status(
            {
                "state": "running",
                "continuous_enabled": True,
                "parallelism_mode": mode,
                "workload": workload,
                "trainer_backend": plan.trainer_backend,
                "round": round_num,
                "completed_rounds": completed_rounds,
                "step": step_num,
                "total_steps": int(args.max_rounds) * int(args.steps_per_round) if int(args.max_rounds) > 0 else 0,
                "loss": res.loss,
                "grad_norm": res.grad_norm,
                "learning_rate": cur_lr,
                "tokens_per_sec": res.tokens_per_sec,
                "workload_metrics": dict(res.workload_metrics),
                "nodes": [n.model_dump(mode="json") for n in all_nodes],
                "loop_health": supervisor_ref.loop_health,
                "pause_reason": supervisor_ref.pause_reason,
                "best_eval_loss": supervisor_ref.promotion_gate.best_eval_loss,
                "best_adapter_version": supervisor_ref.promotion_gate.best_adapter_version,
                "rollback_count": supervisor_ref.total_rollback_count,
                "consecutive_failures": supervisor_ref.consecutive_failures,
                "consecutive_rejections": supervisor_ref.promotion_gate.consecutive_rejections,
                "promoted_count": supervisor_ref.promotion_gate.promoted_count,
            }
        )

    def _send_round_ctrl(
        action_code: int,
        round_num: int,
        steps_n: int,
        lr_val: float,
        resync_flag: bool,
        eval_flag: bool,
        sample_offset: int = 0,
    ) -> None:
        t = transport_ref[0]
        if t is None or getattr(t, "_closed", True):
            raise TransportError("Cannot broadcast round control: transport is closed or unavailable.")
        ctrl_step = _next_wire_step()
        pkg = {
            "ctrl": torch.tensor(
                [
                    float(action_code),
                    float(round_num),
                    float(steps_n),
                    float(lr_val),
                    1.0 if resync_flag else 0.0,
                    1.0 if eval_flag else 0.0,
                ],
                dtype=torch.float32,
            ),
            "meta_i64": torch.tensor(
                [
                    int(action_code),
                    int(round_num),
                    int(steps_n),
                    int(sample_offset),
                ],
                dtype=torch.int64,
            ),
        }
        t.broadcast_state_dict(pkg, src_rank=0, step_id=ctrl_step, codec="fp32_raw", device="cpu")
        if action_code == 0 and resync_flag:
            sd_to_bcast = last_known_full_adapter[0] or supervisor.resumed_adapter_state_dict
            if not sd_to_bcast:
                best_c = ckpt_store.load_best_valid() or ckpt_store.load_latest_valid()
                if best_c is not None and best_c.adapter_state_dict:
                    sd_to_bcast = best_c.adapter_state_dict
                else:
                    sd_to_bcast = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            bcast_step = _next_wire_step()
            t.broadcast_state_dict(sd_to_bcast, src_rank=0, step_id=bcast_step, codec="fp32_raw", device="cpu")
            stage.load_adapter_state_dict(sd_to_bcast, strict=False)
            for pg in opt.param_groups:
                pg["lr"] = float(lr_val)
            if diloco_eng is not None:
                diloco_eng._anchor_state = {
                    k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                    for k, v in stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True).items()
                }

    def _on_worker_rejoin(_cap: NodeCapability, worker_rank: int) -> None:
        # If a killed worker restarts fast (before watchdog triggers) and re-registers on :29500
        # while Coordinator's OLD :29510 NatTcpTransport is still open, close the stale transport
        # BEFORE POST /v1/register returns 200 so the worker never connects to stale seq/step state.
        # If _on_recover already opened a fresh listener (peer.connected_once is False), leave it open!
        t = transport_ref[0]
        if t is None or getattr(t, "_closed", True):
            return
        peer = getattr(t, "_peers", {}).get(worker_rank)
        if peer is None or getattr(peer, "connected_once", False):
            try:
                t.close()
            except Exception:
                pass

    def _on_pause_enter(_reason: str) -> None:
        is_currently_paused[0] = True
        if ctrl_srv is not None:
            ctrl_srv.set_state("paused")
        if mode in ("pipeline_1f1b", "weighted_diloco") and not paused_mid_round_notified[0]:
            try:
                cur_lr = float(opt.param_groups[0]["lr"]) if opt.param_groups else float(args.lr)
                _send_round_ctrl(1, supervisor.round_num, int(args.steps_per_round), cur_lr, False, False)
            except Exception:
                pass
        paused_mid_round_notified[0] = False

    def _on_pause_exit() -> None:
        is_currently_paused[0] = False
        if ctrl_srv is not None:
            ctrl_srv.set_state("running")

    def _on_inbox_rows(new_rows: List[Dict[str, Any]]) -> None:
        live_rows.extend(new_rows)

    watchdog: Optional[_WorkerLivenessWatchdog] = None

    def _on_recover(loaded_ckpt: Optional[LoadedCheckpoint], _fail_count: int) -> None:
        if loaded_ckpt is not None and loaded_ckpt.adapter_state_dict:
            last_known_full_adapter[0] = dict(loaded_ckpt.adapter_state_dict)
        if mode == "solo":
            return
        assert ctrl_srv is not None
        ctrl_srv.set_state("recovering")
        old_t = transport_ref[0]
        if old_t is not None:
            old_t.close()
        new_t = NatTcpTransport(
            rank=0,
            world_size=num_stages,
            token=token,
            bind_host=bind_host,
            data_port=actual_data_port,
            listen=True,
            fwd_codec=plan.transport.fwd_codec,
            bwd_codec=plan.transport.bwd_codec,
            coll_codec=plan.transport.coll_codec,
            reconnect_timeout_sec=min(float(join_timeout), 15.0),
        )
        transport_ref[0] = new_t
        deadline = time.monotonic() + float(join_timeout)
        connected = False
        while time.monotonic() < deadline and not supervisor.should_stop():
            try:
                new_t.wait_until_connected(timeout_sec=0.5)
                connected = True
                break
            except TimeoutError:
                continue
        if not connected:
            new_t.close()
            raise TimeoutError(
                f"Worker(s) failed to rejoin tensor port :{actual_data_port} within {join_timeout}s."
            )
        if pipe_eng is not None:
            pipe_eng.transport = new_t
            pipe_eng._wire_step_seq = 0
        if diloco_eng is not None:
            diloco_eng.transport = new_t
            diloco_eng._wire_step_seq = 0
        needs_resync[0] = True
        if watchdog is not None:
            watchdog.reset_timer()
        ctrl_srv.set_state("running")

    loop_cfg = LoopConfig(
        output_dir=output_dir,
        steps_per_round=max(1, int(args.steps_per_round)),
        max_rounds=max(0, int(args.max_rounds)),
        eval_every_rounds=max(1, int(args.eval_every_rounds)),
        max_consecutive_failures=max(1, int(args.max_consecutive_failures)),
        rollback_eval_tolerance=max(0.0, float(args.rollback_eval_tolerance)),
        retry_base_sec=max(0.05, float(args.retry_base_sec)),
        retry_max_sec=max(0.1, float(args.retry_max_sec)),
        pause_file=Path(args.pause_file) if args.pause_file else None,
        stop_file=Path(args.stop_file) if args.stop_file else None,
        schedule_start=args.schedule_start,
        schedule_end=args.schedule_end,
        inbox_path=Path(args.oflo_inbox) if args.oflo_inbox else None,
        resume_path=Path(args.resume) if args.resume else None,
        node_id=node_id,
        is_coordinator=True,
    )

    supervisor = ContinuousLoopSupervisor(
        loop_cfg,
        backend=backend,
        model=stage,
        optimizer=opt,
        adapter_config=adapter_cfg,
        checkpoint_store=ckpt_store,
        nan_guard=nan_guard,
        promotion_gate=promo_gate,
        oom_controller=oom_ctrl,
        data_cursor=DataCursor(rank=0, world_size=num_stages if mode != "solo" else 1),
        telemetry_hub=hub,
        stop_event=shutdown.stop_event,
        on_pause_enter=_on_pause_enter,
        on_pause_exit=_on_pause_exit,
        on_recover=_on_recover,
        on_inbox_rows=_on_inbox_rows,
    )

    def _round_runner(ctx: RoundContext) -> RoundExecutionResult:
        # Detect if PromotionGate rolled back on the previous round -> force weight resync to workers
        if promo_gate.rollback_count > last_promo_rollbacks[0]:
            last_promo_rollbacks[0] = promo_gate.rollback_count
            best_ckpt = ckpt_store.load_best_valid()
            if best_ckpt is not None:
                last_known_full_adapter[0] = dict(best_ckpt.adapter_state_dict)
            needs_resync[0] = True

        ordered_rows = _rotate_rows_by_cursor(live_rows, ctx.data_cursor.sample_offset)
        cur_lr = float(opt.param_groups[0]["lr"]) if opt.param_groups else float(args.lr)
        should_eval_round = (
            loop_cfg.eval_every_rounds > 0 and (ctx.round_num % loop_cfg.eval_every_rounds == 0)
        )

        # ---- Solo Round ----
        if mode == "solo":
            losses: List[float] = []
            last_gn: Optional[float] = None
            last_tps = 0.0
            last_wm: Dict[str, float] = {}
            steps_exec = 0

            if workload == "sft":
                batches = _build_sft_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=oom_ctrl.micro_batch_size,
                    num_microbatches=ctx.steps_per_round,
                    vocab_size=spec.vocab_size,
                )
            elif workload == "dpo":
                batches = _build_dpo_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=oom_ctrl.micro_batch_size,
                    num_microbatches=ctx.steps_per_round,
                    vocab_size=spec.vocab_size,
                )
            else:
                p_ids, p_msk, metas = _build_grpo_prompts(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    prompts_per_step=max(1, oom_ctrl.micro_batch_size),
                    vocab_size=spec.vocab_size,
                )
                batches = [(p_ids, p_msk, metas) for _ in range(ctx.steps_per_round)]

            for i in range(ctx.steps_per_round):
                if ctx.should_stop():
                    return RoundExecutionResult(
                        steps_executed=steps_exec,
                        loss=(sum(losses) / len(losses)) if losses else None,
                        grad_norm=last_gn,
                        learning_rate=float(opt.param_groups[0]["lr"]),
                        tokens_per_sec=last_tps,
                        workload_metrics=last_wm,
                        data_cursor=ctx.data_cursor,
                        adapter_state_dict=stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                        adapter_config=adapter_cfg,
                        optimizer_state=opt.state_dict(),
                        stopped_mid_round=True,
                    )
                p_reason = ctx.check_pause_reason()
                if p_reason is not None:
                    return RoundExecutionResult(
                        steps_executed=steps_exec,
                        loss=(sum(losses) / len(losses)) if losses else None,
                        grad_norm=last_gn,
                        learning_rate=float(opt.param_groups[0]["lr"]),
                        tokens_per_sec=last_tps,
                        workload_metrics=last_wm,
                        data_cursor=ctx.data_cursor,
                        adapter_state_dict=stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                        adapter_config=adapter_cfg,
                        optimizer_state=opt.state_dict(),
                        paused_mid_round=True,
                        pause_reason=p_reason,
                    )
                res, rolled_back = _run_solo_guarded_step(
                    workload=workload,
                    stage=stage,
                    device=device,
                    opt=opt,
                    nan_guard=ctx.nan_guard,
                    oom_controller=oom_ctrl,
                    backend=backend,
                    step_id=ctx.global_step + steps_exec + 1,
                    sft=sft_wl,
                    dpo=dpo_wl,
                    grpo=grpo_wl,
                    batch=batches[i % len(batches)],
                    tokenizer=tokenizer,
                )
                steps_exec += 1
                ctx.data_cursor.sample_offset += max(1, oom_ctrl.micro_batch_size)
                if not rolled_back and res.loss == res.loss:
                    losses.append(res.loss)
                last_gn = res.grad_norm
                last_tps = res.tokens_per_sec
                last_wm = dict(res.workload_metrics)
                _emit_step_telemetry(
                    step_num=ctx.global_step + steps_exec,
                    round_num=ctx.round_num,
                    completed_rounds=ctx.completed_rounds,
                    res=res,
                    supervisor_ref=supervisor,
                )

            return RoundExecutionResult(
                steps_executed=steps_exec,
                loss=(sum(losses) / len(losses)) if losses else None,
                grad_norm=last_gn,
                learning_rate=float(opt.param_groups[0]["lr"]),
                tokens_per_sec=last_tps,
                workload_metrics=last_wm,
                data_cursor=ctx.data_cursor,
                adapter_state_dict=stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                adapter_config=adapter_cfg,
                optimizer_state=opt.state_dict(),
            )

        # ---- Multi-Node 1F1B Round ----
        if mode == "pipeline_1f1b":
            assert pipe_eng is not None and transport_ref[0] is not None
            t = transport_ref[0]
            _send_round_ctrl(
                0,
                ctx.round_num,
                ctx.steps_per_round,
                cur_lr,
                needs_resync[0],
                should_eval_round,
                sample_offset=ctx.data_cursor.sample_offset,
            )
            needs_resync[0] = False

            num_mbs = max(plan.num_microbatches, 4 * num_stages)
            losses = []
            last_gn = None
            last_tps = 0.0
            last_wm = {}
            steps_exec = 0

            if workload == "sft":
                mbs = _build_sft_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=oom_ctrl.micro_batch_size,
                    num_microbatches=num_mbs,
                    vocab_size=spec.vocab_size,
                )
                batch_wire = pipe_eng._next_wire_step()
                t.broadcast_state_dict(
                    _pack_1f1b_mbs_for_broadcast(mbs),
                    src_rank=0,
                    step_id=batch_wire,
                    codec="fp32_raw",
                    device="cpu",
                )
            elif workload == "dpo":
                mbs = _build_dpo_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=oom_ctrl.micro_batch_size,
                    num_microbatches=num_mbs,
                    vocab_size=spec.vocab_size,
                )
                batch_wire = pipe_eng._next_wire_step()
                t.broadcast_state_dict(
                    _pack_1f1b_mbs_for_broadcast(mbs),
                    src_rank=0,
                    step_id=batch_wire,
                    codec="fp32_raw",
                    device="cpu",
                )
            else:
                g = max(2, int(args.grpo_group_size))
                prompts_needed = max(1, (4 * num_stages + g - 1) // g)
                p_ids, p_msk, metas = _build_grpo_prompts(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    prompts_per_step=prompts_needed,
                    vocab_size=spec.vocab_size,
                )
                batch_wire = pipe_eng._next_wire_step()
                t.broadcast_state_dict(
                    _pack_grpo_prompts_for_broadcast(p_ids, p_msk, metas),
                    src_rank=0,
                    step_id=batch_wire,
                    codec="fp32_raw",
                    device="cpu",
                )

            def _gather_full_1f1b_adapter() -> Dict[str, torch.Tensor]:
                g_step = pipe_eng._next_wire_step()
                local_peft = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
                gathered_map = t.gather_state_dict(
                    local_peft,
                    dst_rank=0,
                    step_id=g_step,
                    codec="fp32_raw",
                    device=torch.device("cpu"),
                )
                assert gathered_map is not None
                stage_dicts_local = (
                    list(gathered_map.values()) if isinstance(gathered_map, Mapping) else list(gathered_map)
                )
                merged = gather_peft_state_dict(stage_dicts_local)
                last_known_full_adapter[0] = dict(merged)
                return merged

            for i in range(ctx.steps_per_round):
                ctrl_step = pipe_eng._next_wire_step()
                p_reason = ctx.check_pause_reason()
                local_ctrl = 2.0 if ctx.should_stop() else (1.0 if p_reason is not None else 0.0)
                agreed_ctrl = t.allreduce_scalar_f64(local_ctrl, op="max", step_id=ctrl_step, tag="step_ctrl")
                if agreed_ctrl >= 1.5:
                    fresh_adapter = _gather_full_1f1b_adapter() if steps_exec > 0 else last_known_full_adapter[0]
                    return RoundExecutionResult(
                        steps_executed=steps_exec,
                        loss=(sum(losses) / len(losses)) if losses else None,
                        grad_norm=last_gn,
                        learning_rate=float(opt.param_groups[0]["lr"]),
                        tokens_per_sec=last_tps,
                        workload_metrics=last_wm,
                        data_cursor=ctx.data_cursor,
                        adapter_state_dict=fresh_adapter,
                        adapter_config=adapter_cfg,
                        optimizer_state=opt.state_dict(),
                        stopped_mid_round=True,
                    )
                if agreed_ctrl >= 0.5:
                    fresh_adapter = _gather_full_1f1b_adapter() if steps_exec > 0 else last_known_full_adapter[0]
                    paused_mid_round_notified[0] = True
                    if ctrl_srv is not None:
                        ctrl_srv.set_state("paused")
                    return RoundExecutionResult(
                        steps_executed=steps_exec,
                        loss=(sum(losses) / len(losses)) if losses else None,
                        grad_norm=last_gn,
                        learning_rate=float(opt.param_groups[0]["lr"]),
                        tokens_per_sec=last_tps,
                        workload_metrics=last_wm,
                        data_cursor=ctx.data_cursor,
                        adapter_state_dict=fresh_adapter,
                        adapter_config=adapter_cfg,
                        optimizer_state=opt.state_dict(),
                        paused_mid_round=True,
                        pause_reason=p_reason or "query",
                    )

                step_num = ctx.global_step + steps_exec + 1
                if workload == "sft":
                    assert sft_wl is not None
                    res = sft_wl.step_pipeline_1f1b(pipe_eng, mbs, step_id=step_num)
                elif workload == "dpo":
                    assert dpo_wl is not None
                    res = dpo_wl.step_pipeline_1f1b(pipe_eng, mbs, step_id=step_num)
                else:
                    assert grpo_wl is not None
                    res = grpo_wl.step_pipeline_1f1b(
                        pipe_eng,
                        p_ids.to(device),
                        p_msk.to(device),
                        tokenizer,
                        metas,
                        step_id=step_num,
                    )
                steps_exec += 1
                ctx.data_cursor.sample_offset += max(1, plan.global_batch_size)
                if res.loss == res.loss:
                    losses.append(res.loss)
                last_gn = res.grad_norm
                last_tps = res.tokens_per_sec
                last_wm = dict(res.workload_metrics)
                _emit_step_telemetry(
                    step_num=step_num,
                    round_num=ctx.round_num,
                    completed_rounds=ctx.completed_rounds,
                    res=res,
                    supervisor_ref=supervisor,
                )

            # Gather full canonical PEFT adapter across all pipeline stages to Coordinator
            full_adapter = _gather_full_1f1b_adapter()

            eval_loss_val: Optional[float] = None
            if should_eval_round:
                eval_loss_val = evaluate_holdout_pipeline_1f1b(pipe_eng, holdout_batches)

            return RoundExecutionResult(
                steps_executed=steps_exec,
                loss=(sum(losses) / len(losses)) if losses else None,
                grad_norm=last_gn,
                learning_rate=float(opt.param_groups[0]["lr"]),
                tokens_per_sec=last_tps,
                workload_metrics=last_wm,
                data_cursor=ctx.data_cursor,
                adapter_state_dict=full_adapter,
                adapter_config=adapter_cfg,
                optimizer_state=opt.state_dict(),
                eval_loss=eval_loss_val,
            )

        # ---- Multi-Node Weighted DiLoCo Round ----
        assert diloco_eng is not None and transport_ref[0] is not None
        t = transport_ref[0]
        _send_round_ctrl(
            0,
            ctx.round_num,
            ctx.steps_per_round,
            cur_lr,
            needs_resync[0],
            should_eval_round,
            sample_offset=ctx.data_cursor.sample_offset,
        )
        needs_resync[0] = False

        h_sync_base = max(1, min(int(plan.diloco_sync_steps), ctx.steps_per_round))
        steps_exec = 0
        losses = []
        last_gn = None
        last_tps = 0.0
        last_wm = {}
        sync_sub = 0

        while steps_exec < ctx.steps_per_round:
            ctrl_step = diloco_eng._next_wire_step()
            p_reason = ctx.check_pause_reason()
            local_ctrl = 2.0 if ctx.should_stop() else (1.0 if p_reason is not None else 0.0)
            agreed_ctrl = t.allreduce_scalar_f64(local_ctrl, op="max", step_id=ctrl_step, tag="step_ctrl")
            if agreed_ctrl >= 1.5:
                return RoundExecutionResult(
                    steps_executed=steps_exec,
                    loss=(sum(losses) / len(losses)) if losses else None,
                    grad_norm=last_gn,
                    learning_rate=float(opt.param_groups[0]["lr"]),
                    tokens_per_sec=last_tps,
                    workload_metrics=last_wm,
                    data_cursor=ctx.data_cursor,
                    adapter_state_dict=stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                    adapter_config=adapter_cfg,
                    optimizer_state=opt.state_dict(),
                    stopped_mid_round=True,
                )
            if agreed_ctrl >= 0.5:
                paused_mid_round_notified[0] = True
                if ctrl_srv is not None:
                    ctrl_srv.set_state("paused")
                return RoundExecutionResult(
                    steps_executed=steps_exec,
                    loss=(sum(losses) / len(losses)) if losses else None,
                    grad_norm=last_gn,
                    learning_rate=float(opt.param_groups[0]["lr"]),
                    tokens_per_sec=last_tps,
                    workload_metrics=last_wm,
                    data_cursor=ctx.data_cursor,
                    adapter_state_dict=stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                    adapter_config=adapter_cfg,
                    optimizer_state=opt.state_dict(),
                    paused_mid_round=True,
                    pause_reason=p_reason or "query",
                )

            rem = ctx.steps_per_round - steps_exec
            diloco_eng.h_sync = min(h_sync_base, rem)
            sync_sub += 1

            if workload == "sft":
                assert sft_wl is not None
                batches = _build_sft_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, diloco_eng.h_sync * my_assign.grad_accum_steps),
                    vocab_size=spec.vocab_size,
                )
                res = sft_wl.step_weighted_diloco(diloco_eng, batches, round_idx=ctx.round_num * 100 + sync_sub)
            elif workload == "dpo":
                assert dpo_wl is not None
                batches = _build_dpo_batches(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    micro_batch_size=my_assign.micro_batch_size,
                    num_microbatches=max(1, diloco_eng.h_sync),
                    vocab_size=spec.vocab_size,
                )
                dev_batches = [{k: v.to(device) for k, v in b.items()} for b in batches]
                res = dpo_wl.step_weighted_diloco(diloco_eng, dev_batches, round_idx=ctx.round_num * 100 + sync_sub)
            else:
                assert grpo_wl is not None
                p_ids, p_msk, metas = _build_grpo_prompts(
                    ordered_rows,
                    tokenizer,
                    max_seq_len=oom_ctrl.max_seq_len,
                    prompts_per_step=max(1, my_assign.micro_batch_size),
                    vocab_size=spec.vocab_size,
                )
                p_batches = [(p_ids.to(device), p_msk.to(device), metas) for _ in range(max(1, diloco_eng.h_sync))]
                res = grpo_wl.step_weighted_diloco(
                    diloco_eng, p_batches, tokenizer, round_idx=ctx.round_num * 100 + sync_sub
                )

            steps_exec += diloco_eng.h_sync
            ctx.data_cursor.sample_offset += max(1, diloco_eng.h_sync * my_assign.effective_local_batch)
            if res.loss == res.loss:
                losses.append(res.loss)
            last_gn = res.grad_norm
            last_tps = res.tokens_per_sec
            last_wm = dict(res.workload_metrics)
            hub.update_status({"sync_round": ctx.round_num})
            _emit_step_telemetry(
                step_num=ctx.global_step + steps_exec,
                round_num=ctx.round_num,
                completed_rounds=ctx.completed_rounds,
                res=res,
                supervisor_ref=supervisor,
            )

        full_adapter = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        last_known_full_adapter[0] = dict(full_adapter)
        return RoundExecutionResult(
            steps_executed=steps_exec,
            loss=(sum(losses) / len(losses)) if losses else None,
            grad_norm=last_gn,
            learning_rate=float(opt.param_groups[0]["lr"]),
            tokens_per_sec=last_tps,
            workload_metrics=last_wm,
            data_cursor=ctx.data_cursor,
            adapter_state_dict=full_adapter,
            adapter_config=adapter_cfg,
            optimizer_state=opt.state_dict(),
        )

    def _eval_fn(_ctx: RoundContext) -> Optional[float]:
        # 1F1B already returns lockstep eval_loss inside RoundExecutionResult.eval_loss
        if mode == "pipeline_1f1b":
            return None
        return evaluate_holdout_solo(stage, holdout_batches, device=device)

    try:
        if mode in ("pipeline_1f1b", "weighted_diloco") and ctrl_srv is not None:
            ctrl_srv.set_on_worker_rejoin(_on_worker_rejoin)
            watchdog = _WorkerLivenessWatchdog(
                ctrl_srv=ctrl_srv,
                get_transport=lambda: transport_ref[0],
                coord_node_id=node_id,
                heartbeat_timeout_sec=float(args.worker_heartbeat_timeout),
                is_paused=lambda: is_currently_paused[0],
            )
            with watchdog:
                loop_res = supervisor.run(_round_runner, eval_fn=_eval_fn)
        else:
            loop_res = supervisor.run(_round_runner, eval_fn=_eval_fn)

        if mode in ("pipeline_1f1b", "weighted_diloco"):
            if loop_res.ok:
                try:
                    _send_round_ctrl(2, supervisor.round_num, int(args.steps_per_round), float(args.lr), False, False)
                except Exception:
                    pass
                if ctrl_srv is not None:
                    ctrl_srv.set_state("completed")
            elif ctrl_srv is not None:
                ctrl_srv.record_error(
                    DiagnosticError(
                        code="CIRCUIT_BREAKER_OPEN",
                        stage="continuous_loop",
                        node_id=node_id,
                        message=loop_res.cluster_error or "Continuous training circuit breaker opened.",
                    )
                )
        return loop_res
    finally:
        if ctrl_srv is not None:
            ctrl_srv.set_on_worker_rejoin(None)
        if ref_cache is not None:
            ref_cache.close()
        active_t = transport_ref[0]
        if active_t is not None:
            active_t.close()


def _run_continuous_worker_loop(
    *,
    plan: ClusterPlan,
    rank: int,
    node_id: str,
    model_path: str,
    backend: DeviceBackend,
    client: ControlClient,
    coord_data_host: str,
    coord_data_port: int,
    token: str,
    args: argparse.Namespace,
    output_dir: Path,
    shutdown: GracefulShutdownController,
    initial_transport: NatTcpTransport,
    worker_cap: Optional[NodeCapability] = None,
) -> Tuple[int, int, Optional[float], Optional[float]]:
    """Run lockstep continuous training on a Worker node with pause VRAM release & auto-rejoin.

    Returns ``(exit_code, completed_rounds, first_loss, last_loss)``.
    """
    with _MODEL_LOAD_LOCK:
        spec = inspect_hf_model(model_path)
        tokenizer = _load_tokenizer(
            model_path,
            vocab_size=spec.vocab_size,
            eos_id=getattr(spec.config, "eos_token_id", 2),
            pad_id=getattr(spec.config, "pad_token_id", 0),
        )
        my_assign = next(
            (a for a in plan.device_assignments if a.node_id == node_id),
            plan.device_assignments[min(rank, len(plan.device_assignments) - 1)],
        )
        device = backend.torch_device(my_assign.device_index)
        eff_stage_idx = my_assign.stage_index if plan.parallelism_mode == "pipeline_1f1b" else 0
        eff_num_stages = len(plan.device_assignments) if plan.parallelism_mode == "pipeline_1f1b" else 1
        stage = load_pipeline_stage(
            spec,
            stage_index=eff_stage_idx,
            num_stages=eff_num_stages,
            layer_start=my_assign.layer_start,
            layer_end=my_assign.layer_end,
            device=device,
            compute_dtype=plan.compute_dtype,
            quantization_mode=plan.quantization_mode,
            lora_config=plan.lora_config,
            grad_checkpointing=my_assign.grad_checkpointing,
            backend=backend,
            strata_config=plan.strata_offload if plan.strata_offload.active else None,
            strata_vram_cache_mb=my_assign.strata_vram_cache_mb if my_assign.strata_active else None,
            strata_ram_cache_mb=my_assign.strata_ram_cache_mb if my_assign.strata_active else None,
            strata_nvme_cache_dir=my_assign.strata_nvme_cache_dir if my_assign.strata_active else None,
        )

    mode = plan.parallelism_mode
    workload = plan.workload
    num_stages = len(plan.device_assignments)
    static_rows = _read_static_dataset_rows(args.dataset)
    train_rows, holdout_rows = _split_train_and_holdout(static_rows)
    holdout_batches = _build_sft_batches(
        holdout_rows,
        tokenizer,
        max_seq_len=plan.max_seq_len,
        micro_batch_size=max(1, min(my_assign.micro_batch_size, 2)),
        num_microbatches=2,
        vocab_size=spec.vocab_size,
    )

    oom_ctrl = OomRecoveryController(
        global_batch_size=plan.global_batch_size,
        micro_batch_size=my_assign.micro_batch_size,
        num_microbatches=plan.num_microbatches,
        grad_accum_steps=my_assign.grad_accum_steps,
        grad_checkpointing=my_assign.grad_checkpointing,
        max_seq_len=plan.max_seq_len,
        num_stages=num_stages if mode == "pipeline_1f1b" else 1,
        parallelism_mode=mode,
        strata_vram_cache_shrink_cb=(
            stage.strata_store.shrink_vram_cache
            if getattr(stage, "strata_store", None) is not None
            else None
        ),
    )
    nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-7)
    opt = build_stage_optimizer(stage, lr=float(args.lr), weight_decay=0.01)

    transport: Optional[NatTcpTransport] = initial_transport
    pipe_eng: Optional[Asymmetric1F1BEngine] = None
    diloco_eng: Optional[WeightedDiLoCoEngine] = None

    def _bind_engine(t: NatTcpTransport) -> None:
        nonlocal pipe_eng, diloco_eng
        if mode == "pipeline_1f1b":
            if pipe_eng is None:
                pipe_eng = Asymmetric1F1BEngine(
                    stage,
                    t,
                    optimizer=opt,
                    backend=backend,
                    oom_controller=oom_ctrl,
                    nan_guard=nan_guard,
                    fwd_codec=plan.transport.fwd_codec,
                    bwd_codec=plan.transport.bwd_codec,
                    enforce_min_microbatches=True,
                )
            else:
                pipe_eng.transport = t
                pipe_eng._wire_step_seq = 0
        else:
            if diloco_eng is None:
                diloco_eng = WeightedDiLoCoEngine(
                    stage,
                    t,
                    h_sync=max(1, min(int(plan.diloco_sync_steps), int(args.steps_per_round))),
                    micro_batch_size=my_assign.micro_batch_size,
                    grad_accum_steps=my_assign.grad_accum_steps,
                    optimizer=opt,
                    coll_codec=plan.transport.coll_codec,
                    backend=backend,
                    oom_controller=oom_ctrl,
                    nan_guard=nan_guard,
                    device=device,
                )
            else:
                diloco_eng.transport = t
                diloco_eng._wire_step_seq = 0

    _bind_engine(initial_transport)

    def _next_wire_step() -> int:
        if pipe_eng is not None:
            return pipe_eng._next_wire_step()
        if diloco_eng is not None:
            return diloco_eng._next_wire_step()
        return 0

    stop_file = Path(args.stop_file) if args.stop_file else None
    pause_file = Path(args.pause_file) if args.pause_file else None

    def _worker_stop_requested() -> bool:
        return shutdown.stop_event.is_set() or (stop_file is not None and stop_file.exists())

    def _wait_while_coord_paused() -> Optional[int]:
        backend.empty_cache(my_assign.device_index)
        while not _worker_stop_requested():
            try:
                h = client.health()
                st = str(h.get("state") or "")
                if st in ("completed", "stopping"):
                    return 0
                if st == "failed":
                    return 6
                if st != "paused":
                    return None
            except Exception:
                return None
            shutdown.stop_event.wait(0.25)
        return 0

    ref_cache: Optional[RefLogProbCache] = None
    if workload == "dpo" and (mode != "pipeline_1f1b" or stage.is_last_stage):
        db_path = Path(args.dpo_ref_cache) if args.dpo_ref_cache else (output_dir / "dpo_ref_cache.sqlite")
        ref_cache = RefLogProbCache(db_path)

    dpo_key = RefCacheKey.from_parity(plan.parity) if workload == "dpo" else None
    verifier = _build_reward_verifier(args.reward_plugin) if workload == "grpo" else None
    sft_wl = SFTWorkload(SFTWorkloadConfig()) if workload == "sft" else None
    dpo_wl = (
        DPOWorkload(
            DPOWorkloadConfig(beta=float(args.dpo_beta), pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0)),
            ref_cache=ref_cache,
            cache_key=dpo_key if (mode != "pipeline_1f1b" or stage.is_last_stage) else None,
        )
        if workload == "dpo"
        else None
    )
    grpo_wl = (
        GRPOWorkload(
            GRPOWorkloadConfig(
                group_size=max(2, int(args.grpo_group_size)),
                max_new_tokens=max(2, int(args.grpo_max_new_tokens)),
                decode_microbatch_size=max(1, min(my_assign.micro_batch_size, 2)),
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
            ),
            reward_verifier=verifier,
        )
        if workload == "grpo"
        else None
    )

    completed_rounds = 0
    consecutive_failures = 0
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    max_failures = max(1, int(args.max_consecutive_failures))
    retry_base = max(0.05, float(args.retry_base_sec))
    retry_max = max(0.1, float(args.retry_max_sec))
    global_step = 0
    live_worker_rows: List[Dict[str, Any]] = list(train_rows)
    worker_inbox_reader: Optional[InboxCursorReader] = (
        InboxCursorReader(args.oflo_inbox, output_dir / f"worker-{node_id}-inbox.cursor.json")
        if args.oflo_inbox
        else None
    )

    try:
        while not _worker_stop_requested():
            try:
                if transport is None:
                    raise ConnectionError("Worker transport is disconnected; retrying rejoin.")
                ctrl_step = _next_wire_step()
                ctrl_pkg = transport.broadcast_state_dict(
                    None,
                    src_rank=0,
                    step_id=ctrl_step,
                    codec="fp32_raw",
                    device="cpu",
                )
                ctrl_vec = ctrl_pkg["ctrl"].tolist()
                meta_i64 = ctrl_pkg.get("meta_i64")
                if meta_i64 is not None and len(meta_i64) >= 4:
                    action_code = int(meta_i64[0].item())
                    round_num = int(meta_i64[1].item())
                    steps_n = max(1, int(meta_i64[2].item()))
                    coord_sample_offset = int(meta_i64[3].item())
                else:
                    action_code = int(round(ctrl_vec[0]))
                    round_num = int(round(ctrl_vec[1]))
                    steps_n = max(1, int(round(ctrl_vec[2])))
                    coord_sample_offset = global_step * max(1, plan.global_batch_size)
                lr_val = float(ctrl_vec[3])
                resync_flag = ctrl_vec[4] > 0.5
                eval_flag = ctrl_vec[5] > 0.5

                if action_code == 2:
                    return 0, completed_rounds, first_loss, last_loss
                if action_code == 1:
                    rc_wait = _wait_while_coord_paused()
                    if rc_wait is not None:
                        return rc_wait, completed_rounds, first_loss, last_loss
                    continue

                if resync_flag:
                    bcast_step = _next_wire_step()
                    synced_sd = transport.broadcast_state_dict(
                        None,
                        src_rank=0,
                        step_id=bcast_step,
                        codec="fp32_raw",
                        device="cpu",
                    )
                    stage.load_adapter_state_dict(synced_sd, strict=False)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_val
                    if diloco_eng is not None:
                        diloco_eng._anchor_state = {
                            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                            for k, v in stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True).items()
                        }

                if worker_inbox_reader is not None:
                    new_w_rows, _hits = worker_inbox_reader.consume_new_records()
                    if new_w_rows:
                        live_worker_rows.extend(new_w_rows)
                ordered_rows = _rotate_rows_by_cursor(live_worker_rows, coord_sample_offset)
                paused_mid = False
                stopped_mid = False

                if mode == "pipeline_1f1b":
                    assert pipe_eng is not None
                    # Receive exact bit-for-bit round microbatches broadcast by Coordinator Stage 0
                    # (guarantees Stage 0 input_ids & Stage 1 labels match across --resume, rejoin & --oflo-inbox)
                    batch_wire = pipe_eng._next_wire_step()
                    bcast_batch = transport.broadcast_state_dict(
                        None,
                        src_rank=0,
                        step_id=batch_wire,
                        codec="fp32_raw",
                        device="cpu",
                    )
                    if workload in ("sft", "dpo"):
                        mbs = _unpack_1f1b_mbs_from_broadcast(bcast_batch)
                    else:
                        p_ids, p_msk, metas = _unpack_grpo_prompts_from_broadcast(bcast_batch)

                    def _send_local_1f1b_adapter() -> None:
                        g_step = pipe_eng._next_wire_step()
                        local_peft = stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
                        transport.gather_state_dict(
                            local_peft,
                            dst_rank=0,
                            step_id=g_step,
                            codec="fp32_raw",
                            device=torch.device("cpu"),
                        )

                    steps_ran = 0
                    for _i in range(steps_n):
                        step_ctrl_wire = pipe_eng._next_wire_step()
                        local_ctrl = 2.0 if _worker_stop_requested() else (
                            1.0 if read_pause_file_reason(pause_file) is not None else 0.0
                        )
                        agreed_ctrl = transport.allreduce_scalar_f64(
                            local_ctrl, op="max", step_id=step_ctrl_wire, tag="step_ctrl"
                        )
                        if agreed_ctrl >= 1.5:
                            if steps_ran > 0:
                                _send_local_1f1b_adapter()
                            stopped_mid = True
                            break
                        if agreed_ctrl >= 0.5:
                            if steps_ran > 0:
                                _send_local_1f1b_adapter()
                            paused_mid = True
                            break
                        global_step += 1
                        if workload == "sft":
                            assert sft_wl is not None
                            res = sft_wl.step_pipeline_1f1b(pipe_eng, mbs, step_id=global_step)
                        elif workload == "dpo":
                            assert dpo_wl is not None
                            res = dpo_wl.step_pipeline_1f1b(pipe_eng, mbs, step_id=global_step)
                        else:
                            assert grpo_wl is not None
                            res = grpo_wl.step_pipeline_1f1b(
                                pipe_eng,
                                p_ids.to(device),
                                p_msk.to(device),
                                tokenizer,
                                metas,
                                step_id=global_step,
                            )
                        steps_ran += 1
                        first_loss = res.loss if first_loss is None else first_loss
                        last_loss = res.loss

                    if stopped_mid:
                        return 0, completed_rounds, first_loss, last_loss
                    if paused_mid:
                        rc_wait = _wait_while_coord_paused()
                        if rc_wait is not None:
                            return rc_wait, completed_rounds, first_loss, last_loss
                        continue

                    _send_local_1f1b_adapter()
                    if eval_flag:
                        _ = evaluate_holdout_pipeline_1f1b(pipe_eng, holdout_batches)
                else:
                    assert diloco_eng is not None
                    h_sync_base = max(1, min(int(plan.diloco_sync_steps), steps_n))
                    steps_done = 0
                    sync_sub = 0
                    while steps_done < steps_n:
                        step_ctrl_wire = diloco_eng._next_wire_step()
                        local_ctrl = 2.0 if _worker_stop_requested() else (
                            1.0 if read_pause_file_reason(pause_file) is not None else 0.0
                        )
                        agreed_ctrl = transport.allreduce_scalar_f64(
                            local_ctrl, op="max", step_id=step_ctrl_wire, tag="step_ctrl"
                        )
                        if agreed_ctrl >= 1.5:
                            stopped_mid = True
                            break
                        if agreed_ctrl >= 0.5:
                            paused_mid = True
                            break
                        rem = steps_n - steps_done
                        diloco_eng.h_sync = min(h_sync_base, rem)
                        sync_sub += 1
                        if workload == "sft":
                            assert sft_wl is not None
                            batches = _build_sft_batches(
                                ordered_rows,
                                tokenizer,
                                max_seq_len=oom_ctrl.max_seq_len,
                                micro_batch_size=my_assign.micro_batch_size,
                                num_microbatches=max(1, diloco_eng.h_sync * my_assign.grad_accum_steps),
                                vocab_size=spec.vocab_size,
                            )
                            res = sft_wl.step_weighted_diloco(diloco_eng, batches, round_idx=round_num * 100 + sync_sub)
                        elif workload == "dpo":
                            assert dpo_wl is not None
                            batches = _build_dpo_batches(
                                ordered_rows,
                                tokenizer,
                                max_seq_len=oom_ctrl.max_seq_len,
                                micro_batch_size=my_assign.micro_batch_size,
                                num_microbatches=max(1, diloco_eng.h_sync),
                                vocab_size=spec.vocab_size,
                            )
                            dev_batches = [{k: v.to(device) for k, v in b.items()} for b in batches]
                            res = dpo_wl.step_weighted_diloco(
                                diloco_eng, dev_batches, round_idx=round_num * 100 + sync_sub
                            )
                        else:
                            assert grpo_wl is not None
                            p_ids, p_msk, metas = _build_grpo_prompts(
                                ordered_rows,
                                tokenizer,
                                max_seq_len=oom_ctrl.max_seq_len,
                                prompts_per_step=max(1, my_assign.micro_batch_size),
                                vocab_size=spec.vocab_size,
                            )
                            p_batches = [(p_ids.to(device), p_msk.to(device), metas) for _ in range(max(1, diloco_eng.h_sync))]
                            res = grpo_wl.step_weighted_diloco(
                                diloco_eng, p_batches, tokenizer, round_idx=round_num * 100 + sync_sub
                            )
                        steps_done += diloco_eng.h_sync
                        global_step += diloco_eng.h_sync
                        first_loss = res.loss if first_loss is None else first_loss
                        last_loss = res.loss
                    if stopped_mid:
                        return 0, completed_rounds, first_loss, last_loss
                    if paused_mid:
                        rc_wait = _wait_while_coord_paused()
                        if rc_wait is not None:
                            return rc_wait, completed_rounds, first_loss, last_loss
                        continue

                completed_rounds += 1
                consecutive_failures = 0

            except Exception:
                backend.empty_cache(my_assign.device_index)
                # Inspect coordinator health first: clean exit on completed/stopping, fail fast on failed
                try:
                    h = client.health()
                    st = str(h.get("state") or "")
                    if st in ("completed", "stopping"):
                        return 0, completed_rounds, first_loss, last_loss
                    if st == "failed":
                        return 6, completed_rounds, first_loss, last_loss
                except Exception:
                    pass

                consecutive_failures += 1
                if consecutive_failures >= max_failures or _worker_stop_requested():
                    return (0 if _worker_stop_requested() else 6), completed_rounds, first_loss, last_loss

                if transport is not None:
                    transport.close()
                    transport = None

                # Re-register on :29500 BEFORE re-probing :29510 so Coordinator's on_worker_rejoin
                # closes any stale data-plane listener (prevents deadlock when heartbeats stay live).
                if worker_cap is not None:
                    try:
                        client.register(worker_cap)
                    except Exception:
                        pass

                backoff = min(retry_max, retry_base * (2.0 ** max(0, consecutive_failures - 1)))
                shutdown.stop_event.wait(backoff)
                if _worker_stop_requested():
                    return 0, completed_rounds, first_loss, last_loss

                # Wait for Coordinator's fresh :29510 recovery listener before dialing NatTcpTransport
                probe_deadline = time.monotonic() + float(args.join_timeout)
                ok_reprobe = False
                while time.monotonic() < probe_deadline and not _worker_stop_requested():
                    try:
                        h = client.health()
                        st = str(h.get("state") or "")
                        if st in ("completed", "stopping"):
                            return 0, completed_rounds, first_loss, last_loss
                        if st == "failed":
                            return 6, completed_rounds, first_loss, last_loss
                    except Exception:
                        pass
                    ok_reprobe, _ = probe_tcp_data_handshake(
                        coord_data_host,
                        coord_data_port,
                        token,
                        timeout_sec=min(5.0, float(args.join_timeout)),
                    )
                    if ok_reprobe:
                        break
                    shutdown.stop_event.wait(0.3)

                if _worker_stop_requested():
                    return 0, completed_rounds, first_loss, last_loss

                if not ok_reprobe:
                    continue

                try:
                    transport = NatTcpTransport(
                        rank=rank,
                        world_size=num_stages,
                        token=token,
                        bind_host="0.0.0.0",
                        data_port=int(args.tensor_port),
                        listen=(not plan.transport.worker_outbound_only),
                        peer_endpoints={0: (coord_data_host, coord_data_port)},
                        fwd_codec=plan.transport.fwd_codec,
                        bwd_codec=plan.transport.bwd_codec,
                        coll_codec=plan.transport.coll_codec,
                    )
                    transport.wait_until_connected(timeout_sec=float(args.join_timeout))
                    _bind_engine(transport)
                except Exception:
                    if transport is not None:
                        transport.close()
                        transport = None
                    continue

        return 0, completed_rounds, first_loss, last_loss
    finally:
        if ref_cache is not None:
            ref_cache.close()
        if transport is not None:
            transport.close()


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

    _first_status_write = [True]

    def _on_bridge_status(snap: Dict[str, Any]) -> None:
        assert bridge is not None
        is_fresh = _first_status_write[0]
        _first_status_write[0] = False
        bridge.write_snapshot(snap, fresh_session=is_fresh)

    hub = TelemetryHub(
        run_id=run_id,
        auth_token=token,
        on_stop=lambda: shutdown.trigger("api_stop"),
        on_status_update=_on_bridge_status if bridge is not None else None,
    )
    telemetry = TelemetryServer(
        hub,
        host=args.bind_host,
        port=args.telemetry_port,
    )

    coord_id = args.node_id or f"coord-{socket.gethostname()}"
    adv_ip = _select_fastest_advertise_ip(
        args.advertise_ip,
        expected_nodes=expected_nodes,
        bind_host=args.bind_host,
    )
    img_digest = _resolve_image_digest(args.container_image_digest)
    lora_spec = LoraConfigSpec(
        r=int(args.lora_r),
        alpha=max(1, int(round(float(args.lora_alpha)))),
        use_rslora=bool(args.use_rslora),
    )

    try:
        if lock_mgr is not None:
            lock_mgr.acquire()
        with shutdown, telemetry:
            node_t = _sample_node_telemetry(backend=backend, role="coordinator", node_id=coord_id)
            is_continuous = bool(getattr(args, "continuous", False))
            init_total_steps = (
                (int(args.max_rounds) * int(args.steps_per_round) if int(args.max_rounds) > 0 else 0)
                if is_continuous
                else int(args.steps)
            )
            hub.update_status(
                TelemetrySnapshot(
                    run_id=run_id,
                    state="starting",
                    workload=args.workload,
                    trainer_backend=args.trainer_backend,
                    parallelism_mode=initial_mode,  # type: ignore[arg-type]
                    step=0,
                    total_steps=init_total_steps,
                    continuous_enabled=is_continuous,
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
                hub.update_status({"state": "completed", "step": 0, "total_steps": init_total_steps})
                summary = {
                    "ok": True,
                    "dry_run": True,
                    "continuous": is_continuous,
                    "steps_per_round": int(args.steps_per_round),
                    "max_rounds": int(args.max_rounds),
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

            # Real model resolution (local dir / HF repo / Ollama GGUF tag) & parity digest
            hub.update_status({"state": "preflight"})
            try:
                resolved_src = resolve_model_source(args.model)
                args.model = resolved_src.load_source
                with _MODEL_LOAD_LOCK:
                    spec = inspect_hf_model(args.model)
                    if resolved_src.hf_repo_id and not spec.hf_repo_id:
                        spec.hf_repo_id = resolved_src.hf_repo_id
                        spec.hf_revision = resolved_src.hf_revision
                    local_parity = compute_model_parity_digest(
                        args.model,
                        spec=spec,
                        lora_config=lora_spec,
                        container_image_digest=img_digest,
                    )
            except Exception as exc:
                diag = DiagnosticError(
                    code="E_MODEL_NOT_FOUND",
                    stage="stage1_model_resolve",
                    node_id=coord_id,
                    message=f"Failed to resolve or inspect base model '{args.model}': {exc}",
                    remediation=(
                        "Configure a valid HuggingFace safetensors repo ID (e.g. 'Qwen/Qwen4-35B-A3B') "
                        "or local safetensors directory, or ensure HuggingFace Hub access is available."
                    ),
                )
                err_str = diag.to_cluster_error_string()
                hub.emit_error(err_str, code=diag.code)
                if args.json:
                    print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": err_str}, indent=2))
                else:
                    print(f"CLUSTER ERROR: {err_str}", file=sys.stderr)
                return 4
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
            loop_result: Optional[LoopRunResult] = None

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
                    err_str = err.to_cluster_error_string() if err else "Preflight failed"
                    hub.emit_error(
                        err_str,
                        code=err.code if err else "PREFLIGHT_FAILED",
                    )
                    if args.json:
                        print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": err_str}, indent=2))
                    else:
                        print(f"CLUSTER ERROR: {err_str}", file=sys.stderr)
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
                    strata_mode=str(getattr(args, "strata_offload", "auto")),  # type: ignore[arg-type]
                    strata_vram_cache_mb=int(getattr(args, "strata_vram_cache_mb", 0)),
                    strata_ram_cache_mb=int(getattr(args, "strata_ram_cache_mb", 0)),
                    strata_nvme_cache_dir=str(getattr(args, "strata_nvme_cache_dir", "") or ""),
                    strata_nvme_cache_cap_gb=int(getattr(args, "strata_nvme_cache_cap_gb", 96)),
                    routed_expert_lora=bool(getattr(args, "routed_expert_lora", False)),
                    auto_export_gguf_lora=bool(getattr(args, "auto_export_gguf_lora", True)),
                    hot_reload_strata_inference=bool(getattr(args, "hot_reload_strata_inference", True)),
                )
                active_plan = cal.plan
                hub.set_plan(active_plan)
                if is_continuous:
                    loop_result = _run_continuous_coordinator_loop(
                        plan=active_plan,
                        node_id=coord_id,
                        model_path=args.model,
                        backend=backend,
                        transport=None,
                        token=token,
                        bind_host=args.bind_host,
                        actual_data_port=args.tensor_port,
                        join_timeout=float(args.join_timeout),
                        args=args,
                        output_dir=out_dir,
                        shutdown=shutdown,
                        hub=hub,
                        ctrl_srv=None,
                    )
                    peft_dir = loop_result.peft_dir
                    first_loss = loop_result.first_loss
                    last_loss = loop_result.last_loss
                else:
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
                    on_stop=lambda: shutdown.trigger("control_stop"),
                ) as ctrl_srv:
                    shutdown.set_on_stop(ctrl_srv.request_stop)
                    ctrl_srv.set_state("preflight")
                    ctrl_srv.register_node(coord_cap)
                    ctrl_srv.submit_parity(coord_id, local_parity)
                    try:
                        joined = ctrl_srv.wait_for_nodes(
                            expected_nodes=expected_nodes,
                            timeout_sec=float(args.join_timeout),
                        )
                        if shutdown.stop_event.is_set() or ctrl_srv.abort_requested:
                            hub.update_status({"state": "completed"})
                            return 0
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
                                strata_mode=str(getattr(args, "strata_mode", "auto") or "auto"),
                                strata_vram_cache_mb=int(getattr(args, "strata_vram_cache_mb", 0) or 0),
                                strata_ram_cache_mb=int(getattr(args, "strata_ram_cache_mb", 0) or 0),
                                strata_nvme_cache_dir=getattr(args, "strata_nvme_cache_dir", None),
                                strata_routed_expert_lora=bool(getattr(args, "strata_routed_expert_lora", False)),
                            )
                            active_plan = cal.plan
                            hub.set_plan(active_plan)
                            if is_continuous:
                                loop_result = _run_continuous_coordinator_loop(
                                    plan=active_plan,
                                    node_id=coord_id,
                                    model_path=args.model,
                                    backend=backend,
                                    transport=None,
                                    token=token,
                                    bind_host=args.bind_host,
                                    actual_data_port=actual_data_port,
                                    join_timeout=float(args.join_timeout),
                                    args=args,
                                    output_dir=out_dir,
                                    shutdown=shutdown,
                                    hub=hub,
                                    ctrl_srv=None,
                                )
                                peft_dir = loop_result.peft_dir
                                first_loss = loop_result.first_loss
                                last_loss = loop_result.last_loss
                            else:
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
                            parity_deadline = time.monotonic() + float(args.join_timeout)
                            while (
                                time.monotonic() < parity_deadline
                                and not shutdown.stop_event.is_set()
                                and not ctrl_srv.abort_requested
                            ):
                                errs = ctrl_srv.get_errors()
                                if errs:
                                    err_str = errs[0].to_cluster_error_string()
                                    hub.emit_error(err_str, code=errs[0].code)
                                    if args.json:
                                        print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": err_str}, indent=2))
                                    else:
                                        print(f"CLUSTER ERROR: {err_str}", file=sys.stderr)
                                    return 4
                                parities = ctrl_srv.get_parity_digests()
                                if len(parities) >= len(joined):
                                    break
                                time.sleep(0.05)

                            if shutdown.stop_event.is_set() or ctrl_srv.abort_requested:
                                hub.update_status({"state": "completed"})
                                return 0

                            errs = ctrl_srv.get_errors()
                            if errs:
                                err_str = errs[0].to_cluster_error_string()
                                hub.emit_error(err_str, code=errs[0].code)
                                if args.json:
                                    print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": err_str}, indent=2))
                                else:
                                    print(f"CLUSTER ERROR: {err_str}", file=sys.stderr)
                                return 4

                            parities = ctrl_srv.get_parity_digests()
                            _, _, adv_link_cls = _detect_local_nic_info(adv_ip)
                            # Build probe metrics from coordinator NIC / worker telemetry
                            link_metrics = LinkProbeMetrics(
                                endpoint_ip=adv_ip,
                                control_port=ctrl_srv.port,
                                link_class=adv_link_cls,  # type: ignore[arg-type]
                                rtt_ms=0.5,
                                goodput_mbps=1000.0,
                            )
                            worker_tels = ctrl_srv.get_node_telemetry()
                            for nid, ntel in worker_tels.items():
                                if nid != coord_id and ntel.rtt_ms is not None and ntel.goodput_mbps is not None:
                                    resolved_lc = (
                                        "wifi"
                                        if (adv_link_cls == "wifi" or ntel.link_class == "wifi")
                                        else (
                                            "direct_ethernet"
                                            if (adv_link_cls == "direct_ethernet" or ntel.link_class == "direct_ethernet")
                                            else ntel.link_class
                                        )
                                    )
                                    link_metrics = LinkProbeMetrics(
                                        endpoint_ip=adv_ip,
                                        control_port=ctrl_srv.port,
                                        link_class=resolved_lc,  # type: ignore[arg-type]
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
                                err_str = err.to_cluster_error_string()
                                ctrl_srv.record_error(err)
                                hub.emit_error(err_str, code=err.code)
                                if args.json:
                                    print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": err_str}, indent=2))
                                else:
                                    print(f"CLUSTER ERROR: {err_str}", file=sys.stderr)
                                return 4

                            hub.update_status({"state": "calibrating"})
                            ctrl_srv.set_state("calibrating")

                            # Pass 1 empirical GPU speed probes across nodes (prevents VRAM-heuristic speed inversion
                            # e.g. faster 16 GB RTX 5080 vs slower 24 GB RTX PRO 4000 Blackwell).
                            probe_overrides: Dict[Tuple[str, int], DeviceProbeProfile] = {}
                            if backend.backend_type != "cpu" and pf.negotiated_precision is not None:
                                prec_n = pf.negotiated_precision
                                try:
                                    coord_slot = DeviceSlot(
                                        node_id=coord_id,
                                        role="coordinator",
                                        descriptor=coord_cap.primary_device,
                                    )
                                    coord_p1 = run_pass1_two_layer_probe(
                                        spec,
                                        coord_slot,
                                        backend,
                                        compute_dtype=prec_n.compute_dtype,
                                        quantization_mode=prec_n.quantization_mode,
                                        lora_config=lora_spec,
                                        probe_seq_len=128,
                                    )
                                    # Re-scale measured layer_ms to 512-token reference if max_pos < 512
                                    c_tps = max(1e-3, coord_p1.measured_tps)
                                    c_ms_ckpt = (512.0 / c_tps) * 1000.0 / max(1, spec.num_layers)
                                    c_ana = estimate_probe_from_device_spec(
                                        spec,
                                        coord_slot,
                                        compute_dtype=prec_n.compute_dtype,
                                        quantization_mode=prec_n.quantization_mode,
                                        lora_config=lora_spec,
                                    )
                                    probe_overrides[coord_slot.slot_key] = DeviceProbeProfile(
                                        node_id=c_ana.node_id,
                                        device_index=c_ana.device_index,
                                        backend=c_ana.backend,
                                        usable_mem_mb=c_ana.usable_mem_mb,
                                        layer_weight_mb=c_ana.layer_weight_mb,
                                        embed_mb=c_ana.embed_mb,
                                        lm_head_mb=c_ana.lm_head_mb,
                                        chunked_ce_workspace_mb=c_ana.chunked_ce_workspace_mb,
                                        runtime_overhead_mb=c_ana.runtime_overhead_mb,
                                        act_mb_per_layer_per_token_no_ckpt=c_ana.act_mb_per_layer_per_token_no_ckpt,
                                        act_mb_per_layer_per_token_ckpt=c_ana.act_mb_per_layer_per_token_ckpt,
                                        layer_ms_no_ckpt=max(0.05, c_ms_ckpt / 1.32),
                                        layer_ms_ckpt=max(0.06, c_ms_ckpt),
                                        measured_tps=c_tps,
                                        empirical=True,
                                        resident_layer_weight_mb=c_ana.resident_layer_weight_mb,
                                        routed_expert_layer_mb=c_ana.routed_expert_layer_mb,
                                        strata_tile_workspace_mb=c_ana.strata_tile_workspace_mb,
                                        ram_free_mb=c_ana.ram_free_mb,
                                        nvme_read_mbps=c_ana.nvme_read_mbps,
                                        nvme_cache_dir=c_ana.nvme_cache_dir,
                                        is_server_pc=c_ana.is_server_pc,
                                    )
                                except Exception:
                                    pass
                                latest_tels = ctrl_srv.get_node_telemetry()
                                for ncap in joined:
                                    if ncap.node_id == coord_id:
                                        continue
                                    ntel_w = latest_tels.get(ncap.node_id)
                                    if ntel_w is not None and ntel_w.tokens_per_sec > 0.0:
                                        w_slot = DeviceSlot(
                                            node_id=ncap.node_id,
                                            role="worker",
                                            descriptor=ncap.primary_device,
                                        )
                                        w_ana = estimate_probe_from_device_spec(
                                            spec,
                                            w_slot,
                                            compute_dtype=prec_n.compute_dtype,
                                            quantization_mode=prec_n.quantization_mode,
                                            lora_config=lora_spec,
                                        )
                                        w_tps = max(1e-3, float(ntel_w.tokens_per_sec))
                                        w_ms_ckpt = (512.0 / w_tps) * 1000.0 / max(1, spec.num_layers)
                                        probe_overrides[w_slot.slot_key] = DeviceProbeProfile(
                                            node_id=w_ana.node_id,
                                            device_index=w_ana.device_index,
                                            backend=w_ana.backend,
                                            usable_mem_mb=w_ana.usable_mem_mb,
                                            layer_weight_mb=w_ana.layer_weight_mb,
                                            embed_mb=w_ana.embed_mb,
                                            lm_head_mb=w_ana.lm_head_mb,
                                            chunked_ce_workspace_mb=w_ana.chunked_ce_workspace_mb,
                                            runtime_overhead_mb=w_ana.runtime_overhead_mb,
                                            act_mb_per_layer_per_token_no_ckpt=w_ana.act_mb_per_layer_per_token_no_ckpt,
                                            act_mb_per_layer_per_token_ckpt=w_ana.act_mb_per_layer_per_token_ckpt,
                                            layer_ms_no_ckpt=max(0.05, w_ms_ckpt / 1.32),
                                            layer_ms_ckpt=max(0.06, w_ms_ckpt),
                                            measured_tps=w_tps,
                                            empirical=True,
                                            resident_layer_weight_mb=w_ana.resident_layer_weight_mb,
                                            routed_expert_layer_mb=w_ana.routed_expert_layer_mb,
                                            strata_tile_workspace_mb=w_ana.strata_tile_workspace_mb,
                                            ram_free_mb=w_ana.ram_free_mb,
                                            nvme_read_mbps=w_ana.nvme_read_mbps,
                                            nvme_cache_dir=w_ana.nvme_cache_dir,
                                            is_server_pc=w_ana.is_server_pc,
                                        )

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
                                probe_overrides=probe_overrides or None,
                                local_backend=backend,
                                strata_mode=str(getattr(args, "strata_offload", "auto")),  # type: ignore[arg-type]
                                strata_vram_cache_mb=int(getattr(args, "strata_vram_cache_mb", 0)),
                                strata_ram_cache_mb=int(getattr(args, "strata_ram_cache_mb", 0)),
                                strata_nvme_cache_dir=str(getattr(args, "strata_nvme_cache_dir", "") or ""),
                                strata_nvme_cache_cap_gb=int(getattr(args, "strata_nvme_cache_cap_gb", 96)),
                                routed_expert_lora=bool(getattr(args, "routed_expert_lora", False)),
                                auto_export_gguf_lora=bool(getattr(args, "auto_export_gguf_lora", True)),
                                hot_reload_strata_inference=bool(getattr(args, "hot_reload_strata_inference", True)),
                            )
                            active_plan = cal.plan
                            # Align coordinator transport default codecs with negotiated ClusterPlan
                            transport._fwd_codec = active_plan.transport.fwd_codec
                            transport._bwd_codec = active_plan.transport.bwd_codec
                            transport._coll_codec = active_plan.transport.coll_codec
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
                            if is_continuous:
                                loop_result = _run_continuous_coordinator_loop(
                                    plan=active_plan,
                                    node_id=coord_id,
                                    model_path=args.model,
                                    backend=backend,
                                    transport=transport,
                                    token=token,
                                    bind_host=args.bind_host,
                                    actual_data_port=actual_data_port,
                                    join_timeout=float(args.join_timeout),
                                    args=args,
                                    output_dir=out_dir,
                                    shutdown=shutdown,
                                    hub=hub,
                                    ctrl_srv=ctrl_srv,
                                )
                                peft_dir = loop_result.peft_dir
                                first_loss = loop_result.first_loss
                                last_loss = loop_result.last_loss
                            else:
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
                        shutdown.set_on_stop(None)
                        if transport is not None:
                            transport.close()

            if loop_result is not None and not loop_result.ok:
                fail_summary = {
                    "ok": False,
                    "run_id": run_id,
                    "continuous": True,
                    "workload": args.workload,
                    "parallelism_mode": active_plan.parallelism_mode if active_plan else initial_mode,
                    "rounds_completed": loop_result.rounds_completed,
                    "global_step": loop_result.global_step,
                    "loop_health": loop_result.loop_health,
                    "circuit_open": loop_result.circuit_open,
                    "consecutive_failures": loop_result.consecutive_failures,
                    "rollback_count": loop_result.rollback_count,
                    "best_eval_loss": loop_result.best_eval_loss,
                    "best_adapter_version": loop_result.best_adapter_version,
                    "cluster_error": loop_result.cluster_error,
                }
                if args.json:
                    print(json.dumps(fail_summary, indent=2))
                else:
                    print(f"CLUSTER ERROR: {loop_result.cluster_error}", file=sys.stderr)
                return int(loop_result.exit_code or 6)

            # Optional GGUF / GGUF-LoRA / Ollama export
            export_out = None
            exported_gguf_lora_path: Optional[str] = None
            want_gguf_lora = bool(
                peft_dir is not None
                and active_plan is not None
                and active_plan.strata_offload.auto_export_gguf_lora
                and (active_plan.strata_offload.active or getattr(args, "export_gguf_lora", False))
            )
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
            elif want_gguf_lora and peft_dir is not None:
                hub.update_status({"state": "exporting"})
                try:
                    export_out = export_pipeline(
                        base_model_dir=args.model,
                        adapter_dir=peft_dir,
                        output_dir=out_dir / "export",
                        fmt="gguf_lora",
                    )
                    if export_out.gguf_path is not None:
                        exported_gguf_lora_path = str(export_out.gguf_path)
                        hub.update_status({"exported_gguf_lora_path": exported_gguf_lora_path})
                except Exception as exc:
                    print(f"[oflo-train] gguf_lora export warning: {exc}", file=sys.stderr)

            if loop_result is not None:
                hub.update_status(
                    {
                        "state": "completed",
                        "loop_health": loop_result.loop_health,
                        "completed_rounds": loop_result.rounds_completed,
                        "best_eval_loss": loop_result.best_eval_loss,
                        "best_adapter_version": loop_result.best_adapter_version,
                        "rollback_count": loop_result.rollback_count,
                        "consecutive_failures": loop_result.consecutive_failures,
                        "consecutive_rejections": loop_result.consecutive_rejections,
                    }
                )
            else:
                hub.update_status({"state": "completed"})

            snap_final = hub.get_status()
            result_summary: Dict[str, Any] = {
                "ok": True,
                "run_id": run_id,
                "workload": args.workload,
                "parallelism_mode": active_plan.parallelism_mode if active_plan else initial_mode,
                "steps": loop_result.global_step if loop_result is not None else int(args.steps),
                "first_loss": first_loss,
                "last_loss": last_loss,
                "tokens_per_sec": snap_final.get("tokens_per_sec", 0.0),
                "peft_dir": str(peft_dir) if peft_dir else None,
                "gguf_path": str(export_out.gguf_path) if (export_out and export_out.gguf_path) else None,
                "degraded_solo_reason": degraded_reason,
            }
            if active_plan is not None:
                result_summary["plan"] = {
                    "compute_dtype": active_plan.compute_dtype,
                    "quantization_mode": active_plan.quantization_mode,
                    "global_batch_size": active_plan.global_batch_size,
                    "num_microbatches": active_plan.num_microbatches,
                    "max_seq_len": active_plan.max_seq_len,
                    "diloco_sync_steps": active_plan.diloco_sync_steps,
                    "transport": {
                        "mode": active_plan.transport.mode,
                        "active_link_class": active_plan.transport.active_link_class,
                        "measured_rtt_ms": active_plan.transport.measured_rtt_ms,
                        "measured_goodput_mbps": active_plan.transport.measured_goodput_mbps,
                        "fwd_codec": active_plan.transport.fwd_codec,
                        "bwd_codec": active_plan.transport.bwd_codec,
                        "coll_codec": active_plan.transport.coll_codec,
                    },
                    "device_assignments": [
                        a.model_dump(mode="json") for a in active_plan.device_assignments
                    ],
                }
            if loop_result is not None:
                result_summary.update(
                    {
                        "continuous": True,
                        "rounds_completed": loop_result.rounds_completed,
                        "loop_health": loop_result.loop_health,
                        "best_eval_loss": loop_result.best_eval_loss,
                        "best_adapter_version": loop_result.best_adapter_version,
                        "rollback_count": loop_result.rollback_count,
                        "consecutive_failures": loop_result.consecutive_failures,
                        "consecutive_rejections": loop_result.consecutive_rejections,
                        "promoted_count": loop_result.promoted_count,
                        "pause_count": loop_result.pause_count,
                        "inbox_rows_ingested": loop_result.inbox_rows_ingested,
                    }
                )
            if args.json:
                print(json.dumps(result_summary, indent=2))
            else:
                print(f"Training completed: {json.dumps(result_summary)}")
            return 0
    except RunLockError as exc:
        if args.json:
            print(json.dumps({"ok": False, "run_id": run_id, "cluster_error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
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
        raw_parts = [p.strip() for p in str(args.coordinator).split(",") if p.strip()]
        candidate_eps: List[AdvertisedEndpoint] = []
        seen_ep_keys: set[tuple[str, int]] = set()
        for raw_item in raw_parts:
            try:
                c_ip, parsed_port = parse_http_endpoint(raw_item)
            except InvalidEndpointError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            c_port = int(parsed_port) if parsed_port is not None else DEFAULT_CONTROL_PORT
            if (c_ip, c_port) in seen_ep_keys:
                continue
            seen_ep_keys.add((c_ip, c_port))
            c_nic, c_speed, c_link_cls = _detect_local_nic_info(c_ip)
            candidate_eps.append(
                AdvertisedEndpoint(
                    ip=c_ip,
                    port=c_port,
                    link_class=c_link_cls,  # type: ignore[arg-type]
                    nic_name=c_nic,
                    link_speed_mbps=c_speed,
                )
            )
        candidate_eps.sort(
            key=lambda e: (_LINK_CLASS_RANK.get(e.link_class, 0), float(e.link_speed_mbps or 0.0)),
            reverse=True,
        )
        client = ControlClient(token=token, node_id=node_id, endpoints=candidate_eps, timeout_sec=15.0)
        is_continuous = bool(getattr(args, "continuous", False))
        # Retry transient connection errors while Coordinator finishes model startup up to --join-timeout,
        # while still failing fast on explicit HTTP 401/403 authentication rejections.
        connect_deadline = time.monotonic() + float(args.join_timeout)
        last_conn_err: Optional[Exception] = None
        selected_ep: Optional[AdvertisedEndpoint] = None
        while True:
            try:
                selected_ep = client.select_best_endpoint(probe_timeout_sec=5.0)
                last_conn_err = None
                break
            except Exception as exc:
                last_conn_err = exc
                msg_low = str(exc).lower()
                is_auth_reject = ("http 401" in msg_low) or ("http 403" in msg_low)
                if is_auth_reject or time.monotonic() >= connect_deadline or shutdown.stop_event.is_set():
                    break
                shutdown.stop_event.wait(0.5)
        if last_conn_err is not None or selected_ep is None:
            print(
                f"Worker failed to authenticate/reach coordinator {args.coordinator}: {last_conn_err}",
                file=sys.stderr,
            )
            return 2

        coord_ip = selected_ep.ip
        coord_port = selected_ep.port
        coord_link_cls = selected_ep.link_class
        if args.advertise_ip and args.advertise_ip.strip() != "127.0.0.1":
            adv_ip = args.advertise_ip.strip()
        elif args.advertise_ip and args.advertise_ip.strip() == "127.0.0.1" and coord_ip == "127.0.0.1":
            adv_ip = "127.0.0.1"
        else:
            # Prefer a local physical NIC on the same subnet as the fastest reachable coordinator link
            local_ranked = _discover_ranked_local_endpoints(args.tensor_port)
            coord_prefix = ".".join(coord_ip.split(".")[:3])
            same_sub = next((e.ip for e in local_ranked if e.ip.startswith(coord_prefix + ".")), None)
            adv_ip = same_sub or (local_ranked[0].ip if local_ranked else "127.0.0.1")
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

        ok_data = False
        data_msg = ""
        probe_deadline = time.monotonic() + (float(args.join_timeout) if is_continuous else 0.1)
        while True:
            ok_data, data_msg = probe_tcp_data_handshake(
                coord_data_host,
                coord_data_port,
                token,
                timeout_sec=min(5.0, float(args.join_timeout)),
            )
            if ok_data or not is_continuous or time.monotonic() >= probe_deadline or shutdown.stop_event.is_set():
                break
            shutdown.stop_event.wait(0.3)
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

        probe_tps_box: List[float] = [0.0]

        # Send initial telemetry (carrying measured RTT/goodput/Pass-1 TPS) and start 1 Hz heartbeat loop
        def _tel_provider() -> NodeTelemetry:
            return _sample_node_telemetry(
                backend=backend,
                role="worker",
                node_id=node_id,
                link_class=coord_link_cls,
                rtt_ms=probe_rtt,
                goodput_mbps=probe_mbps,
                tokens_per_sec=probe_tps_box[0],
            )

        try:
            client.send_heartbeat(_tel_provider())
        except Exception:
            pass
        client.start_heartbeat_loop(_tel_provider, interval_sec=1.0)

        transport: Optional[NatTcpTransport] = None
        try:
            # Submit worker ModelParityDigest for Stage 5 cross-node verification
            raw_model_path = args.model or os.environ.get("OFLO_MODEL")
            model_path: Optional[str] = None
            if raw_model_path:
                try:
                    resolved_w = resolve_model_source(raw_model_path)
                    model_path = resolved_w.load_source
                    with _MODEL_LOAD_LOCK:
                        spec_local = inspect_hf_model(model_path)
                        if resolved_w.hf_repo_id and not spec_local.hf_repo_id:
                            spec_local.hf_repo_id = resolved_w.hf_repo_id
                            spec_local.hf_revision = resolved_w.hf_revision
                        w_parity = compute_model_parity_digest(
                            model_path,
                            spec=spec_local,
                            lora_config=lora_spec,
                            container_image_digest=img_digest,
                        )
                except Exception as exc:
                    diag = DiagnosticError(
                        code="E_MODEL_NOT_FOUND",
                        stage="stage1_model_resolve",
                        node_id=node_id,
                        message=f"Worker {node_id} failed to resolve base model '{raw_model_path}': {exc}",
                        remediation=(
                            "Ensure this worker can reach HuggingFace Hub or has the matching safetensors "
                            "model cached under ~/.cache/huggingface/hub."
                        ),
                    )
                    try:
                        client.report_error(diag)
                    except Exception:
                        pass
                    print(f"CLUSTER ERROR: {diag.to_cluster_error_string()}", file=sys.stderr)
                    return 4
                if backend.backend_type != "cpu":
                    try:
                        dev_desc = backend.get_device_descriptor(0)
                        prec_local = negotiate_cluster_precision([dev_desc], prefer_qlora=False)
                        w_p1 = run_pass1_two_layer_probe(
                            spec_local,
                            DeviceSlot(node_id=node_id, role="worker", descriptor=dev_desc),
                            backend,
                            compute_dtype=prec_local.compute_dtype,
                            quantization_mode="none",
                            lora_config=lora_spec,
                            probe_seq_len=512,
                        )
                        probe_tps_box[0] = float(w_p1.measured_tps)
                        try:
                            client.send_heartbeat(_tel_provider())
                        except Exception:
                            pass
                    except Exception:
                        pass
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

            if model_path:
                resolved_model = model_path
            else:
                try:
                    resolved_model = resolve_model_source(plan.parity.model_id).load_source
                except Exception:
                    resolved_model = plan.parity.model_id
            final_tensor_port = int(args.coordinator_tensor_port or reg.get("data_port") or plan.transport.data_port)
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
            if is_continuous:
                rc_w, w_rounds, first_loss, last_loss = _run_continuous_worker_loop(
                    plan=plan,
                    rank=rank,
                    node_id=node_id,
                    model_path=resolved_model,
                    backend=backend,
                    client=client,
                    coord_data_host=coord_data_host,
                    coord_data_port=final_tensor_port,
                    token=token,
                    args=args,
                    output_dir=out_dir,
                    shutdown=shutdown,
                    initial_transport=transport,
                    worker_cap=cap,
                )
                summary = {
                    "ok": rc_w == 0,
                    "continuous": True,
                    "rank": rank,
                    "node_id": node_id,
                    "parallelism_mode": plan.parallelism_mode,
                    "workload": plan.workload,
                    "rounds_completed": w_rounds,
                    "first_loss": first_loss,
                    "last_loss": last_loss,
                }
                if args.json:
                    print(json.dumps(summary, indent=2))
                else:
                    print(f"Worker finished (rc={rc_w}): {json.dumps(summary)}")
                return rc_w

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
    p_up.add_argument("--strata-offload", choices=("auto", "off"), default="auto")
    p_up.add_argument("--strata-vram-cache-mb", type=int, default=0)
    p_up.add_argument("--strata-ram-cache-mb", type=int, default=0)
    p_up.add_argument("--strata-nvme-cache-dir", default="")
    p_up.add_argument("--strata-nvme-cache-cap-gb", type=int, default=96)
    p_up.add_argument("--routed-expert-lora", action="store_true", default=False)
    p_up.add_argument("--export-gguf-lora", action="store_true", default=False)
    p_up.add_argument("--auto-export-gguf-lora", dest="auto_export_gguf_lora", action="store_true", default=True)
    p_up.add_argument("--no-auto-export-gguf-lora", dest="auto_export_gguf_lora", action="store_false")
    p_up.add_argument("--hot-reload-strata-inference", dest="hot_reload_strata_inference", action="store_true", default=True)
    p_up.add_argument("--no-hot-reload-strata-inference", dest="hot_reload_strata_inference", action="store_false")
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
    _add_continuous_loop_args(p_up)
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
    p_join.add_argument("--strata-offload", choices=("auto", "off"), default="auto")
    p_join.add_argument("--strata-vram-cache-mb", type=int, default=0)
    p_join.add_argument("--strata-ram-cache-mb", type=int, default=0)
    p_join.add_argument("--strata-nvme-cache-dir", default="")
    p_join.add_argument("--strata-nvme-cache-cap-gb", type=int, default=96)
    p_join.add_argument("--routed-expert-lora", action="store_true", default=False)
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
    _add_continuous_loop_args(p_join)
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
    p_export.add_argument("--format", choices=("peft", "gguf_lora", "merged_bf16", "gguf", "ollama"), default="gguf")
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
