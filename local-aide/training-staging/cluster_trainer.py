#!/usr/bin/env python3
"""Multi-GPU / Multi-PC Distributed LoRA Cluster Trainer for Oflo.

Trains ONE selected model across ALL contributing cluster GPUs (Server PC +
contributing Host PC + dedicated OfloNode PCs) using:
1. Heterogeneous compute/VRAM-weighted non-overlapping dataset sharding
   (`plan_cluster_training_shards`), strictly excluding any Host PC whose
   `contributeHostHardware` toggle is False.
2. Real DiLoCo / FedLoRA outer-momentum Nesterov LoRA aggregation
   (`aggregate_lora_deltas`) supporting real PEFT safetensors/PyTorch adapters
   AND lightweight `.npz`/JSON representations, with Elastic Host Drop Survival,
   atomic `cluster_training_state.json`, and `status_writer.py` live telemetry.
3. Sync DDP (`torchrun` Gloo/NCCL) launch spec generation (`build_ddp_launch_spec`)
   binding `GLOO_SOCKET_IFNAME` / `NCCL_SOCKET_IFNAME` to the Ethernet or LAN NIC,
   preferring `gloo` on Windows and `nccl` on Linux CUDA.
4. Authenticated HTTP Coordinator/Worker LoRA delta sync (`--role server|worker`)
   with Bearer auth and SHA-256 integrity checks across `:11438` / `:11435`,
   plus `--dry-run` and `--self-test` verification modes.

All JSON models use strict camelCase matching Rust `oflo-core::cluster::models`
and C# `LocalAideMonitor.Models.ClusterModels`.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import hmac
import http.server
import io
import json
import math
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

# Preserve commit 20ccfcb UTF-8 and TQDM_ASCII safety (>= 2 chars to avoid ZeroDivisionError)
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if len(os.environ.get("TQDM_ASCII", "")) < 2:
    os.environ["TQDM_ASCII"] = " 123456789#"

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

try:
    import status_writer as _status_writer  # type: ignore
except Exception:
    _status_writer = None  # type: ignore

try:
    import adapter_state as _adapter_state  # type: ignore
except Exception:
    _adapter_state = None  # type: ignore

# ---------------------------------------------------------------------------
# Cross-layer camelCase schema constants (parity with Rust & C#)
# ---------------------------------------------------------------------------
NODE_MODE_SERVER = "server"
NODE_MODE_HOST = "host"
NODE_MODE_NODE = "node"
VALID_NODE_MODES = (NODE_MODE_SERVER, NODE_MODE_HOST, NODE_MODE_NODE)

NETWORK_LINK_LAN = "lan"
NETWORK_LINK_ETHERNET = "ethernet"
VALID_NETWORK_LINK_MODES = (NETWORK_LINK_LAN, NETWORK_LINK_ETHERNET)

SYNC_STRATEGY_DILOCO = "diLoCo"
SYNC_STRATEGY_DDP_GLOO = "syncDdpGloo"
VALID_SYNC_STRATEGIES = (SYNC_STRATEGY_DILOCO, SYNC_STRATEGY_DDP_GLOO)

DEFAULT_SYNC_EVERY_STEPS = 8
DEFAULT_OUTER_LR = 0.7
DEFAULT_OUTER_MOMENTUM = 0.9
DEFAULT_COORDINATOR_PORT = 11438
FALLBACK_COORDINATOR_PORT = 11435
DEFAULT_DDP_MASTER_PORT = 29500


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [cluster_trainer] {msg}", flush=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_training_dir() -> Path:
    env = (os.environ.get("OFLO_TRAINING_DIR") or os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    if env:
        return Path(env)
    if (SCRIPT_DIR / "config.json").is_file() or (SCRIPT_DIR / "scripts").is_dir():
        return SCRIPT_DIR
    return Path.home() / "oflo" / "training"


def atomic_write_json(path: Union[str, Path], data: Any, indent: int = 2) -> None:
    p = Path(path)
    if _status_writer is not None and hasattr(_status_writer, "atomic_write_json"):
        _status_writer.atomic_write_json(p, data, indent=indent)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(p))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: Union[str, Path], payload: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(p))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def update_training_telemetry(status_path: Optional[Union[str, Path]], **fields: Any) -> Dict[str, Any]:
    if status_path is None:
        return dict(fields)
    p = Path(status_path)
    if _status_writer is not None:
        return _status_writer.update_status(str(p), **fields)
    cur: Dict[str, Any] = {}
    if p.is_file():
        try:
            cur = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            cur = {}
    cur.update(fields)
    cur["updatedUtc"] = utc_now_iso()
    atomic_write_json(p, cur)
    return cur


# ---------------------------------------------------------------------------
# Normalizers & camelCase DTOs
# ---------------------------------------------------------------------------
def normalize_node_mode(raw: Any, *, is_coordinator: bool = False) -> str:
    val = str(raw or "").strip().lower()
    if val in ("server", "coordinator"):
        return NODE_MODE_SERVER
    if val in ("host", "workstation"):
        return NODE_MODE_HOST
    if val in ("node", "oflonode", "worker", "peer"):
        return NODE_MODE_NODE
    return NODE_MODE_SERVER if is_coordinator else NODE_MODE_NODE


def normalize_network_link_mode(raw: Any) -> str:
    val = str(raw or "").strip().lower().replace("_", "").replace("-", "")
    if val in ("ethernet", "ethernetdirect", "ethernetswitch", "wired", "wiredethernet"):
        return NETWORK_LINK_ETHERNET
    return NETWORK_LINK_LAN


def normalize_sync_strategy(raw: Any) -> str:
    val = str(raw or "").strip().lower().replace("_", "").replace("-", "")
    if val in ("syncddpgloo", "ddp", "syncddp", "gloo", "nccl", "torchrun"):
        return SYNC_STRATEGY_DDP_GLOO
    return SYNC_STRATEGY_DILOCO


def normalize_link_class(raw: Any) -> str:
    val = str(raw or "").strip().lower().replace("_", "").replace("-", "")
    if val in ("loopback", "local", "localhost"):
        return "loopback"
    if val in ("wiredethernet", "ethernet", "wired"):
        return "wiredEthernet"
    if val in ("wifi", "wireless", "wlan"):
        return "wifi"
    return "unknown"


def _bool_field(mapping: Mapping[str, Any], *keys: str, default: bool) -> bool:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            val = mapping[k]
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, float)):
                return bool(val)
            if isinstance(val, str):
                s = val.strip().lower()
                if s in ("true", "1", "yes", "on"):
                    return True
                if s in ("false", "0", "no", "off"):
                    return False
    return default


def _float_field(mapping: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            try:
                v = float(mapping[k])
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                continue
    return default


def _int_field(mapping: Mapping[str, Any], *keys: str, default: int = 0) -> int:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            try:
                return int(mapping[k])
            except (TypeError, ValueError):
                continue
    return default


def _str_field(mapping: Mapping[str, Any], *keys: str, default: str = "") -> str:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            s = str(mapping[k]).strip()
            if s:
                return s
    return default


@dataclasses.dataclass(frozen=True)
class ClusterTrainingConfig:
    enabled: bool = False
    sync_strategy: str = SYNC_STRATEGY_DILOCO
    sync_every_steps: int = DEFAULT_SYNC_EVERY_STEPS
    outer_lr: float = DEFAULT_OUTER_LR
    outer_momentum: float = DEFAULT_OUTER_MOMENTUM
    include_contributing_host: bool = True
    network_link_mode: str = NETWORK_LINK_LAN
    node_mode: str = NODE_MODE_SERVER
    contribute_host_hardware: bool = True
    coordinator_url: str = f"http://127.0.0.1:{DEFAULT_COORDINATOR_PORT}"

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "ClusterTrainingConfig":
        root = cfg if isinstance(cfg, Mapping) else {}
        cluster_obj = root.get("cluster") if isinstance(root.get("cluster"), Mapping) else {}
        tr_obj: Mapping[str, Any] = {}
        if isinstance(root.get("clusterTraining"), Mapping):
            tr_obj = root["clusterTraining"]
        elif isinstance(root.get("cluster_training"), Mapping):
            tr_obj = root["cluster_training"]
        elif isinstance(cluster_obj.get("training"), Mapping):
            tr_obj = cluster_obj["training"]
        elif any(k in root for k in ("syncStrategy", "sync_strategy", "syncEverySteps", "outerLr", "outerMomentum", "includeContributingHost")):
            tr_obj = root

        enabled = _bool_field(tr_obj, "enabled", default=_bool_field(root, "clusterTrainingEnabled", default=False))
        sync_strategy = normalize_sync_strategy(
            _str_field(tr_obj, "syncStrategy", "sync_strategy", default=SYNC_STRATEGY_DILOCO)
        )
        sync_every_steps = max(
            1,
            _int_field(tr_obj, "syncEverySteps", "sync_every_steps", default=DEFAULT_SYNC_EVERY_STEPS),
        )
        outer_lr = _float_field(tr_obj, "outerLr", "outer_lr", default=DEFAULT_OUTER_LR)
        if outer_lr <= 0.0:
            outer_lr = DEFAULT_OUTER_LR
        outer_momentum = _float_field(tr_obj, "outerMomentum", "outer_momentum", default=DEFAULT_OUTER_MOMENTUM)
        outer_momentum = max(0.0, min(0.999, outer_momentum))
        include_host = _bool_field(
            tr_obj, "includeContributingHost", "include_contributing_host", default=True
        )

        # Cluster-level role / host contribution / link mode (supports nested cluster.*, clusterTraining.*, and Rust-projected top-level fields)
        is_coord = _bool_field(cluster_obj, "isCoordinator", "is_coordinator", default=True)
        raw_mode = _str_field(
            tr_obj,
            "nodeMode",
            "node_mode",
            default=_str_field(
                cluster_obj,
                "nodeMode",
                "node_mode",
                default=_str_field(root, "clusterNodeMode", "cluster_node_mode", "nodeMode", "node_mode", default=""),
            ),
        )
        node_mode = normalize_node_mode(raw_mode, is_coordinator=is_coord)
        contribute_host = _bool_field(
            tr_obj,
            "contributeHostHardware",
            "contribute_host_hardware",
            default=_bool_field(
                cluster_obj,
                "contributeHostHardware",
                "contribute_host_hardware",
                default=_bool_field(root, "contributeHostHardware", "contribute_host_hardware", default=True),
            ),
        )
        raw_net = _str_field(
            tr_obj,
            "networkLinkMode",
            "network_link_mode",
            default=_str_field(
                cluster_obj,
                "networkLinkMode",
                "network_link_mode",
                default=_str_field(
                    root,
                    "clusterNetworkLinkMode",
                    "cluster_network_link_mode",
                    "networkLinkMode",
                    "network_link_mode",
                    default=_str_field(cluster_obj, "transportMode", "transport_mode", default=NETWORK_LINK_LAN),
                ),
            ),
        )
        network_link_mode = normalize_network_link_mode(raw_net)

        coord_port = _int_field(cluster_obj, "coordinatorPort", "coordinator_port", default=DEFAULT_COORDINATOR_PORT)
        coord_url = _str_field(
            tr_obj,
            "coordinatorUrl",
            "coordinator_url",
            default=_str_field(cluster_obj, "coordinatorUrl", "coordinator_url", default=f"http://127.0.0.1:{coord_port}"),
        )

        return cls(
            enabled=enabled,
            sync_strategy=sync_strategy,
            sync_every_steps=sync_every_steps,
            outer_lr=outer_lr,
            outer_momentum=outer_momentum,
            include_contributing_host=include_host,
            network_link_mode=network_link_mode,
            node_mode=node_mode,
            contribute_host_hardware=contribute_host,
            coordinator_url=coord_url,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "syncStrategy": self.sync_strategy,
            "syncEverySteps": self.sync_every_steps,
            "outerLr": self.outer_lr,
            "outerMomentum": self.outer_momentum,
            "includeContributingHost": self.include_contributing_host,
            "networkLinkMode": self.network_link_mode,
            "nodeMode": self.node_mode,
            "contributeHostHardware": self.contribute_host_hardware,
            "coordinatorUrl": self.coordinator_url,
        }


@dataclasses.dataclass(frozen=True)
class ClusterPeer:
    node_id: str
    node_mode: str
    contribute_host_hardware: bool
    vram_total_mb: float
    est_fp16_tflops: float
    link_class: str = "unknown"
    host_name: str = ""
    lan_ip: str = ""
    nic_name: str = ""
    gpu_count: int = 1
    online: bool = True
    healthy: bool = True
    training_capable: bool = True

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], index: int = 0) -> "ClusterPeer":
        is_coord = _bool_field(raw, "isCoordinator", "is_coordinator", default=False)
        is_dedicated = _bool_field(raw, "isDedicatedNode", "is_dedicated_node", default=False)
        node_mode = normalize_node_mode(
            _str_field(raw, "nodeMode", "node_mode", "machineRole", "machine_role", default=""),
            is_coordinator=is_coord,
        )
        if is_dedicated and node_mode != NODE_MODE_SERVER:
            node_mode = NODE_MODE_NODE
        node_id = _str_field(raw, "nodeId", "node_id", "id", default=f"{node_mode}-{index}")
        contribute_host = _bool_field(
            raw, "contributeHostHardware", "contribute_host_hardware", default=True
        )
        gpus = raw.get("gpus") if isinstance(raw.get("gpus"), list) else []

        vram_mb = _float_field(raw, "vramTotalMb", "vram_total_mb", default=0.0)
        if vram_mb <= 0.0 and gpus:
            vram_mb = sum(_float_field(g, "vramTotalMb", "vram_total_mb", default=0.0) for g in gpus if isinstance(g, Mapping))

        tflops = _float_field(
            raw,
            "estFp16Tflops",
            "est_fp16_tflops",
            "computeTflopsFp16",
            "compute_tflops_fp16",
            default=0.0,
        )
        if tflops <= 0.0 and gpus:
            tflops = sum(
                _float_field(
                    g, "estFp16Tflops", "computeTflopsFp16", "compute_tflops_fp16", default=0.0
                )
                for g in gpus
                if isinstance(g, Mapping)
            )
        if tflops <= 0.0 and vram_mb > 0.0:
            # Conservative FP16 TFLOPS estimate when only VRAM is reported
            tflops = round(max(1.0, (vram_mb / 1024.0) * 2.5), 2)

        gpu_count = _int_field(raw, "gpuCount", "gpu_count", default=len(gpus) if gpus else (1 if vram_mb > 0 or tflops > 0 else 0))
        gpu_count = max(1 if (vram_mb > 0 or tflops > 0) else 0, gpu_count)

        return cls(
            node_id=node_id,
            node_mode=node_mode,
            contribute_host_hardware=contribute_host,
            vram_total_mb=max(0.0, vram_mb),
            est_fp16_tflops=max(0.0, tflops),
            link_class=normalize_link_class(_str_field(raw, "linkClass", "link_class", default="unknown")),
            host_name=_str_field(raw, "hostName", "host_name", default=node_id),
            lan_ip=_str_field(raw, "lanIp", "lan_ip", default=""),
            nic_name=_str_field(raw, "nicName", "nic_name", "preferredNicName", "preferred_nic_name", "ifname", default=""),
            gpu_count=gpu_count,
            online=_bool_field(raw, "online", default=True),
            healthy=_bool_field(raw, "healthy", default=True),
            training_capable=_bool_field(raw, "trainingCapable", "training_capable", default=True),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodeId": self.node_id,
            "nodeMode": self.node_mode,
            "contributeHostHardware": self.contribute_host_hardware,
            "vramTotalMb": int(round(self.vram_total_mb)),
            "estFp16Tflops": round(self.est_fp16_tflops, 2),
            "linkClass": self.link_class,
            "hostName": self.host_name,
            "lanIp": self.lan_ip,
            "nicName": self.nic_name,
            "gpuCount": self.gpu_count,
            "online": self.online,
            "healthy": self.healthy,
            "trainingCapable": self.training_capable,
        }


def filter_training_peers(
    peers: Sequence[Mapping[str, Any]],
    *,
    include_contributing_host: bool = True,
) -> Tuple[List[ClusterPeer], List[Dict[str, Any]]]:
    """Partition cluster peers into active training participants and excluded nodes.

    Strictly excludes any `host` node with `contributeHostHardware == False`, and
    also respects `include_contributing_host == False`, offline/unhealthy flags,
    and zero-GPU capacity.
    """
    active: List[ClusterPeer] = []
    excluded: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(peers):
        if isinstance(raw, ClusterPeer):
            peer = raw
        elif isinstance(raw, Mapping):
            peer = ClusterPeer.from_dict(raw, index=idx)
        else:
            continue

        if peer.node_id in seen_ids:
            excluded.append(
                {
                    "nodeId": peer.node_id,
                    "nodeMode": peer.node_mode,
                    "contributeHostHardware": peer.contribute_host_hardware,
                    "reason": "duplicate_node_id",
                }
            )
            continue
        seen_ids.add(peer.node_id)

        reason: Optional[str] = None
        if peer.node_mode == NODE_MODE_HOST and not peer.contribute_host_hardware:
            reason = "host_hardware_contribution_disabled"
        elif peer.node_mode == NODE_MODE_HOST and not include_contributing_host:
            reason = "include_contributing_host_false"
        elif not peer.online or not peer.healthy:
            reason = "offline_or_unhealthy"
        elif not peer.training_capable:
            reason = "training_not_capable"
        elif peer.vram_total_mb <= 0.0 and peer.est_fp16_tflops <= 0.0:
            reason = "no_gpu_capacity"

        if reason is not None:
            excluded.append(
                {
                    "nodeId": peer.node_id,
                    "nodeMode": peer.node_mode,
                    "contributeHostHardware": peer.contribute_host_hardware,
                    "vramTotalMb": int(round(peer.vram_total_mb)),
                    "estFp16Tflops": round(peer.est_fp16_tflops, 2),
                    "linkClass": peer.link_class,
                    "reason": reason,
                }
            )
        else:
            active.append(peer)

    # Deterministic ordering: Server first, then Host, then Node, breaking ties by nodeId
    mode_rank = {NODE_MODE_SERVER: 0, NODE_MODE_HOST: 1, NODE_MODE_NODE: 2}
    active.sort(key=lambda p: (mode_rank.get(p.node_mode, 9), p.node_id))
    return active, excluded


def _compute_peer_capacity_score(peer: ClusterPeer) -> float:
    """Compute heterogeneous GPU capacity weight (homogeneous of degree 1 in compute & VRAM)."""
    vram_gb = max(1.0, peer.vram_total_mb / 1024.0)
    tflops = max(1.0, peer.est_fp16_tflops if peer.est_fp16_tflops > 0.0 else vram_gb * 2.5)
    # 70% compute (FP16 TFLOPS) + 30% VRAM geometric blend -> scaling both by k scales weight by k
    return (tflops ** 0.7) * (vram_gb ** 0.3)


def _apportion_counts(total_samples: int, weights: Sequence[float]) -> List[int]:
    """Hamilton (largest-remainder) exact integer apportionment summing to total_samples."""
    k = len(weights)
    if k == 0:
        return []
    if total_samples <= 0:
        return [0] * k

    w_sum = sum(weights)
    norm_w = [w / w_sum for w in weights] if w_sum > 0 else [1.0 / k] * k
    exact = [w * total_samples for w in norm_w]
    floors = [int(math.floor(x)) for x in exact]
    remainder = total_samples - sum(floors)
    order = sorted(range(k), key=lambda i: (exact[i] - floors[i], norm_w[i], -i), reverse=True)
    for i in order[:remainder]:
        floors[i] += 1

    # Guarantee every participating GPU receives at least 1 sample when total_samples >= k
    if total_samples >= k:
        for i in range(k):
            if floors[i] == 0:
                donor = max(range(k), key=lambda j: floors[j])
                if floors[donor] > 1:
                    floors[donor] -= 1
                    floors[i] += 1
    return floors


def _read_jsonl_lines(dataset_path: Path) -> List[str]:
    if not dataset_path.is_file():
        return []
    lines: List[str] = []
    for raw in dataset_path.read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            json.loads(s)
        except json.JSONDecodeError:
            continue
        lines.append(s)
    return lines


def _serialize_row_to_jsonl_line(row: Any) -> str:
    if isinstance(row, str):
        s = row.strip()
        try:
            json.loads(s)
            return s
        except json.JSONDecodeError:
            return json.dumps({"text": s}, ensure_ascii=False)
    return json.dumps(row, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. Heterogeneous Weighted Dataset Sharding
# ---------------------------------------------------------------------------
def plan_cluster_training_shards(
    peers: Sequence[Mapping[str, Any]],
    dataset_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    *,
    rows: Optional[Sequence[Any]] = None,
    training_config: Optional[Mapping[str, Any]] = None,
    round_num: int = 1,
    seed: Optional[int] = 3407,
    include_contributing_host: Optional[bool] = None,
    base_model: str = "",
    write_shards: bool = True,
) -> Dict[str, Any]:
    """Partition a JSONL training dataset across participating GPUs by compute/VRAM weight.

    - Strictly excludes any `host` node with `contributeHostHardware == False`.
    - Writes non-overlapping JSONL shard files into `output_dir` when dataset rows exist
      and `write_shards` is True.
    - Guarantees zero overlap and 100% dataset coverage across participating GPUs.
    """
    tcfg = ClusterTrainingConfig.from_dict(training_config)
    inc_host = tcfg.include_contributing_host if include_contributing_host is None else bool(include_contributing_host)

    active_peers, excluded_nodes = filter_training_peers(
        peers, include_contributing_host=inc_host
    )
    if not active_peers:
        raise ValueError(
            "No eligible training GPUs remain after filtering cluster peers "
            f"(excluded={len(excluded_nodes)})."
        )

    # Load dataset lines either from `rows` or `dataset_path`
    serialized_rows: List[str]
    ds_path_obj: Optional[Path] = Path(dataset_path) if dataset_path is not None else None
    if rows is not None:
        serialized_rows = [_serialize_row_to_jsonl_line(r) for r in rows]
    elif ds_path_obj is not None:
        serialized_rows = _read_jsonl_lines(ds_path_obj)
    else:
        serialized_rows = []

    total_samples = len(serialized_rows)
    raw_scores = [_compute_peer_capacity_score(p) for p in active_peers]
    score_sum = sum(raw_scores) or float(len(active_peers))
    norm_weights = [s / score_sum for s in raw_scores]
    counts = _apportion_counts(total_samples, norm_weights)

    # Deterministic seeded permutation for non-overlapping round sharding
    indices = list(range(total_samples))
    if seed is not None and total_samples > 1:
        rng = random.Random(int(seed) + int(round_num))
        rng.shuffle(indices)

    shard_out_dir: Optional[Path] = None
    if write_shards and output_dir is not None:
        shard_out_dir = Path(output_dir)
    elif write_shards and ds_path_obj is not None and total_samples > 0:
        shard_out_dir = ds_path_obj.parent / "cluster_shards" / f"round_{int(round_num)}"
    if shard_out_dir is not None:
        shard_out_dir.mkdir(parents=True, exist_ok=True)

    participants: List[Dict[str, Any]] = []
    shards: List[Dict[str, Any]] = []
    cursor = 0

    for rank, (peer, raw_score, share, count) in enumerate(
        zip(active_peers, raw_scores, norm_weights, counts)
    ):
        slice_indices = indices[cursor : cursor + count]
        start_idx = cursor
        end_idx = cursor + count
        cursor = end_idx

        shard_file_str: Optional[str] = None
        if shard_out_dir is not None:
            safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in peer.node_id)
            shard_file = shard_out_dir / f"shard_{safe_id}_r{int(round_num)}.jsonl"
            content = "\n".join(serialized_rows[i] for i in slice_indices)
            if content:
                content += "\n"
            atomic_write_bytes(shard_file, content.encode("utf-8"))
            shard_file_str = str(shard_file)

        entry = {
            "rank": rank,
            "nodeId": peer.node_id,
            "nodeMode": peer.node_mode,
            "contributeHostHardware": peer.contribute_host_hardware,
            "vramTotalMb": int(round(peer.vram_total_mb)),
            "estFp16Tflops": round(peer.est_fp16_tflops, 2),
            "linkClass": peer.link_class,
            "hostName": peer.host_name,
            "lanIp": peer.lan_ip,
            "gpuCount": peer.gpu_count,
            "capacityScore": round(raw_score, 4),
            "weight": round(share, 6),
            "shardShare": round(share, 6),
            "shardPercent": round(share * 100.0, 2),
            "sampleCount": count,
            "startIndex": start_idx,
            "endIndex": end_idx,
            "shardPath": shard_file_str,
        }
        participants.append(entry)
        shards.append(
            {
                "nodeId": peer.node_id,
                "nodeMode": peer.node_mode,
                "sampleCount": count,
                "shardShare": round(share, 6),
                "shardPercent": round(share * 100.0, 2),
                "shardPath": shard_file_str,
            }
        )

    combined_vram_mb = int(round(sum(p.vram_total_mb for p in active_peers)))
    combined_tflops = round(sum(p.est_fp16_tflops for p in active_peers), 2)

    return {
        "round": int(round_num),
        "baseModel": str(base_model or ""),
        "syncStrategy": tcfg.sync_strategy,
        "syncEverySteps": tcfg.sync_every_steps,
        "networkLinkMode": tcfg.network_link_mode,
        "includeContributingHost": inc_host,
        "datasetPath": str(ds_path_obj) if ds_path_obj is not None else None,
        "totalSamples": total_samples,
        "participatingNodes": len(participants),
        "combinedVramMb": combined_vram_mb,
        "combinedFp16Tflops": combined_tflops,
        "participants": participants,
        "shards": shards,
        "excludedNodes": excluded_nodes,
    }


# ---------------------------------------------------------------------------
# Tensor / Safetensors / PyTorch / NPZ / JSON Adapter Weight I/O
# ---------------------------------------------------------------------------
def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore
        return torch
    except Exception:
        return None


def _try_import_safetensors_torch() -> Any:
    try:
        from safetensors import torch as st_torch  # type: ignore
        return st_torch
    except Exception:
        return None


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _to_float64_array(val: Any) -> Tuple[Any, Dict[str, Any]]:
    """Convert torch.Tensor, np.ndarray, or nested Python list/number to float64 working tensor."""
    if _is_torch_tensor(val):
        torch_mod = sys.modules["torch"]
        meta = {"kind": "torch", "dtype": val.dtype, "shape": list(val.shape)}
        arr = val.detach().cpu().to(dtype=torch_mod.float64)
        if np is not None:
            return arr.numpy(), meta
        return arr.tolist(), meta

    if np is not None:
        if isinstance(val, np.ndarray):
            meta = {"kind": "numpy", "dtype": str(val.dtype), "shape": list(val.shape)}
            return val.astype(np.float64, copy=False), meta
        arr = np.asarray(val, dtype=np.float64)
        return arr, {"kind": "numpy", "dtype": "float32", "shape": list(arr.shape)}

    # Pure Python fallback
    shape = _list_shape(val)
    return _deep_to_float(val), {"kind": "list", "dtype": "float32", "shape": shape}


def _from_float64_array(arr: Any, meta: Dict[str, Any]) -> Any:
    kind = meta.get("kind", "numpy")
    if kind == "torch":
        torch_mod = _try_import_torch()
        if torch_mod is not None:
            t = torch_mod.as_tensor(arr, dtype=torch_mod.float64)
            target_dtype = meta.get("dtype")
            return t.to(dtype=target_dtype) if target_dtype is not None else t.to(dtype=torch_mod.float32)
    if np is not None:
        a = np.asarray(arr, dtype=np.float64)
        dtype_name = str(meta.get("dtype") or "float32")
        try:
            return a.astype(np.dtype(dtype_name))
        except Exception:
            return a.astype(np.float32)
    return arr


def _list_shape(val: Any) -> List[int]:
    shape: List[int] = []
    cur = val
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return shape


def _deep_to_float(val: Any) -> Any:
    if isinstance(val, (list, tuple)):
        return [_deep_to_float(x) for x in val]
    return float(val)


def _flatten_floats(val: Any) -> List[float]:
    if isinstance(val, (list, tuple)):
        out: List[float] = []
        for x in val:
            out.extend(_flatten_floats(x))
        return out
    return [float(val)]


def _reshape_floats(flat: List[float], shape: List[int]) -> Any:
    if not shape:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_reshape_floats(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _tensor_add(a: Any, b: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)
    if isinstance(a, list) and isinstance(b, list):
        return [_tensor_add(x, y) for x, y in zip(a, b)]
    return float(a) + float(b)


def _tensor_sub(a: Any, b: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if isinstance(a, list) and isinstance(b, list):
        return [_tensor_sub(x, y) for x, y in zip(a, b)]
    return float(a) - float(b)


def _tensor_scale(a: Any, scalar: float) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) * float(scalar)
    if isinstance(a, list):
        return [_tensor_scale(x, scalar) for x in a]
    return float(a) * float(scalar)


def _tensor_zeros_like(a: Any) -> Any:
    if np is not None:
        return np.zeros_like(np.asarray(a, dtype=np.float64))
    if isinstance(a, list):
        return [_tensor_zeros_like(x) for x in a]
    return 0.0


def _tensor_l2_sq(a: Any) -> float:
    if np is not None:
        arr = np.asarray(a, dtype=np.float64)
        return float(np.sum(arr * arr))
    return sum(x * x for x in _flatten_floats(a))


# Pure-Python/NumPy spec-compliant HuggingFace .safetensors serializer/deserializer
_SAFETENSORS_DTYPE_TO_NP = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U8": "<u1",
}
_SAFETENSORS_DTYPE_TO_STRUCT = {
    "F64": ("<d", 8),
    "F32": ("<f", 4),
    "I64": ("<q", 8),
    "I32": ("<i", 4),
}


def _encode_safetensors_bytes(
    weights: Mapping[str, Any],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    st_torch = _try_import_safetensors_torch()
    torch_mod = _try_import_torch()
    if st_torch is not None and torch_mod is not None and all(_is_torch_tensor(v) for v in weights.values()):
        clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        return bytes(st_torch.save({k: v.detach().cpu().contiguous() for k, v in weights.items()}, metadata=clean_meta or None))

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: List[bytes] = []
    offset = 0
    for key in sorted(weights.keys()):
        val = weights[key]
        if _is_torch_tensor(val):
            val = val.detach().cpu().numpy() if np is not None else val.detach().cpu().tolist()

        if np is not None:
            arr = np.asarray(val)
            if arr.dtype == np.float64:
                st_dtype, np_dt = "F64", "<f8"
            elif arr.dtype == np.float16:
                st_dtype, np_dt = "F16", "<f2"
            elif arr.dtype == np.int64:
                st_dtype, np_dt = "I64", "<i8"
            elif arr.dtype == np.int32:
                st_dtype, np_dt = "I32", "<i4"
            else:
                st_dtype, np_dt = "F32", "<f4"
            raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
            shape = list(arr.shape)
        else:
            shape = _list_shape(val)
            flat = _flatten_floats(val)
            st_dtype = "F32"
            raw = struct.pack(f"<{len(flat)}f", *flat)

        end_offset = offset + len(raw)
        header[str(key)] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end_offset],
        }
        chunks.append(raw)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def _decode_safetensors_bytes(raw: bytes) -> Tuple[Dict[str, Any], Dict[str, str]]:
    if len(raw) < 8:
        raise ValueError("Invalid safetensors payload: shorter than 8-byte header length.")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError("Invalid safetensors payload: header extends past buffer.")

    st_torch = _try_import_safetensors_torch()
    torch_mod = _try_import_torch()
    if st_torch is not None and torch_mod is not None:
        header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        meta = header_obj.get("__metadata__") if isinstance(header_obj.get("__metadata__"), dict) else {}
        return dict(st_torch.load(raw)), {str(k): str(v) for k, v in meta.items()}

    header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    meta_raw = header_obj.pop("__metadata__", {})
    meta = {str(k): str(v) for k, v in meta_raw.items()} if isinstance(meta_raw, dict) else {}
    data_buf = raw[8 + header_len :]
    out: Dict[str, Any] = {}

    for key, info in header_obj.items():
        if not isinstance(info, dict):
            continue
        st_dtype = str(info.get("dtype", "F32"))
        shape = [int(d) for d in info.get("shape", [])]
        begin, end = info.get("data_offsets", [0, 0])
        tensor_bytes = data_buf[int(begin) : int(end)]

        if np is not None:
            if st_dtype == "BF16":
                # Convert BF16 little-endian u16 -> F32 by shifting left 16 bits
                u16 = np.frombuffer(tensor_bytes, dtype="<u2")
                u32 = u16.astype("<u4") << 16
                arr = u32.view("<f4").reshape(shape).copy()
            else:
                np_dt = _SAFETENSORS_DTYPE_TO_NP.get(st_dtype, "<f4")
                arr = np.frombuffer(tensor_bytes, dtype=np.dtype(np_dt)).reshape(shape).copy()
            out[key] = arr
        else:
            fmt_ch, item_sz = _SAFETENSORS_DTYPE_TO_STRUCT.get(st_dtype, ("<f", 4))
            count = len(tensor_bytes) // item_sz
            flat = list(struct.unpack(f"<{count}{fmt_ch[1]}", tensor_bytes))
            out[key] = _reshape_floats(flat, shape)

    return out, meta


def load_lora_weights(
    source: Union[Mapping[str, Any], str, Path],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Load LoRA adapter weights from dict, PEFT dir, `.safetensors`, `.pt`, `.npz`, or `.json`."""
    if isinstance(source, Mapping):
        if "tensors" in source and isinstance(source["tensors"], Mapping):
            acfg = source.get("adapterConfig") or source.get("adapter_config")
            return dict(source["tensors"]), dict(acfg) if isinstance(acfg, Mapping) else None, "json"
        return dict(source), None, "memory"

    p = Path(source)
    adapter_cfg: Optional[Dict[str, Any]] = None
    weight_file: Optional[Path] = None

    if p.is_dir():
        cfg_file = p / "adapter_config.json"
        if cfg_file.is_file():
            try:
                adapter_cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            except Exception:
                adapter_cfg = None
        for cand in (
            "adapter_model.safetensors",
            "adapter_model.pt",
            "adapter_model.bin",
            "adapter_model.npz",
            "adapter_model.json",
        ):
            cpath = p / cand
            if cpath.is_file():
                weight_file = cpath
                break
        if weight_file is None:
            raise FileNotFoundError(f"No LoRA weight file found inside directory: {p}")
    else:
        if not p.is_file():
            raise FileNotFoundError(f"LoRA weight file not found: {p}")
        weight_file = p
        sib_cfg = p.parent / "adapter_config.json"
        if sib_cfg.is_file():
            try:
                adapter_cfg = json.loads(sib_cfg.read_text(encoding="utf-8-sig"))
            except Exception:
                adapter_cfg = None

    suffix = weight_file.suffix.lower()
    if suffix == ".safetensors":
        weights, _ = _decode_safetensors_bytes(weight_file.read_bytes())
        return weights, adapter_cfg, "safetensors"
    if suffix in (".pt", ".bin", ".pth"):
        torch_mod = _try_import_torch()
        if torch_mod is None:
            raise RuntimeError(f"PyTorch is required to load {weight_file}")
        obj = torch_mod.load(str(weight_file), map_location="cpu", weights_only=True)
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected state dict in {weight_file}, got {type(obj).__name__}")
        return dict(obj), adapter_cfg, "pt"
    if suffix == ".npz":
        if np is None:
            raise RuntimeError("NumPy is required to load .npz weights")
        with np.load(str(weight_file), allow_pickle=False) as data:
            weights = {k: data[k].copy() for k in data.files}
        return weights, adapter_cfg, "npz"
    if suffix == ".json":
        obj = json.loads(weight_file.read_text(encoding="utf-8-sig"))
        if isinstance(obj, Mapping) and isinstance(obj.get("tensors"), Mapping):
            if adapter_cfg is None and isinstance(obj.get("adapterConfig"), Mapping):
                adapter_cfg = dict(obj["adapterConfig"])
            raw_t = obj["tensors"]
        elif isinstance(obj, Mapping):
            raw_t = obj
        else:
            raise ValueError(f"Invalid JSON weights in {weight_file}")
        weights = {k: (np.asarray(v, dtype=np.float32) if np is not None else v) for k, v in raw_t.items()}
        return weights, adapter_cfg, "json"

    raise ValueError(f"Unsupported LoRA weight format: {weight_file}")


def save_lora_weights(
    weights: Mapping[str, Any],
    destination: Union[str, Path],
    *,
    adapter_config: Optional[Mapping[str, Any]] = None,
    output_format: str = "safetensors",
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Atomically save LoRA weights to a PEFT directory or explicit weight file."""
    dst = Path(destination)
    fmt = (output_format or "safetensors").strip().lower()

    if dst.suffix.lower() in (".safetensors", ".pt", ".bin", ".npz", ".json"):
        target_file = dst
        target_dir = dst.parent
        fmt = dst.suffix.lower().lstrip(".")
    else:
        target_dir = dst
        target_dir.mkdir(parents=True, exist_ok=True)
        ext = "safetensors" if fmt in ("auto", "safetensors") else fmt
        target_file = target_dir / f"adapter_model.{ext}"

    target_dir.mkdir(parents=True, exist_ok=True)

    if fmt in ("auto", "safetensors"):
        raw = _encode_safetensors_bytes(weights, metadata=metadata)
        atomic_write_bytes(target_file, raw)
    elif fmt in ("pt", "bin"):
        torch_mod = _try_import_torch()
        if torch_mod is None:
            raise RuntimeError("PyTorch is required to save .pt/.bin weights")
        buf = io.BytesIO()
        torch_mod.save(
            {k: (v.detach().cpu() if _is_torch_tensor(v) else torch_mod.as_tensor(v)) for k, v in weights.items()},
            buf,
        )
        atomic_write_bytes(target_file, buf.getvalue())
    elif fmt == "npz":
        if np is None:
            raise RuntimeError("NumPy is required to save .npz weights")
        buf = io.BytesIO()
        np.savez(
            buf,
            **{
                k: (v.detach().cpu().numpy() if _is_torch_tensor(v) else np.asarray(v, dtype=np.float32))
                for k, v in weights.items()
            },
        )
        atomic_write_bytes(target_file, buf.getvalue())
    elif fmt == "json":
        serializable = {
            k: (
                v.detach().cpu().tolist()
                if _is_torch_tensor(v)
                else (v.tolist() if (np is not None and isinstance(v, np.ndarray)) else v)
            )
            for k, v in weights.items()
        }
        payload = {"tensors": serializable}
        if adapter_config:
            payload["adapterConfig"] = dict(adapter_config)
        atomic_write_json(target_file, payload)
    else:
        raise ValueError(f"Unsupported output_format: {output_format!r}")

    if adapter_config is not None:
        atomic_write_json(target_dir / "adapter_config.json", dict(adapter_config))
    return target_file


def serialize_weights_payload(
    weights: Mapping[str, Any],
    *,
    adapter_config: Optional[Mapping[str, Any]] = None,
    fmt: str = "safetensors",
    metadata: Optional[Dict[str, str]] = None,
) -> Tuple[bytes, str, str]:
    """Serialize LoRA weights to bytes and compute SHA-256 hex digest."""
    norm_fmt = (fmt or "safetensors").strip().lower()
    if norm_fmt == "safetensors":
        meta = dict(metadata or {})
        if adapter_config is not None:
            meta["oflo_adapter_config_json"] = json.dumps(dict(adapter_config), separators=(",", ":"))
        raw = _encode_safetensors_bytes(weights, metadata=meta)
    elif norm_fmt == "npz" and np is not None:
        buf = io.BytesIO()
        np.savez(
            buf,
            **{
                k: (v.detach().cpu().numpy() if _is_torch_tensor(v) else np.asarray(v, dtype=np.float32))
                for k, v in weights.items()
            },
        )
        raw = buf.getvalue()
    else:
        norm_fmt = "json"
        serializable = {
            k: (
                v.detach().cpu().tolist()
                if _is_torch_tensor(v)
                else (v.tolist() if (np is not None and isinstance(v, np.ndarray)) else v)
            )
            for k, v in weights.items()
        }
        payload: Dict[str, Any] = {"tensors": serializable}
        if adapter_config is not None:
            payload["adapterConfig"] = dict(adapter_config)
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")

    digest = hashlib.sha256(raw).hexdigest()
    return raw, digest, norm_fmt


def deserialize_weights_payload(
    raw: bytes,
    expected_sha256: Optional[str] = None,
    fmt: str = "safetensors",
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Verify SHA-256 (if provided) and decode serialized LoRA payload bytes."""
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        clean_expected = str(expected_sha256).strip().lower()
        if clean_expected.startswith("sha256:"):
            clean_expected = clean_expected[len("sha256:") :]
        if not hmac.compare_digest(actual, clean_expected):
            raise ValueError(f"SHA-256 mismatch: expected {clean_expected}, got {actual}")

    norm_fmt = (fmt or "safetensors").strip().lower()
    if norm_fmt == "safetensors":
        weights, meta = _decode_safetensors_bytes(raw)
        acfg: Optional[Dict[str, Any]] = None
        if "oflo_adapter_config_json" in meta:
            try:
                acfg = json.loads(meta["oflo_adapter_config_json"])
            except Exception:
                acfg = None
        return weights, acfg
    if norm_fmt == "npz":
        if np is None:
            raise RuntimeError("NumPy required to decode .npz payload")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}, None
    obj = json.loads(raw.decode("utf-8"))
    if isinstance(obj, Mapping) and isinstance(obj.get("tensors"), Mapping):
        acfg = dict(obj["adapterConfig"]) if isinstance(obj.get("adapterConfig"), Mapping) else None
        raw_t = obj["tensors"]
    else:
        acfg = None
        raw_t = obj
    weights = {k: (np.asarray(v, dtype=np.float32) if np is not None else v) for k, v in raw_t.items()}
    return weights, acfg


# ---------------------------------------------------------------------------
# 2. Real DiLoCo / FedLoRA Outer-Momentum Aggregation + Elastic Drop Survival
# ---------------------------------------------------------------------------
def aggregate_lora_deltas(
    base_weights: Union[Mapping[str, Any], str, Path],
    node_updates: Sequence[Mapping[str, Any]],
    *,
    prev_momentum: Optional[Union[Mapping[str, Any], str, Path]] = None,
    outer_lr: float = DEFAULT_OUTER_LR,
    outer_momentum: float = DEFAULT_OUTER_MOMENTUM,
    round_num: int = 1,
    adapters_dir: Optional[Union[str, Path]] = None,
    version: Optional[str] = None,
    adapter_config: Optional[Mapping[str, Any]] = None,
    state_path: Optional[Union[str, Path]] = None,
    status_path: Optional[Union[str, Path]] = None,
    expected_nodes: Optional[Sequence[Mapping[str, Any]]] = None,
    sync_strategy: str = SYNC_STRATEGY_DILOCO,
    base_model: str = "",
    output_format: str = "safetensors",
) -> Dict[str, Any]:
    """Perform exact DiLoCo / FedLoRA outer-momentum Nesterov aggregation over node LoRA adapters.

    Math:
      delta_theta = sum_i (n_i / sum_j n_j) * (theta_i - theta^(r))
      v^(r+1)     = beta * v^(r) + delta_theta              (beta = outer_momentum = 0.9)
      theta^(r+1) = theta^(r) + outer_lr * (beta * v^(r+1) + delta_theta)  (outer_lr = 0.7)

    Elastic Host Drop Survival:
      Any node that drops mid-round (marked dropped/failed, missing from `node_updates`,
      has `sampleCount <= 0`, or toggled `contributeHostHardware == False` mid-round)
      is logged cleanly and omitted without crashing; sample weights renormalize cleanly
      over all remaining completed GPUs.
    """
    base_w, base_acfg, _ = load_lora_weights(base_weights)
    if not base_w:
        raise ValueError("base_weights must contain at least one LoRA parameter tensor.")

    resolved_acfg: Dict[str, Any] = dict(adapter_config or base_acfg or {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "use_rslora": True,
        "task_type": "CAUSAL_LM",
    })

    prev_v_raw: Dict[str, Any] = {}
    if prev_momentum is not None:
        if isinstance(prev_momentum, (str, Path)):
            if Path(prev_momentum).exists():
                prev_v_raw, _, _ = load_lora_weights(prev_momentum)
        elif isinstance(prev_momentum, Mapping):
            prev_v_raw = dict(prev_momentum)

    # Convert base weights to float64 for numerically stable accumulation
    base_f64: Dict[str, Any] = {}
    base_meta: Dict[str, Dict[str, Any]] = {}
    for k, v in base_w.items():
        base_f64[k], base_meta[k] = _to_float64_array(v)

    valid_updates: List[Dict[str, Any]] = []
    dropped_nodes: List[Dict[str, Any]] = []
    submitted_ids: set[str] = set()

    for idx, upd in enumerate(node_updates):
        if not isinstance(upd, Mapping):
            continue
        node_id = _str_field(upd, "nodeId", "node_id", default=f"node-{idx}")
        node_mode = normalize_node_mode(_str_field(upd, "nodeMode", "node_mode", default="node"))
        submitted_ids.add(node_id)

        status_str = _str_field(upd, "status", default="completed").lower()
        is_dropped = _bool_field(upd, "dropped", default=False) or status_str in ("dropped", "failed", "timeout", "excluded", "aborted")
        contrib_host = _bool_field(upd, "contributeHostHardware", "contribute_host_hardware", default=True)
        sample_count = _int_field(upd, "sampleCount", "sample_count", "n", default=0)
        vram_mb = _float_field(upd, "vramTotalMb", "vram_total_mb", default=0.0)
        drop_reason = _str_field(upd, "dropReason", "drop_reason", "error", default="")

        if is_dropped:
            reason = drop_reason or f"status_{status_str}"
            log(f"Elastic drop detected: node={node_id} ({node_mode}) reason={reason}; merging remaining GPUs.")
            dropped_nodes.append({"nodeId": node_id, "nodeMode": node_mode, "reason": reason})
            continue
        if node_mode == NODE_MODE_HOST and not contrib_host:
            reason = "host_stopped_contributing_mid_round"
            log(f"Elastic drop detected: node={node_id} (host) disabled hardware contribution mid-round; continuing with remaining GPUs.")
            dropped_nodes.append({"nodeId": node_id, "nodeMode": node_mode, "reason": reason})
            continue
        if sample_count <= 0:
            reason = "non_positive_sample_count"
            log(f"Elastic drop detected: node={node_id} ({node_mode}) reported sampleCount={sample_count}; skipping.")
            dropped_nodes.append({"nodeId": node_id, "nodeMode": node_mode, "reason": reason})
            continue

        raw_weights = upd.get("weights") if "weights" in upd else upd.get("adapterPath") or upd.get("adapter_path")
        if raw_weights is None:
            reason = "missing_weights_payload"
            log(f"Elastic drop detected: node={node_id} ({node_mode}) submitted no weights; skipping.")
            dropped_nodes.append({"nodeId": node_id, "nodeMode": node_mode, "reason": reason})
            continue

        try:
            node_w, node_acfg, _ = load_lora_weights(raw_weights)
            if node_acfg and not adapter_config and not base_acfg:
                resolved_acfg = dict(node_acfg)
            missing_keys = [k for k in base_f64.keys() if k not in node_w]
            if missing_keys:
                raise KeyError(f"missing LoRA keys: {missing_keys[:4]}")
        except Exception as exc:
            reason = f"weight_load_error:{type(exc).__name__}:{exc}"
            log(f"Elastic drop detected: node={node_id} ({node_mode}) failed validation ({reason}); continuing.")
            dropped_nodes.append({"nodeId": node_id, "nodeMode": node_mode, "reason": reason})
            continue

        valid_updates.append(
            {
                "nodeId": node_id,
                "nodeMode": node_mode,
                "sampleCount": sample_count,
                "vramTotalMb": int(round(vram_mb)),
                "weights": node_w,
            }
        )

    # Check expected_nodes for silent drops (e.g., Host PC closed lid / disconnected mid-round)
    if expected_nodes:
        for exp in expected_nodes:
            if not isinstance(exp, Mapping):
                continue
            eid = _str_field(exp, "nodeId", "node_id", default="")
            emode = normalize_node_mode(_str_field(exp, "nodeMode", "node_mode", default="node"))
            if eid and eid not in submitted_ids:
                reason = "dropped_or_timed_out_mid_round"
                log(f"Elastic drop detected: expected node={eid} ({emode}) did not report for round {round_num}; continuing with {len(valid_updates)} completed GPU(s).")
                dropped_nodes.append({"nodeId": eid, "nodeMode": emode, "reason": reason})

    if not valid_updates:
        raise ValueError(
            f"No valid completed GPU adapter deltas available for round {round_num} "
            f"(dropped={len(dropped_nodes)})."
        )

    total_samples = sum(u["sampleCount"] for u in valid_updates)
    beta = float(outer_momentum)
    eta = float(outer_lr)
    norm_strategy = normalize_sync_strategy(sync_strategy)

    delta_f64: Dict[str, Any] = {}
    new_v_f64: Dict[str, Any] = {}
    new_theta_f64: Dict[str, Any] = {}
    new_weights: Dict[str, Any] = {}
    new_momentum_out: Dict[str, Any] = {}
    delta_l2_sq = 0.0

    for key, base_arr in base_f64.items():
        # Sample-weighted pseudo-gradient: delta_theta = sum_i (n_i / N) * (theta_i - theta^(r))
        acc_delta = _tensor_zeros_like(base_arr)
        for upd in valid_updates:
            w_i = float(upd["sampleCount"]) / float(total_samples)
            node_arr, _ = _to_float64_array(upd["weights"][key])
            diff = _tensor_sub(node_arr, base_arr)
            acc_delta = _tensor_add(acc_delta, _tensor_scale(diff, w_i))

        delta_f64[key] = acc_delta
        delta_l2_sq += _tensor_l2_sq(acc_delta)

        # Outer momentum: v^(r+1) = beta * v^(r) + delta_theta
        if key in prev_v_raw:
            prev_v_arr, _ = _to_float64_array(prev_v_raw[key])
        else:
            prev_v_arr = _tensor_zeros_like(base_arr)
        v_next = _tensor_add(_tensor_scale(prev_v_arr, beta), acc_delta)
        new_v_f64[key] = v_next

        # Nesterov DiLoCo update: theta^(r+1) = theta^(r) + outer_lr * (beta * v^(r+1) + delta_theta)
        nesterov_step = _tensor_add(_tensor_scale(v_next, beta), acc_delta)
        theta_next = _tensor_add(base_arr, _tensor_scale(nesterov_step, eta))
        new_theta_f64[key] = theta_next

        new_weights[key] = _from_float64_array(theta_next, base_meta[key])
        new_momentum_out[key] = _from_float64_array(v_next, base_meta[key])

    delta_l2_norm = round(math.sqrt(max(0.0, delta_l2_sq)), 6)

    # Compute combined VRAM across completed nodes (supplementing from expected_nodes if needed)
    exp_vram_by_id: Dict[str, float] = {}
    if expected_nodes:
        for exp in expected_nodes:
            if isinstance(exp, Mapping):
                eid = _str_field(exp, "nodeId", "node_id", default="")
                if eid:
                    exp_vram_by_id[eid] = _float_field(exp, "vramTotalMb", "vram_total_mb", default=0.0)
    combined_vram_mb = 0
    completed_summary: List[Dict[str, Any]] = []
    for u in valid_updates:
        v_mb = u["vramTotalMb"] if u["vramTotalMb"] > 0 else int(round(exp_vram_by_id.get(u["nodeId"], 0.0)))
        combined_vram_mb += v_mb
        completed_summary.append(
            {
                "nodeId": u["nodeId"],
                "nodeMode": u["nodeMode"],
                "sampleCount": u["sampleCount"],
                "weight": round(float(u["sampleCount"]) / float(total_samples), 6),
                "vramTotalMb": v_mb,
                "status": "completed",
            }
        )

    # Save unified merged PEFT adapter (`adapters/<version>/peft`) with intact `adapter_config.json`
    merged_peft_dir: Optional[Path] = None
    merged_weight_file: Optional[Path] = None
    resolved_version = version or ""
    if adapters_dir is not None:
        ad_root = Path(adapters_dir)
        if not resolved_version:
            if _adapter_state is not None:
                resolved_version = _adapter_state.next_candidate_version(ad_root)
            else:
                resolved_version = f"v{int(round_num)}"
        merged_peft_dir = ad_root / resolved_version / "peft"
        merged_weight_file = save_lora_weights(
            new_weights,
            merged_peft_dir,
            adapter_config=resolved_acfg,
            output_format=output_format,
            metadata={
                "format": "pt",
                "oflo_cluster_round": str(round_num),
                "oflo_sync_strategy": norm_strategy,
                "oflo_participating_nodes": str(len(valid_updates)),
            },
        )
        # Always guarantee adapter_model.safetensors exists inside peft/ for adapter_state parity
        if merged_weight_file.name != "adapter_model.safetensors":
            save_lora_weights(
                new_weights,
                merged_peft_dir / "adapter_model.safetensors",
                adapter_config=resolved_acfg,
                output_format="safetensors",
            )

    # Persist outer momentum & cluster_training_state.json
    momentum_path: Optional[Path] = None
    state_file: Optional[Path] = Path(state_path) if state_path is not None else None
    if state_file is not None:
        momentum_path = state_file.parent / "cluster_momentum.safetensors"
        save_lora_weights(new_momentum_out, momentum_path, output_format="safetensors")
        state_payload = {
            "schemaVersion": 1,
            "active": True,
            "baseModel": str(base_model or ""),
            "syncStrategy": norm_strategy,
            "outerLr": eta,
            "outerMomentum": beta,
            "round": int(round_num),
            "currentRound": int(round_num),
            "adapterVersion": resolved_version,
            "mergedPeftDir": str(merged_peft_dir) if merged_peft_dir is not None else None,
            "mergedWeightFile": str(merged_weight_file) if merged_weight_file is not None else None,
            "momentumPath": str(momentum_path),
            "participatingNodes": len(valid_updates),
            "combinedVramMb": combined_vram_mb,
            "totalSamples": total_samples,
            "completedNodes": completed_summary,
            "droppedNodes": dropped_nodes,
            "elasticDropSurvived": bool(dropped_nodes),
            "deltaL2Norm": delta_l2_norm,
            "updatedUtc": utc_now_iso(),
        }
        atomic_write_json(state_file, state_payload)

    # Update live telemetry via status_writer.py (strict parity with LanStatsServer.cs & C# LocalTrainingView)
    participating_node_ids = [u["nodeId"] for u in valid_updates]
    if status_path is not None:
        telemetry_fields: Dict[str, Any] = {
            "cluster_training_active": True,
            "clusterTrainingActive": True,
            "participating_nodes": participating_node_ids,
            "participatingNodes": participating_node_ids,
            "participatingNodeCount": len(valid_updates),
            "round": int(round_num),
            "clusterRound": int(round_num),
            "clusterSyncRound": int(round_num),
            "cluster_sync_round": int(round_num),
            "sync_strategy": norm_strategy,
            "syncStrategy": norm_strategy,
            "combined_vram_mb": combined_vram_mb,
            "combinedVramMb": combined_vram_mb,
            "clusterParticipants": completed_summary,
            "droppedNodes": dropped_nodes,
            "elasticDropSurvived": bool(dropped_nodes),
            "stageDetail": (
                f"Cluster {norm_strategy} round {round_num} merged across {len(valid_updates)} GPU(s) "
                f"({combined_vram_mb} MiB combined VRAM"
                + (f", survived {len(dropped_nodes)} dropped node(s)" if dropped_nodes else "")
                + ")"
            ),
        }
        if resolved_version:
            telemetry_fields["adapterVersion"] = resolved_version
            telemetry_fields["candidateVersion"] = resolved_version
        update_training_telemetry(status_path, **telemetry_fields)

    return {
        "round": int(round_num),
        "syncStrategy": norm_strategy,
        "outerLr": eta,
        "outerMomentum": beta,
        "totalSamples": total_samples,
        "participatingNodes": len(valid_updates),
        "combinedVramMb": combined_vram_mb,
        "completedNodes": completed_summary,
        "droppedNodes": dropped_nodes,
        "elasticDropSurvived": bool(dropped_nodes),
        "deltaL2Norm": delta_l2_norm,
        "adapterVersion": resolved_version,
        "mergedPeftDir": str(merged_peft_dir) if merged_peft_dir is not None else None,
        "mergedWeightFile": str(merged_weight_file) if merged_weight_file is not None else None,
        "momentumPath": str(momentum_path) if momentum_path is not None else None,
        "adapterConfig": resolved_acfg,
        "delta": delta_f64,
        "momentum": new_momentum_out,
        "newWeights": new_weights,
    }


# ---------------------------------------------------------------------------
# 3. Sync DDP (`torchrun` Gloo/NCCL) Launch Spec Builder
# ---------------------------------------------------------------------------
def build_ddp_launch_spec(
    peers: Sequence[Mapping[str, Any]],
    *,
    local_node_id: str,
    script_path: Union[str, Path],
    script_args: Optional[Sequence[str]] = None,
    master_addr: Optional[str] = None,
    master_port: int = DEFAULT_DDP_MASTER_PORT,
    network_link_mode: str = NETWORK_LINK_ETHERNET,
    nic_name: Optional[str] = None,
    platform_name: Optional[str] = None,
    cuda_available: Optional[bool] = None,
    python_exe: Optional[str] = None,
    include_contributing_host: bool = True,
) -> Dict[str, Any]:
    """Generate the exact `torchrun` command and environment for SyncDdpGloo / NCCL training.

    - Strictly excludes any `host` node with `contributeHostHardware == False`.
    - Prefers `gloo` on Windows and `nccl` on Linux CUDA (`gloo` on Linux CPU / macOS).
    - Binds `GLOO_SOCKET_IFNAME` and `NCCL_SOCKET_IFNAME` to the Ethernet or LAN NIC.
    """
    active_peers, excluded_nodes = filter_training_peers(
        peers, include_contributing_host=include_contributing_host
    )
    if not active_peers:
        raise ValueError("No eligible participating GPUs available to build SyncDDP launch spec.")

    node_rank: Optional[int] = None
    local_peer: Optional[ClusterPeer] = None
    for idx, p in enumerate(active_peers):
        if p.node_id == local_node_id:
            node_rank = idx
            local_peer = p
            break
    if node_rank is None or local_peer is None:
        raise ValueError(
            f"local_node_id={local_node_id!r} is not an active participating GPU "
            f"(active={[p.node_id for p in active_peers]}, excluded={[e['nodeId'] for e in excluded_nodes]})."
        )

    nnodes = len(active_peers)
    nproc_per_node = max(1, int(local_peer.gpu_count))
    world_size = sum(max(1, int(p.gpu_count)) for p in active_peers)

    # Resolve master address (rank-0 server LAN IP, or 127.0.0.1 for same-host multi-GPU)
    rank0 = active_peers[0]
    resolved_master_addr = (
        str(master_addr).strip()
        if master_addr and str(master_addr).strip()
        else (rank0.lan_ip if (nnodes > 1 and rank0.lan_ip) else "127.0.0.1")
    )
    resolved_port = int(master_port or DEFAULT_DDP_MASTER_PORT)
    norm_net_mode = normalize_network_link_mode(network_link_mode)

    plat = (platform_name or sys.platform).strip().lower()
    is_windows = plat.startswith("win") or plat == "nt"
    is_linux = plat.startswith("linux")

    if cuda_available is None:
        torch_mod = _try_import_torch()
        if torch_mod is not None:
            try:
                has_cuda = bool(torch_mod.cuda.is_available())
            except Exception:
                has_cuda = False
        else:
            has_cuda = any(p.vram_total_mb > 0 for p in active_peers)
    else:
        has_cuda = bool(cuda_available)

    # Prefer gloo on Windows, nccl on Linux CUDA
    if is_windows:
        backend = "gloo"
    elif is_linux and has_cuda:
        backend = "nccl"
    else:
        backend = "gloo"

    # Bind GLOO_SOCKET_IFNAME / NCCL_SOCKET_IFNAME to Ethernet or LAN NIC
    resolved_nic = (nic_name or local_peer.nic_name or "").strip()
    if not resolved_nic:
        if nnodes == 1 and resolved_master_addr in ("127.0.0.1", "localhost"):
            resolved_nic = "Loopback Pseudo-Interface 1" if is_windows else "lo"
        elif norm_net_mode == NETWORK_LINK_ETHERNET:
            resolved_nic = "Ethernet" if is_windows else "eth0"
        else:
            resolved_nic = "Ethernet" if is_windows else "eth0"

    extra_args = [str(a) for a in (script_args or [])]
    script_str = str(script_path)
    py_bin = str(python_exe or sys.executable)

    common_ddp_flags = [
        f"--nnodes={nnodes}",
        f"--nproc_per_node={nproc_per_node}",
        f"--node_rank={node_rank}",
        f"--master_addr={resolved_master_addr}",
        f"--master_port={resolved_port}",
        "--rdzv_backend=static",
        script_str,
        *extra_args,
    ]
    command = ["torchrun", *common_ddp_flags]
    module_command = [py_bin, "-m", "torch.distributed.run", *common_ddp_flags]

    env: Dict[str, str] = {
        "MASTER_ADDR": resolved_master_addr,
        "MASTER_PORT": str(resolved_port),
        "WORLD_SIZE": str(world_size),
        "NODE_RANK": str(node_rank),
        "LOCAL_WORLD_SIZE": str(nproc_per_node),
        "GLOO_SOCKET_IFNAME": resolved_nic,
        "NCCL_SOCKET_IFNAME": resolved_nic,
        "OFLO_DDP_BACKEND": backend,
        "TORCH_DISTRIBUTED_BACKEND": backend,
        "OFLO_CLUSTER_NETWORK_MODE": norm_net_mode,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "TQDM_ASCII": " 123456789#",
    }
    if backend == "nccl":
        env["NCCL_IB_DISABLE"] = "1"
        env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    if backend == "gloo":
        env["USE_LIBUV"] = "0" if is_windows else "1"

    combined_vram_mb = int(round(sum(p.vram_total_mb for p in active_peers)))
    return {
        "syncStrategy": SYNC_STRATEGY_DDP_GLOO,
        "backend": backend,
        "platform": plat,
        "networkLinkMode": norm_net_mode,
        "masterAddr": resolved_master_addr,
        "masterPort": resolved_port,
        "worldSize": world_size,
        "nnodes": nnodes,
        "nodeRank": node_rank,
        "nprocPerNode": nproc_per_node,
        "nicName": resolved_nic,
        "command": command,
        "moduleCommand": module_command,
        "commandLine": " ".join(command),
        "env": env,
        "participatingNodes": nnodes,
        "combinedVramMb": combined_vram_mb,
        "participants": [p.to_dict() for p in active_peers],
        "excludedNodes": excluded_nodes,
    }


# ---------------------------------------------------------------------------
# 4. Authenticated Coordinator / Worker HTTP Delta Sync
# ---------------------------------------------------------------------------
class ClusterTrainCoordinatorState:
    """Thread-safe coordinator state managing rounds, uploaded deltas, and merged checkpoints."""

    def __init__(
        self,
        *,
        auth_token: str,
        base_model: str = "",
        method: str = "sft",
        sync_strategy: str = SYNC_STRATEGY_DILOCO,
        sync_every_steps: int = DEFAULT_SYNC_EVERY_STEPS,
        outer_lr: float = DEFAULT_OUTER_LR,
        outer_momentum: float = DEFAULT_OUTER_MOMENTUM,
        total_rounds: int = 1,
        peers: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        self.auth_token = auth_token
        self.base_model = base_model
        self.method = method
        self.sync_strategy = normalize_sync_strategy(sync_strategy)
        self.sync_every_steps = max(1, int(sync_every_steps))
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.total_rounds = max(1, int(total_rounds))
        self.peers = list(peers or [])

        self._lock = threading.Lock()
        self.active = False
        self.stop_requested = False
        self.current_round = 0
        self.merged_adapter_path: Optional[str] = None
        self.last_error: Optional[str] = None
        self.plan: Optional[Dict[str, Any]] = None
        # round -> nodeId -> {nodeId, sampleCount, sha256, rawBytes, format, receivedUtc}
        self._deltas: Dict[int, Dict[str, Dict[str, Any]]] = {}
        # round -> {round, adapterVersion, sha256, payloadBase64, format, participatingNodes, droppedNodes}
        self._checkpoints: Dict[int, Dict[str, Any]] = {}
        self._round_events: Dict[int, threading.Event] = {}
        self._checkpoint_downloads: Dict[int, set] = {}
        self._checkpoint_download_events: Dict[int, threading.Event] = {}

    def verify_bearer(self, auth_header: Optional[str]) -> bool:
        if not self.auth_token:
            return True
        if not auth_header:
            return False
        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].strip(), self.auth_token)

    def record_delta(
        self,
        *,
        round_num: int,
        node_id: str,
        sample_count: int,
        sha256_hex: str,
        payload_b64: str,
        fmt: str = "safetensors",
        node_mode: str = "node",
        vram_total_mb: float = 0.0,
    ) -> Dict[str, Any]:
        if sample_count <= 0:
            raise ValueError("sampleCount must be > 0")
        raw = base64.b64decode(payload_b64.encode("ascii"), validate=True)
        actual = hashlib.sha256(raw).hexdigest()
        clean_expected = sha256_hex.strip().lower()
        if clean_expected.startswith("sha256:"):
            clean_expected = clean_expected[len("sha256:") :]
        if not hmac.compare_digest(actual, clean_expected):
            raise ValueError(f"SHA-256 mismatch for node {node_id}: expected {clean_expected}, got {actual}")

        with self._lock:
            rd = self._deltas.setdefault(int(round_num), {})
            rd[node_id] = {
                "nodeId": node_id,
                "nodeMode": normalize_node_mode(node_mode),
                "sampleCount": int(sample_count),
                "vramTotalMb": float(vram_total_mb),
                "sha256": actual,
                "rawBytes": raw,
                "format": (fmt or "safetensors").strip().lower(),
                "receivedUtc": utc_now_iso(),
            }
            ev = self._round_events.setdefault(int(round_num), threading.Event())
            ev.set()
            return {
                "ok": True,
                "round": int(round_num),
                "nodeId": node_id,
                "sampleCount": int(sample_count),
                "sha256": actual,
                "bytesStored": len(raw),
                "deltasReceivedForRound": len(rd),
                "receivedDeltas": len(rd),
                "message": f"Stored delta for round {round_num} from {node_id}",
            }

    def get_round_deltas(self, round_num: int) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._deltas.get(int(round_num), {}).values())

    def wait_for_round_deltas(
        self,
        round_num: int,
        expected_count: int,
        timeout_sec: float,
    ) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        while True:
            with self._lock:
                cur = list(self._deltas.get(int(round_num), {}).values())
                if len(cur) >= expected_count or self.stop_requested:
                    return cur
                ev = self._round_events.setdefault(int(round_num), threading.Event())
                ev.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self.get_round_deltas(round_num)
            ev.wait(timeout=min(0.25, remaining))

    def publish_checkpoint(
        self,
        *,
        round_num: int,
        weights: Mapping[str, Any],
        adapter_config: Optional[Mapping[str, Any]] = None,
        adapter_version: str = "",
        participating_nodes: int = 1,
        contributor_node_ids: Optional[Sequence[str]] = None,
        total_sample_count: int = 0,
        dropped_nodes: Optional[List[Dict[str, Any]]] = None,
        merged_adapter_path: Optional[str] = None,
        fmt: str = "safetensors",
    ) -> Dict[str, Any]:
        raw, digest, norm_fmt = serialize_weights_payload(
            weights,
            adapter_config=adapter_config,
            fmt=fmt,
            metadata={"oflo_cluster_round": str(round_num), "oflo_adapter_version": adapter_version},
        )
        entry = {
            "ok": True,
            "round": int(round_num),
            "adapterVersion": adapter_version,
            "sha256": digest,
            "payloadBase64": base64.b64encode(raw).decode("ascii"),
            "format": norm_fmt,
            "byteLength": len(raw),
            "contributorNodeIds": list(contributor_node_ids or []),
            "totalSampleCount": int(total_sample_count),
            "mergedAdapterPath": merged_adapter_path,
            "participatingNodes": int(participating_nodes),
            "droppedNodes": list(dropped_nodes or []),
            "publishedUtc": utc_now_iso(),
        }
        with self._lock:
            self._checkpoints[int(round_num)] = entry
            self.current_round = max(self.current_round, int(round_num))
            if merged_adapter_path:
                self.merged_adapter_path = merged_adapter_path
        return entry

    def get_checkpoint(self, round_num: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            cp = self._checkpoints.get(int(round_num))
            return dict(cp) if cp is not None else None

    def record_checkpoint_download(self, round_num: int, node_id: str) -> None:
        with self._lock:
            dl = self._checkpoint_downloads.setdefault(int(round_num), set())
            key = node_id.strip() if node_id and node_id.strip() else f"anon-{len(dl) + 1}"
            dl.add(key)
            ev = self._checkpoint_download_events.setdefault(int(round_num), threading.Event())
            ev.set()

    def wait_for_checkpoint_downloads(
        self,
        round_num: int,
        expected_node_ids: Sequence[str],
        *,
        timeout_sec: float = 30.0,
    ) -> set:
        expected_norm = {str(n).strip().lower() for n in expected_node_ids if str(n).strip()}
        if not expected_norm:
            return set()
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        while True:
            with self._lock:
                seen = set(self._checkpoint_downloads.get(int(round_num), set()))
                seen_norm = {s.lower() for s in seen}
                if expected_norm.issubset(seen_norm) or len(seen) >= len(expected_norm):
                    return seen
                ev = self._checkpoint_download_events.setdefault(int(round_num), threading.Event())
                ev.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._lock:
                    return set(self._checkpoint_downloads.get(int(round_num), set()))
            ev.wait(timeout=min(0.25, remaining))

    def status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            participants = (self.plan or {}).get("participants", [])
            combined_vram = int((self.plan or {}).get("combinedVramMb", 0) or 0)
            return {
                "active": self.active,
                "baseModel": self.base_model,
                "method": self.method,
                "syncStrategy": self.sync_strategy,
                "currentRound": self.current_round,
                "totalRounds": self.total_rounds,
                "syncEverySteps": self.sync_every_steps,
                "participants": participants,
                "combinedVramMb": combined_vram,
                "mergedAdapterPath": self.merged_adapter_path,
                "lastError": self.last_error,
                "updatedUtc": utc_now_iso(),
            }


class ClusterTrainHttpServer:
    """Lightweight authenticated HTTP server implementing `/oflo/cluster/train/*`."""

    def __init__(
        self,
        state: ClusterTrainCoordinatorState,
        host: str = "127.0.0.1",
        port: int = DEFAULT_COORDINATOR_PORT,
    ) -> None:
        self.state = state
        self.host = host
        self.port = port
        self._httpd: Optional[http.server.ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        actual_port = self._httpd.server_address[1] if self._httpd is not None else self.port
        return f"http://{self.host}:{actual_port}"

    def start(self) -> str:
        coord_state = self.state

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> Dict[str, Any]:
                cl = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                return obj

            def _require_auth(self) -> bool:
                if not coord_state.verify_bearer(self.headers.get("Authorization")):
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
                    return False
                return True

            def do_GET(self) -> None:
                if not self._require_auth():
                    return
                raw_path, _, raw_query = self.path.partition("?")
                path = raw_path.rstrip("/")
                if path == "/oflo/cluster/train/status":
                    self._send_json(200, coord_state.status_snapshot())
                    return
                prefix = "/oflo/cluster/train/checkpoint/"
                if path.startswith(prefix):
                    round_str = path[len(prefix) :]
                    try:
                        round_num = int(round_str)
                    except ValueError:
                        self._send_json(400, {"ok": False, "error": "invalid round number"})
                        return
                    cp = coord_state.get_checkpoint(round_num)
                    if cp is None:
                        self._send_json(404, {"ok": False, "error": f"checkpoint for round {round_num} not ready"})
                        return
                    qparams = urllib.parse.parse_qs(raw_query)
                    req_node = (qparams.get("nodeId") or [""])[0]
                    self._send_json(200, cp)
                    coord_state.record_checkpoint_download(round_num, req_node)
                    return
                shard_prefix = "/oflo/cluster/train/shard/"
                if path.startswith(shard_prefix):
                    rest = path[len(shard_prefix) :].strip("/")
                    parts = rest.split("/", 1)
                    if len(parts) != 2:
                        self._send_json(400, {"ok": False, "error": "expected /shard/<round>/<nodeId>"})
                        return
                    try:
                        req_round = int(parts[0])
                    except ValueError:
                        self._send_json(400, {"ok": False, "error": "invalid round number"})
                        return
                    req_node = parts[1].strip()
                    plan_obj = coord_state.plan or {}
                    participants_list = plan_obj.get("participants") or []
                    match = next(
                        (
                            p
                            for p in participants_list
                            if str(p.get("nodeId") or "").lower() == req_node.lower()
                            or str(p.get("hostName") or "").lower() == req_node.lower()
                        ),
                        None,
                    )
                    if match is None and len(participants_list) > 1:
                        match = next(
                            (p for p in participants_list if str(p.get("nodeMode") or "").lower() != "server"),
                            participants_list[-1],
                        )
                    if match is None or not match.get("shardPath"):
                        self._send_json(404, {"ok": False, "error": f"shard not ready for round {req_round} node {req_node}"})
                        return
                    sp = Path(str(match["shardPath"]))
                    if not sp.is_file():
                        self._send_json(404, {"ok": False, "error": f"shard file missing: {sp.name}"})
                        return
                    raw_shard = sp.read_bytes()
                    sha_hex = hashlib.sha256(raw_shard).hexdigest()
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "round": req_round,
                            "nodeId": str(match.get("nodeId") or req_node),
                            "sampleCount": int(match.get("sampleCount") or 0),
                            "vramTotalMb": int(match.get("vramTotalMb") or 0),
                            "sha256": sha_hex,
                            "payloadBase64": base64.b64encode(raw_shard).decode("ascii"),
                            "participants": participants_list,
                        },
                    )
                    return
                self._send_json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:
                if not self._require_auth():
                    return
                path = self.path.split("?", 1)[0].rstrip("/")
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"invalid json: {exc}"})
                    return

                if path == "/oflo/cluster/train/upload-delta":
                    try:
                        res = coord_state.record_delta(
                            round_num=int(body["round"]),
                            node_id=str(body["nodeId"]),
                            sample_count=int(body["sampleCount"]),
                            sha256_hex=str(body["sha256"]),
                            payload_b64=str(body["payloadBase64"]),
                            fmt=str(body.get("format") or "safetensors"),
                            node_mode=str(body.get("nodeMode") or "node"),
                            vram_total_mb=float(body.get("vramTotalMb") or 0.0),
                        )
                        self._send_json(200, res)
                    except (KeyError, ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                    return

                if path == "/oflo/cluster/train/plan":
                    try:
                        peers_in = body.get("peers") or coord_state.peers
                        plan = plan_cluster_training_shards(
                            peers_in,
                            rows=body.get("rows"),
                            dataset_path=body.get("datasetPath"),
                            round_num=int(body.get("round", 1)),
                            base_model=str(body.get("baseModel") or coord_state.base_model),
                            include_contributing_host=body.get("includeContributingHost"),
                            write_shards=bool(body.get("writeShards", False)),
                        )
                        coord_state.plan = plan
                        self._send_json(200, plan)
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                    return

                if path == "/oflo/cluster/train/start":
                    coord_state.active = True
                    coord_state.stop_requested = False
                    self._send_json(200, {"ok": True, "status": coord_state.status_snapshot()})
                    return

                if path == "/oflo/cluster/train/stop":
                    coord_state.active = False
                    coord_state.stop_requested = True
                    self._send_json(200, {"ok": True, "status": coord_state.status_snapshot()})
                    return

                self._send_json(404, {"ok": False, "error": "not found"})

        class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True

        self._httpd = _ReusableThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="oflo-cluster-train-http", daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class ClusterTrainHttpClient:
    """Authenticated HTTP client talking to Server PC `:11438` (or `:11435` proxy)."""

    def __init__(
        self,
        base_url: str,
        auth_token: str = "",
        timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token
        self.timeout_sec = float(timeout_sec)

    def _headers(self, content_type: Optional[str] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if content_type:
            hdrs["Content-Type"] = content_type
        if self.auth_token:
            hdrs["Authorization"] = f"Bearer {self.auth_token}"
        return hdrs

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers("application/json" if data is not None else None),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read()
                obj = json.loads(raw.decode("utf-8")) if raw else {}
                return int(resp.status), obj
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
            finally:
                exc.close()
            try:
                err_obj = json.loads(err_raw.decode("utf-8"))
            except Exception:
                err_obj = {"ok": False, "error": err_raw.decode("utf-8", errors="replace")}
            return int(exc.code), err_obj

    def get_status(self) -> Dict[str, Any]:
        code, obj = self._request_json("GET", "/oflo/cluster/train/status")
        if code != 200:
            raise RuntimeError(f"GET /oflo/cluster/train/status failed (HTTP {code}): {obj}")
        return obj

    def upload_delta(
        self,
        *,
        round_num: int,
        node_id: str,
        sample_count: int,
        weights: Union[Mapping[str, Any], str, Path],
        adapter_config: Optional[Mapping[str, Any]] = None,
        fmt: str = "safetensors",
        node_mode: str = "node",
        vram_total_mb: float = 0.0,
    ) -> Dict[str, Any]:
        w_dict, loaded_acfg, _ = load_lora_weights(weights)
        raw, sha256_hex, norm_fmt = serialize_weights_payload(
            w_dict, adapter_config=adapter_config or loaded_acfg, fmt=fmt
        )
        payload = {
            "round": int(round_num),
            "nodeId": str(node_id),
            "nodeMode": normalize_node_mode(node_mode),
            "vramTotalMb": int(round(vram_total_mb)),
            "sampleCount": int(sample_count),
            "sha256": sha256_hex,
            "payloadBase64": base64.b64encode(raw).decode("ascii"),
            "format": norm_fmt,
        }
        code, obj = self._request_json("POST", "/oflo/cluster/train/upload-delta", payload)
        if code != 200:
            raise RuntimeError(f"POST /oflo/cluster/train/upload-delta failed (HTTP {code}): {obj}")
        return obj

    def download_checkpoint(
        self,
        round_num: int,
        *,
        dest_peft_dir: Optional[Union[str, Path]] = None,
        poll_timeout_sec: float = 30.0,
        poll_interval_sec: float = 0.25,
        node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.1, float(poll_timeout_sec))
        last_err: Optional[Exception] = None
        endpoint = f"/oflo/cluster/train/checkpoint/{int(round_num)}"
        if node_id:
            endpoint += f"?nodeId={urllib.parse.quote(str(node_id), safe='')}"
        while True:
            try:
                code, obj = self._request_json("GET", endpoint)
            except (OSError, urllib.error.URLError) as exc:
                last_err = exc
                if time.monotonic() < deadline:
                    time.sleep(min(poll_interval_sec, max(0.05, deadline - time.monotonic())))
                    continue
                raise RuntimeError(f"GET /oflo/cluster/train/checkpoint/{round_num} unreachable: {exc}") from exc
            if code == 200:
                payload_b64 = str(obj.get("payloadBase64") or "")
                expected_sha = str(obj.get("sha256") or "")
                fmt = str(obj.get("format") or "safetensors")
                raw = base64.b64decode(payload_b64.encode("ascii"), validate=True)
                weights, acfg = deserialize_weights_payload(raw, expected_sha256=expected_sha, fmt=fmt)
                saved_path: Optional[str] = None
                if dest_peft_dir is not None:
                    saved_file = save_lora_weights(
                        weights,
                        dest_peft_dir,
                        adapter_config=acfg,
                        output_format="safetensors",
                    )
                    saved_path = str(saved_file)
                return {
                    "round": int(obj.get("round", round_num)),
                    "adapterVersion": str(obj.get("adapterVersion") or ""),
                    "sha256": expected_sha,
                    "format": fmt,
                    "weights": weights,
                    "adapterConfig": acfg,
                    "savedPath": saved_path,
                    "participatingNodes": int(obj.get("participatingNodes", 0) or 0),
                    "droppedNodes": list(obj.get("droppedNodes") or []),
                }
            if code in (404, 202) and time.monotonic() < deadline:
                time.sleep(min(poll_interval_sec, max(0.05, deadline - time.monotonic())))
                continue
            raise RuntimeError(f"GET /oflo/cluster/train/checkpoint/{round_num} failed (HTTP {code}): {obj}")


    def download_shard(
        self,
        round_num: int,
        node_id: str,
        *,
        dest_path: Union[str, Path],
        poll_timeout_sec: float = 45.0,
        poll_interval_sec: float = 0.5,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.2, float(poll_timeout_sec))
        while True:
            try:
                code, obj = self._request_json("GET", f"/oflo/cluster/train/shard/{int(round_num)}/{node_id}")
            except (OSError, urllib.error.URLError) as exc:
                if time.monotonic() < deadline:
                    time.sleep(min(poll_interval_sec, max(0.05, deadline - time.monotonic())))
                    continue
                raise RuntimeError(f"GET /oflo/cluster/train/shard/{round_num}/{node_id} unreachable: {exc}") from exc
            if code == 200:
                payload_b64 = str(obj.get("payloadBase64") or "")
                expected_sha = str(obj.get("sha256") or "")
                raw = base64.b64decode(payload_b64.encode("ascii"), validate=True)
                actual_sha = hashlib.sha256(raw).hexdigest()
                if expected_sha and actual_sha.lower() != expected_sha.lower():
                    raise RuntimeError(f"Shard SHA-256 mismatch for {node_id}: expected {expected_sha}, got {actual_sha}")
                atomic_write_bytes(dest_path, raw)
                return {
                    "round": int(obj.get("round", round_num)),
                    "nodeId": str(obj.get("nodeId") or node_id),
                    "sampleCount": int(obj.get("sampleCount") or 0),
                    "vramTotalMb": int(obj.get("vramTotalMb") or 0),
                    "shardPath": str(dest_path),
                    "participants": list(obj.get("participants") or []),
                }
            if code in (404, 202) and time.monotonic() < deadline:
                time.sleep(min(poll_interval_sec, max(0.05, deadline - time.monotonic())))
                continue
            raise RuntimeError(f"GET /oflo/cluster/train/shard/{round_num}/{node_id} failed (HTTP {code}): {obj}")


def compute_hardware_training_profile(
    participants: Sequence[Mapping[str, Any]],
    local_node_id: str,
    base_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Maximizes local GPU utilization while keeping LoRA rank unified across all cluster GPUs.

    Each GPU gets its own optimal micro-batch size, sequence length, and gradient accumulation
    based on its individual VRAM tier, while unified LoRA rank (`lora_r`, `lora_alpha`) and
    effective cluster step budget scale up with the combined cluster VRAM pool (e.g. 24 GB + 16 GB).
    """
    cfg = dict(base_cfg or {})
    total_vram_mb = sum(max(0.0, _float_field(p, "vramTotalMb", "vram_total_mb", default=0.0)) for p in participants)
    active_count = max(1, len(participants))
    local_entry = next(
        (
            p
            for p in participants
            if str(p.get("nodeId") or "").lower() == str(local_node_id or "").lower()
            or str(p.get("hostName") or "").lower() == str(local_node_id or "").lower()
        ),
        participants[0] if participants else {},
    )
    local_vram_gb = max(0.0, _float_field(local_entry, "vramTotalMb", "vram_total_mb", default=0.0)) / 1024.0
    combined_vram_gb = total_vram_mb / 1024.0

    # Per-GPU hardware-maximized micro-batch & context length to saturate every GPU near 100% compute
    if local_vram_gb >= 22.0:
        batch_size = max(int(cfg.get("batch_size") or 2), 4)
        eval_batch_size = max(int(cfg.get("eval_batch_size") or 1), 4)
        max_seq_len = max(int(cfg.get("max_seq_len") or 1536), 2048)
        grad_accum = 2
    elif local_vram_gb >= 14.5:
        batch_size = max(int(cfg.get("batch_size") or 2), 4)
        eval_batch_size = max(int(cfg.get("eval_batch_size") or 1), 2)
        max_seq_len = max(int(cfg.get("max_seq_len") or 1536), 1536)
        grad_accum = 2
    elif local_vram_gb >= 10.5:
        batch_size = 2
        eval_batch_size = 2
        max_seq_len = 1280
        grad_accum = 4
    else:
        batch_size = 1
        eval_batch_size = 1
        max_seq_len = 1024
        grad_accum = 8

    # Unified LoRA rank across ALL participating GPUs (mandatory for exact DiLoCo weight averaging)
    base_lora_r = int(cfg.get("lora_r") or 16)
    if combined_vram_gb >= 36.0 and active_count >= 2:
        unified_lora_r = max(base_lora_r, 32)
    elif combined_vram_gb >= 22.0:
        unified_lora_r = max(base_lora_r, 24)
    else:
        unified_lora_r = base_lora_r
    unified_lora_alpha = int(cfg.get("lora_alpha") or (unified_lora_r * 2))
    if unified_lora_alpha < unified_lora_r:
        unified_lora_alpha = unified_lora_r * 2

    # Scale effective sync steps smoothly with combined hardware capacity (capped to avoid stale drift)
    base_steps = max(1, int(cfg.get("sync_every_steps") or DEFAULT_SYNC_EVERY_STEPS))
    hw_scale = 1.0 + min(0.75, max(0.0, (active_count - 1) * 0.35))

    return {
        "localNodeId": str(local_entry.get("nodeId") or local_node_id),
        "localVramGb": round(local_vram_gb, 1),
        "combinedVramGb": round(combined_vram_gb, 1),
        "activeNodes": active_count,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_seq_len": max_seq_len,
        "lora_r": unified_lora_r,
        "lora_alpha": unified_lora_alpha,
        "dataloader_pin_memory": True,
        "bf16": True,
        "tf32": True,
        "gradient_checkpointing": True,
        "recommended_sync_steps": max(base_steps, int(round(base_steps * hw_scale))),
    }


def _safe_path(raw: Any, fallback: Path) -> Path:
    if raw is None:
        return fallback
    s = str(raw).strip()
    if not s:
        return fallback
    p = Path(s)
    if os.name == "nt" and p.anchor:
        try:
            if not os.path.exists(p.anchor):
                return fallback
        except OSError:
            return fallback
    return p


def ensure_round_dataset(
    cfg: Mapping[str, Any],
    dataset_path: Path,
    train_root: Path,
    round_num: int,
) -> Path:
    """Guarantees a non-empty JSONL training dataset exists for `round_num`.

    Resolution order:
    1. Existing `dataset_path` if it already has >= 2 valid JSONL rows.
    2. `dataset_stream.fetch_round_chunk` (exact same streaming fetcher used by `continuous_trainer.py`,
       so `cleanup-storage.ps1` deleting static `datasets/train.jsonl` NEVER causes empty shards).
    3. `gold.jsonl` / `datasets/distilled/gold.jsonl` local fallback.
    4. `prepare_dataset.py` subprocess fallback.
    """
    if dataset_path.is_file() and len(_read_jsonl_lines(dataset_path)) >= 2:
        return dataset_path

    # 2. Stream a fresh round chunk using dataset_stream (same pipeline as continuous_trainer.py)
    try:
        import dataset_stream as _ds  # type: ignore

        stream_cfg = dict(cfg)
        if os.name == "nt":
            for k, v in list(stream_cfg.items()):
                if isinstance(v, str) and len(v) >= 3 and v[1] == ":" and v[2] in ("\\", "/"):
                    p_val = Path(v)
                    try:
                        if p_val.anchor and not os.path.exists(p_val.anchor):
                            # Re-root missing-drive paths (e.g. A:\qwen4-lora\state\...) under train_root
                            parts = p_val.parts[2:] if len(p_val.parts) > 2 else p_val.parts[1:]
                            stream_cfg[k] = str(train_root.joinpath(*parts))
                    except OSError:
                        pass
        stream_cfg["state_dir"] = str(train_root / "state")
        stream_cfg["inbox_dir"] = str(train_root / "datasets" / "inbox")
        stream_cfg["round_tmp_dir"] = str(_safe_path(stream_cfg.get("round_tmp_dir"), train_root / "state" / "round_tmp"))
        stream_cfg["gold_dataset_path"] = str(_safe_path(stream_cfg.get("gold_dataset_path"), train_root / "datasets" / "distilled" / "gold.jsonl"))
        stream_cfg["local_buffer_dir"] = str(_safe_path(stream_cfg.get("local_buffer_dir"), train_root / "state" / "local_buffer"))
        stream_cfg["hf_home"] = str(_safe_path(stream_cfg.get("hf_home"), train_root / "hf-cache"))
        out_path, row_count, breakdown = _ds.fetch_round_chunk(
            stream_cfg,
            round_num=int(round_num),
            mark_inbox_consumed=False,
        )
        out_p = Path(out_path)
        if row_count >= 2 and out_p.is_file() and len(_read_jsonl_lines(out_p)) >= 2:
            log(f"Streamed round {round_num} cluster dataset via dataset_stream: {row_count} rows ({breakdown}) -> {out_p}")
            return out_p
    except Exception as exc:
        log(f"dataset_stream round {round_num} fetch note ({type(exc).__name__}: {exc}); trying local fallbacks...")

    # 3. Local gold.jsonl / existing datasets fallback
    for cand in (
        _safe_path(cfg.get("gold_dataset_path"), train_root / "datasets" / "distilled" / "gold.jsonl"),
        train_root / "gold.jsonl",
        SCRIPT_DIR / "gold.jsonl",
        train_root / "datasets" / "distilled" / "gold.jsonl",
    ):
        if cand.is_file() and len(_read_jsonl_lines(cand)) >= 2:
            log(f"Using fallback training dataset for round {round_num}: {cand}")
            return cand

    # 4. Last-resort prepare_dataset.py invocation
    prep_script = SCRIPT_DIR / "prepare_dataset.py"
    if prep_script.is_file():
        try:
            env = dict(os.environ)
            env["LOCAL_AIDE_TRAINING_DIR"] = str(train_root)
            env["OFLO_TRAINING_DIR"] = str(train_root)
            subprocess.run([sys.executable, str(prep_script)], env=env, timeout=120, check=False)
            if dataset_path.is_file() and len(_read_jsonl_lines(dataset_path)) >= 2:
                return dataset_path
        except Exception as exc:
            log(f"prepare_dataset.py fallback warning: {exc}")

    return dataset_path


def write_hardware_maximized_config(
    base_config_path: Path,
    profile: Mapping[str, Any],
    dest_path: Path,
    *,
    training_root: Optional[Path] = None,
) -> Path:
    merged = load_config_safe(base_config_path)
    bs = int(profile["batch_size"])
    ga = int(profile["gradient_accumulation_steps"])
    seq = int(profile["max_seq_len"])
    merged["batch_size"] = bs
    merged["eval_batch_size"] = int(profile.get("eval_batch_size") or 2)
    merged["gradient_accumulation_steps"] = ga
    merged["max_seq_len"] = seq
    merged["lora_r"] = int(profile["lora_r"])
    merged["lora_alpha"] = int(profile["lora_alpha"])
    merged["bf16"] = True
    merged["tf32"] = True
    merged["dataloader_pin_memory"] = True
    merged["gradient_checkpointing"] = True

    # Ensure train_lora.py does not inherit broken drive letters (e.g. missing A:\) on worker PCs
    root = training_root or default_training_dir()
    merged["adapters_dir"] = str(_safe_path(merged.get("adapters_dir"), root / "adapters"))
    merged["status_file"] = str(_safe_path(merged.get("status_file"), root / "state" / "training-status.json"))
    merged["hf_home"] = str(_safe_path(merged.get("hf_home"), root / "hf-cache"))
    merged["dataset_train_path"] = str(_safe_path(merged.get("dataset_train_path"), root / "datasets" / "train.jsonl"))
    merged["dataset_holdout_path"] = str(_safe_path(merged.get("dataset_holdout_path"), root / "datasets" / "holdout.jsonl"))

    # Keep existing 35B/large-model saturation profiles safe if present, otherwise align profiles to maximized hardware
    model_hint = str(merged.get("base_model_tag") or merged.get("base_model") or "").lower()
    is_large_30b = any(tok in model_hint for tok in ("35b", "32b", "30b", "70b", "qwen4"))
    if not is_large_30b:
        merged["gpu_saturation_profiles"] = [
            {"name": "cluster-max", "offload_layers": 0, "offload_embedding": False, "batch_size": bs, "grad_accum": ga, "max_seq_len": seq},
            {"name": "cluster-safe", "offload_layers": 0, "offload_embedding": True, "batch_size": max(1, bs // 2), "grad_accum": min(16, ga * 2), "max_seq_len": max(1024, seq - 256)},
        ]

    atomic_write_json(dest_path, merged)
    return dest_path


# ---------------------------------------------------------------------------
# Subprocess invocation of existing train_lora.py / continuous_trainer.py
# ---------------------------------------------------------------------------
def build_local_trainer_command(
    *,
    trainer_script: str,
    config_path: Path,
    shard_path: Path,
    sync_every_steps: int,
    version: str,
    python_exe: Optional[str] = None,
) -> List[str]:
    py = str(python_exe or sys.executable)
    if trainer_script == "continuous_trainer":
        script = SCRIPT_DIR / "continuous_trainer.py"
        return [py, str(script), "--config", str(config_path), "--max-rounds", "1"]
    script = SCRIPT_DIR / "train_lora.py"
    return [
        py,
        str(script),
        "--config",
        str(config_path),
        "--dataset",
        str(shard_path),
        "--max-steps",
        str(max(1, int(sync_every_steps))),
        "--version",
        str(version),
    ]


def _run_local_shard_training(
    *,
    trainer_script: str,
    config_path: Path,
    shard_path: Path,
    sync_every_steps: int,
    version: str,
    training_root: Path,
) -> int:
    cmd = build_local_trainer_command(
        trainer_script=trainer_script,
        config_path=config_path,
        shard_path=shard_path,
        sync_every_steps=sync_every_steps,
        version=version,
    )
    env = dict(os.environ)
    env["OFLO_TRAINING_DIR"] = str(training_root)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TQDM_ASCII"] = " 123456789#"
    env["TORCH_CUDA_ALLOW_TF32"] = "1"
    env["CUDNN_BENCHMARK"] = "1"
    env["CUDA_LAUNCH_BLOCKING"] = "0"
    log(f"Launching local shard trainer: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env)
    return int(proc.returncode)


def _run_local_shard_training_with_retry(
    *,
    trainer_script: str,
    base_config_path: Path,
    hw_profile: Mapping[str, Any],
    node_cfg_path: Path,
    shard_path: Path,
    sync_every_steps: int,
    version: str,
    training_root: Path,
    max_attempts: int = 3,
) -> int:
    """Runs local shard training with automatic VRAM step-down retry on OOM / native CUDA abort."""
    cur_profile = dict(hw_profile)
    last_rc = 1
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        write_hardware_maximized_config(base_config_path, cur_profile, node_cfg_path, training_root=training_root)
        rc = _run_local_shard_training(
            trainer_script=trainer_script,
            config_path=node_cfg_path,
            shard_path=shard_path,
            sync_every_steps=sync_every_steps,
            version=version,
            training_root=training_root,
        )
        if rc == 0:
            return 0
        last_rc = rc
        if attempt >= max_attempts:
            break
        old_bs = int(cur_profile.get("batch_size") or 2)
        old_seq = int(cur_profile.get("max_seq_len") or 1536)
        cur_profile["batch_size"] = max(1, old_bs // 2)
        cur_profile["gradient_accumulation_steps"] = min(16, int(cur_profile.get("gradient_accumulation_steps") or 2) * 2)
        cur_profile["max_seq_len"] = max(1024, old_seq - 256)
        log(
            f"WARN: shard trainer exited with code {rc} (attempt {attempt}/{max_attempts}); "
            f"stepping down to batch={cur_profile['batch_size']} grad_accum={cur_profile['gradient_accumulation_steps']} "
            f"seq={cur_profile['max_seq_len']} and retrying in 3s..."
        )
        time.sleep(3.0)
    return last_rc


# ---------------------------------------------------------------------------
# Helpers for loading config & peer lists
# ---------------------------------------------------------------------------
def load_config_safe(config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
    if config_path is None:
        return {}
    p = Path(config_path)
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        return obj if isinstance(obj, dict) else {}
    except Exception as exc:
        log(f"Warning: failed to load {p}: {exc}")
        return {}


def parse_nodes_json(raw_arg: Optional[str], cfg: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    if raw_arg:
        s = raw_arg.strip()
        if s.startswith("base64:"):
            raw_bytes = base64.b64decode(s[len("base64:") :].encode("ascii"))
            data = json.loads(raw_bytes.decode("utf-8-sig"))
        elif s.startswith("@"):
            data = json.loads(Path(s[1:]).read_text(encoding="utf-8-sig"))
        elif Path(s).is_file():
            data = json.loads(Path(s).read_text(encoding="utf-8-sig"))
        else:
            data = json.loads(s)
        if isinstance(data, list):
            return [dict(item) for item in data if isinstance(item, Mapping)]
        if isinstance(data, Mapping) and isinstance(data.get("peers"), list):
            return [dict(item) for item in data["peers"] if isinstance(item, Mapping)]
        if isinstance(data, Mapping) and isinstance(data.get("nodes"), list):
            return [dict(item) for item in data["nodes"] if isinstance(item, Mapping)]
        raise ValueError("--nodes-json must decode to a JSON array or object with 'peers'/'nodes'")

    if isinstance(cfg, Mapping):
        ct = cfg.get("clusterTraining") or cfg.get("cluster_training") or {}
        if isinstance(ct, Mapping) and isinstance(ct.get("nodes"), list):
            return [dict(item) for item in ct["nodes"] if isinstance(item, Mapping)]
        cl = cfg.get("cluster") if isinstance(cfg.get("cluster"), Mapping) else {}
        if isinstance(cl.get("peers"), list):
            return [dict(item) for item in cl["peers"] if isinstance(item, Mapping)]

    env_nodes_file = (os.environ.get("OFLO_CLUSTER_NODES_FILE") or "").strip()
    if env_nodes_file and Path(env_nodes_file).is_file():
        return parse_nodes_json(f"@{env_nodes_file}", cfg=None)

    # Safe local fallback: single local Server GPU descriptor
    host = socket.gethostname() or "local-server"
    return [
        {
            "nodeId": f"server-{host}",
            "nodeMode": NODE_MODE_SERVER,
            "contributeHostHardware": True,
            "vramTotalMb": 16384,
            "estFp16Tflops": 80.0,
            "linkClass": "loopback",
            "lanIp": "127.0.0.1",
            "gpuCount": 1,
        }
    ]


# ---------------------------------------------------------------------------
# In-process Self-Test (2-GPU DiLoCo Convergence + Host Exclusion + Elastic Drop + HTTP Sync + DDP)
# ---------------------------------------------------------------------------
def _matmul_2d(a: Any, b: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)
    rows_a = len(a)
    cols_a = len(a[0])
    cols_b = len(b[0])
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for k in range(cols_a):
            aik = a[i][k]
            for j in range(cols_b):
                out[i][j] += aik * b[k][j]
    return out


def _transpose_2d(a: Any) -> Any:
    if np is not None:
        return np.asarray(a, dtype=np.float64).T
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def _synthetic_lora_loss_and_step(
    lora_a: Any,
    lora_b: Any,
    xs: Any,
    ys: Any,
    *,
    inner_steps: int = 4,
    inner_lr: float = 0.04,
) -> Tuple[Any, Any, float]:
    """Run local inner-loop SGD on a LoRA low-rank residual Y ~= X @ (A @ B)."""
    a = np.array(lora_a, dtype=np.float64, copy=True) if np is not None else _deep_to_float(lora_a)
    b = np.array(lora_b, dtype=np.float64, copy=True) if np is not None else _deep_to_float(lora_b)
    n = max(1, len(xs))
    loss_val = 0.0

    for _ in range(inner_steps):
        w = _matmul_2d(a, b)
        pred = _matmul_2d(xs, w)
        err = _tensor_sub(pred, ys)
        loss_val = 0.5 * _tensor_l2_sq(err) / float(n)
        # dL/dW = (1/n) * X^T @ err
        grad_w = _tensor_scale(_matmul_2d(_transpose_2d(xs), err), 1.0 / float(n))
        # dL/dA = grad_w @ B^T, dL/dB = A^T @ grad_w
        grad_a = _matmul_2d(grad_w, _transpose_2d(b))
        grad_b = _matmul_2d(_transpose_2d(a), grad_w)
        a = _tensor_sub(a, _tensor_scale(grad_a, inner_lr))
        b = _tensor_sub(b, _tensor_scale(grad_b, inner_lr))

    w_final = _matmul_2d(a, b)
    pred_final = _matmul_2d(xs, w_final)
    loss_val = 0.5 * _tensor_l2_sq(_tensor_sub(pred_final, ys)) / float(n)
    return a, b, loss_val


def run_self_test() -> int:
    """In-process proof covering weighted sharding, Host exclusion, 2-GPU DiLoCo convergence,
    Elastic Host Drop survival, authenticated HTTP delta/checkpoint SHA-256 sync, and SyncDDP spec.
    """
    log("Running cluster_trainer.py --self-test ...")
    with tempfile.TemporaryDirectory(prefix="oflo_cluster_selftest_") as td:
        root = Path(td)
        ds_path = root / "train.jsonl"
        adapters_dir = root / "adapters"
        state_path = root / "state" / "cluster_training_state.json"
        status_path = root / "state" / "training-status.json"

        # Build deterministic 60-sample JSONL dataset
        rng = random.Random(2026)
        in_dim, rank, out_dim = 4, 2, 4
        # Ground-truth low-rank LoRA target W* = A* @ B*
        true_a = [[0.6, -0.3], [-0.4, 0.7], [0.5, 0.2], [-0.2, -0.6]]
        true_b = [[0.5, -0.4, 0.3, 0.2], [-0.3, 0.6, -0.2, 0.5]]
        true_w = _matmul_2d(true_a, true_b)

        raw_rows: List[Dict[str, Any]] = []
        all_xs: List[List[float]] = []
        all_ys: List[List[float]] = []
        for idx in range(60):
            x = [round(rng.uniform(-1.0, 1.0), 4) for _ in range(in_dim)]
            y = _matmul_2d([x], true_w)[0]
            y_list = [round(float(v), 6) for v in y]
            all_xs.append(x)
            all_ys.append(y_list)
            raw_rows.append({"id": idx, "x": x, "y": y_list, "text": f"sample-{idx}"})
        ds_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

        # 1. Verify Host exclusion when contributeHostHardware == False
        peers_host_off = [
            {
                "nodeId": "server-rtx5080",
                "nodeMode": "server",
                "contributeHostHardware": True,
                "vramTotalMb": 16384,
                "estFp16Tflops": 112.0,
                "linkClass": "loopback",
                "lanIp": "192.168.10.10",
                "nicName": "Ethernet",
                "gpuCount": 1,
            },
            {
                "nodeId": "host-workstation",
                "nodeMode": "host",
                "contributeHostHardware": False,
                "vramTotalMb": 12288,
                "estFp16Tflops": 45.0,
                "linkClass": "wiredEthernet",
                "lanIp": "192.168.10.20",
                "nicName": "Ethernet",
                "gpuCount": 1,
            },
            {
                "nodeId": "oflonode-rtx4070",
                "nodeMode": "node",
                "contributeHostHardware": True,
                "vramTotalMb": 12288,
                "estFp16Tflops": 58.0,
                "linkClass": "wiredEthernet",
                "lanIp": "192.168.10.30",
                "nicName": "Ethernet",
                "gpuCount": 1,
            },
        ]
        plan_off = plan_cluster_training_shards(
            peers_host_off,
            dataset_path=ds_path,
            output_dir=root / "shards_off",
            round_num=1,
            base_model="qwen3:14b",
        )
        p_ids_off = [p["nodeId"] for p in plan_off["participants"]]
        assert "host-workstation" not in p_ids_off, f"Excluded host leaked into participants: {p_ids_off}"
        assert p_ids_off == ["server-rtx5080", "oflonode-rtx4070"], f"Unexpected participants: {p_ids_off}"
        assert plan_off["participatingNodes"] == 2
        assert plan_off["combinedVramMb"] == 16384 + 12288
        assert plan_off["participants"][0]["sampleCount"] > plan_off["participants"][1]["sampleCount"]
        assert sum(p["sampleCount"] for p in plan_off["participants"]) == 60

        # Verify non-overlapping shard IDs across files
        seen_ids: set[int] = set()
        for p in plan_off["participants"]:
            shard_rows = [json.loads(line) for line in Path(p["shardPath"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(shard_rows) == p["sampleCount"]
            for sr in shard_rows:
                assert sr["id"] not in seen_ids, f"Duplicate sample id {sr['id']} across shards!"
                seen_ids.add(sr["id"])
        assert len(seen_ids) == 60

        # 2. Simulated 2-GPU DiLoCo Convergence Proof (8 outer rounds, beta=0.9, outer_lr=0.7)
        theta: Dict[str, Any] = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": [
                [0.15, -0.10],
                [-0.10, 0.15],
                [0.12, 0.08],
                [-0.08, -0.12],
            ],
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": [
                [0.05, 0.02, -0.03, 0.04],
                [-0.04, 0.05, 0.02, -0.02],
            ],
        }
        if np is not None:
            theta = {k: np.asarray(v, dtype=np.float32) for k, v in theta.items()}

        def _global_loss(weights_map: Mapping[str, Any]) -> float:
            wa = weights_map["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]
            wb = weights_map["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]
            pred = _matmul_2d(all_xs, _matmul_2d(wa, wb))
            return 0.5 * _tensor_l2_sq(_tensor_sub(pred, all_ys)) / float(len(all_xs))

        initial_loss = _global_loss(theta)
        momentum: Optional[Dict[str, Any]] = None
        last_agg: Dict[str, Any] = {}
        loss_curve: List[float] = [round(initial_loss, 6)]

        # Pre-load the two non-overlapping GPU shards
        gpu_shards: List[Tuple[Dict[str, Any], List[List[float]], List[List[float]]]] = []
        for p in plan_off["participants"]:
            srows = [json.loads(ln) for ln in Path(p["shardPath"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            gpu_shards.append((p, [r["x"] for r in srows], [r["y"] for r in srows]))

        for rd in range(1, 13):
            updates: List[Dict[str, Any]] = []
            for p, xs_shard, ys_shard in gpu_shards:
                na, nb, _ = _synthetic_lora_loss_and_step(
                    theta["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"],
                    theta["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"],
                    xs_shard,
                    ys_shard,
                    inner_steps=6,
                    inner_lr=0.14,
                )
                updates.append(
                    {
                        "nodeId": p["nodeId"],
                        "nodeMode": p["nodeMode"],
                        "sampleCount": p["sampleCount"],
                        "vramTotalMb": p["vramTotalMb"],
                        "weights": {
                            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (
                                np.asarray(na, dtype=np.float32) if np is not None else na
                            ),
                            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": (
                                np.asarray(nb, dtype=np.float32) if np is not None else nb
                            ),
                        },
                    }
                )
            last_agg = aggregate_lora_deltas(
                theta,
                updates,
                prev_momentum=momentum,
                outer_lr=DEFAULT_OUTER_LR,
                outer_momentum=DEFAULT_OUTER_MOMENTUM,
                round_num=rd,
                adapters_dir=adapters_dir,
                version=f"v{rd}",
                state_path=state_path,
                status_path=status_path,
                expected_nodes=plan_off["participants"],
                base_model="qwen3:14b",
            )
            theta = last_agg["newWeights"]
            momentum = last_agg["momentum"]
            loss_curve.append(round(_global_loss(theta), 6))

        final_loss = loss_curve[-1]
        assert final_loss < initial_loss * 0.25, f"DiLoCo did not converge strongly: {initial_loss:.6f} -> {final_loss:.6f}"
        merged_peft = Path(last_agg["mergedPeftDir"])
        assert (merged_peft / "adapter_model.safetensors").is_file()
        assert (merged_peft / "adapter_config.json").is_file()
        assert state_path.is_file()
        assert status_path.is_file()
        st_obj = json.loads(status_path.read_text(encoding="utf-8-sig"))
        assert st_obj["cluster_training_active"] is True
        assert st_obj["clusterTrainingActive"] is True
        assert st_obj["participating_nodes"] == ["server-rtx5080", "oflonode-rtx4070"]
        assert st_obj["participatingNodes"] == ["server-rtx5080", "oflonode-rtx4070"]
        assert st_obj["participatingNodeCount"] == 2
        assert st_obj["round"] == 12
        assert st_obj["clusterSyncRound"] == 12
        assert st_obj["sync_strategy"] == SYNC_STRATEGY_DILOCO
        assert st_obj["combined_vram_mb"] == 16384 + 12288

        # 3. Elastic Host Drop Survival Proof (3-GPU round where Host PC drops mid-round!)
        peers_3gpu = [dict(p) for p in peers_host_off]
        peers_3gpu[1]["contributeHostHardware"] = True
        plan_3gpu = plan_cluster_training_shards(
            peers_3gpu, dataset_path=ds_path, output_dir=root / "shards_3gpu", round_num=13, base_model="qwen3:14b"
        )
        assert plan_3gpu["participatingNodes"] == 3

        drop_updates = [
            {
                "nodeId": "server-rtx5080",
                "nodeMode": "server",
                "sampleCount": plan_3gpu["participants"][0]["sampleCount"],
                "vramTotalMb": 16384,
                "weights": theta,
            },
            {
                "nodeId": "host-workstation",
                "nodeMode": "host",
                "dropped": True,
                "dropReason": "host_sleep_mid_round",
                "sampleCount": 0,
            },
            {
                "nodeId": "oflonode-rtx4070",
                "nodeMode": "node",
                "sampleCount": plan_3gpu["participants"][2]["sampleCount"],
                "vramTotalMb": 12288,
                "weights": theta,
            },
        ]
        drop_agg = aggregate_lora_deltas(
            theta,
            drop_updates,
            prev_momentum=momentum,
            round_num=13,
            adapters_dir=adapters_dir,
            version="v13",
            state_path=state_path,
            status_path=status_path,
            expected_nodes=plan_3gpu["participants"],
            base_model="qwen3:14b",
        )
        assert drop_agg["elasticDropSurvived"] is True
        assert drop_agg["participatingNodes"] == 2
        assert len(drop_agg["droppedNodes"]) == 1
        assert drop_agg["droppedNodes"][0]["nodeId"] == "host-workstation"

        # 4. Authenticated HTTP Delta Sync + Tamper Rejection + SyncDDP Launch Spec
        token = "oflo-selftest-secret-token"
        coord_state = ClusterTrainCoordinatorState(
            auth_token=token, base_model="qwen3:14b", peers=peers_host_off
        )
        server = ClusterTrainHttpServer(coord_state, host="127.0.0.1", port=0)
        url = server.start()
        try:
            # Unauth client must get 401
            bad_client = ClusterTrainHttpClient(url, auth_token="wrong-token")
            unauth_code, _ = bad_client._request_json("GET", "/oflo/cluster/train/status")
            assert unauth_code == 401, f"Expected 401 Unauthorized, got {unauth_code}"

            # Tampered SHA-256 delta must get 400
            good_client = ClusterTrainHttpClient(url, auth_token=token)
            tamper_code, _ = good_client._request_json(
                "POST",
                "/oflo/cluster/train/upload-delta",
                {
                    "round": 1,
                    "nodeId": "oflonode-rtx4070",
                    "sampleCount": 20,
                    "sha256": "0" * 64,
                    "payloadBase64": base64.b64encode(b"tampered").decode("ascii"),
                },
            )
            assert tamper_code == 400, f"Expected 400 on SHA-256 mismatch, got {tamper_code}"

            # Authenticated upload + publish + verified checkpoint download
            up_res = good_client.upload_delta(
                round_num=1,
                node_id="oflonode-rtx4070",
                sample_count=20,
                weights=theta,
            )
            assert up_res["ok"] is True
            coord_state.publish_checkpoint(
                round_num=1,
                weights=theta,
                adapter_config=last_agg["adapterConfig"],
                adapter_version="v13",
                participating_nodes=2,
            )
            dl = good_client.download_checkpoint(1, dest_peft_dir=root / "worker_ckpt_r1")
            assert dl["round"] == 1
            assert (root / "worker_ckpt_r1" / "adapter_model.safetensors").is_file()
        finally:
            server.stop()

        ddp_win = build_ddp_launch_spec(
            peers_host_off,
            local_node_id="server-rtx5080",
            script_path=SCRIPT_DIR / "train_lora.py",
            network_link_mode="ethernet",
            platform_name="win32",
        )
        assert ddp_win["backend"] == "gloo"
        assert ddp_win["worldSize"] == 2
        assert ddp_win["env"]["GLOO_SOCKET_IFNAME"] == "Ethernet"

        ddp_linux = build_ddp_launch_spec(
            peers_host_off,
            local_node_id="server-rtx5080",
            script_path=SCRIPT_DIR / "train_lora.py",
            network_link_mode="ethernet",
            nic_name="eth0",
            platform_name="linux",
            cuda_available=True,
        )
        assert ddp_linux["backend"] == "nccl"
        assert ddp_linux["env"]["NCCL_SOCKET_IFNAME"] == "eth0"

        summary = {
            "selfTest": "PASS",
            "hostExclusionVerified": True,
            "initialLoss": round(initial_loss, 6),
            "finalLoss": round(final_loss, 6),
            "lossReductionPct": round((1.0 - (final_loss / max(1e-9, initial_loss))) * 100.0, 2),
            "rounds": 12,
            "elasticHostDropSurvived": True,
            "httpAuthAndSha256Verified": True,
            "ddpWindowsBackend": ddp_win["backend"],
            "ddpLinuxCudaBackend": ddp_linux["backend"],
        }
        print(json.dumps(summary, indent=2), flush=True)
        log("Self-test passed 100%.")
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--role server|worker`, `--dry-run`, `--self-test`)
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Oflo Multi-GPU / Multi-PC Distributed LoRA Cluster Trainer (DiLoCo + SyncDDP)."
    )
    p.add_argument("--config", default=None, help="Path to training config.json")
    p.add_argument("--dataset", default=None, help="Override path to JSONL training dataset")
    p.add_argument("--role", choices=("server", "worker"), default="server", help="Coordinator server or GPU worker role")
    p.add_argument("--node-id", default=None, help="Explicit nodeId for this machine")
    p.add_argument("--nodes-json", default=None, help="JSON array/object or @path of cluster peer descriptors")
    p.add_argument("--sync-strategy", default=None, help="diLoCo (DiLoCo) or syncDdpGloo (SyncDdpGloo)")
    p.add_argument("--sync-every-steps", type=int, default=0, help="Local optimizer steps per DiLoCo sync round")
    p.add_argument("--outer-lr", type=float, default=0.0, help="DiLoCo outer learning rate (default 0.7)")
    p.add_argument("--outer-momentum", type=float, default=-1.0, help="DiLoCo outer Nesterov momentum (default 0.9)")
    p.add_argument("--network-mode", default=None, help="Cluster network link mode: lan or ethernet")
    p.add_argument("--nic-name", default=None, help="Explicit Ethernet/LAN NIC name for GLOO/NCCL binding")
    p.add_argument("--coordinator-url", default=None, help="Server coordinator URL (e.g. http://192.168.1.10:11438)")
    p.add_argument("--auth-token", default=None, help="Bearer auth token (or OFLO_CLUSTER_TOKEN env var)")
    p.add_argument("--bind-host", default="0.0.0.0", help="HTTP bind host for --role server")
    p.add_argument("--bind-port", type=int, default=DEFAULT_COORDINATOR_PORT, help="HTTP bind port for --role server")
    p.add_argument("--rounds", type=int, default=1, help="Number of outer DiLoCo rounds")
    p.add_argument("--max-steps", type=int, default=0, help="Override local steps per round")
    p.add_argument("--round-timeout-sec", type=float, default=600.0, help="Barrier wait timeout before elastic drop")
    p.add_argument("--trainer-script", choices=("train_lora", "continuous_trainer"), default="train_lora")
    p.add_argument("--status-file", default=None, help="Override training-status.json path")
    p.add_argument("--dry-run", action="store_true", help="Print shard split, DDP/DiLoCo plan, and combined VRAM without training")
    p.add_argument("--self-test", action="store_true", help="Run in-process 2-GPU DiLoCo convergence + Host-drop proof and exit 0")
    return p


def run_cli(args: argparse.Namespace) -> int:
    if args.self_test:
        return run_self_test()

    train_root = default_training_dir()
    config_path = Path(args.config) if args.config else (train_root / "config.json")
    cfg = load_config_safe(config_path)
    tcfg = ClusterTrainingConfig.from_dict(cfg)

    sync_strategy = normalize_sync_strategy(args.sync_strategy or tcfg.sync_strategy)
    sync_every_steps = (
        int(args.max_steps)
        if args.max_steps > 0
        else (int(args.sync_every_steps) if args.sync_every_steps > 0 else tcfg.sync_every_steps)
    )
    outer_lr = float(args.outer_lr) if args.outer_lr > 0.0 else tcfg.outer_lr
    outer_momentum = float(args.outer_momentum) if args.outer_momentum >= 0.0 else tcfg.outer_momentum
    network_mode = normalize_network_link_mode(args.network_mode or tcfg.network_link_mode)

    dataset_path = _safe_path(args.dataset or cfg.get("dataset_train_path"), train_root / "datasets" / "train.jsonl")
    adapters_dir = _safe_path(cfg.get("adapters_dir"), train_root / "adapters")
    state_dir = train_root / "state"
    status_path = _safe_path(args.status_file or cfg.get("status_file"), state_dir / "training-status.json")
    cluster_state_path = state_dir / "cluster_training_state.json"
    base_model = str(cfg.get("base_model_tag") or cfg.get("baseModelTag") or cfg.get("ollama_live_tag") or "")

    if not args.dry_run and args.role == "server":
        dataset_path = ensure_round_dataset(cfg, dataset_path, train_root, round_num=1)

    peers = parse_nodes_json(args.nodes_json, cfg=cfg)
    plan = plan_cluster_training_shards(
        peers,
        dataset_path=dataset_path if dataset_path.is_file() else None,
        output_dir=(state_dir / "cluster_shards" / "round_1") if (not args.dry_run and dataset_path.is_file()) else None,
        training_config={
            "syncStrategy": sync_strategy,
            "syncEverySteps": sync_every_steps,
            "outerLr": outer_lr,
            "outerMomentum": outer_momentum,
            "includeContributingHost": tcfg.include_contributing_host,
            "networkLinkMode": network_mode,
        },
        round_num=1,
        base_model=base_model,
        write_shards=not args.dry_run,
    )

    local_node_id = (args.node_id or "").strip()
    if not local_node_id:
        if args.role == "server":
            local_node_id = plan["participants"][0]["nodeId"]
        else:
            local_node_id = plan["participants"][-1]["nodeId"]

    ddp_spec = build_ddp_launch_spec(
        peers,
        local_node_id=local_node_id if any(p["nodeId"] == local_node_id for p in plan["participants"]) else plan["participants"][0]["nodeId"],
        script_path=SCRIPT_DIR / f"{args.trainer_script}.py",
        script_args=["--config", str(config_path)],
        network_link_mode=network_mode,
        nic_name=args.nic_name,
        include_contributing_host=tcfg.include_contributing_host,
    )

    if args.dry_run:
        dry_summary = {
            "mode": "dry_run",
            "role": args.role,
            "nodeId": local_node_id,
            "baseModel": base_model,
            "syncStrategy": sync_strategy,
            "syncEverySteps": sync_every_steps,
            "outerLr": outer_lr,
            "outerMomentum": outer_momentum,
            "networkLinkMode": network_mode,
            "participatingNodes": plan["participatingNodes"],
            "combinedVramMb": plan["combinedVramMb"],
            "combinedFp16Tflops": plan["combinedFp16Tflops"],
            "shardPlan": plan,
            "ddpLaunchSpec": ddp_spec,
        }
        print(json.dumps(dry_summary, indent=2), flush=True)
        try:
            dry_node_ids = [p["nodeId"] for p in plan["participants"]]
            update_training_telemetry(
                status_path,
                cluster_training_active=False,
                clusterTrainingActive=False,
                participating_nodes=dry_node_ids,
                participatingNodes=dry_node_ids,
                participatingNodeCount=plan["participatingNodes"],
                round=0,
                clusterSyncRound=0,
                cluster_sync_round=0,
                sync_strategy=sync_strategy,
                syncStrategy=sync_strategy,
                combined_vram_mb=plan["combinedVramMb"],
                combinedVramMb=plan["combinedVramMb"],
                stageDetail=f"Cluster dry-run planned {plan['participatingNodes']} GPU(s) ({plan['combinedVramMb']} MiB combined VRAM, {sync_strategy})",
            )
        except OSError as exc:
            if args.status_file:
                raise
            log(f"Dry-run skipped status_file write ({status_path}): {exc}")
        return 0

    # Live SyncDdpGloo execution path
    if sync_strategy == SYNC_STRATEGY_DDP_GLOO:
        ddp_node_ids = [p["nodeId"] for p in ddp_spec["participants"]]
        update_training_telemetry(
            status_path,
            cluster_training_active=True,
            clusterTrainingActive=True,
            participating_nodes=ddp_node_ids,
            participatingNodes=ddp_node_ids,
            participatingNodeCount=ddp_spec["participatingNodes"],
            round=1,
            clusterSyncRound=1,
            cluster_sync_round=1,
            sync_strategy=SYNC_STRATEGY_DDP_GLOO,
            syncStrategy=SYNC_STRATEGY_DDP_GLOO,
            combined_vram_mb=ddp_spec["combinedVramMb"],
            combinedVramMb=ddp_spec["combinedVramMb"],
            stageDetail=f"Launching SyncDDP ({ddp_spec['backend']}) across {ddp_spec['worldSize']} GPU process(es)...",
        )
        env = dict(os.environ)
        env.update(ddp_spec["env"])
        env["OFLO_TRAINING_DIR"] = str(train_root)
        cmd = ddp_spec["moduleCommand"]
        log(f"Starting SyncDDP: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env)
        update_training_telemetry(
            status_path,
            cluster_training_active=False,
            clusterTrainingActive=False,
            stageDetail=f"SyncDDP exited with code {proc.returncode}",
        )
        return int(proc.returncode)

    # Live DiLoCo execution path
    auth_token = (
        args.auth_token
        or os.environ.get("OFLO_CLUSTER_TOKEN")
        or os.environ.get("OFLO_AUTH_TOKEN")
        or str(cfg.get("cluster_auth_token") or "")
    ).strip()
    coordinator_url = (
        args.coordinator_url
        or os.environ.get("OFLO_CLUSTER_COORDINATOR_URL")
        or os.environ.get("OFLO_CLUSTER_URL")
        or tcfg.coordinator_url
        or f"http://127.0.0.1:{DEFAULT_COORDINATOR_PORT}"
    ).strip()

    if args.role == "worker":
        client = ClusterTrainHttpClient(coordinator_url, auth_token=auth_token)
        my_entry = next((p for p in plan["participants"] if p["nodeId"] == local_node_id), plan["participants"][-1])
        worker_shards_dir = state_dir / "cluster_worker_shards"
        worker_shards_dir.mkdir(parents=True, exist_ok=True)
        for rd in range(1, max(1, int(args.rounds)) + 1):
            round_ver = f"cluster_worker_{local_node_id}_r{rd}"
            shard_file = Path(my_entry["shardPath"] or dataset_path)
            active_participants_for_hw = list(plan["participants"])
            sample_count = max(1, int(my_entry["sampleCount"]))
            try:
                pulled = client.download_shard(
                    rd,
                    local_node_id,
                    dest_path=worker_shards_dir / f"round_{rd}_{local_node_id}.jsonl",
                    poll_timeout_sec=min(45.0, float(args.round_timeout_sec)),
                )
                shard_file = Path(pulled["shardPath"])
                if pulled.get("sampleCount"):
                    sample_count = max(1, int(pulled["sampleCount"]))
                if pulled.get("participants"):
                    active_participants_for_hw = list(pulled["participants"])
                log(f"Worker {local_node_id} pulled round {rd} shard ({sample_count} samples) from coordinator.")
            except Exception as exc:
                log(f"Worker {local_node_id} using local shard fallback ({shard_file}): {exc}")

            hw_profile = compute_hardware_training_profile(active_participants_for_hw, local_node_id, cfg)
            node_cfg_path = state_dir / f"cluster_worker_cfg_{local_node_id}.json"
            log(
                f"Worker {local_node_id} maximized hardware profile: {hw_profile['localVramGb']}GB/{hw_profile['combinedVramGb']}GB "
                f"batch={hw_profile['batch_size']} grad_accum={hw_profile['gradient_accumulation_steps']} "
                f"seq={hw_profile['max_seq_len']} lora_r={hw_profile['lora_r']}"
            )
            rc = _run_local_shard_training_with_retry(
                trainer_script=args.trainer_script,
                base_config_path=config_path,
                hw_profile=hw_profile,
                node_cfg_path=node_cfg_path,
                shard_path=shard_file,
                sync_every_steps=sync_every_steps,
                version=round_ver,
                training_root=train_root,
            )
            if rc != 0:
                return rc
            peft_dir = adapters_dir / round_ver / "peft"
            client.upload_delta(
                round_num=rd,
                node_id=local_node_id,
                sample_count=sample_count,
                weights=peft_dir,
                node_mode=my_entry["nodeMode"],
                vram_total_mb=my_entry["vramTotalMb"],
            )
            ckpt = client.download_checkpoint(
                rd,
                dest_peft_dir=adapters_dir / f"cluster_synced_r{rd}" / "peft",
                poll_timeout_sec=args.round_timeout_sec,
                node_id=local_node_id,
            )
            log(f"Worker {local_node_id} synced round {rd} merged checkpoint ({ckpt['adapterVersion']}).")
        return 0

    # Server / Coordinator DiLoCo loop
    coord_state = ClusterTrainCoordinatorState(
        auth_token=auth_token,
        base_model=base_model,
        method=str(cfg.get("method") or cfg.get("training_method") or "sft"),
        sync_strategy=SYNC_STRATEGY_DILOCO,
        sync_every_steps=sync_every_steps,
        outer_lr=outer_lr,
        outer_momentum=outer_momentum,
        total_rounds=max(1, int(args.rounds)),
        peers=peers,
    )
    coord_state.plan = plan
    coord_state.active = True
    server = ClusterTrainHttpServer(coord_state, host=args.bind_host, port=args.bind_port)
    url = server.start()
    log(f"Coordinator HTTP delta server listening at {url}")

    try:
        server_entry = plan["participants"][0]
        prev_momentum_path: Optional[Path] = None
        base_adapter_path: Optional[Path] = None

        for rd in range(1, max(1, int(args.rounds)) + 1):
            round_ds = ensure_round_dataset(cfg, dataset_path, train_root, round_num=rd)
            round_rows = _read_jsonl_lines(round_ds)
            if not round_rows:
                raise RuntimeError(
                    f"Cluster round {rd} has 0 training rows (checked {round_ds}, dataset_stream, and gold.jsonl)."
                )
            round_plan = plan_cluster_training_shards(
                peers,
                dataset_path=round_ds,
                output_dir=state_dir / "cluster_shards" / f"round_{rd}",
                training_config=tcfg.to_dict(),
                round_num=rd,
                base_model=base_model,
                write_shards=True,
            )
            coord_state.plan = round_plan
            server_entry = round_plan["participants"][0]
            round_ver = f"cluster_srv_r{rd}"
            srv_hw_profile = compute_hardware_training_profile(round_plan["participants"], server_entry["nodeId"], cfg)
            srv_cfg_path = state_dir / f"cluster_server_cfg_r{rd}.json"
            log(
                f"Server {server_entry['nodeId']} maximized hardware profile: {srv_hw_profile['localVramGb']}GB/{srv_hw_profile['combinedVramGb']}GB "
                f"({srv_hw_profile['activeNodes']} GPUs) batch={srv_hw_profile['batch_size']} grad_accum={srv_hw_profile['gradient_accumulation_steps']} "
                f"seq={srv_hw_profile['max_seq_len']} lora_r={srv_hw_profile['lora_r']}"
            )
            rc = _run_local_shard_training_with_retry(
                trainer_script=args.trainer_script,
                base_config_path=config_path,
                hw_profile=srv_hw_profile,
                node_cfg_path=srv_cfg_path,
                shard_path=Path(server_entry["shardPath"] or dataset_path),
                sync_every_steps=sync_every_steps,
                version=round_ver,
                training_root=train_root,
            )
            if rc != 0:
                return rc

            local_peft = adapters_dir / round_ver / "peft"
            local_w, local_acfg, _ = load_lora_weights(local_peft)
            if base_adapter_path is None:
                # First round baseline is zero-delta base; subsequent rounds use prior merged PEFT
                base_w_map = {k: _tensor_zeros_like(_to_float64_array(v)[0]) for k, v in local_w.items()}
            else:
                base_w_map, _, _ = load_lora_weights(base_adapter_path)

            expected_remote = max(0, round_plan["participatingNodes"] - 1)
            remote_raw = (
                coord_state.wait_for_round_deltas(rd, expected_remote, timeout_sec=args.round_timeout_sec)
                if expected_remote > 0
                else []
            )
            updates: List[Dict[str, Any]] = [
                {
                    "nodeId": server_entry["nodeId"],
                    "nodeMode": server_entry["nodeMode"],
                    "sampleCount": max(1, int(server_entry["sampleCount"])),
                    "vramTotalMb": server_entry["vramTotalMb"],
                    "weights": local_w,
                }
            ]
            for r_item in remote_raw:
                try:
                    rw, _ = deserialize_weights_payload(r_item["rawBytes"], expected_sha256=r_item["sha256"], fmt=r_item["format"])
                    updates.append(
                        {
                            "nodeId": r_item["nodeId"],
                            "nodeMode": r_item["nodeMode"],
                            "sampleCount": r_item["sampleCount"],
                            "vramTotalMb": r_item["vramTotalMb"],
                            "weights": rw,
                        }
                    )
                except Exception as exc:
                    updates.append(
                        {
                            "nodeId": r_item["nodeId"],
                            "nodeMode": r_item["nodeMode"],
                            "dropped": True,
                            "dropReason": str(exc),
                        }
                    )

            agg = aggregate_lora_deltas(
                base_w_map,
                updates,
                prev_momentum=prev_momentum_path,
                outer_lr=outer_lr,
                outer_momentum=outer_momentum,
                round_num=rd,
                adapters_dir=adapters_dir,
                adapter_config=local_acfg,
                state_path=cluster_state_path,
                status_path=status_path,
                expected_nodes=round_plan["participants"],
                sync_strategy=SYNC_STRATEGY_DILOCO,
                base_model=base_model,
            )
            base_adapter_path = Path(agg["mergedPeftDir"]) if agg["mergedPeftDir"] else None
            prev_momentum_path = Path(agg["momentumPath"]) if agg["momentumPath"] else None
            coord_state.publish_checkpoint(
                round_num=rd,
                weights=agg["newWeights"],
                adapter_config=agg["adapterConfig"],
                adapter_version=agg["adapterVersion"],
                participating_nodes=agg["participatingNodes"],
                contributor_node_ids=[c["nodeId"] for c in agg["completedNodes"]],
                total_sample_count=agg["totalSamples"],
                dropped_nodes=agg["droppedNodes"],
                merged_adapter_path=agg["mergedPeftDir"],
            )
            remote_contributors = [
                c["nodeId"]
                for c in agg["completedNodes"]
                if str(c.get("nodeId") or "").lower() != str(server_entry.get("nodeId") or "").lower()
            ]
            if remote_contributors:
                synced_workers = coord_state.wait_for_checkpoint_downloads(
                    rd,
                    remote_contributors,
                    timeout_sec=min(45.0, float(args.round_timeout_sec)),
                )
                log(
                    f"Coordinator round {rd} checkpoint synced to {len(synced_workers)}/{len(remote_contributors)} remote worker(s): "
                    f"{sorted(synced_workers)}"
                )
        return 0
    finally:
        coord_state.active = False
        server.stop()
        update_training_telemetry(
            status_path,
            cluster_training_active=False,
            clusterTrainingActive=False,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
