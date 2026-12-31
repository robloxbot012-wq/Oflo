"""4-point-gated Linux host-network homogeneous NCCL/RCCL collective fast-path transport."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.distributed as dist

from oflo_train import DEFAULT_COLLECTIVE_PORT
from oflo_train.schemas import (
    CollectiveBackend,
    LinkClass,
    NodeCapability,
    WireCodec,
)
from oflo_train.transport.base import ChannelType, ReduceOp, TensorTransport

MAX_COLLECTIVE_FASTPATH_RTT_MS = 5.0


@dataclass(frozen=True)
class CollectiveEligibility:
    """Audit result of the 4-point NCCL/RCCL collective fast-path gate."""

    eligible: bool
    backend: CollectiveBackend
    reasons: tuple[str, ...] = ()


def check_collective_fastpath_eligibility(
    nodes: Sequence[NodeCapability],
    *,
    link_class: LinkClass,
    rtt_ms: float,
    torch_dist_nccl_available: bool | None = None,
) -> CollectiveEligibility:
    """Evaluate all 4 strict gates required to enable Linux host-net NCCL/RCCL fast-path."""
    reasons: list[str] = []
    if len(nodes) < 2:
        return CollectiveEligibility(
            eligible=False,
            backend="none",
            reasons=("Collective fast-path requires at least 2 nodes.",),
        )

    # Gate 1: All nodes must run Linux (no Windows 10/11 or macOS).
    non_linux = [f"{n.node_id}({n.os_family})" for n in nodes if n.os_family != "linux"]
    if non_linux:
        reasons.append(f"Gate 1 failed (Linux required): non-Linux nodes {non_linux}.")

    # Gate 2: All nodes must run in host network mode (`docker_host`, never `docker_nat`).
    non_host_net = [
        f"{n.node_id}({n.runtime_mode})" for n in nodes if n.runtime_mode != "docker_host"
    ]
    if non_host_net:
        reasons.append(
            f"Gate 2 failed (Linux --network host required): non-host-net nodes {non_host_net}."
        )

    # Gate 3: Homogeneous GPU vendor across all devices (all CUDA -> nccl, or all ROCm -> rccl).
    all_backends = {dev.backend for n in nodes for dev in n.devices}
    chosen_backend: CollectiveBackend = "none"
    if all_backends == {"cuda"}:
        chosen_backend = "nccl"
    elif all_backends == {"rocm"}:
        chosen_backend = "rccl"
    else:
        reasons.append(
            f"Gate 3 failed (homogeneous CUDA or ROCm required): found backends={sorted(all_backends)}."
        )

    # Gate 4: Wired Ethernet (never Wi-Fi), low RTT, and PyTorch NCCL/RCCL support available.
    if link_class == "wifi":
        reasons.append("Gate 4 failed (wired Ethernet required): active link_class is wifi.")
    if rtt_ms > MAX_COLLECTIVE_FASTPATH_RTT_MS:
        reasons.append(
            f"Gate 4 failed (RTT <= {MAX_COLLECTIVE_FASTPATH_RTT_MS} ms required): measured {rtt_ms:.2f} ms."
        )

    nccl_ok = (
        bool(dist.is_available() and dist.is_nccl_available())
        if torch_dist_nccl_available is None
        else bool(torch_dist_nccl_available)
    )
    if not nccl_ok:
        reasons.append("Gate 4 failed: torch.distributed NCCL/RCCL backend is not available.")

    if reasons:
        return CollectiveEligibility(eligible=False, backend="none", reasons=tuple(reasons))
    return CollectiveEligibility(eligible=True, backend=chosen_backend, reasons=())


class CollectiveFastPathTransport(TensorTransport):
    """Optional Linux `--network host` homogeneous NCCL/RCCL transport bound to fixed :29515."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        master_addr: str,
        master_port: int = DEFAULT_COLLECTIVE_PORT,
        backend: CollectiveBackend = "nccl",
        device_index: int = 0,
        eligibility: CollectiveEligibility | None = None,
    ) -> None:
        if eligibility is not None and not eligibility.eligible:
            raise RuntimeError(
                "CollectiveFastPathTransport blocked by 4-point gate: "
                + "; ".join(eligibility.reasons)
            )
        if backend not in ("nccl", "rccl"):
            raise ValueError(f"CollectiveFastPathTransport requires 'nccl' or 'rccl', got {backend!r}.")
        if not (dist.is_available() and dist.is_nccl_available()):
            raise RuntimeError("torch.distributed NCCL/RCCL backend is unavailable on this runtime.")

        self._rank = rank
        self._world_size = world_size
        self._backend = backend
        self._device = torch.device("cuda", device_index)
        self._aborted_steps: set[int] = set()
        self._closed = False

        # Both NCCL and RCCL initialize via PyTorch's "nccl" process-group backend.
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://{master_addr}:{master_port}",
                rank=rank,
                world_size=world_size,
            )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def _send_meta_and_tensor(self, dst_rank: int, tensor: torch.Tensor) -> None:
        gpu_t = tensor.detach().contiguous().to(self._device)
        meta = json.dumps({"shape": list(gpu_t.shape), "dtype": str(gpu_t.dtype).split(".")[-1]}).encode(
            "utf-8"
        )
        meta_len = torch.tensor([len(meta)], dtype=torch.int64, device=self._device)
        meta_t = torch.tensor(list(meta), dtype=torch.uint8, device=self._device)
        dist.send(meta_len, dst=dst_rank)
        dist.send(meta_t, dst=dst_rank)
        dist.send(gpu_t, dst=dst_rank)

    def _recv_meta_and_tensor(
        self,
        src_rank: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        meta_len = torch.zeros(1, dtype=torch.int64, device=self._device)
        dist.recv(meta_len, src=src_rank)
        meta_t = torch.zeros(int(meta_len.item()), dtype=torch.uint8, device=self._device)
        dist.recv(meta_t, src=src_rank)
        meta = json.loads(bytes(meta_t.cpu().tolist()).decode("utf-8"))
        tensor_dtype: torch.dtype = getattr(torch, meta["dtype"])
        recv_buf = torch.empty(tuple(meta["shape"]), dtype=tensor_dtype, device=self._device)
        dist.recv(recv_buf, src=src_rank)
        if dtype is not None:
            recv_buf = recv_buf.to(dtype=dtype)
        if device is not None:
            recv_buf = recv_buf.to(device=device)
        return recv_buf

    def send_tensor(
        self,
        dst_rank: int,
        tensor: torch.Tensor,
        *,
        tag: str,
        step_id: int,
        microbatch_id: int = 0,
        channel: ChannelType = "FWD",
        codec: WireCodec | None = None,
    ) -> None:
        self._send_meta_and_tensor(dst_rank, tensor)

    def recv_tensor(
        self,
        src_rank: int,
        *,
        tag: str,
        step_id: int,
        microbatch_id: int = 0,
        channel: ChannelType = "FWD",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        timeout_sec: float = 120.0,
    ) -> torch.Tensor:
        return self._recv_meta_and_tensor(src_rank, device=device, dtype=dtype)

    def allreduce_scalar_f64(
        self,
        value: float,
        *,
        op: ReduceOp = "sum",
        step_id: int = 0,
        tag: str = "scalar",
    ) -> float:
        buf = torch.tensor([float(value)], dtype=torch.float64, device=self._device)
        dist_op = {
            "sum": dist.ReduceOp.SUM,
            "mean": dist.ReduceOp.SUM,
            "max": dist.ReduceOp.MAX,
            "min": dist.ReduceOp.MIN,
        }[op]
        dist.all_reduce(buf, op=dist_op)
        result = float(buf.item())
        if op == "mean":
            result /= float(self._world_size)
        return result

    def broadcast_state_dict(
        self,
        state_dict: dict[str, torch.Tensor] | None,
        *,
        src_rank: int = 0,
        step_id: int = 0,
        codec: WireCodec | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        if self._rank == src_rank:
            if state_dict is None:
                raise ValueError("src_rank must supply state_dict.")
            keys = sorted(state_dict.keys())
            manifest = [
                (k, list(state_dict[k].shape), str(state_dict[k].dtype).split(".")[-1])
                for k in keys
            ]
            raw = json.dumps(manifest).encode("utf-8")
            len_t = torch.tensor([len(raw)], dtype=torch.int64, device=self._device)
            dist.broadcast(len_t, src=src_rank)
            meta_t = torch.tensor(list(raw), dtype=torch.uint8, device=self._device)
            dist.broadcast(meta_t, src=src_rank)
            out: dict[str, torch.Tensor] = {}
            for k in keys:
                gpu_t = state_dict[k].detach().contiguous().to(self._device)
                dist.broadcast(gpu_t, src=src_rank)
                out[k] = gpu_t.to(device=device) if device is not None else gpu_t
            return out

        len_t = torch.zeros(1, dtype=torch.int64, device=self._device)
        dist.broadcast(len_t, src=src_rank)
        meta_t = torch.zeros(int(len_t.item()), dtype=torch.uint8, device=self._device)
        dist.broadcast(meta_t, src=src_rank)
        manifest = json.loads(bytes(meta_t.cpu().tolist()).decode("utf-8"))
        out = {}
        for key, shape, dtype_name in manifest:
            dt: torch.dtype = getattr(torch, dtype_name)
            buf = torch.empty(tuple(shape), dtype=dt, device=self._device)
            dist.broadcast(buf, src=src_rank)
            out[key] = buf.to(device=device) if device is not None else buf
        return out

    def gather_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        dst_rank: int = 0,
        step_id: int = 0,
        codec: WireCodec | None = None,
        device: torch.device | str | None = None,
    ) -> dict[int, dict[str, torch.Tensor]] | None:
        keys = sorted(state_dict.keys())
        if self._rank == dst_rank:
            gathered: dict[int, dict[str, torch.Tensor]] = {
                dst_rank: {
                    k: (v.detach().to(device) if device is not None else v.detach().clone())
                    for k, v in state_dict.items()
                }
            }
            for src in range(self._world_size):
                if src == dst_rank:
                    continue
                peer_sd: dict[str, torch.Tensor] = {}
                for k in keys:
                    peer_sd[k] = self._recv_meta_and_tensor(src, device=device)
                gathered[src] = peer_sd
            return gathered

        for k in keys:
            self._send_meta_and_tensor(dst_rank, state_dict[k])
        return None

    def abort_step(self, step_id: int, reason: str = "") -> None:
        self._aborted_steps.add(step_id)

    def is_step_aborted(self, step_id: int) -> bool:
        return step_id in self._aborted_steps

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if dist.is_initialized():
                dist.destroy_process_group()


__all__ = [
    "MAX_COLLECTIVE_FASTPATH_RTT_MS",
    "CollectiveEligibility",
    "check_collective_fastpath_eligibility",
    "CollectiveFastPathTransport",
]
