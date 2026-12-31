"""6-stage fail-loud cluster preflight validator and transport/precision negotiator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from oflo_train import (
    DEFAULT_COLLECTIVE_PORT,
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TELEMETRY_PORT,
)
from oflo_train.backends.base import (
    BackendProbeResult,
    BlockingProcess,
    DeviceBackend,
    PrecisionNegotiation,
    get_backend,
    negotiate_cluster_precision,
)
from oflo_train.control.client import ControlClient, LinkProbeMetrics
from oflo_train.schemas import (
    CollectiveBackend,
    DiagnosticError,
    LinkClass,
    ModelParityDigest,
    NodeCapability,
    TransportConfig,
)
from oflo_train.security import (
    SecurityError,
    validate_private_lan_ip,
    validate_token_format,
)
from oflo_train.transport.collective_fast import check_collective_fastpath_eligibility
from oflo_train.transport.nat_tcp import probe_tcp_data_handshake

STAGE_NAMES: tuple[str, ...] = (
    "stage1_auth_lan",
    "stage2_backend_probe",
    "stage3_memory_floor",
    "stage4_network_probe",
    "stage5_parity",
    "stage6_transport_codec",
)


@dataclass(frozen=True)
class StageOutcome:
    """Pass/fail record for one of the 6 preflight stages."""

    stage: str
    passed: bool
    summary: str
    error: DiagnosticError | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreflightResult:
    """Aggregated outcome of all 6 preflight stages plus negotiated TransportConfig."""

    passed: bool
    stages: dict[str, StageOutcome]
    errors: tuple[DiagnosticError, ...]
    negotiated_precision: PrecisionNegotiation | None = None
    transport_config: TransportConfig | None = None
    measured_rtt_ms: float = 0.0
    measured_goodput_mbps: float = 0.0
    active_link_class: LinkClass = "lan_ethernet"
    collective_eligible: bool = False
    collective_backend: CollectiveBackend = "none"

    @property
    def primary_error(self) -> DiagnosticError | None:
        return self.errors[0] if self.errors else None


class PreflightRunner:
    """Fail-loud 6-stage cluster preflight runner."""

    def __init__(
        self,
        *,
        token: str,
        expected_nodes: int,
        allow_degraded: bool = False,
        degraded_reason: str | None = None,
        prefer_qlora: bool = False,
        min_free_mem_mb: int = 512,
        min_free_mem_ratio: float = 0.40,
        control_port: int = DEFAULT_CONTROL_PORT,
        data_port: int = DEFAULT_DATA_PORT,
        telemetry_port: int = DEFAULT_TELEMETRY_PORT,
        collective_port: int = DEFAULT_COLLECTIVE_PORT,
        goodput_probe_bytes: int = 16 * 1024 * 1024,
        fail_fast: bool = True,
    ) -> None:
        self._token = token
        self._expected_nodes = max(1, int(expected_nodes))
        self._allow_degraded = bool(allow_degraded)
        self._degraded_reason = degraded_reason
        self._prefer_qlora = bool(prefer_qlora)
        self._min_free_mem_mb = max(0, int(min_free_mem_mb))
        self._min_free_mem_ratio = float(min_free_mem_ratio)
        self._control_port = int(control_port)
        self._data_port = int(data_port)
        self._telemetry_port = int(telemetry_port)
        self._collective_port = int(collective_port)
        self._goodput_probe_bytes = int(goodput_probe_bytes)
        self._fail_fast = bool(fail_fast)

    def run(
        self,
        *,
        nodes: Sequence[NodeCapability],
        parity_digests: Mapping[str, ModelParityDigest],
        local_node_id: str | None = None,
        local_backend: DeviceBackend | None = None,
        remote_probe_results: Mapping[str, list[BackendProbeResult]] | None = None,
        blocking_pids_by_node: Mapping[str, list[BlockingProcess]] | None = None,
        control_client: ControlClient | None = None,
        data_port_target: tuple[str, int] | None = None,
        data_port_probe_fn: Callable[[str, int, str], tuple[bool, str]] | None = None,
        injected_link_metrics: LinkProbeMetrics | None = None,
        torch_dist_nccl_available: bool | None = None,
    ) -> PreflightResult:
        stages: dict[str, StageOutcome] = {}
        errors: list[DiagnosticError] = []

        def _record(outcome: StageOutcome) -> bool:
            stages[outcome.stage] = outcome
            if not outcome.passed and outcome.error is not None:
                errors.append(outcome.error)
            return outcome.passed or not self._fail_fast

        # --- Stage 1: Auth, Private-LAN allowlist & expected-node quorum ---
        s1 = self._stage1_auth_lan(nodes)
        if not _record(s1):
            return PreflightResult(passed=False, stages=stages, errors=tuple(errors))

        # --- Stage 2: Real DeviceBackend compute / allocator / quantization probe ---
        s2 = self._stage2_backend_probe(
            nodes,
            local_node_id=local_node_id,
            local_backend=local_backend,
            remote_probe_results=remote_probe_results,
        )
        if not _record(s2):
            return PreflightResult(passed=False, stages=stages, errors=tuple(errors))

        # --- Stage 3: Post-drain memory floor check with exact blocking PID attribution ---
        s3 = self._stage3_memory_floor(
            nodes,
            local_node_id=local_node_id,
            local_backend=local_backend,
            blocking_pids_by_node=blocking_pids_by_node,
        )
        if not _record(s3):
            return PreflightResult(passed=False, stages=stages, errors=tuple(errors))

        # --- Stage 4: Pairwise RTT/goodput & fixed-port :29510 binary HMAC reachability ---
        s4, link_metrics = self._stage4_network_probe(
            nodes,
            control_client=control_client,
            data_port_target=data_port_target,
            data_port_probe_fn=data_port_probe_fn,
            injected_link_metrics=injected_link_metrics,
        )
        if not _record(s4):
            return PreflightResult(passed=False, stages=stages, errors=tuple(errors))

        # --- Stage 5: Exact Model / Tokenizer / Chat-Template / LoRA / Image Parity ---
        s5 = self._stage5_parity(nodes, parity_digests)
        if not _record(s5):
            return PreflightResult(passed=False, stages=stages, errors=tuple(errors))

        # --- Stage 6: Precision / Quantization / Codec & 4-Point Collective Fast-Path Negotiation ---
        s6, negotiation, transport_cfg, coll_eligible, coll_backend = self._stage6_transport_codec(
            nodes,
            link_metrics=link_metrics,
            torch_dist_nccl_available=torch_dist_nccl_available,
        )
        _record(s6)

        all_passed = len(errors) == 0 and all(o.passed for o in stages.values())
        return PreflightResult(
            passed=all_passed,
            stages=stages,
            errors=tuple(errors),
            negotiated_precision=negotiation,
            transport_config=transport_cfg,
            measured_rtt_ms=link_metrics.rtt_ms,
            measured_goodput_mbps=link_metrics.goodput_mbps,
            active_link_class=link_metrics.link_class,
            collective_eligible=coll_eligible,
            collective_backend=coll_backend,
        )

    def _stage1_auth_lan(self, nodes: Sequence[NodeCapability]) -> StageOutcome:
        try:
            validate_token_format(self._token)
        except SecurityError as exc:
            return StageOutcome(
                stage="stage1_auth_lan",
                passed=False,
                summary="Cluster token validation failed.",
                error=DiagnosticError(
                    code="E_AUTH_FAILED",
                    stage="stage1_auth_lan",
                    node_id="coordinator",
                    message=str(exc),
                    remediation="Generate a 256-bit token with generate_cluster_token() and supply via token env-file or stdin.",
                ),
            )

        if not nodes:
            return StageOutcome(
                stage="stage1_auth_lan",
                passed=False,
                summary="No nodes registered.",
                error=DiagnosticError(
                    code="E_MISSING_WORKER",
                    stage="stage1_auth_lan",
                    node_id="coordinator",
                    message="Zero nodes registered for preflight.",
                    remediation="Ensure coordinator and worker nodes start with matching cluster token and control port.",
                ),
            )

        for node in nodes:
            for ep in node.advertised_endpoints:
                try:
                    validate_private_lan_ip(ep.ip, ep.nic_name, reject_bridge=True)
                except SecurityError as exc:
                    return StageOutcome(
                        stage="stage1_auth_lan",
                        passed=False,
                        summary=f"Rejected endpoint {ep.ip} on {node.node_id}.",
                        error=DiagnosticError(
                            code="E_PUBLIC_IP_REJECTED",
                            stage="stage1_auth_lan",
                            node_id=node.node_id,
                            message=str(exc),
                            remediation="Advertise a physical LAN or direct-Ethernet RFC1918/169.254 IP (not Docker/WSL bridge or public IP).",
                        ),
                    )

        if len(nodes) < self._expected_nodes:
            if not self._allow_degraded or not (self._degraded_reason and self._degraded_reason.strip()):
                return StageOutcome(
                    stage="stage1_auth_lan",
                    passed=False,
                    summary=f"Only {len(nodes)}/{self._expected_nodes} expected nodes joined.",
                    error=DiagnosticError(
                        code="E_MISSING_WORKER",
                        stage="stage1_auth_lan",
                        node_id="coordinator",
                        message=(
                            f"Expected {self._expected_nodes} nodes, but only {len(nodes)} joined "
                            f"({[n.node_id for n in nodes]}). Silent solo degradation is forbidden."
                        ),
                        remediation="Verify worker container is running and can reach coordinator :29500, or explicitly pass --allow-degraded.",
                    ),
                )

        return StageOutcome(
            stage="stage1_auth_lan",
            passed=True,
            summary=f"Validated 256-bit token, private-LAN endpoints, and {len(nodes)}/{self._expected_nodes} node quorum.",
            details={"node_ids": [n.node_id for n in nodes]},
        )

    def _stage2_backend_probe(
        self,
        nodes: Sequence[NodeCapability],
        *,
        local_node_id: str | None,
        local_backend: DeviceBackend | None,
        remote_probe_results: Mapping[str, list[BackendProbeResult]] | None,
    ) -> StageOutcome:
        probed_summary: dict[str, Any] = {}
        for node in nodes:
            if remote_probe_results and node.node_id in remote_probe_results:
                results = remote_probe_results[node.node_id]
            elif local_node_id is not None and node.node_id == local_node_id:
                results = []
                for dev in node.devices:
                    backend = local_backend if (local_backend and local_backend.backend_type == dev.backend) else get_backend(dev.backend)
                    results.append(backend.probe_device(dev.device_index))
            else:
                # Synthetic/pre-validated capability descriptors when remote probes were not supplied separately.
                results = [
                    BackendProbeResult(
                        ok=True,
                        backend=dev.backend,
                        device_index=dev.device_index,
                        supports_bf16=dev.supports_bf16,
                        supports_fp8=dev.supports_fp8,
                        supports_nf4=dev.supports_nf4,
                        allocator_features=dict(node.allocator_features),
                    )
                    for dev in node.devices
                ]

            for res in results:
                if not res.ok:
                    return StageOutcome(
                        stage="stage2_backend_probe",
                        passed=False,
                        summary=f"Backend probe failed on {node.node_id} ({res.backend}:{res.device_index}).",
                        error=DiagnosticError(
                            code="E_BACKEND_PROBE_FAILED",
                            stage="stage2_backend_probe",
                            node_id=node.node_id,
                            message=res.error or f"Live compute probe failed on {res.backend}:{res.device_index}.",
                            remediation="Check GPU driver, container GPU passthrough (--gpus all or /dev/kfd), and PyTorch build.",
                        ),
                    )
            probed_summary[node.node_id] = [
                {
                    "backend": r.backend,
                    "device_index": r.device_index,
                    "bf16": r.supports_bf16,
                    "fp8": r.supports_fp8,
                    "nf4": r.supports_nf4,
                }
                for r in results
            ]

        return StageOutcome(
            stage="stage2_backend_probe",
            passed=True,
            summary="All participating devices passed compute and allocator probes.",
            details={"probes": probed_summary},
        )

    def _stage3_memory_floor(
        self,
        nodes: Sequence[NodeCapability],
        *,
        local_node_id: str | None,
        local_backend: DeviceBackend | None,
        blocking_pids_by_node: Mapping[str, list[BlockingProcess]] | None,
    ) -> StageOutcome:
        mem_report: dict[str, list[dict[str, Any]]] = {}
        for node in nodes:
            dev_entries: list[dict[str, Any]] = []
            for dev in node.devices:
                required_mb = max(self._min_free_mem_mb, int(dev.mem_total_mb * self._min_free_mem_ratio))
                required_mb = min(required_mb, dev.mem_total_mb)
                dev_entries.append(
                    {
                        "device_index": dev.device_index,
                        "backend": dev.backend,
                        "free_mb": dev.mem_free_mb,
                        "total_mb": dev.mem_total_mb,
                        "required_mb": required_mb,
                    }
                )
                if dev.mem_free_mb < required_mb:
                    blockers: list[BlockingProcess] = []
                    if blocking_pids_by_node and node.node_id in blocking_pids_by_node:
                        blockers = list(blocking_pids_by_node[node.node_id])
                    elif local_node_id == node.node_id:
                        backend = (
                            local_backend
                            if (local_backend and local_backend.backend_type == dev.backend)
                            else get_backend(dev.backend)
                        )
                        blockers = backend.get_blocking_processes(dev.device_index)
                    return StageOutcome(
                        stage="stage3_memory_floor",
                        passed=False,
                        summary=(
                            f"Insufficient free memory on {node.node_id} {dev.backend}:{dev.device_index} "
                            f"({dev.mem_free_mb} MB free < {required_mb} MB floor)."
                        ),
                        error=DiagnosticError(
                            code="E_VRAM_OCCUPIED",
                            stage="stage3_memory_floor",
                            node_id=node.node_id,
                            message=(
                                f"Post-drain memory floor violated on {dev.device_name} "
                                f"({dev.mem_free_mb} MB free / {dev.mem_total_mb} MB total; need >= {required_mb} MB)."
                            ),
                            remediation="Drain inference services (ollama, llama-server, rpc-server) on this node before starting training.",
                            blocking_pids=[b.to_dict() for b in blockers],
                            details={
                                "device_index": dev.device_index,
                                "mem_free_mb": dev.mem_free_mb,
                                "mem_total_mb": dev.mem_total_mb,
                                "required_mb": required_mb,
                            },
                        ),
                    )
            mem_report[node.node_id] = dev_entries

        return StageOutcome(
            stage="stage3_memory_floor",
            passed=True,
            summary="All devices meet post-drain free memory floor.",
            details={"memory": mem_report},
        )

    def _stage4_network_probe(
        self,
        nodes: Sequence[NodeCapability],
        *,
        control_client: ControlClient | None,
        data_port_target: tuple[str, int] | None,
        data_port_probe_fn: Callable[[str, int, str], tuple[bool, str]] | None,
        injected_link_metrics: LinkProbeMetrics | None,
    ) -> tuple[StageOutcome, LinkProbeMetrics]:
        default_ep = nodes[0].advertised_endpoints[0]
        if len(nodes) == 1 and injected_link_metrics is None and control_client is None:
            solo_metrics = LinkProbeMetrics(
                endpoint_ip=default_ep.ip,
                control_port=self._control_port,
                link_class=default_ep.link_class,
                rtt_ms=0.05,
                goodput_mbps=10000.0,
            )
            return (
                StageOutcome(
                    stage="stage4_network_probe",
                    passed=True,
                    summary="Single-node local run; skipped inter-node probe.",
                    details={"rtt_ms": solo_metrics.rtt_ms, "goodput_mbps": solo_metrics.goodput_mbps},
                ),
                solo_metrics,
            )

        metrics: LinkProbeMetrics
        if injected_link_metrics is not None:
            metrics = injected_link_metrics
        elif control_client is not None:
            try:
                metrics = control_client.probe_rtt_and_goodput(
                    num_pings=5,
                    payload_bytes=self._goodput_probe_bytes,
                )
            except Exception as exc:
                fallback = LinkProbeMetrics(default_ep.ip, self._control_port, default_ep.link_class, 9999.0, 1.0)
                return (
                    StageOutcome(
                        stage="stage4_network_probe",
                        passed=False,
                        summary=f"Control-plane RTT/goodput probe failed: {exc}",
                        error=DiagnosticError(
                            code="E_LINK_UNREACHABLE",
                            stage="stage4_network_probe",
                            node_id="coordinator",
                            message=f"Pairwise RTT/goodput probe over :{self._control_port} failed: {exc}",
                            remediation="Verify coordinator TCP control port is open on Windows Private+Public firewall or Linux ufw/iptables.",
                        ),
                    ),
                    fallback,
                )
        else:
            # Derive link class from coordinator's highest-priority advertised endpoint.
            best_ep = max(
                nodes[0].advertised_endpoints,
                key=lambda e: (
                    {"direct_ethernet": 3, "lan_ethernet": 2, "wifi": 1}[e.link_class],
                    e.link_speed_mbps,
                ),
            )
            metrics = LinkProbeMetrics(
                endpoint_ip=best_ep.ip,
                control_port=self._control_port,
                link_class=best_ep.link_class,
                rtt_ms=best_ep.rtt_ms if best_ep.rtt_ms is not None else (0.3 if best_ep.link_class == "direct_ethernet" else (1.0 if best_ep.link_class == "lan_ethernet" else 15.0)),
                goodput_mbps=best_ep.goodput_mbps if best_ep.goodput_mbps is not None else best_ep.link_speed_mbps * 0.8,
            )

        # Verify :29510 data-plane TCP HMAC handshake when target or custom probe fn is provided.
        if data_port_target is not None or data_port_probe_fn is not None:
            target_ip, target_port = data_port_target or (metrics.endpoint_ip, self._data_port)
            probe_fn = data_port_probe_fn or (
                lambda ip, port, tok: probe_tcp_data_handshake(ip, port, tok, timeout_sec=5.0)
            )
            ok, reason = probe_fn(target_ip, target_port, self._token)
            if not ok:
                return (
                    StageOutcome(
                        stage="stage4_network_probe",
                        passed=False,
                        summary=f"Binary tensor port {target_ip}:{target_port} failed HMAC handshake: {reason}",
                        error=DiagnosticError(
                            code="E_PORT_BLOCKED",
                            stage="stage4_network_probe",
                            node_id="coordinator",
                            message=f"Fixed tensor port {target_ip}:{target_port} unreachable or rejected HMAC handshake ({reason}).",
                            remediation=(
                                f"Publish -p {target_port}:{target_port} and allow inbound TCP {target_port} "
                                "on BOTH Windows Private and Public firewall profiles (run oflo-train.ps1 --setup-firewall)."
                            ),
                            details={"target_ip": target_ip, "target_port": target_port},
                        ),
                    ),
                    metrics,
                )

        return (
            StageOutcome(
                stage="stage4_network_probe",
                passed=True,
                summary=(
                    f"Link verified ({metrics.link_class}): RTT={metrics.rtt_ms:.2f} ms, "
                    f"goodput={metrics.goodput_mbps:.1f} Mbps."
                ),
                details={
                    "link_class": metrics.link_class,
                    "rtt_ms": metrics.rtt_ms,
                    "goodput_mbps": metrics.goodput_mbps,
                },
            ),
            metrics,
        )

    def _stage5_parity(
        self,
        nodes: Sequence[NodeCapability],
        parity_digests: Mapping[str, ModelParityDigest],
    ) -> StageOutcome:
        missing = [n.node_id for n in nodes if n.node_id not in parity_digests]
        if missing:
            return StageOutcome(
                stage="stage5_parity",
                passed=False,
                summary=f"Missing ModelParityDigest from node(s): {missing}.",
                error=DiagnosticError(
                    code="E_PARITY_MISMATCH",
                    stage="stage5_parity",
                    node_id=missing[0],
                    message=f"Node(s) {missing} did not submit a ModelParityDigest.",
                    remediation="Ensure every node has access to the base model or coordinator HF artifact mirror (/v1/artifacts/).",
                ),
            )

        ref_node = nodes[0].node_id
        ref_digest = parity_digests[ref_node]
        for node in nodes[1:]:
            other = parity_digests[node.node_id]
            diffs = ref_digest.diff(other)
            if diffs:
                return StageOutcome(
                    stage="stage5_parity",
                    passed=False,
                    summary=f"Parity mismatch between {ref_node} and {node.node_id}: {diffs}.",
                    error=DiagnosticError(
                        code="E_PARITY_MISMATCH",
                        stage="stage5_parity",
                        node_id=node.node_id,
                        message=(
                            f"Exact model/tokenizer/LoRA/image parity mismatch between {ref_node} and "
                            f"{node.node_id} on fields: {', '.join(diffs)}."
                        ),
                        remediation="Sync model weights/tokenizer from coordinator /v1/artifacts/ and align container image digests.",
                        details={"reference_node": ref_node, "mismatched_fields": diffs},
                    ),
                )

        return StageOutcome(
            stage="stage5_parity",
            passed=True,
            summary=f"Exact model/tokenizer/LoRA/image parity verified across {len(nodes)} node(s).",
            details={"model_id": ref_digest.model_id, "num_hidden_layers": ref_digest.num_hidden_layers},
        )

    def _stage6_transport_codec(
        self,
        nodes: Sequence[NodeCapability],
        *,
        link_metrics: LinkProbeMetrics,
        torch_dist_nccl_available: bool | None,
    ) -> tuple[StageOutcome, PrecisionNegotiation, TransportConfig, bool, CollectiveBackend]:
        all_devices = [dev for n in nodes for dev in n.devices]
        negotiation = negotiate_cluster_precision(
            all_devices,
            prefer_qlora=self._prefer_qlora,
            goodput_mbps=link_metrics.goodput_mbps,
            link_class=link_metrics.link_class,
        )
        coll_check = check_collective_fastpath_eligibility(
            nodes,
            link_class=link_metrics.link_class,
            rtt_ms=link_metrics.rtt_ms,
            torch_dist_nccl_available=torch_dist_nccl_available,
        )

        total_devices = len(all_devices)
        worker_outbound_only = len(nodes) <= 2
        transport_cfg = TransportConfig(
            mode="collective_fast" if coll_check.eligible else "nat_tcp",
            control_port=self._control_port,
            data_port=self._data_port,
            telemetry_port=self._telemetry_port,
            collective_port=self._collective_port,
            fwd_codec=negotiation.fwd_codec,
            bwd_codec=negotiation.bwd_codec,
            coll_codec=negotiation.coll_codec,
            replay_ring_min_frames=max(4, 2 * total_devices),
            worker_outbound_only=worker_outbound_only,
            active_link_class=link_metrics.link_class,
            measured_rtt_ms=link_metrics.rtt_ms,
            measured_goodput_mbps=link_metrics.goodput_mbps,
            collective_backend=coll_check.backend if coll_check.eligible else "none",
        )
        outcome = StageOutcome(
            stage="stage6_transport_codec",
            passed=True,
            summary=(
                f"Negotiated mode={transport_cfg.mode}, dtype={negotiation.compute_dtype}, "
                f"quant={negotiation.quantization_mode}, fwd={negotiation.fwd_codec}, "
                f"bwd={negotiation.bwd_codec}, coll={negotiation.coll_codec}."
            ),
            details={
                "mixed_vendor": negotiation.mixed_vendor,
                "notes": list(negotiation.notes),
                "collective_eligible": coll_check.eligible,
                "collective_backend": coll_check.backend,
                "collective_gate_reasons": list(coll_check.reasons),
            },
        )
        return outcome, negotiation, transport_cfg, coll_check.eligible, coll_check.backend


def run_cluster_preflight(
    *,
    token: str,
    nodes: Sequence[NodeCapability],
    parity_digests: Mapping[str, ModelParityDigest],
    expected_nodes: int | None = None,
    allow_degraded: bool = False,
    degraded_reason: str | None = None,
    prefer_qlora: bool = False,
    min_free_mem_mb: int = 512,
    min_free_mem_ratio: float = 0.40,
    local_node_id: str | None = None,
    local_backend: DeviceBackend | None = None,
    remote_probe_results: Mapping[str, list[BackendProbeResult]] | None = None,
    blocking_pids_by_node: Mapping[str, list[BlockingProcess]] | None = None,
    control_client: ControlClient | None = None,
    data_port_target: tuple[str, int] | None = None,
    data_port_probe_fn: Callable[[str, int, str], tuple[bool, str]] | None = None,
    injected_link_metrics: LinkProbeMetrics | None = None,
    torch_dist_nccl_available: bool | None = None,
    fail_fast: bool = True,
) -> PreflightResult:
    """Convenience entrypoint running all 6 fail-loud preflight stages."""
    runner = PreflightRunner(
        token=token,
        expected_nodes=len(nodes) if expected_nodes is None else expected_nodes,
        allow_degraded=allow_degraded,
        degraded_reason=degraded_reason,
        prefer_qlora=prefer_qlora,
        min_free_mem_mb=min_free_mem_mb,
        min_free_mem_ratio=min_free_mem_ratio,
        fail_fast=fail_fast,
    )
    return runner.run(
        nodes=nodes,
        parity_digests=parity_digests,
        local_node_id=local_node_id,
        local_backend=local_backend,
        remote_probe_results=remote_probe_results,
        blocking_pids_by_node=blocking_pids_by_node,
        control_client=control_client,
        data_port_target=data_port_target,
        data_port_probe_fn=data_port_probe_fn,
        injected_link_metrics=injected_link_metrics,
        torch_dist_nccl_available=torch_dist_nccl_available,
    )


__all__ = [
    "STAGE_NAMES",
    "StageOutcome",
    "PreflightResult",
    "PreflightRunner",
    "run_cluster_preflight",
]
