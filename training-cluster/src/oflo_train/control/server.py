"""Fixed-port (:29500) HMAC-authenticated HTTP control server with read-only HF artifact mirror."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import ValidationError

from oflo_train import DEFAULT_CONTROL_PORT, DEFAULT_DATA_PORT, PROTOCOL_VERSION
from oflo_train.schemas import (
    ClusterPlan,
    DiagnosticError,
    ModelParityDigest,
    NodeCapability,
    NodeTelemetry,
    RunState,
)
from oflo_train.security import (
    validate_token_format,
    verify_bearer_token,
    verify_http_request,
)

MAX_CONTROL_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB (accommodates 16 MiB goodput probes)
ARTIFACT_STREAM_CHUNK = 1024 * 1024  # 1 MiB


class _ControlHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], owner: ControlServer) -> None:
        self.owner = owner
        super().__init__(server_address, handler_cls)


class _BarrierState:
    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.participants: set[str] = set()
        self.cond = threading.Condition()


class _ReduceState:
    def __init__(self, expected: int, op: str) -> None:
        self.expected = expected
        self.op = op
        self.values: dict[str, float] = {}
        self.result: float | None = None
        self.cond = threading.Condition()


class ControlServer:
    """Coordinator control server (:29500) for registration, barriers, FP64 allreduce, and HF mirror."""

    def __init__(
        self,
        *,
        token: str,
        run_id: str,
        coordinator_node_id: str = "coordinator",
        bind_host: str = "0.0.0.0",
        control_port: int = DEFAULT_CONTROL_PORT,
        data_port: int = DEFAULT_DATA_PORT,
        expected_nodes: int = 1,
        artifact_root: str | Path | None = None,
    ) -> None:
        self._token = validate_token_format(token)
        self._run_id = run_id
        self._coordinator_node_id = coordinator_node_id
        self._bind_host = bind_host
        self._requested_port = int(control_port)
        self._data_port = int(data_port)
        self._expected_nodes = max(1, int(expected_nodes))
        self._artifact_root: Path | None = (
            Path(artifact_root).resolve() if artifact_root is not None else None
        )

        self._lock = threading.RLock()
        self._nodes_cond = threading.Condition(self._lock)
        self._state: RunState = "idle"
        self._active_step: int = 0
        self._abort_requested: bool = False

        self._capabilities: dict[str, NodeCapability] = {}
        self._ranks: dict[str, int] = {}
        self._next_worker_rank: int = 1
        self._telemetry: dict[str, NodeTelemetry] = {}
        self._heartbeat_monotonic: dict[str, float] = {}
        self._parity_digests: dict[str, ModelParityDigest] = {}
        self._plan: ClusterPlan | None = None
        self._errors: list[DiagnosticError] = []

        self._barriers: dict[str, _BarrierState] = {}
        self._reduces: dict[str, _ReduceState] = {}

        self._httpd: _ControlHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int = self._requested_port

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def abort_requested(self) -> bool:
        with self._lock:
            return self._abort_requested

    @property
    def state(self) -> RunState:
        with self._lock:
            return self._state

    def set_state(self, state: RunState, *, active_step: int | None = None) -> None:
        with self._lock:
            self._state = state
            if active_step is not None:
                self._active_step = int(active_step)

    def start(self) -> int:
        if self._httpd is not None:
            return self._bound_port
        self._httpd = _ControlHTTPServer(
            (self._bind_host, self._requested_port),
            _make_handler(),
            self,
        )
        self._bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name=f"oflo-ctrl-srv-{self._bound_port}",
            daemon=True,
        )
        self._thread.start()
        return self._bound_port

    def stop(self) -> None:
        self.request_stop()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> ControlServer:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def request_stop(self) -> None:
        with self._lock:
            self._abort_requested = True
            self._nodes_cond.notify_all()
            barriers = list(self._barriers.values())
            reduces = list(self._reduces.values())
        for b in barriers:
            with b.cond:
                b.cond.notify_all()
        for r in reduces:
            with r.cond:
                r.cond.notify_all()

    def register_node(self, capability: NodeCapability) -> dict[str, Any]:
        with self._lock:
            node_id = capability.node_id
            if node_id not in self._ranks:
                if capability.role == "coordinator" or node_id == self._coordinator_node_id:
                    rank = 0
                else:
                    rank = self._next_worker_rank
                    self._next_worker_rank += 1
                self._ranks[node_id] = rank
            else:
                rank = self._ranks[node_id]
            self._capabilities[node_id] = capability
            self._nodes_cond.notify_all()
            return {
                "ok": True,
                "rank": rank,
                "node_id": node_id,
                "run_id": self._run_id,
                "expected_nodes": self._expected_nodes,
                "coordinator_node_id": self._coordinator_node_id,
                "data_port": self._data_port,
            }

    def wait_for_nodes(self, expected_nodes: int | None = None, timeout_sec: float = 60.0) -> list[NodeCapability]:
        target = self._expected_nodes if expected_nodes is None else int(expected_nodes)
        deadline = time.monotonic() + float(timeout_sec)
        with self._lock:
            while len(self._capabilities) < target and not self._abort_requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._nodes_cond.wait(timeout=min(0.25, remaining))
            return [
                self._capabilities[nid]
                for nid, _ in sorted(self._ranks.items(), key=lambda kv: kv[1])
                if nid in self._capabilities
            ]

    def update_heartbeat(self, telemetry: NodeTelemetry) -> dict[str, Any]:
        with self._lock:
            self._telemetry[telemetry.node_id] = telemetry
            self._heartbeat_monotonic[telemetry.node_id] = time.monotonic()
            return {
                "ok": True,
                "state": self._state,
                "abort_requested": self._abort_requested,
                "active_step": self._active_step,
            }

    def publish_plan(self, plan: ClusterPlan) -> None:
        with self._lock:
            self._plan = plan

    def get_plan(self) -> ClusterPlan | None:
        with self._lock:
            return self._plan

    def submit_parity(self, node_id: str, digest: ModelParityDigest) -> None:
        with self._lock:
            self._parity_digests[node_id] = digest

    def get_parity_digests(self) -> dict[str, ModelParityDigest]:
        with self._lock:
            return dict(self._parity_digests)

    def record_error(self, error: DiagnosticError) -> None:
        with self._lock:
            self._errors.append(error)
            self._state = "failed"
            self._abort_requested = True
        self.request_stop()

    def get_errors(self) -> list[DiagnosticError]:
        with self._lock:
            return list(self._errors)

    def get_registered_capabilities(self) -> dict[str, NodeCapability]:
        with self._lock:
            return dict(self._capabilities)

    def get_ranks(self) -> dict[str, int]:
        with self._lock:
            return dict(self._ranks)

    def get_node_telemetry(self) -> dict[str, NodeTelemetry]:
        with self._lock:
            return dict(self._telemetry)

    def wait_barrier(
        self,
        barrier_id: str,
        node_id: str,
        *,
        expected_participants: int | None = None,
        timeout_sec: float = 60.0,
    ) -> tuple[bool, list[str], str]:
        target = self._expected_nodes if expected_participants is None else max(1, int(expected_participants))
        with self._lock:
            bstate = self._barriers.get(barrier_id)
            if bstate is None:
                bstate = _BarrierState(expected=target)
                self._barriers[barrier_id] = bstate

        deadline = time.monotonic() + float(timeout_sec)
        with bstate.cond:
            bstate.participants.add(node_id)
            if len(bstate.participants) >= bstate.expected:
                bstate.cond.notify_all()
                return True, sorted(bstate.participants), "ok"
            while len(bstate.participants) < bstate.expected and not self.abort_requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return (
                        False,
                        sorted(bstate.participants),
                        f"Barrier {barrier_id!r} timed out ({len(bstate.participants)}/{bstate.expected}).",
                    )
                bstate.cond.wait(timeout=min(0.25, remaining))
            if self.abort_requested and len(bstate.participants) < bstate.expected:
                return False, sorted(bstate.participants), f"Barrier {barrier_id!r} aborted."
            return True, sorted(bstate.participants), "ok"

    def allreduce_scalar_f64(
        self,
        reduce_id: str,
        node_id: str,
        value: float,
        *,
        op: str = "sum",
        expected_participants: int | None = None,
        timeout_sec: float = 60.0,
    ) -> tuple[bool, float | None, str]:
        if op not in ("sum", "mean", "max", "min"):
            return False, None, f"Unsupported allreduce op: {op!r}"
        target = self._expected_nodes if expected_participants is None else max(1, int(expected_participants))
        with self._lock:
            rstate = self._reduces.get(reduce_id)
            if rstate is None:
                rstate = _ReduceState(expected=target, op=op)
                self._reduces[reduce_id] = rstate
            elif rstate.op != op:
                return False, None, f"Op mismatch on reduce {reduce_id!r}: {op} vs {rstate.op}"

        deadline = time.monotonic() + float(timeout_sec)
        with rstate.cond:
            rstate.values[node_id] = float(value)
            if len(rstate.values) >= rstate.expected and rstate.result is None:
                vals = [rstate.values[k] for k in sorted(rstate.values.keys())]
                if rstate.op == "sum":
                    rstate.result = math.fsum(vals)
                elif rstate.op == "mean":
                    rstate.result = math.fsum(vals) / float(len(vals))
                elif rstate.op == "max":
                    rstate.result = max(vals)
                elif rstate.op == "min":
                    rstate.result = min(vals)
                rstate.cond.notify_all()
                return True, rstate.result, "ok"

            while rstate.result is None and not self.abort_requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return (
                        False,
                        None,
                        f"FP64 allreduce {reduce_id!r} timed out ({len(rstate.values)}/{rstate.expected}).",
                    )
                rstate.cond.wait(timeout=min(0.25, remaining))
            if rstate.result is None:
                return False, None, f"FP64 allreduce {reduce_id!r} aborted."
            return True, rstate.result, "ok"

    def resolve_artifact_path(self, relpath: str) -> tuple[Path | None, int, str]:
        """Resolve a read-only HF artifact path strictly inside `artifact_root`."""
        if self._artifact_root is None:
            return None, HTTPStatus.NOT_FOUND, "Artifact mirror is not enabled."
        decoded = unquote(relpath)
        if "\x00" in decoded or decoded.startswith(("/", "\\")):
            return None, HTTPStatus.FORBIDDEN, "Invalid artifact path."
        raw_parts = decoded.replace("\\", "/").split("/")
        if any(part == ".." for part in raw_parts):
            return None, HTTPStatus.FORBIDDEN, "Path traversal rejected."
        candidate = (self._artifact_root / decoded).resolve()
        try:
            is_inside = candidate.is_relative_to(self._artifact_root)
        except AttributeError:  # pragma: no cover
            is_inside = str(candidate).startswith(str(self._artifact_root))
        if not is_inside:
            return None, HTTPStatus.FORBIDDEN, "Symlink or path escape outside artifact root rejected."
        if not candidate.is_file():
            return None, HTTPStatus.NOT_FOUND, f"Artifact not found: {decoded}"
        return candidate, HTTPStatus.OK, "ok"


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        @property
        def ctrl(self) -> ControlServer:
            return self.server.owner  # type: ignore[attr-defined]

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes | None:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length."})
                return None
            if length < 0 or length > MAX_CONTROL_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": f"Body length {length} exceeds max {MAX_CONTROL_BODY_BYTES}."},
                )
                return None
            return self.rfile.read(length) if length > 0 else b""

        def _authenticate(self, method: str, path: str, body: bytes, *, allow_bearer: bool = False) -> bool:
            headers_map = {k: v for k, v in self.headers.items()}
            ok, reason = verify_http_request(self.ctrl._token, method, path, body, headers_map)
            if ok:
                return True
            if allow_bearer and verify_bearer_token(self.ctrl._token, self.headers.get("Authorization")):
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": reason})
            return False

        def do_PUT(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Read-only endpoint."})

        def do_DELETE(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Read-only endpoint."})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/v1/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "protocol_version": PROTOCOL_VERSION,
                        "run_id": self.ctrl.run_id,
                        "state": self.ctrl.state,
                        "registered_nodes": len(self.ctrl.get_registered_capabilities()),
                        "data_port": self.ctrl._data_port,
                    },
                )
                return

            if not self._authenticate("GET", self.path, b""):
                return

            if path == "/v1/plan":
                plan = self.ctrl.get_plan()
                if plan is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Plan not yet published."})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "plan": plan.model_dump(mode="json")})
                return

            if path == "/v1/nodes":
                caps = {k: v.model_dump(mode="json") for k, v in self.ctrl.get_registered_capabilities().items()}
                tel = {k: v.model_dump(mode="json") for k, v in self.ctrl.get_node_telemetry().items()}
                errs = [e.model_dump(mode="json") for e in self.ctrl.get_errors()]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "ranks": self.ctrl.get_ranks(),
                        "capabilities": caps,
                        "telemetry": tel,
                        "errors": errs,
                    },
                )
                return

            if path == "/v1/parity":
                digests = {k: v.model_dump(mode="json") for k, v in self.ctrl.get_parity_digests().items()}
                self._send_json(HTTPStatus.OK, {"ok": True, "digests": digests})
                return

            if path == "/v1/probe/download":
                qs = parse_qs(parsed.query)
                try:
                    nbytes = min(16 * 1024 * 1024, max(1, int(qs.get("bytes", ["65536"])[0])))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid bytes param."})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(nbytes))
                self.send_header("Connection", "close")
                self.end_headers()
                chunk = b"\xA5" * min(nbytes, ARTIFACT_STREAM_CHUNK)
                remaining = nbytes
                while remaining > 0:
                    to_send = min(remaining, len(chunk))
                    self.wfile.write(chunk[:to_send])
                    remaining -= to_send
                return

            if path.startswith("/v1/artifacts/"):
                rel = path[len("/v1/artifacts/") :]
                file_path, code, msg = self.ctrl.resolve_artifact_path(rel)
                if file_path is None:
                    self._send_json(code, {"ok": False, "error": msg})
                    return
                size = file_path.stat().st_size
                sha = hashlib.sha256()
                with file_path.open("rb") as fh:
                    while True:
                        blk = fh.read(ARTIFACT_STREAM_CHUNK)
                        if not blk:
                            break
                        sha.update(blk)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("X-Oflo-Sha256", sha.hexdigest())
                self.send_header("Connection", "close")
                self.end_headers()
                with file_path.open("rb") as fh:
                    while True:
                        blk = fh.read(ARTIFACT_STREAM_CHUNK)
                        if not blk:
                            break
                        self.wfile.write(blk)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/v1/artifacts/"):
                self._send_json(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    {"ok": False, "error": "HF artifact mirror is strictly read-only."},
                )
                return

            body = self._read_body()
            if body is None:
                return

            allow_bearer = path == "/v1/stop"
            if not self._authenticate("POST", self.path, body, allow_bearer=allow_bearer):
                return

            if path == "/v1/probe/echo":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "bytes_received": len(body),
                        "server_monotonic": time.monotonic(),
                        "sha256": hashlib.sha256(body).hexdigest() if len(body) <= 65536 else "",
                    },
                )
                return

            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if path == "/v1/register":
                try:
                    cap = NodeCapability.model_validate(data)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)})
                    return
                resp = self.ctrl.register_node(cap)
                self._send_json(HTTPStatus.OK, resp)
                return

            if path == "/v1/heartbeat":
                try:
                    tel = NodeTelemetry.model_validate(data)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)})
                    return
                resp = self.ctrl.update_heartbeat(tel)
                self._send_json(HTTPStatus.OK, resp)
                return

            if path == "/v1/barrier":
                barrier_id = str(data.get("barrier_id", ""))
                node_id = str(data.get("node_id", ""))
                if not barrier_id or not node_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing barrier_id or node_id."})
                    return
                ok, participants, msg = self.ctrl.wait_barrier(
                    barrier_id,
                    node_id,
                    expected_participants=data.get("expected_participants"),
                    timeout_sec=float(data.get("timeout_sec", 60.0)),
                )
                status = HTTPStatus.OK if ok else HTTPStatus.REQUEST_TIMEOUT
                self._send_json(
                    status,
                    {"ok": ok, "barrier_id": barrier_id, "participants": participants, "message": msg},
                )
                return

            if path == "/v1/allreduce_f64":
                reduce_id = str(data.get("reduce_id", ""))
                node_id = str(data.get("node_id", ""))
                if not reduce_id or not node_id or "value" not in data:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "Missing reduce_id, node_id, or value."},
                    )
                    return
                ok, result, msg = self.ctrl.allreduce_scalar_f64(
                    reduce_id,
                    node_id,
                    float(data["value"]),
                    op=str(data.get("op", "sum")),
                    expected_participants=data.get("expected_participants"),
                    timeout_sec=float(data.get("timeout_sec", 60.0)),
                )
                status = HTTPStatus.OK if ok else HTTPStatus.REQUEST_TIMEOUT
                self._send_json(
                    status,
                    {"ok": ok, "reduce_id": reduce_id, "value": result, "message": msg},
                )
                return

            if path == "/v1/parity":
                node_id = str(data.get("node_id", ""))
                digest_raw = data.get("digest")
                if not node_id or not isinstance(digest_raw, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing node_id or digest."})
                    return
                try:
                    digest = ModelParityDigest.model_validate(digest_raw)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)})
                    return
                self.ctrl.submit_parity(node_id, digest)
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/v1/plan":
                try:
                    plan = ClusterPlan.model_validate(data)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)})
                    return
                self.ctrl.publish_plan(plan)
                self._send_json(HTTPStatus.OK, {"ok": True, "plan_id": plan.plan_id})
                return

            if path == "/v1/error":
                try:
                    err = DiagnosticError.model_validate(data)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)})
                    return
                self.ctrl.record_error(err)
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/v1/stop":
                self.ctrl.request_stop()
                self._send_json(HTTPStatus.OK, {"ok": True, "stop_requested": True})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})

    return _Handler


__all__ = ["ControlServer", "MAX_CONTROL_BODY_BYTES"]
