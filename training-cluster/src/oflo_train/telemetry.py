"""Async HTTP/SSE telemetry server on ``:29520`` for ``oflo-train``.

Exposes:
  - ``GET  /health``         -> service liveness & state JSON
  - ``GET  /api/v1/plan``    -> calibrated ``ClusterPlan`` JSON (404 until ready)
  - ``GET  /api/v1/status``  -> latest ``TelemetrySnapshot`` JSON
  - ``GET  /api/v1/events``  -> Server-Sent Events (``text/event-stream``)
  - ``GET  /``               -> embedded single-page live HTML monitor
  - ``POST /api/v1/stop``    -> Bearer-authenticated graceful stop trigger

Uses FastAPI + Uvicorn whenever installed (default in container images), and
falls back transparently to an identical wire-compatible stdlib
``ThreadingHTTPServer`` when running in lightweight local environments without
FastAPI/Uvicorn installed.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hmac
import json
import queue
import socket
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

try:
    import fastapi
    import uvicorn
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def _serialize_payload(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump(mode="json"))
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return dict(vars(obj))


def format_sse_event(event: str, data: Mapping[str, Any], seq: int) -> str:
    """Format a canonical SSE frame."""
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"id: {seq}\nevent: {event}\ndata: {encoded}\n\n"


EMBEDDED_MONITOR_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Oflo Cluster Training Live Monitor</title>
<style>
  :root { color-scheme: dark; --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --ok:#3fb950; --warn:#d29922; --err:#f85149; --acc:#58a6ff; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--fg); padding:20px; }
  h1 { margin:0 0 8px 0; font-size:20px; display:flex; align-items:center; gap:10px; }
  .badge { font-size:12px; padding:3px 8px; border-radius:999px; border:1px solid var(--border); background:var(--card); text-transform:uppercase; }
  .banner { display:none; margin:12px 0; padding:12px 16px; border-radius:8px; border:1px solid var(--err); background:rgba(248,81,73,0.12); color:#ffb3ad; font-weight:600; }
  .banner.warn { border-color:var(--warn); background:rgba(210,153,34,0.12); color:#f2cc60; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:14px 0; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .label { font-size:12px; color:var(--muted); margin-bottom:4px; }
  .val { font-size:22px; font-weight:600; font-variant-numeric: tabular-nums; }
  table { width:100%; border-collapse:collapse; margin-top:12px; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  th, td { text-align:left; padding:10px 12px; border-bottom:1px solid var(--border); font-size:13px; }
  th { color:var(--muted); font-weight:600; }
  .ok { color:var(--ok); } .err { color:var(--err); }
</style>
</head>
<body>
  <h1>Oflo Cluster Training <span id="stateBadge" class="badge">idle</span> <span id="modeBadge" class="badge">solo</span> <span id="healthBadge" class="badge">healthy</span></h1>
  <div id="errorBanner" class="banner"></div>
  <div id="degradedBanner" class="banner warn"></div>
  <div id="pauseBanner" class="banner warn"></div>
  <div class="grid">
    <div class="card"><div class="label">Step</div><div id="stepVal" class="val">0 / 0</div></div>
    <div class="card"><div class="label">Round / Completed</div><div id="roundVal" class="val">0 / 0</div></div>
    <div class="card"><div class="label">Loss / Best Eval</div><div id="lossVal" class="val">-</div></div>
    <div class="card"><div class="label">Tokens / sec</div><div id="tpsVal" class="val">0.0</div></div>
    <div class="card"><div class="label">Workload / Backend</div><div id="workloadVal" class="val">sft / native</div></div>
    <div class="card"><div class="label">Grad Norm</div><div id="gradVal" class="val">-</div></div>
    <div class="card"><div class="label">Rollbacks / Fail / Rej</div><div id="guardVal" class="val">0 / 0 / 0</div></div>
    <div class="card"><div class="label">GRPO Reward / DPO Margin</div><div id="rlVal" class="val">-</div></div>
  </div>
  <table>
    <thead><tr><th>Node</th><th>Role</th><th>Backend / Device</th><th>Util %</th><th>Memory</th><th>Link</th><th>Stage / Layers</th><th>Status</th></tr></thead>
    <tbody id="nodesBody"><tr><td colspan="8" style="color:var(--muted)">Waiting for telemetry...</td></tr></tbody>
  </table>
<script>
(function() {
  function fmt(v, d) { return (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d); }
  function render(s) {
    document.getElementById("stateBadge").textContent = s.state || "idle";
    document.getElementById("modeBadge").textContent = s.parallelism_mode || "solo";
    document.getElementById("healthBadge").textContent = s.loop_health || "healthy";
    document.getElementById("stepVal").textContent = (s.step || 0) + " / " + (s.total_steps || 0);
    document.getElementById("roundVal").textContent = (s.round || 0) + " / " + (s.completed_rounds || 0);
    document.getElementById("lossVal").textContent = fmt(s.loss, 4) + (s.best_eval_loss != null ? (" / " + fmt(s.best_eval_loss, 4)) : "");
    document.getElementById("tpsVal").textContent = fmt(s.tokens_per_sec, 1);
    document.getElementById("workloadVal").textContent = (s.workload || "sft") + " / " + (s.trainer_backend || "native");
    document.getElementById("gradVal").textContent = fmt(s.grad_norm, 3);
    document.getElementById("guardVal").textContent = (s.rollback_count || 0) + " / " + (s.consecutive_failures || 0) + " / " + (s.consecutive_rejections || 0);
    var wm = s.workload_metrics || {};
    var rl = wm.grpo_mean_reward != null ? ("R=" + fmt(wm.grpo_mean_reward, 3)) :
             (wm.dpo_reward_margin != null ? ("M=" + fmt(wm.dpo_reward_margin, 3)) : "-");
    document.getElementById("rlVal").textContent = rl;

    var eb = document.getElementById("errorBanner");
    if (s.cluster_error) { eb.style.display = "block"; eb.textContent = "CLUSTER ERROR: " + s.cluster_error; }
    else { eb.style.display = "none"; }

    var db = document.getElementById("degradedBanner");
    if (s.degraded_solo_reason) { db.style.display = "block"; db.textContent = "DEGRADED SOLO: " + s.degraded_solo_reason; }
    else { db.style.display = "none"; }

    var pb = document.getElementById("pauseBanner");
    if (s.pause_reason) { pb.style.display = "block"; pb.textContent = "PAUSED: " + s.pause_reason; }
    else { pb.style.display = "none"; }

    var body = document.getElementById("nodesBody");
    var nodes = s.nodes || [];
    if (!nodes.length) {
      body.innerHTML = '<tr><td colspan="8" style="color:var(--muted)">No active nodes reported yet.</td></tr>';
      return;
    }
    body.innerHTML = nodes.map(function(n) {
      var mem = (n.mem_used_mb || 0) + " / " + (n.mem_total_mb || 0) + " MB";
      var link = (n.link_class || "-") + (n.rtt_ms != null ? (" (" + fmt(n.rtt_ms, 1) + "ms, " + fmt(n.goodput_mbps, 0) + " Mbps)") : "");
      var layers = n.layer_range ? ("S" + (n.stage_index ?? 0) + " [" + n.layer_range[0] + ".." + n.layer_range[1] + "]") : "-";
      var st = n.healthy === false ? ('<span class="err">' + (n.error || "unhealthy") + "</span>") : '<span class="ok">healthy</span>';
      return "<tr><td>" + (n.hostname || n.node_id || "-") + "</td><td>" + (n.role || "-") + "</td><td>" +
             (n.backend || "-") + " / " + (n.device_name || "-") + "</td><td>" + fmt(n.utilization_pct, 1) +
             "%</td><td>" + mem + "</td><td>" + link + "</td><td>" + layers + "</td><td>" + st + "</td></tr>";
    }).join("");
  }
  fetch("/api/v1/status").then(function(r){ return r.json(); }).then(render).catch(function(){});
  var es = new EventSource("/api/v1/events");
  es.addEventListener("status", function(ev) { try { render(JSON.parse(ev.data)); } catch(e) {} });
})();
</script>
</body>
</html>
"""


class TelemetryHub:
    """Thread-safe & asyncio-safe state hub for live training telemetry and SSE fan-out."""

    def __init__(
        self,
        *,
        run_id: str = "",
        auth_token: str = "",
        on_stop: Optional[Callable[[], None]] = None,
        on_status_update: Optional[Callable[[Dict[str, Any]], None]] = None,
        keepalive_sec: float = 15.0,
    ) -> None:
        self._lock = threading.RLock()
        self.run_id = run_id or f"run-{int(time.time())}"
        self._auth_token = auth_token or ""
        self._on_stop = on_stop
        self._on_status_update = on_status_update
        self.keepalive_sec = max(0.5, float(keepalive_sec))
        self._seq = 1
        self._stop_requested = False
        self._closed = False
        self._plan: Optional[Dict[str, Any]] = None
        self._status: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "state": "idle",
            "parallelism_mode": "solo",
            "workload": "sft",
            "trainer_backend": "native",
            "step": 0,
            "total_steps": 0,
            "sync_round": 0,
            "loss": None,
            "eval_loss": None,
            "grad_norm": None,
            "learning_rate": None,
            "tokens_per_sec": 0.0,
            "workload_metrics": {
                "dpo_reward_margin": None,
                "dpo_win_accuracy": None,
                "grpo_mean_reward": None,
                "grpo_pass_rate": None,
                "grpo_kl_divergence": None,
            },
            "nodes": [],
            "cluster_error": None,
            "degraded_solo_reason": None,
            "host_pid": None,
            "continuous_enabled": False,
            "round": 0,
            "completed_rounds": 0,
            "loop_health": "healthy",
            "pause_reason": None,
            "best_eval_loss": None,
            "best_adapter_version": None,
            "rollback_count": 0,
            "consecutive_failures": 0,
            "consecutive_rejections": 0,
            "promoted_count": 0,
        }
        self._sync_subs: List[queue.Queue[Optional[str]]] = []
        self._async_subs: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Optional[str]]]] = []

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def get_health(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "service": "oflo-train-telemetry",
                "run_id": self._status.get("run_id") or self.run_id,
                "state": self._status.get("state") or "idle",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }

    def get_plan(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._plan) if self._plan is not None else None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._status))

    def set_plan(self, plan: Any) -> Dict[str, Any]:
        data = _serialize_payload(plan)
        with self._lock:
            self._plan = data
            self._seq += 1
            frame = format_sse_event("plan", data, self._seq)
            self._broadcast_locked(frame)
        return data

    def update_status(self, snapshot: Any) -> Dict[str, Any]:
        incoming = _serialize_payload(snapshot)
        with self._lock:
            merged = dict(self._status)
            merged.update(incoming)
            merged.setdefault("run_id", self.run_id)
            merged["timestamp_utc"] = incoming.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
            if "workload_metrics" in incoming and isinstance(incoming["workload_metrics"], Mapping):
                wm = dict(self._status.get("workload_metrics") or {})
                wm.update(incoming["workload_metrics"])
                merged["workload_metrics"] = wm
            if "strata_training" in incoming and isinstance(incoming["strata_training"], Mapping):
                st = dict(self._status.get("strata_training") or {})
                st.update(incoming["strata_training"])
                merged["strata_training"] = st
            self._status = merged
            self._seq += 1
            frame = format_sse_event("status", self._status, self._seq)
            self._broadcast_locked(frame)
            cb = self._on_status_update
            snapshot_copy = json.loads(json.dumps(self._status))
        if cb is not None:
            try:
                cb(snapshot_copy)
            except Exception:
                pass
        return snapshot_copy

    def emit_error(
        self,
        message: str,
        *,
        code: str = "CLUSTER_ERROR",
        loop_health: Optional[str] = None,
        consecutive_failures: Optional[int] = None,
    ) -> Dict[str, Any]:
        err_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "code": code,
            "message": message,
        }
        with self._lock:
            self._seq += 1
            self._broadcast_locked(format_sse_event("error", err_payload, self._seq))
        update: Dict[str, Any] = {"state": "failed", "cluster_error": message}
        if loop_health is not None:
            update["loop_health"] = loop_health
        if consecutive_failures is not None:
            update["consecutive_failures"] = int(consecutive_failures)
        return self.update_status(update)

    def verify_bearer(self, authorization: Optional[str]) -> bool:
        if not self._auth_token:
            return False
        if not authorization:
            return False
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].encode("utf-8"), self._auth_token.encode("utf-8"))

    def request_stop(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            cb = self._on_stop
            cur_state = self._status.get("state")
            run_id = self._status.get("run_id") or self.run_id
        if cur_state not in ("completed", "failed"):
            self.update_status({"state": "stopping"})
        if cb is not None:
            cb()
        return {"ok": True, "stop_requested": True, "run_id": run_id}

    def subscribe_sync(self) -> Tuple[queue.Queue[Optional[str]], str]:
        q: queue.Queue[Optional[str]] = queue.Queue(maxsize=256)
        with self._lock:
            initial = format_sse_event("status", self._status, self._seq)
            self._sync_subs.append(q)
        return q, initial

    def unsubscribe_sync(self, q: queue.Queue[Optional[str]]) -> None:
        with self._lock:
            try:
                self._sync_subs.remove(q)
            except ValueError:
                pass

    def subscribe_async(self, loop: asyncio.AbstractEventLoop) -> Tuple[asyncio.Queue[Optional[str]], str]:
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=256)
        with self._lock:
            initial = format_sse_event("status", self._status, self._seq)
            self._async_subs.append((loop, q))
        return q, initial

    def unsubscribe_async(self, q: asyncio.Queue[Optional[str]]) -> None:
        with self._lock:
            self._async_subs = [(lp, sub) for (lp, sub) in self._async_subs if sub is not q]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for q in list(self._sync_subs):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            for loop, aq in list(self._async_subs):
                try:
                    loop.call_soon_threadsafe(aq.put_nowait, None)
                except Exception:
                    pass

    def _broadcast_locked(self, frame: str) -> None:
        for q in list(self._sync_subs):
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(frame)
                except Exception:
                    pass
        for loop, aq in list(self._async_subs):
            def _push(target_q: asyncio.Queue[Optional[str]] = aq, data: str = frame) -> None:
                try:
                    target_q.put_nowait(data)
                except asyncio.QueueFull:
                    try:
                        target_q.get_nowait()
                        target_q.put_nowait(data)
                    except Exception:
                        pass

            try:
                loop.call_soon_threadsafe(_push)
            except Exception:
                pass


def create_fastapi_app(hub: TelemetryHub) -> Any:
    """Create the FastAPI ASGI app for ``:29520`` telemetry."""
    if not HAS_FASTAPI:
        raise RuntimeError("fastapi/uvicorn are not installed in this Python environment")

    app = FastAPI(title="Oflo Cluster Training Telemetry", version="1.0.0")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(hub.get_health())

    @app.get("/api/v1/plan")
    async def get_plan() -> JSONResponse:
        plan = hub.get_plan()
        if plan is None:
            raise HTTPException(status_code=404, detail="plan not ready")
        return JSONResponse(plan)

    @app.get("/api/v1/status")
    async def get_status() -> JSONResponse:
        return JSONResponse(hub.get_status())

    @app.get("/api/v1/events")
    async def sse_events(request: Request) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        q, initial = hub.subscribe_async(loop)

        async def _stream():
            try:
                yield initial.encode("utf-8")
                while not hub._closed:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=hub.keepalive_sec)
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    yield item.encode("utf-8")
            finally:
                hub.unsubscribe_async(q)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/", response_class=HTMLResponse)
    async def root_monitor() -> HTMLResponse:
        return HTMLResponse(EMBEDDED_MONITOR_HTML)

    @app.post("/api/v1/stop")
    async def post_stop(authorization: Optional[str] = Header(default=None)) -> JSONResponse:
        if not hub.verify_bearer(authorization):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")
        return JSONResponse(hub.request_stop())

    return app


def _make_stdlib_handler(hub: TelemetryHub) -> type[BaseHTTPRequestHandler]:
    class _TelemetryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, hub.get_health())
                return
            if path == "/api/v1/plan":
                plan = hub.get_plan()
                if plan is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"detail": "plan not ready"})
                else:
                    self._send_json(HTTPStatus.OK, plan)
                return
            if path == "/api/v1/status":
                self._send_json(HTTPStatus.OK, hub.get_status())
                return
            if path == "/":
                raw = EMBEDDED_MONITOR_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/v1/events":
                q, initial = hub.subscribe_sync()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    self.wfile.write(initial.encode("utf-8"))
                    self.wfile.flush()
                    while not hub._closed:
                        try:
                            item = q.get(timeout=hub.keepalive_sec)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if item is None:
                            break
                        self.wfile.write(item.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    hub.unsubscribe_sync(q)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            # Drain request body if any
            clen = int(self.headers.get("Content-Length") or 0)
            if clen > 0:
                _ = self.rfile.read(min(clen, 65536))
            if path == "/api/v1/stop":
                auth = self.headers.get("Authorization")
                if not hub.verify_bearer(auth):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "invalid or missing bearer token"})
                    return
                self._send_json(HTTPStatus.OK, hub.request_stop())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    return _TelemetryHandler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class TelemetryServer:
    """Lifecycle wrapper running the ``:29520`` telemetry server in a daemon thread."""

    def __init__(
        self,
        hub: TelemetryHub,
        *,
        host: str = "0.0.0.0",
        port: int = 29520,
        prefer_fastapi: bool = True,
    ) -> None:
        self.hub = hub
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.using_fastapi = bool(prefer_fastapi and HAS_FASTAPI)
        self._thread: Optional[threading.Thread] = None
        self._uvicorn_server: Any = None
        self._http_server: Optional[ThreadingHTTPServer] = None
        self._ready = threading.Event()

    @property
    def base_url(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "", "::") else self.host
        return f"http://{connect_host}:{self.port}"

    def start(self, timeout_sec: float = 5.0) -> "TelemetryServer":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._ready.clear()
        if self.using_fastapi:
            app = create_fastapi_app(self.hub)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.requested_port))
            self.port = int(sock.getsockname()[1])
            sock.listen(128)
            cfg = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning")
            server = uvicorn.Server(cfg)
            self._uvicorn_server = server

            def _run_uvicorn() -> None:
                self._ready.set()
                try:
                    server.run(sockets=[sock])
                finally:
                    try:
                        sock.close()
                    except OSError:
                        pass

            self._thread = threading.Thread(target=_run_uvicorn, name="oflo-telemetry-uvicorn", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=timeout_sec)
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline and not getattr(server, "started", False):
                time.sleep(0.02)
        else:
            handler_cls = _make_stdlib_handler(self.hub)
            httpd = _ReusableThreadingHTTPServer((self.host, self.requested_port), handler_cls)
            self.port = int(httpd.server_address[1])
            self._http_server = httpd

            def _run_stdlib() -> None:
                self._ready.set()
                httpd.serve_forever(poll_interval=0.1)

            self._thread = threading.Thread(target=_run_stdlib, name="oflo-telemetry-http", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=timeout_sec)
        return self

    def stop(self) -> None:
        self.hub.close()
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
            self._http_server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> "TelemetryServer":
        return self.start()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()
