"""Pure-Python asyncio userspace TCP proxy and network-fault simulator.

Simulates Direct Ethernet, Router LAN, and Wi-Fi links (RTT, jitter, bandwidth rate cap,
and mid-run TCP RST fault injection) across Windows 10, Windows 11, Linux, and macOS
with zero kernel privileges (no CAP_NET_ADMIN / tc netem required).

Can be imported directly in pytest E2E tests via ``LinkShaper`` or launched standalone
from the command line / ``docker-compose.yml``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class LinkPreset:
    """Named network link profile for distributed training E2E validation."""

    name: str
    rtt_ms: float
    jitter_ms: float
    rate_mbps: float


DIRECT_ETHERNET = LinkPreset(
    name="DIRECT_ETHERNET",
    rtt_ms=0.3,
    jitter_ms=0.05,
    rate_mbps=2500.0,
)
ROUTER_LAN = LinkPreset(
    name="ROUTER_LAN",
    rtt_ms=1.0,
    jitter_ms=0.2,
    rate_mbps=1000.0,
)
WIFI = LinkPreset(
    name="WIFI",
    rtt_ms=15.0,
    jitter_ms=5.0,
    rate_mbps=200.0,
)

PRESETS: dict[str, LinkPreset] = {
    "DIRECT_ETHERNET": DIRECT_ETHERNET,
    "ROUTER_LAN": ROUTER_LAN,
    "WIFI": WIFI,
}


def resolve_preset(preset: LinkPreset | str) -> LinkPreset:
    """Resolve a preset enum/object or case-insensitive name."""
    if isinstance(preset, LinkPreset):
        return preset
    key = preset.strip().upper().replace("-", "_")
    aliases = {
        "ETHERNET": "DIRECT_ETHERNET",
        "DIRECT": "DIRECT_ETHERNET",
        "LAN": "ROUTER_LAN",
        "LAN_ETHERNET": "ROUTER_LAN",
        "WI_FI": "WIFI",
    }
    key = aliases.get(key, key)
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown LinkShaper preset {preset!r}; expected one of: {valid}")
    return PRESETS[key]


@dataclass(slots=True)
class LinkStats:
    """Live traffic and fault-injection counters for a LinkShaper instance."""

    bytes_client_to_target: int = 0
    bytes_target_to_client: int = 0
    connections_total: int = 0
    connections_active: int = 0
    resets_injected: int = 0

    @property
    def total_bytes(self) -> int:
        return self.bytes_client_to_target + self.bytes_target_to_client

    def to_dict(self) -> dict[str, int]:
        return {
            "bytes_client_to_target": self.bytes_client_to_target,
            "bytes_target_to_client": self.bytes_target_to_client,
            "total_bytes": self.total_bytes,
            "connections_total": self.connections_total,
            "connections_active": self.connections_active,
            "resets_injected": self.resets_injected,
        }


def _force_tcp_rst(writer: asyncio.StreamWriter) -> None:
    """Force an immediate TCP RST (SO_LINGER l_onoff=1, l_linger=0) on a StreamWriter."""
    transport = writer.transport
    if transport is None:
        return
    sock = transport.get_extra_info("socket")
    if sock is not None:
        try:
            # Windows Winsock uses two unsigned shorts (4B); POSIX uses two ints (8B).
            linger_fmt = "HH" if sys.platform == "win32" else "ii"
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger_fmt, 1, 0))
        except OSError:
            pass
    try:
        transport.abort()
    except Exception:
        try:
            writer.close()
        except Exception:
            pass


def _close_gracefully(writer: asyncio.StreamWriter) -> None:
    """Close a StreamWriter cleanly with FIN."""
    try:
        if not writer.is_closing():
            writer.close()
    except Exception:
        pass


class _ProxySession:
    """Active bidirectional proxied TCP connection managed by LinkShaper."""

    __slots__ = (
        "session_id",
        "client_reader",
        "client_writer",
        "target_reader",
        "target_writer",
        "tasks",
        "closed",
    )

    def __init__(
        self,
        session_id: int,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        target_reader: asyncio.StreamReader,
        target_writer: asyncio.StreamWriter,
    ) -> None:
        self.session_id = session_id
        self.client_reader = client_reader
        self.client_writer = client_writer
        self.target_reader = target_reader
        self.target_writer = target_writer
        self.tasks: list[asyncio.Task[None]] = []
        self.closed = False

    def reset(self, *, send_rst: bool = True, side: str = "both") -> None:
        if self.closed:
            return
        self.closed = True
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if send_rst:
            if side in ("both", "client"):
                _force_tcp_rst(self.client_writer)
            else:
                _close_gracefully(self.client_writer)
            if side in ("both", "target"):
                _force_tcp_rst(self.target_writer)
            else:
                _close_gracefully(self.target_writer)
        else:
            _close_gracefully(self.client_writer)
            _close_gracefully(self.target_writer)


class LinkShaper:
    """Pure-Python asyncio TCP proxy with RTT, jitter, bandwidth cap, and RST injection.

    Uses a two-stage FIFO async queue per direction so latency and bandwidth are decoupled
    accurately (full pipelined ``rate_mbps`` throughput while each chunk experiences
    monotonic one-way ``rtt_ms / 2 +- jitter_ms / 2`` propagation delay without TCP byte
    reordering).
    """

    def __init__(
        self,
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        target_host: str = "127.0.0.1",
        target_port: int = 29510,
        *,
        rtt_ms: float | None = None,
        jitter_ms: float | None = None,
        rate_mbps: float | None = None,
        preset: LinkPreset | str | None = None,
        chunk_size: int = 65536,
        queue_chunks: int = 64,
        connect_timeout_s: float = 10.0,
        seed: int | None = None,
        name: str = "link-shaper",
    ) -> None:
        if preset is not None:
            resolved = resolve_preset(preset)
            eff_rtt = resolved.rtt_ms if rtt_ms is None else float(rtt_ms)
            eff_jitter = resolved.jitter_ms if jitter_ms is None else float(jitter_ms)
            eff_rate = resolved.rate_mbps if rate_mbps is None else float(rate_mbps)
        else:
            eff_rtt = 0.0 if rtt_ms is None else float(rtt_ms)
            eff_jitter = 0.0 if jitter_ms is None else float(jitter_ms)
            eff_rate = None if rate_mbps is None else float(rate_mbps)

        if eff_rtt < 0 or eff_jitter < 0:
            raise ValueError("rtt_ms and jitter_ms must be non-negative")
        if eff_rate is not None and eff_rate <= 0:
            raise ValueError("rate_mbps must be positive when specified")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.target_host = target_host
        self.target_port = int(target_port)
        self.rtt_ms = eff_rtt
        self.jitter_ms = eff_jitter
        self.rate_mbps = eff_rate
        self.chunk_size = int(chunk_size)
        self.queue_chunks = max(4, int(queue_chunks))
        self.connect_timeout_s = float(connect_timeout_s)
        self.name = name

        self._rng = random.Random(seed)
        self._server: asyncio.AbstractServer | None = None
        self._bound_host: str = listen_host
        self._bound_port: int = int(listen_port)
        self._sessions: dict[int, _ProxySession] = {}
        self._session_tasks: set[asyncio.Task[None]] = set()
        self._aux_tasks: set[asyncio.Task[object]] = set()
        self._next_session_id = 1
        self._stats = LinkStats()
        self._byte_reset_threshold: int | None = None
        self._byte_reset_send_rst: bool = True
        self._byte_reset_once: bool = True
        self._byte_reset_fired: bool = False

    @classmethod
    def from_preset(
        cls,
        preset: LinkPreset | str,
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        target_host: str = "127.0.0.1",
        target_port: int = 29510,
        **kwargs: object,
    ) -> LinkShaper:
        """Construct a LinkShaper directly from a named preset (DIRECT_ETHERNET/ROUTER_LAN/WIFI)."""
        return cls(
            listen_host=listen_host,
            listen_port=listen_port,
            target_host=target_host,
            target_port=target_port,
            preset=preset,
            **kwargs,  # type: ignore[arg-type]
        )

    @property
    def bound_host(self) -> str:
        return self._bound_host

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def bound_address(self) -> tuple[str, int]:
        return (self._bound_host, self._bound_port)

    @property
    def stats(self) -> LinkStats:
        return self._stats

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    def update_profile(
        self,
        *,
        rtt_ms: float | None = None,
        jitter_ms: float | None = None,
        rate_mbps: float | None = None,
        preset: LinkPreset | str | None = None,
    ) -> None:
        """Dynamically adjust link latency/jitter/rate without restarting sockets."""
        if preset is not None:
            resolved = resolve_preset(preset)
            self.rtt_ms = resolved.rtt_ms if rtt_ms is None else float(rtt_ms)
            self.jitter_ms = resolved.jitter_ms if jitter_ms is None else float(jitter_ms)
            self.rate_mbps = resolved.rate_mbps if rate_mbps is None else float(rate_mbps)
            return
        if rtt_ms is not None:
            if rtt_ms < 0:
                raise ValueError("rtt_ms must be non-negative")
            self.rtt_ms = float(rtt_ms)
        if jitter_ms is not None:
            if jitter_ms < 0:
                raise ValueError("jitter_ms must be non-negative")
            self.jitter_ms = float(jitter_ms)
        if rate_mbps is not None:
            if rate_mbps <= 0:
                raise ValueError("rate_mbps must be positive")
            self.rate_mbps = float(rate_mbps)

    def arm_reset_after_bytes(
        self,
        byte_threshold: int,
        *,
        send_rst: bool = True,
        once: bool = True,
    ) -> None:
        """Automatically inject a TCP reset once cumulative proxied traffic reaches threshold."""
        if byte_threshold <= 0:
            raise ValueError("byte_threshold must be positive")
        self._byte_reset_threshold = int(byte_threshold)
        self._byte_reset_send_rst = send_rst
        self._byte_reset_once = once
        self._byte_reset_fired = False

    def arm_reset_after_seconds(
        self,
        delay_s: float,
        *,
        send_rst: bool = True,
    ) -> asyncio.Task[int]:
        """Schedule a mid-run TCP reset after ``delay_s`` seconds."""
        if delay_s < 0:
            raise ValueError("delay_s must be non-negative")

        async def _delayed() -> int:
            await asyncio.sleep(delay_s)
            return await self.inject_reset(send_rst=send_rst)

        task: asyncio.Task[int] = asyncio.create_task(_delayed())
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)
        return task

    async def start(self) -> tuple[str, int]:
        """Bind and start accepting TCP connections."""
        if self._server is not None:
            return self.bound_address

        self._server = await asyncio.start_server(
            self._on_client_connected,
            host=self.listen_host,
            port=self.listen_port,
            reuse_address=True,
        )
        sockets = self._server.sockets
        if sockets:
            sockname = sockets[0].getsockname()
            self._bound_host = str(sockname[0])
            self._bound_port = int(sockname[1])
        return self.bound_address

    async def stop(self) -> None:
        """Stop listening and cleanly close all active proxied sessions."""
        for task in list(self._aux_tasks):
            if not task.done():
                task.cancel()
        if self._aux_tasks:
            await asyncio.gather(*list(self._aux_tasks), return_exceptions=True)
            self._aux_tasks.clear()

        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

        for session in list(self._sessions.values()):
            session.reset(send_rst=False)
        self._sessions.clear()

        if self._session_tasks:
            for task in list(self._session_tasks):
                if not task.done():
                    task.cancel()
            await asyncio.gather(*list(self._session_tasks), return_exceptions=True)
            self._session_tasks.clear()
        self._stats.connections_active = 0

    async def __aenter__(self) -> LinkShaper:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    async def inject_reset(
        self,
        *,
        count: int | None = None,
        send_rst: bool = True,
        side: str = "both",
    ) -> int:
        """Abruptly drop active proxied TCP connections (sending TCP RST by default).

        Args:
            count: Optional max number of active connections to reset (None = all active).
            send_rst: When True (default), configures ``SO_LINGER(1, 0)`` so peers observe
                a genuine TCP reset (``ConnectionResetError`` / ``ECONNRESET``).
            side: Which side(s) receive the RST: ``"both"`` (default), ``"client"``, or ``"target"``.

        Returns:
            Number of active sessions that were reset.
        """
        targets = list(self._sessions.values())
        if count is not None:
            targets = targets[: max(0, int(count))]

        reset_count = 0
        for session in targets:
            if not session.closed:
                session.reset(send_rst=send_rst, side=side)
                reset_count += 1
        self._stats.resets_injected += reset_count
        # Yield once so cancelled pump tasks tear down promptly.
        await asyncio.sleep(0)
        return reset_count

    def _on_client_connected(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(self._handle_connection(client_reader, client_writer))
        self._session_tasks.add(task)
        task.add_done_callback(self._session_tasks.discard)

    def _sample_one_way_delay_s(self) -> float:
        if self.rtt_ms <= 0.0 and self.jitter_ms <= 0.0:
            return 0.0
        half_rtt = self.rtt_ms * 0.5
        if self.jitter_ms > 0.0:
            half_jitter = self.jitter_ms * 0.5
            delay_ms = half_rtt + self._rng.uniform(-half_jitter, half_jitter)
        else:
            delay_ms = half_rtt
        return max(0.0, delay_ms) / 1000.0

    def _serialization_delay_s(self, num_bytes: int) -> float:
        rate = self.rate_mbps
        if rate is None or rate <= 0.0 or num_bytes <= 0:
            return 0.0
        return (num_bytes * 8.0) / (rate * 1_000_000.0)

    def _effective_read_size(self) -> int:
        rate = self.rate_mbps
        if rate is None:
            return self.chunk_size
        # Cap chunk size to ~10ms worth of bytes at low rates so pacing stays smooth.
        ten_ms_bytes = int((rate * 1_000_000.0 / 8.0) * 0.01)
        return max(1024, min(self.chunk_size, ten_ms_bytes))

    async def _handle_connection(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        self._configure_socket(client_writer)
        try:
            target_reader, target_writer = await asyncio.wait_for(
                asyncio.open_connection(self.target_host, self.target_port),
                timeout=self.connect_timeout_s,
            )
        except Exception:
            _close_gracefully(client_writer)
            return

        self._configure_socket(target_writer)
        session_id = self._next_session_id
        self._next_session_id += 1
        session = _ProxySession(
            session_id=session_id,
            client_reader=client_reader,
            client_writer=client_writer,
            target_reader=target_reader,
            target_writer=target_writer,
        )
        self._sessions[session_id] = session
        self._stats.connections_total += 1
        self._stats.connections_active += 1

        up_task = asyncio.create_task(
            self._pump_direction(session, client_reader, target_writer, client_to_target=True)
        )
        down_task = asyncio.create_task(
            self._pump_direction(session, target_reader, client_writer, client_to_target=False)
        )
        session.tasks = [up_task, down_task]

        try:
            await asyncio.gather(up_task, down_task, return_exceptions=True)
        finally:
            self._sessions.pop(session_id, None)
            self._stats.connections_active = max(0, self._stats.connections_active - 1)
            if not session.closed:
                session.closed = True
                _close_gracefully(client_writer)
                _close_gracefully(target_writer)

    @staticmethod
    def _configure_socket(writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

    async def _pump_direction(
        self,
        session: _ProxySession,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        client_to_target: bool,
    ) -> None:
        # Use time.perf_counter() rather than loop.time() so Windows' 15.6ms
        # GetTickCount64 monotonic clock cannot cause chunks to skip propagation delay.
        queue: asyncio.Queue[tuple[float, bytes] | None] = asyncio.Queue(
            maxsize=self.queue_chunks
        )

        async def _reader_stage() -> None:
            next_serialize_at = time.perf_counter()
            prev_deliver_at = 0.0
            try:
                while not session.closed:
                    data = await reader.read(self._effective_read_size())
                    if not data:
                        break

                    if client_to_target:
                        self._stats.bytes_client_to_target += len(data)
                    else:
                        self._stats.bytes_target_to_client += len(data)

                    # Trigger armed byte-threshold reset if configured.
                    if (
                        self._byte_reset_threshold is not None
                        and not self._byte_reset_fired
                        and self._stats.total_bytes >= self._byte_reset_threshold
                    ):
                        if self._byte_reset_once:
                            self._byte_reset_fired = True
                        session.reset(send_rst=self._byte_reset_send_rst, side="both")
                        self._stats.resets_injected += 1
                        return

                    now = time.perf_counter()
                    serial_s = self._serialization_delay_s(len(data))
                    if serial_s > 0.0:
                        next_serialize_at = max(now, next_serialize_at) + serial_s
                        while not session.closed:
                            rem = next_serialize_at - time.perf_counter()
                            if rem <= 0.0002:
                                break
                            await asyncio.sleep(rem)
                        now = time.perf_counter()

                    prop_s = self._sample_one_way_delay_s()
                    # Monotonic delivery timestamp preserves strict TCP FIFO byte ordering.
                    deliver_at = max(prev_deliver_at, now + prop_s) if prop_s > 0.0 else 0.0
                    prev_deliver_at = deliver_at
                    await queue.put((deliver_at, data))
            except (asyncio.CancelledError, ConnectionError, OSError):
                pass
            finally:
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

        async def _writer_stage() -> None:
            try:
                while not session.closed:
                    item = await queue.get()
                    if item is None:
                        break
                    deliver_at, data = item
                    if deliver_at > 0.0:
                        while not session.closed:
                            wait_s = deliver_at - time.perf_counter()
                            if wait_s <= 0.0002:
                                break
                            await asyncio.sleep(wait_s)
                    if session.closed:
                        break
                    writer.write(data)
                    await writer.drain()
                if not session.closed and writer.can_write_eof():
                    try:
                        writer.write_eof()
                    except OSError:
                        pass
            except (asyncio.CancelledError, ConnectionError, OSError):
                pass

        r_task = asyncio.create_task(_reader_stage())
        w_task = asyncio.create_task(_writer_stage())
        try:
            await asyncio.gather(r_task, w_task, return_exceptions=True)
        finally:
            for sub in (r_task, w_task):
                if not sub.done():
                    sub.cancel()


class _ControlServer:
    """Tiny zero-dependency HTTP control server for remote reset/stats in docker-compose."""

    def __init__(self, shapers: list[LinkShaper], host: str = "0.0.0.0", port: int = 29599) -> None:
        self._shapers = shapers
        self._host = host
        self._port = port
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle, host=self._host, port=self._port, reuse_address=True
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            header_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            _close_gracefully(writer)
            return

        first_line = header_bytes.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        parts = first_line.split()
        method = parts[0].upper() if len(parts) >= 1 else "GET"
        path = parts[1] if len(parts) >= 2 else "/"

        content_len = 0
        for line in header_bytes.split(b"\r\n")[1:]:
            if line.lower().startswith(b"content-length:"):
                try:
                    content_len = int(line.split(b":", 1)[1].strip())
                except ValueError:
                    content_len = 0

        body = b""
        if content_len > 0:
            try:
                body = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0)
            except Exception:
                body = b""

        status = "200 OK"
        payload: dict[str, object]
        if method == "GET" and path in ("/health", "/stats"):
            payload = {
                "ok": True,
                "shapers": [
                    {
                        "name": s.name,
                        "listen": f"{s.bound_host}:{s.bound_port}",
                        "target": f"{s.target_host}:{s.target_port}",
                        "rtt_ms": s.rtt_ms,
                        "jitter_ms": s.jitter_ms,
                        "rate_mbps": s.rate_mbps,
                        "stats": s.stats.to_dict(),
                    }
                    for s in self._shapers
                ],
            }
        elif method == "POST" and path == "/reset":
            total_reset = 0
            for s in self._shapers:
                total_reset += await s.inject_reset(send_rst=True)
            payload = {"ok": True, "resets_injected": total_reset}
        elif method == "POST" and path == "/profile":
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
                for s in self._shapers:
                    s.update_profile(
                        preset=data.get("preset"),
                        rtt_ms=data.get("rtt_ms"),
                        jitter_ms=data.get("jitter_ms"),
                        rate_mbps=data.get("rate_mbps"),
                    )
                payload = {"ok": True}
            except Exception as exc:
                status = "400 Bad Request"
                payload = {"ok": False, "error": str(exc)}
        else:
            status = "404 Not Found"
            payload = {"ok": False, "error": f"Unknown route {method} {path}"}

        raw = json.dumps(payload).encode("utf-8")
        resp = (
            f"HTTP/1.1 {status}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii") + raw
        try:
            writer.write(resp)
            await writer.drain()
        except OSError:
            pass
        finally:
            _close_gracefully(writer)


def _parse_host_port(spec: str) -> tuple[str, int]:
    if ":" not in spec:
        raise ValueError(f"Expected HOST:PORT, got {spec!r}")
    host, port_str = spec.rsplit(":", 1)
    host = host.strip("[]") or "127.0.0.1"
    return host, int(port_str)


def _parse_forward(spec: str) -> tuple[str, int, str, int]:
    if "=" not in spec:
        raise ValueError(f"Expected LISTEN_HOST:PORT=TARGET_HOST:PORT, got {spec!r}")
    listen_part, target_part = spec.split("=", 1)
    l_host, l_port = _parse_host_port(listen_part)
    t_host, t_port = _parse_host_port(target_part)
    return l_host, l_port, t_host, t_port


def _env_float(name: str) -> float | None:
    val = os.environ.get(name, "").strip()
    if not val:
        return None
    return float(val)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="link_shaper",
        description=(
            "Pure-Python asyncio userspace TCP network-fault simulator "
            "(DIRECT_ETHERNET / ROUTER_LAN / WIFI + TCP RST injection)."
        ),
    )
    parser.add_argument(
        "--listen",
        help="Single proxy listen address as HOST:PORT (paired with --target).",
    )
    parser.add_argument(
        "--target",
        help="Single proxy upstream target as HOST:PORT (paired with --listen).",
    )
    parser.add_argument(
        "--forward",
        action="append",
        default=[],
        help="Multi-port mapping LISTEN_HOST:PORT=TARGET_HOST:PORT (repeatable).",
    )
    parser.add_argument(
        "--preset",
        default=os.environ.get("OFLO_LINK_PRESET", ""),
        help="Link profile preset: DIRECT_ETHERNET, ROUTER_LAN, or WIFI.",
    )
    parser.add_argument("--rtt-ms", type=float, default=_env_float("OFLO_RTT_MS"))
    parser.add_argument("--jitter-ms", type=float, default=_env_float("OFLO_JITTER_MS"))
    parser.add_argument("--rate-mbps", type=float, default=_env_float("OFLO_RATE_MBPS"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--inject-reset-after-sec",
        type=float,
        default=None,
        help="Optionally inject a TCP RST across all active sessions after N seconds.",
    )
    parser.add_argument(
        "--inject-reset-after-bytes",
        type=int,
        default=None,
        help="Optionally inject a TCP RST once N bytes pass through a shaper.",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=0,
        help="Optional HTTP control port (GET /stats, POST /reset, POST /profile).",
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    mappings: list[tuple[str, int, str, int]] = []
    for item in args.forward:
        mappings.append(_parse_forward(item))
    if args.listen or args.target:
        if not (args.listen and args.target):
            raise ValueError("--listen and --target must be supplied together")
        l_host, l_port = _parse_host_port(args.listen)
        t_host, t_port = _parse_host_port(args.target)
        mappings.append((l_host, l_port, t_host, t_port))
    if not mappings:
        raise ValueError("Specify --listen/--target or at least one --forward mapping")

    preset_arg: str | None = args.preset.strip() or None
    shapers: list[LinkShaper] = []
    for idx, (l_host, l_port, t_host, t_port) in enumerate(mappings):
        shaper = LinkShaper(
            listen_host=l_host,
            listen_port=l_port,
            target_host=t_host,
            target_port=t_port,
            rtt_ms=args.rtt_ms,
            jitter_ms=args.jitter_ms,
            rate_mbps=args.rate_mbps,
            preset=preset_arg,
            seed=(args.seed + idx) if args.seed is not None else None,
            name=f"shaper-{idx}-{l_port}",
        )
        if args.inject_reset_after_bytes:
            shaper.arm_reset_after_bytes(args.inject_reset_after_bytes)
        shapers.append(shaper)

    control: _ControlServer | None = None
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        for s in shapers:
            host, port = await s.start()
            print(
                f"[link_shaper] {s.name} listening on {host}:{port} -> "
                f"{s.target_host}:{s.target_port} "
                f"(rtt={s.rtt_ms:.2f}ms jitter={s.jitter_ms:.2f}ms rate={s.rate_mbps}Mbps)",
                flush=True,
            )
            if args.inject_reset_after_sec is not None:
                s.arm_reset_after_seconds(args.inject_reset_after_sec)

        if args.control_port > 0:
            control = _ControlServer(shapers, host="0.0.0.0", port=args.control_port)
            await control.start()
            print(f"[link_shaper] control API listening on 0.0.0.0:{args.control_port}", flush=True)

        await stop_event.wait()
    except asyncio.CancelledError:
        pass
    finally:
        if control is not None:
            await control.stop()
        for s in shapers:
            await s.stop()
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
