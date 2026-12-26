"""Fixed-port NAT-safe binary TCP tensor transport (OFT1) with Wi-Fi replay recovery."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

from oflo_train import DEFAULT_DATA_PORT
from oflo_train.schemas import WireCodec
from oflo_train.security import (
    HANDSHAKE_SIZE,
    ROLE_CLIENT,
    ROLE_SERVER,
    HandshakeAuthError,
    build_tcp_handshake,
    validate_token_format,
    verify_tcp_handshake,
)
from oflo_train.transport.base import (
    CODEC_TO_ID,
    ChannelType,
    PinnedBufferPool,
    ReduceOp,
    TensorTransport,
    decode_tensor,
    encode_tensor,
)

try:
    import crc32c as _crc32c_ext
except ImportError:  # pragma: no cover - pure-Python Castagnoli fallback
    _crc32c_ext = None

FRAME_MAGIC = b"OFT1"
FRAME_HEADER_SIZE = 40
FRAME_HEADER_NO_CRC_STRUCT = struct.Struct("!4sBBHQQIII")  # 36 bytes
FRAME_HEADER_STRUCT = struct.Struct("!4sBBHQQIIII")  # 40 bytes

MSG_TENSOR_CHUNK = 1
MSG_ACK = 2
MSG_SCALAR_REQ = 3
MSG_SCALAR_RESP = 4
MSG_ABORT_STEP = 5
MSG_REPLAY_REQ = 6
MSG_PING = 7

CHANNEL_TO_ID: dict[str, int] = {"FWD": 0, "BWD": 1, "COLL": 2, "CTRL": 3}
ID_TO_CHANNEL: dict[int, str] = {v: k for k, v in CHANNEL_TO_ID.items()}

FLAG_LAST_CHUNK = 0x0010
HANDSHAKE_FLAG_PROBE_ONLY = 0x0001

DEFAULT_CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MiB
DEFAULT_REPLAY_RING_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_REPLAY_RING_MIN_FRAMES = 4


def _make_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78  # Reflected Castagnoli polynomial (RFC 3720 / iSCSI)
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def compute_crc32c(data: bytes | memoryview) -> int:
    """Compute Castagnoli CRC32C checksum (RFC 3720)."""
    if _crc32c_ext is not None:
        return int(_crc32c_ext.crc32c(data)) & 0xFFFFFFFF
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


class TransportError(RuntimeError):
    """Base error raised by NatTcpTransport."""


class FrameCorruptionError(TransportError):
    """Raised when an OFT1 header magic or CRC32C check fails."""


class StaleStepError(TransportError):
    """Raised when attempting to receive a fenced or aborted training step."""


class StepAbortedError(TransportError):
    """Raised when the current step was aborted by a peer (e.g. coordinated OOM recovery)."""


@dataclass(frozen=True)
class FrameHeader:
    """Decoded 40-byte OFT1 binary frame header."""

    msg_type: int
    channel: int
    flags: int
    seq_id: int
    step_id: int
    microbatch_id: int
    chunk_index: int
    total_chunks: int
    payload_len: int
    hdr_crc32c: int


def pack_frame_header(
    *,
    msg_type: int,
    channel: int,
    flags: int,
    seq_id: int,
    step_id: int,
    microbatch_id: int,
    chunk_index: int,
    total_chunks: int,
    payload_len: int,
) -> bytes:
    """Pack a 40-byte OFT1 header including Castagnoli hdr_crc32c."""
    if not (0 <= chunk_index <= 0xFFFF and 0 <= total_chunks <= 0xFFFF):
        raise ValueError(f"Chunk index/total out of uint16 range: {chunk_index}/{total_chunks}")
    chunk_packed = ((total_chunks & 0xFFFF) << 16) | (chunk_index & 0xFFFF)
    body36 = FRAME_HEADER_NO_CRC_STRUCT.pack(
        FRAME_MAGIC,
        msg_type & 0xFF,
        channel & 0xFF,
        flags & 0xFFFF,
        seq_id & 0xFFFFFFFFFFFFFFFF,
        step_id & 0xFFFFFFFFFFFFFFFF,
        microbatch_id & 0xFFFFFFFF,
        chunk_packed,
        payload_len & 0xFFFFFFFF,
    )
    crc = compute_crc32c(body36)
    hdr = body36 + struct.pack("!I", crc)
    assert len(hdr) == FRAME_HEADER_SIZE
    return hdr


def unpack_frame_header(raw: bytes) -> FrameHeader:
    """Unpack and CRC32C-verify a 40-byte OFT1 header."""
    if len(raw) != FRAME_HEADER_SIZE:
        raise FrameCorruptionError(f"Expected {FRAME_HEADER_SIZE}-byte OFT1 header, got {len(raw)}.")
    (
        magic,
        msg_type,
        channel,
        flags,
        seq_id,
        step_id,
        microbatch_id,
        chunk_packed,
        payload_len,
        hdr_crc32c,
    ) = FRAME_HEADER_STRUCT.unpack(raw)
    if magic != FRAME_MAGIC:
        raise FrameCorruptionError(f"Invalid OFT1 magic: {magic!r}")
    expected_crc = compute_crc32c(raw[:36])
    if hdr_crc32c != expected_crc:
        raise FrameCorruptionError(
            f"OFT1 header CRC32C mismatch: got 0x{hdr_crc32c:08x}, expected 0x{expected_crc:08x}."
        )
    total_chunks = (chunk_packed >> 16) & 0xFFFF
    chunk_index = chunk_packed & 0xFFFF
    return FrameHeader(
        msg_type=msg_type,
        channel=channel,
        flags=flags,
        seq_id=seq_id,
        step_id=step_id,
        microbatch_id=microbatch_id,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        payload_len=payload_len,
        hdr_crc32c=hdr_crc32c,
    )


class ReplayRingBuffer:
    """Bounded FIFO replay ring preserving >= min_frames / <= max_bytes of unacked frames."""

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_REPLAY_RING_MAX_BYTES,
        min_frames: int = DEFAULT_REPLAY_RING_MIN_FRAMES,
    ) -> None:
        self._max_bytes = max(65536, int(max_bytes))
        self._min_frames = max(2, int(min_frames))
        self._entries: deque[tuple[int, bytes]] = deque()
        self._total_bytes = 0

    def append(self, seq_id: int, raw_frame: bytes) -> None:
        self._entries.append((seq_id, raw_frame))
        self._total_bytes += len(raw_frame)
        while self._total_bytes > self._max_bytes and len(self._entries) > self._min_frames:
            _, evicted = self._entries.popleft()
            self._total_bytes -= len(evicted)

    def ack_up_to(self, seq_id: int) -> int:
        removed = 0
        while self._entries and self._entries[0][0] <= seq_id:
            _, evicted = self._entries.popleft()
            self._total_bytes -= len(evicted)
            removed += 1
        return removed

    def frames_after(self, seq_id: int) -> list[tuple[int, bytes]]:
        return [(s, data) for s, data in self._entries if s > seq_id]

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        chunk = sock.recv(nbytes - received)
        if not chunk:
            raise ConnectionResetError(f"Socket closed after {received}/{nbytes} bytes.")
        view[received : received + len(chunk)] = chunk
        received += len(chunk)
    return bytes(buf)


def _send_all(sock: socket.socket, data: bytes | memoryview) -> None:
    sock.sendall(data)


def _configure_tcp_socket(sock: socket.socket, *, timeout: float | None = 30.0) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 4 * 1024 * 1024)
        except OSError:
            pass
    sock.settimeout(timeout)


def _pack_tensor_envelope(tag: str, meta: bytes, payload: bytes) -> bytes:
    tag_bytes = tag.encode("utf-8")
    if len(tag_bytes) > 0xFFFF:
        raise ValueError("Tensor tag too long (>65535 bytes).")
    return struct.pack("!HI", len(tag_bytes), len(meta)) + tag_bytes + meta + payload


def _unpack_tensor_envelope(envelope: bytes) -> tuple[str, bytes, bytes]:
    tag_len, meta_len = struct.unpack_from("!HI", envelope, 0)
    off = 6
    tag = envelope[off : off + tag_len].decode("utf-8")
    off += tag_len
    meta = envelope[off : off + meta_len]
    off += meta_len
    payload = envelope[off:]
    return tag, meta, payload


@dataclass
class _PeerState:
    peer_rank: int
    dial_addr: tuple[str, int] | None
    replay_ring: ReplayRingBuffer
    tensor_send_lock: threading.Lock = field(default_factory=threading.Lock)
    write_lock: threading.Lock = field(default_factory=threading.Lock)
    conn_cond: threading.Condition = field(default_factory=threading.Condition)
    sock: socket.socket | None = None
    reader_thread: threading.Thread | None = None
    next_send_seq: int = 1
    last_recv_seq: int = 0
    connected_once: bool = False
    resets_recovered: int = 0
    chunks_in_flight: dict[tuple[int, int, int], list[bytes | None]] = field(default_factory=dict)
    reconnecting: bool = False


class NatTcpTransport(TensorTransport):
    """Fixed-port NAT-safe binary TCP transport with HMAC auth, chunking, fencing, and replay."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        token: str,
        bind_host: str = "0.0.0.0",
        data_port: int = DEFAULT_DATA_PORT,
        listen: bool | None = None,
        peer_endpoints: dict[int, tuple[str, int]] | None = None,
        fwd_codec: WireCodec = "bf16_raw",
        bwd_codec: WireCodec = "bf16_raw",
        coll_codec: WireCodec = "int8_zstd",
        chunk_size_bytes: int = DEFAULT_CHUNK_SIZE_BYTES,
        replay_ring_max_bytes: int = DEFAULT_REPLAY_RING_MAX_BYTES,
        replay_ring_min_frames: int | None = None,
        connect_timeout_sec: float = 30.0,
        reconnect_timeout_sec: float = 30.0,
        buffer_pool: PinnedBufferPool | None = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")
        self._rank = rank
        self._world_size = world_size
        self._token = validate_token_format(token)
        self._bind_host = bind_host
        self._requested_port = int(data_port)
        self._peer_endpoints: dict[int, tuple[str, int]] = dict(peer_endpoints or {})
        self._fwd_codec: WireCodec = fwd_codec
        self._bwd_codec: WireCodec = bwd_codec
        self._coll_codec: WireCodec = coll_codec
        self._chunk_size = max(1024, int(chunk_size_bytes))
        self._replay_max_bytes = max(65536, int(replay_ring_max_bytes))
        self._replay_min_frames = max(
            4,
            2 * world_size if replay_ring_min_frames is None else int(replay_ring_min_frames),
        )
        self._connect_timeout = float(connect_timeout_sec)
        self._reconnect_timeout = float(reconnect_timeout_sec)
        self._buffer_pool = buffer_pool or PinnedBufferPool()

        self._closed = False
        self._close_event = threading.Event()
        self._peers_lock = threading.RLock()
        self._peers: dict[int, _PeerState] = {}

        # Step fencing & coordinated OOM abort state.
        self._fence_lock = threading.RLock()
        self._min_step_id = 0
        self._aborted_steps: set[int] = set()
        self._stale_frames_dropped = 0

        # Inbound completed tensor queue keyed by (src_rank, step_id, microbatch_id, channel, tag).
        self._recv_cond = threading.Condition()
        self._completed_tensors: dict[tuple[int, int, int, str, str], deque[tuple[bytes, bytes]]] = {}

        # Scalar FP64 allreduce coordination.
        self._scalar_cond = threading.Condition()
        self._scalar_requests: dict[tuple[int, str], dict[int, float]] = {}
        self._scalar_responses: dict[tuple[int, str], float] = {}

        # Per-CUDA-device dedicated async communication streams.
        self._comm_streams: dict[int, Any] = {}
        self._comm_stream_lock = threading.Lock()

        # By default rank 0 listens so workers need zero inbound firewall ports on N=2 / DiLoCo.
        self._should_listen = (rank == 0) if listen is None else bool(listen)
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._bound_port = self._requested_port

        for peer_rank in range(world_size):
            if peer_rank == rank:
                continue
            dial_addr = self._peer_endpoints.get(peer_rank)
            if not self._should_listen and dial_addr is None:
                continue
            self._peers[peer_rank] = _PeerState(
                peer_rank=peer_rank,
                dial_addr=dial_addr,
                replay_ring=ReplayRingBuffer(
                    max_bytes=self._replay_max_bytes,
                    min_frames=self._replay_min_frames,
                ),
            )

        if self._should_listen:
            self._start_listener()

        # Proactively dial peers for which we hold an outbound address (e.g. worker -> coordinator).
        for peer_rank, peer in self._peers.items():
            if peer.dial_addr is not None and not self._should_expect_inbound(peer_rank):
                self._start_dial_loop(peer)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def stale_frames_dropped(self) -> int:
        with self._fence_lock:
            return self._stale_frames_dropped

    @property
    def total_resets_recovered(self) -> int:
        with self._peers_lock:
            return sum(p.resets_recovered for p in self._peers.values())

    def _should_expect_inbound(self, peer_rank: int) -> bool:
        """Determine tie-breaking when both sides listen: lower rank listens, higher dials."""
        if not self._should_listen:
            return False
        if peer_rank not in self._peer_endpoints:
            return True
        return self._rank < peer_rank

    def _start_listener(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._bind_host, self._requested_port))
        srv.listen(max(16, self._world_size * 4))
        srv.settimeout(0.5)
        self._server_sock = srv
        self._bound_port = int(srv.getsockname()[1])
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"oflo-tcp-accept-r{self._rank}",
            daemon=True,
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._close_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_inbound_connection,
                args=(conn,),
                name=f"oflo-tcp-hs-r{self._rank}",
                daemon=True,
            ).start()

    def _handle_inbound_connection(self, conn: socket.socket) -> None:
        _configure_tcp_socket(conn, timeout=15.0)
        try:
            client_pkt = _recv_exact(conn, HANDSHAKE_SIZE)
            payload = verify_tcp_handshake(
                self._token,
                client_pkt,
                expected_role=ROLE_CLIENT,
            )
            peer_rank = payload.peer_rank
            if payload.flags & HANDSHAKE_FLAG_PROBE_ONLY:
                server_pkt = build_tcp_handshake(
                    self._token,
                    role=ROLE_SERVER,
                    peer_rank=self._rank,
                    flags=HANDSHAKE_FLAG_PROBE_ONLY,
                    challenge_nonce=payload.nonce,
                )
                _send_all(conn, server_pkt)
                try:
                    conn.close()
                except OSError:
                    pass
                return
            if peer_rank == self._rank or peer_rank not in self._peers:
                raise HandshakeAuthError(f"Unknown peer rank {peer_rank}.")

            server_pkt = build_tcp_handshake(
                self._token,
                role=ROLE_SERVER,
                peer_rank=self._rank,
                challenge_nonce=payload.nonce,
            )
            _send_all(conn, server_pkt)
            peer = self._peers[peer_rank]
            self._complete_post_handshake(peer, conn)
        except Exception:
            try:
                conn.close()
            except OSError:
                pass

    def _start_dial_loop(self, peer: _PeerState) -> None:
        with peer.conn_cond:
            if peer.reconnecting or self._closed:
                return
            peer.reconnecting = True
        threading.Thread(
            target=self._dial_peer_until_connected,
            args=(peer,),
            name=f"oflo-tcp-dial-r{self._rank}-to-r{peer.peer_rank}",
            daemon=True,
        ).start()

    def _dial_peer_until_connected(self, peer: _PeerState) -> None:
        assert peer.dial_addr is not None
        backoff = 0.05
        deadline = time.monotonic() + max(self._connect_timeout, self._reconnect_timeout)
        try:
            while not self._close_event.is_set():
                sock: socket.socket | None = None
                try:
                    sock = socket.create_connection(peer.dial_addr, timeout=5.0)
                    _configure_tcp_socket(sock, timeout=15.0)
                    client_pkt = build_tcp_handshake(
                        self._token,
                        role=ROLE_CLIENT,
                        peer_rank=self._rank,
                    )
                    client_nonce = client_pkt[16:32]
                    _send_all(sock, client_pkt)
                    server_pkt = _recv_exact(sock, HANDSHAKE_SIZE)
                    srv_payload = verify_tcp_handshake(
                        self._token,
                        server_pkt,
                        expected_role=ROLE_SERVER,
                        challenge_nonce=client_nonce,
                    )
                    if srv_payload.peer_rank != peer.peer_rank:
                        raise HandshakeAuthError(
                            f"Peer rank mismatch: expected {peer.peer_rank}, got {srv_payload.peer_rank}."
                        )
                    self._complete_post_handshake(peer, sock)
                    return
                except HandshakeAuthError:
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                    # Auth failure is terminal; do not hammer peer.
                    return
                except OSError:
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                    if time.monotonic() > deadline:
                        return
                    self._close_event.wait(backoff)
                    backoff = min(1.0, backoff * 2.0)
        finally:
            with peer.conn_cond:
                peer.reconnecting = False
                peer.conn_cond.notify_all()

    def _complete_post_handshake(self, peer: _PeerState, conn: socket.socket) -> None:
        """Exchange REPLAY_REQ, flush unacked frames under write_lock, then start reader."""
        with peer.write_lock:
            my_replay_hdr = pack_frame_header(
                msg_type=MSG_REPLAY_REQ,
                channel=CHANNEL_TO_ID["CTRL"],
                flags=0,
                seq_id=peer.last_recv_seq,
                step_id=0,
                microbatch_id=0,
                chunk_index=0,
                total_chunks=0,
                payload_len=0,
            )
            _send_all(conn, my_replay_hdr)
            peer_replay_hdr = unpack_frame_header(_recv_exact(conn, FRAME_HEADER_SIZE))
            if peer_replay_hdr.msg_type != MSG_REPLAY_REQ:
                raise FrameCorruptionError(
                    f"Expected MSG_REPLAY_REQ after handshake, got type={peer_replay_hdr.msg_type}."
                )
            peer_ack_seq = peer_replay_hdr.seq_id
            peer.replay_ring.ack_up_to(peer_ack_seq)

            # Flush any unacknowledged frames before releasing write_lock so ordering is exact.
            for _seq, raw_frame in peer.replay_ring.frames_after(peer_ack_seq):
                _send_all(conn, raw_frame)

            conn.settimeout(None)
            old_sock = peer.sock
            if peer.connected_once:
                peer.resets_recovered += 1
            peer.connected_once = True
            peer.sock = conn
            if old_sock is not None and old_sock is not conn:
                try:
                    old_sock.close()
                except OSError:
                    pass

            reader = threading.Thread(
                target=self._peer_read_loop,
                args=(peer, conn),
                name=f"oflo-tcp-read-r{self._rank}-from-r{peer.peer_rank}",
                daemon=True,
            )
            peer.reader_thread = reader
            reader.start()

        with peer.conn_cond:
            peer.conn_cond.notify_all()

    def _peer_read_loop(self, peer: _PeerState, conn: socket.socket) -> None:
        try:
            while not self._close_event.is_set():
                hdr_bytes = _recv_exact(conn, FRAME_HEADER_SIZE)
                hdr = unpack_frame_header(hdr_bytes)
                payload = _recv_exact(conn, hdr.payload_len) if hdr.payload_len > 0 else b""
                self._dispatch_inbound_frame(peer, conn, hdr, payload)
        except (OSError, FrameCorruptionError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            trigger_redial = False
            with peer.write_lock:
                if peer.sock is conn:
                    peer.sock = None
                    if (
                        not self._close_event.is_set()
                        and peer.dial_addr is not None
                        and not self._should_expect_inbound(peer.peer_rank)
                    ):
                        trigger_redial = True
            with peer.conn_cond:
                peer.conn_cond.notify_all()
            if trigger_redial:
                self._start_dial_loop(peer)

    def _send_ack(self, peer: _PeerState, conn: socket.socket, ack_seq: int) -> None:
        ack_hdr = pack_frame_header(
            msg_type=MSG_ACK,
            channel=CHANNEL_TO_ID["CTRL"],
            flags=0,
            seq_id=ack_seq,
            step_id=0,
            microbatch_id=0,
            chunk_index=0,
            total_chunks=0,
            payload_len=0,
        )
        with peer.write_lock:
            if peer.sock is conn:
                try:
                    _send_all(conn, ack_hdr)
                except OSError:
                    pass

    def _dispatch_inbound_frame(
        self,
        peer: _PeerState,
        conn: socket.socket,
        hdr: FrameHeader,
        payload: bytes,
    ) -> None:
        if hdr.msg_type == MSG_ACK:
            with peer.write_lock:
                peer.replay_ring.ack_up_to(hdr.seq_id)
            return

        if hdr.msg_type == MSG_PING:
            return

        # Deduplicate reliable sequenced frames (replay safety).
        if hdr.seq_id > 0:
            if hdr.seq_id <= peer.last_recv_seq:
                return
            peer.last_recv_seq = hdr.seq_id

        if hdr.msg_type == MSG_ABORT_STEP:
            with self._fence_lock:
                self._aborted_steps.add(hdr.step_id)
            with self._recv_cond:
                self._recv_cond.notify_all()
            self._send_ack(peer, conn, peer.last_recv_seq)
            return

        if hdr.msg_type == MSG_SCALAR_REQ:
            (val,) = struct.unpack_from("!d", payload, 0)
            tag = payload[8:].decode("utf-8")
            with self._scalar_cond:
                bucket = self._scalar_requests.setdefault((hdr.step_id, tag), {})
                bucket[peer.peer_rank] = float(val)
                self._scalar_cond.notify_all()
            self._send_ack(peer, conn, peer.last_recv_seq)
            return

        if hdr.msg_type == MSG_SCALAR_RESP:
            (val,) = struct.unpack_from("!d", payload, 0)
            tag = payload[8:].decode("utf-8")
            with self._scalar_cond:
                self._scalar_responses[(hdr.step_id, tag)] = float(val)
                self._scalar_cond.notify_all()
            self._send_ack(peer, conn, peer.last_recv_seq)
            return

        if hdr.msg_type == MSG_TENSOR_CHUNK:
            # Step fencing: drop frames older than current active step fence.
            with self._fence_lock:
                if hdr.step_id < self._min_step_id or hdr.step_id in self._aborted_steps:
                    self._stale_frames_dropped += 1
                    self._send_ack(peer, conn, peer.last_recv_seq)
                    return

            key = (hdr.channel, hdr.step_id, hdr.microbatch_id)
            total = max(1, hdr.total_chunks)
            chunks = peer.chunks_in_flight.get(key)
            if chunks is None or len(chunks) != total or hdr.chunk_index == 0:
                chunks = [None] * total
                peer.chunks_in_flight[key] = chunks
            if 0 <= hdr.chunk_index < total:
                chunks[hdr.chunk_index] = payload

            if (hdr.chunk_index + 1) % 4 == 0 and hdr.chunk_index != total - 1:
                self._send_ack(peer, conn, peer.last_recv_seq)

            if all(c is not None for c in chunks):
                peer.chunks_in_flight.pop(key, None)
                envelope = b"".join(chunks)  # type: ignore[arg-type]
                tag, meta, tensor_payload = _unpack_tensor_envelope(envelope)
                ch_name = ID_TO_CHANNEL.get(hdr.channel, "FWD")
                q_key = (peer.peer_rank, hdr.step_id, hdr.microbatch_id, ch_name, tag)
                with self._recv_cond:
                    self._completed_tensors.setdefault(q_key, deque()).append((meta, tensor_payload))
                    self._recv_cond.notify_all()
                self._send_ack(peer, conn, peer.last_recv_seq)

    def wait_until_connected(
        self,
        timeout_sec: float | None = None,
        *,
        peer_ranks: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """Block until expected peers have completed authenticated TCP handshakes."""
        deadline = time.monotonic() + (
            self._connect_timeout if timeout_sec is None else float(timeout_sec)
        )
        targets = (
            [self._peers[r] for r in peer_ranks]
            if peer_ranks is not None
            else list(self._peers.values())
        )
        for peer in targets:
            with peer.conn_cond:
                while peer.sock is None and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for authenticated TCP link between rank {self._rank} "
                            f"and rank {peer.peer_rank} on port {self._bound_port}."
                        )
                    peer.conn_cond.wait(timeout=min(0.25, remaining))

    def _enqueue_and_send_frame(
        self,
        peer: _PeerState,
        *,
        msg_type: int,
        channel: int,
        flags: int,
        step_id: int,
        microbatch_id: int,
        chunk_index: int,
        total_chunks: int,
        payload: bytes,
    ) -> None:
        """Assign monotonic seq_id, record in replay ring, and transmit with Wi-Fi reconnect retry."""
        deadline = time.monotonic() + self._reconnect_timeout
        with peer.write_lock:
            seq_id = peer.next_send_seq
            peer.next_send_seq += 1
            hdr = pack_frame_header(
                msg_type=msg_type,
                channel=channel,
                flags=flags,
                seq_id=seq_id,
                step_id=step_id,
                microbatch_id=microbatch_id,
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                payload_len=len(payload),
            )
            raw_frame = hdr + payload
            peer.replay_ring.append(seq_id, raw_frame)

            sock = peer.sock
            if sock is not None:
                try:
                    _send_all(sock, raw_frame)
                    return
                except OSError:
                    try:
                        sock.close()
                    except OSError:
                        pass
                    if peer.sock is sock:
                        peer.sock = None

        # Socket was down or reset mid-send: trigger redial (if dialer) and wait for reconnect;
        # _complete_post_handshake will automatically replay `raw_frame` from `peer.replay_ring`!
        if peer.dial_addr is not None and not self._should_expect_inbound(peer.peer_rank):
            self._start_dial_loop(peer)

        with peer.conn_cond:
            while peer.sock is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError(
                        f"Reconnect timeout sending seq={seq_id} from rank {self._rank} to rank {peer.peer_rank}."
                    )
                peer.conn_cond.wait(timeout=min(0.25, remaining))
        if self._closed:
            raise TransportError("Transport closed during send.")

    def _get_comm_stream(self, device_index: int) -> Any | None:
        if not torch.cuda.is_available():
            return None
        with self._comm_stream_lock:
            stream = self._comm_streams.get(device_index)
            if stream is None:
                stream = torch.cuda.Stream(device=torch.device("cuda", device_index))
                self._comm_streams[device_index] = stream
            return stream

    def _copy_to_host_async(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type == "cuda" and torch.cuda.is_available():
            dev_idx = tensor.device.index or 0
            comm_stream = self._get_comm_stream(dev_idx)
            assert comm_stream is not None
            compute_stream = torch.cuda.current_stream(tensor.device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(compute_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ready_evt)
                contig = tensor.detach().contiguous()
                host_t = torch.empty(contig.shape, dtype=contig.dtype, pin_memory=True)
                host_t.copy_(contig, non_blocking=True)
                done_evt = torch.cuda.Event()
                done_evt.record(comm_stream)
            done_evt.synchronize()
            return host_t
        return tensor.detach().contiguous().cpu()

    def _copy_to_device_async(self, tensor_cpu: torch.Tensor, target_device: torch.device) -> torch.Tensor:
        if target_device.type == "cuda" and torch.cuda.is_available():
            dev_idx = target_device.index or 0
            comm_stream = self._get_comm_stream(dev_idx)
            assert comm_stream is not None
            pinned = tensor_cpu.pin_memory() if not tensor_cpu.is_pinned() else tensor_cpu
            with torch.cuda.stream(comm_stream):
                gpu_t = pinned.to(target_device, non_blocking=True)
                h2d_evt = torch.cuda.Event()
                h2d_evt.record(comm_stream)
            compute_stream = torch.cuda.current_stream(target_device)
            compute_stream.wait_event(h2d_evt)
            gpu_t.record_stream(compute_stream)
            return gpu_t
        return tensor_cpu.to(device=target_device)

    def _default_codec_for_channel(self, channel: ChannelType) -> WireCodec:
        if channel == "FWD":
            return self._fwd_codec
        if channel == "BWD":
            return self._bwd_codec
        return self._coll_codec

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
        if self._closed:
            raise TransportError("Cannot send on a closed NatTcpTransport.")
        if dst_rank not in self._peers:
            raise ValueError(f"Unknown dst_rank={dst_rank} (self rank={self._rank}).")
        peer = self._peers[dst_rank]
        chosen_codec = codec or self._default_codec_for_channel(channel)
        host_t = self._copy_to_host_async(tensor)
        encoded = encode_tensor(host_t, chosen_codec)
        envelope = _pack_tensor_envelope(tag, encoded.meta, encoded.payload)

        total_len = len(envelope)
        total_chunks = max(1, (total_len + self._chunk_size - 1) // self._chunk_size)
        ch_id = CHANNEL_TO_ID[channel]
        codec_bits = CODEC_TO_ID[encoded.effective_codec] & 0x000F

        with peer.tensor_send_lock:
            for idx in range(total_chunks):
                start = idx * self._chunk_size
                end = min(total_len, start + self._chunk_size)
                chunk = envelope[start:end]
                flags = codec_bits | (FLAG_LAST_CHUNK if idx == total_chunks - 1 else 0)
                self._enqueue_and_send_frame(
                    peer,
                    msg_type=MSG_TENSOR_CHUNK,
                    channel=ch_id,
                    flags=flags,
                    step_id=step_id,
                    microbatch_id=microbatch_id,
                    chunk_index=idx,
                    total_chunks=total_chunks,
                    payload=chunk,
                )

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
        if self._closed:
            raise TransportError("Cannot receive on a closed NatTcpTransport.")
        with self._fence_lock:
            if step_id < self._min_step_id:
                raise StaleStepError(
                    f"Requested step_id={step_id} is behind active step fence {self._min_step_id}."
                )
            if step_id in self._aborted_steps:
                raise StepAbortedError(f"Step {step_id} was aborted.")

        q_key = (src_rank, step_id, microbatch_id, channel, tag)
        deadline = time.monotonic() + float(timeout_sec)
        meta: bytes
        payload: bytes
        with self._recv_cond:
            while True:
                if step_id in self._aborted_steps:
                    raise StepAbortedError(f"Step {step_id} was aborted while waiting for {tag!r}.")
                if self._closed:
                    raise TransportError("Transport closed while waiting for tensor.")
                bucket = self._completed_tensors.get(q_key)
                if bucket:
                    meta, payload = bucket.popleft()
                    if not bucket:
                        self._completed_tensors.pop(q_key, None)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out after {timeout_sec}s waiting for tensor {q_key} on rank {self._rank}."
                    )
                self._recv_cond.wait(timeout=min(0.25, remaining))

        cpu_t = decode_tensor(meta, payload, device="cpu", target_dtype=dtype)
        if device is None:
            return cpu_t
        target_dev = torch.device(device)
        return self._copy_to_device_async(cpu_t, target_dev)

    def advance_step(self, step_id: int) -> None:
        """Advance step fence so stale frames from earlier steps are dropped."""
        with self._fence_lock:
            if step_id > self._min_step_id:
                self._min_step_id = step_id
        with self._recv_cond:
            stale_keys = [k for k in self._completed_tensors if k[1] < self._min_step_id]
            for k in stale_keys:
                self._completed_tensors.pop(k, None)

    def abort_step(self, step_id: int, reason: str = "") -> None:
        """Broadcast coordinated ABORT_STEP to all peers and wake blocked receivers."""
        with self._fence_lock:
            self._aborted_steps.add(step_id)
        reason_bytes = reason.encode("utf-8")[:1024]
        for peer in self._peers.values():
            try:
                self._enqueue_and_send_frame(
                    peer,
                    msg_type=MSG_ABORT_STEP,
                    channel=CHANNEL_TO_ID["CTRL"],
                    flags=0,
                    step_id=step_id,
                    microbatch_id=0,
                    chunk_index=0,
                    total_chunks=1,
                    payload=reason_bytes,
                )
            except TransportError:
                pass
        with self._recv_cond:
            self._recv_cond.notify_all()

    def is_step_aborted(self, step_id: int) -> bool:
        with self._fence_lock:
            return step_id in self._aborted_steps

    def allreduce_scalar_f64(
        self,
        value: float,
        *,
        op: ReduceOp = "sum",
        step_id: int = 0,
        tag: str = "scalar",
    ) -> float:
        local_val = float(value)
        if self._world_size == 1:
            return local_val

        key = (step_id, tag)
        tag_bytes = tag.encode("utf-8")
        if self._rank == 0:
            deadline = time.monotonic() + 120.0
            with self._scalar_cond:
                bucket = self._scalar_requests.setdefault(key, {})
                bucket[0] = local_val
                while len(bucket) < self._world_size and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Rank 0 timed out waiting for scalar allreduce {key}: "
                            f"got {len(bucket)}/{self._world_size}."
                        )
                    self._scalar_cond.wait(timeout=min(0.25, remaining))
                if self._closed and len(bucket) < self._world_size:
                    raise TransportError("Transport closed during scalar allreduce.")
                values = [bucket[r] for r in range(self._world_size)]
                self._scalar_requests.pop(key, None)

            if op == "sum":
                reduced = math.fsum(values)
            elif op == "mean":
                reduced = math.fsum(values) / float(len(values))
            elif op == "max":
                reduced = max(values)
            elif op == "min":
                reduced = min(values)
            else:
                raise ValueError(f"Unsupported scalar reduce op: {op!r}")

            resp_payload = struct.pack("!d", reduced) + tag_bytes
            for peer_rank in range(1, self._world_size):
                self._enqueue_and_send_frame(
                    self._peers[peer_rank],
                    msg_type=MSG_SCALAR_RESP,
                    channel=CHANNEL_TO_ID["COLL"],
                    flags=0,
                    step_id=step_id,
                    microbatch_id=0,
                    chunk_index=0,
                    total_chunks=1,
                    payload=resp_payload,
                )
            return reduced

        req_payload = struct.pack("!d", local_val) + tag_bytes
        self._enqueue_and_send_frame(
            self._peers[0],
            msg_type=MSG_SCALAR_REQ,
            channel=CHANNEL_TO_ID["COLL"],
            flags=0,
            step_id=step_id,
            microbatch_id=0,
            chunk_index=0,
            total_chunks=1,
            payload=req_payload,
        )
        deadline = time.monotonic() + 120.0
        with self._scalar_cond:
            while key not in self._scalar_responses and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Rank {self._rank} timed out waiting for scalar allreduce response {key}."
                    )
                self._scalar_cond.wait(timeout=min(0.25, remaining))
            if key not in self._scalar_responses:
                raise TransportError("Transport closed during scalar allreduce.")
            return self._scalar_responses.pop(key)

    def broadcast_state_dict(
        self,
        state_dict: dict[str, torch.Tensor] | None,
        *,
        src_rank: int = 0,
        step_id: int = 0,
        codec: WireCodec | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        chosen_codec = codec or self._coll_codec
        if self._rank == src_rank:
            if state_dict is None:
                raise ValueError("src_rank must supply state_dict for broadcast_state_dict.")
            keys = sorted(state_dict.keys())
            manifest_bytes = json.dumps(keys).encode("utf-8")
            manifest_t = torch.tensor(list(manifest_bytes), dtype=torch.uint8)
            for peer_rank in range(self._world_size):
                if peer_rank == src_rank:
                    continue
                self.send_tensor(
                    peer_rank,
                    manifest_t,
                    tag="__bcast_manifest__",
                    step_id=step_id,
                    channel="COLL",
                    codec="fp32_raw",
                )
                for key in keys:
                    self.send_tensor(
                        peer_rank,
                        state_dict[key],
                        tag=f"bcast:{key}",
                        step_id=step_id,
                        channel="COLL",
                        codec=chosen_codec,
                    )
            if device is None:
                return {k: v.detach().clone() for k, v in state_dict.items()}
            target_dev = torch.device(device)
            return {k: v.detach().to(target_dev) for k, v in state_dict.items()}

        manifest_t = self.recv_tensor(
            src_rank,
            tag="__bcast_manifest__",
            step_id=step_id,
            channel="COLL",
            device="cpu",
        )
        keys = json.loads(bytes(manifest_t.tolist()).decode("utf-8"))
        out: dict[str, torch.Tensor] = {}
        for key in keys:
            out[key] = self.recv_tensor(
                src_rank,
                tag=f"bcast:{key}",
                step_id=step_id,
                channel="COLL",
                device=device,
            )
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
        chosen_codec = codec or self._coll_codec
        if self._rank == dst_rank:
            gathered: dict[int, dict[str, torch.Tensor]] = {}
            if device is None:
                gathered[dst_rank] = {k: v.detach().clone() for k, v in state_dict.items()}
            else:
                target_dev = torch.device(device)
                gathered[dst_rank] = {k: v.detach().to(target_dev) for k, v in state_dict.items()}

            for src_rank in range(self._world_size):
                if src_rank == dst_rank:
                    continue
                manifest_t = self.recv_tensor(
                    src_rank,
                    tag="__gather_manifest__",
                    step_id=step_id,
                    channel="COLL",
                    device="cpu",
                )
                keys = json.loads(bytes(manifest_t.tolist()).decode("utf-8"))
                peer_sd: dict[str, torch.Tensor] = {}
                for key in keys:
                    peer_sd[key] = self.recv_tensor(
                        src_rank,
                        tag=f"gather:{key}",
                        step_id=step_id,
                        channel="COLL",
                        device=device,
                    )
                gathered[src_rank] = peer_sd
            return gathered

        keys = sorted(state_dict.keys())
        manifest_bytes = json.dumps(keys).encode("utf-8")
        manifest_t = torch.tensor(list(manifest_bytes), dtype=torch.uint8)
        self.send_tensor(
            dst_rank,
            manifest_t,
            tag="__gather_manifest__",
            step_id=step_id,
            channel="COLL",
            codec="fp32_raw",
        )
        for key in keys:
            self.send_tensor(
                dst_rank,
                state_dict[key],
                tag=f"gather:{key}",
                step_id=step_id,
                channel="COLL",
                codec=chosen_codec,
            )
        return None

    def force_drop_peer_socket(self, peer_rank: int) -> bool:
        """Close the active TCP socket for `peer_rank` without closing transport (for Wi-Fi fault tests)."""
        peer = self._peers.get(peer_rank)
        if peer is None:
            return False
        with peer.write_lock:
            sock = peer.sock
            if sock is None:
                return False
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
            return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
        for peer in self._peers.values():
            with peer.write_lock:
                if peer.sock is not None:
                    try:
                        peer.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        peer.sock.close()
                    except OSError:
                        pass
                    peer.sock = None
            with peer.conn_cond:
                peer.conn_cond.notify_all()
        with self._recv_cond:
            self._recv_cond.notify_all()
        with self._scalar_cond:
            self._scalar_cond.notify_all()
        self._buffer_pool.clear()


def probe_tcp_data_handshake(
    host: str,
    port: int,
    token: str,
    *,
    peer_rank: int = 1,
    timeout_sec: float = 5.0,
) -> tuple[bool, str]:
    """Perform a single 64-byte HMAC-SHA256 handshake probe against a listening `:29510` server."""
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout_sec)
        _configure_tcp_socket(sock, timeout=timeout_sec)
        client_pkt = build_tcp_handshake(
            token,
            role=ROLE_CLIENT,
            peer_rank=peer_rank,
            flags=HANDSHAKE_FLAG_PROBE_ONLY,
        )
        client_nonce = client_pkt[16:32]
        _send_all(sock, client_pkt)
        server_pkt = _recv_exact(sock, HANDSHAKE_SIZE)
        verify_tcp_handshake(
            token,
            server_pkt,
            expected_role=ROLE_SERVER,
            challenge_nonce=client_nonce,
        )
        return True, "ok"
    except Exception as exc:
        return False, str(exc)
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


__all__ = [
    "FRAME_MAGIC",
    "FRAME_HEADER_SIZE",
    "MSG_TENSOR_CHUNK",
    "MSG_ACK",
    "MSG_SCALAR_REQ",
    "MSG_SCALAR_RESP",
    "MSG_ABORT_STEP",
    "MSG_REPLAY_REQ",
    "MSG_PING",
    "CHANNEL_TO_ID",
    "ID_TO_CHANNEL",
    "DEFAULT_CHUNK_SIZE_BYTES",
    "DEFAULT_REPLAY_RING_MAX_BYTES",
    "DEFAULT_REPLAY_RING_MIN_FRAMES",
    "compute_crc32c",
    "TransportError",
    "FrameCorruptionError",
    "StaleStepError",
    "StepAbortedError",
    "FrameHeader",
    "pack_frame_header",
    "unpack_frame_header",
    "ReplayRingBuffer",
    "NatTcpTransport",
    "probe_tcp_data_handshake",
]
