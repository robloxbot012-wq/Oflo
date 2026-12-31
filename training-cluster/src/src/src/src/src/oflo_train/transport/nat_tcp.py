"""Fixed-port NAT-safe binary TCP tensor transport (OFT1) with Wi-Fi replay recovery."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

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

_crc32c_fn: Callable[[bytes | bytearray | memoryview], int] | None = None
try:
    import crc32c as _crc32c_ext

    _crc32c_fn = _crc32c_ext.crc32c
except ImportError:  # pragma: no cover - optional C extension
    _crc32c_ext = None
    try:
        import google_crc32c as _google_crc32c_ext

        _crc32c_fn = _google_crc32c_ext.value
    except ImportError:  # pragma: no cover - optional C extension
        _google_crc32c_ext = None

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python slicing-by-8 fallback
    _np = None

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


def _make_crc32c_slice8_tables() -> tuple[tuple[int, ...], ...]:
    poly = 0x82F63B78  # Reflected Castagnoli polynomial (RFC 3720 / iSCSI)
    t0: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        t0.append(crc)
    tables: list[tuple[int, ...]] = [tuple(t0)]
    for k in range(1, 8):
        prev = tables[k - 1]
        tables.append(tuple(t0[prev[i] & 0xFF] ^ (prev[i] >> 8) for i in range(256)))
    return tuple(tables)


_CRC32C_TABLES = _make_crc32c_slice8_tables()
_CRC32C_TABLE = _CRC32C_TABLES[0]
_UNPACK_U64_LE = struct.Struct("<Q").unpack_from
_NP_CRC32C_BLOCK_SIZE = 64
_NP_CRC32C_THRESHOLD = 512
_NP_CRC32C_TILE_BLOCKS = 512


def _build_numpy_crc32c_tables() -> (
    tuple[Any, Any, Any, tuple[tuple[Any, Any, Any, Any], ...], tuple[tuple[tuple[int, ...], ...], ...]]
    | None
):
    if _np is None:
        return None
    t0 = _CRC32C_TABLE
    # Precomputed GF(2) (64, 256) uint32 block-XOR table:
    # row j gives CRC contribution of a byte at offset j followed by (63 - j) zero bytes.
    blk_tbl = _np.zeros((_NP_CRC32C_BLOCK_SIZE, 256), dtype=_np.uint32)
    blk_tbl[_NP_CRC32C_BLOCK_SIZE - 1] = _np.array(t0, dtype=_np.uint32)
    for j in range(_NP_CRC32C_BLOCK_SIZE - 2, -1, -1):
        prev_row = blk_tbl[j + 1]
        blk_tbl[j] = _np.array(
            [t0[int(v) & 0xFF] ^ (int(v) >> 8) for v in prev_row],
            dtype=_np.uint32,
        )
    flat_tbl = _np.ascontiguousarray(blk_tbl.ravel())
    offsets = _np.arange(_NP_CRC32C_BLOCK_SIZE, dtype=_np.intp) * 256

    def _shift64(c: int) -> int:
        for _ in range(_NP_CRC32C_BLOCK_SIZE):
            c = t0[c & 0xFF] ^ (c >> 8)
        return c

    # 4-table 32-bit block-shift combiner for 64B, doubled via GF(2) composition up to 64 KiB.
    s64 = (
        _np.array([_shift64(v) for v in range(256)], dtype=_np.uint32),
        _np.array([_shift64(v << 8) for v in range(256)], dtype=_np.uint32),
        _np.array([_shift64(v << 16) for v in range(256)], dtype=_np.uint32),
        _np.array([_shift64(v << 24) for v in range(256)], dtype=_np.uint32),
    )

    def _double_shift(st: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
        s0, s1, s2, s3 = st

        def _apply(arr: Any) -> Any:
            b = arr.view(_np.uint8).reshape(-1, 4)
            return s0[b[:, 0]] ^ s1[b[:, 1]] ^ s2[b[:, 2]] ^ s3[b[:, 3]]

        return (_apply(s0), _apply(s1), _apply(s2), _apply(s3))

    shift_levels: list[tuple[Any, Any, Any, Any]] = [s64]
    for _ in range(10):  # 64B .. 65536B
        shift_levels.append(_double_shift(shift_levels[-1]))
    py_shift_levels = tuple(
        tuple(tuple(int(x) for x in s) for s in st) for st in shift_levels
    )
    return blk_tbl, flat_tbl, offsets, tuple(shift_levels), py_shift_levels


_NP_CRC32C_STATE = _build_numpy_crc32c_tables()
_CRC32C_TLS = threading.local()


def _get_np_idx_buf() -> Any:
    buf = getattr(_CRC32C_TLS, "idx_buf", None)
    if buf is None:
        buf = _np.empty((_NP_CRC32C_TILE_BLOCKS, _NP_CRC32C_BLOCK_SIZE), dtype=_np.intp)
        _CRC32C_TLS.idx_buf = buf
    return buf


def _crc32c_slice8_raw(mv: memoryview, crc: int) -> int:
    t0, t1, t2, t3, t4, t5, t6, t7 = _CRC32C_TABLES
    n = len(mv)
    off = 0
    limit = n - 7
    unpack_u64 = _UNPACK_U64_LE
    while off < limit:
        word = unpack_u64(mv, off)[0]
        lo = (word & 0xFFFFFFFF) ^ crc
        hi = word >> 32
        crc = (
            t7[lo & 0xFF]
            ^ t6[(lo >> 8) & 0xFF]
            ^ t5[(lo >> 16) & 0xFF]
            ^ t4[lo >> 24]
            ^ t3[hi & 0xFF]
            ^ t2[(hi >> 8) & 0xFF]
            ^ t1[(hi >> 16) & 0xFF]
            ^ t0[hi >> 24]
        )
        off += 8
    while off < n:
        crc = t0[(crc ^ mv[off]) & 0xFF] ^ (crc >> 8)
        off += 1
    return crc


def _crc32c_numpy(mv: memoryview) -> int:
    assert _np is not None and _NP_CRC32C_STATE is not None
    _blk_tbl, flat_tbl, offsets, shift_levels, py_shift_levels = _NP_CRC32C_STATE
    n = len(mv)
    nb = n // _NP_CRC32C_BLOCK_SIZE
    arr = _np.frombuffer(mv, dtype=_np.uint8, count=nb * _NP_CRC32C_BLOCK_SIZE).reshape(
        nb, _NP_CRC32C_BLOCK_SIZE
    )
    tile = _NP_CRC32C_TILE_BLOCKS
    if nb <= tile:
        idx = _np.add(arr, offsets, dtype=_np.intp)
        cur = _np.bitwise_xor.reduce(flat_tbl[idx], axis=1)
    else:
        idx_buf = _get_np_idx_buf()
        cur = _np.empty(nb, dtype=_np.uint32)
        full = (nb // tile) * tile
        for s in range(0, full, tile):
            _np.add(arr[s : s + tile], offsets, out=idx_buf)
            _np.bitwise_xor.reduce(flat_tbl[idx_buf], axis=1, out=cur[s : s + tile])
        if full < nb:
            sub_idx = idx_buf[: nb - full]
            _np.add(arr[full:], offsets, out=sub_idx)
            _np.bitwise_xor.reduce(flat_tbl[sub_idx], axis=1, out=cur[full:])

    tails: list[tuple[int, int]] = []
    lvl = 0
    max_lvl = len(shift_levels)
    while cur.shape[0] >= 32 and lvl < max_lvl:
        m = int(cur.shape[0])
        if m & 1:
            tails.append((int(cur[-1]), lvl))
            cur = cur[:-1]
        st = shift_levels[lvl]
        b = cur.view(_np.uint8).reshape(-1, 8)
        cur = st[0][b[:, 0]] ^ st[1][b[:, 1]] ^ st[2][b[:, 2]] ^ st[3][b[:, 3]] ^ cur[1::2]
        lvl += 1

    crc = 0xFFFFFFFF
    if lvl < max_lvl:
        s0, s1, s2, s3 = py_shift_levels[lvl]
        for bc in cur.tolist():
            crc = (
                s0[crc & 0xFF]
                ^ s1[(crc >> 8) & 0xFF]
                ^ s2[(crc >> 16) & 0xFF]
                ^ s3[crc >> 24]
                ^ bc
            )
    else:
        s0, s1, s2, s3 = py_shift_levels[max_lvl - 1]
        for bc in cur.tolist():
            crc = s0[crc & 0xFF] ^ s1[(crc >> 8) & 0xFF] ^ s2[(crc >> 16) & 0xFF] ^ s3[crc >> 24]
            crc = (
                s0[crc & 0xFF]
                ^ s1[(crc >> 8) & 0xFF]
                ^ s2[(crc >> 16) & 0xFF]
                ^ s3[crc >> 24]
                ^ bc
            )
    for tail_bc, tail_lvl in reversed(tails):
        s0, s1, s2, s3 = py_shift_levels[tail_lvl]
        crc = (
            s0[crc & 0xFF]
            ^ s1[(crc >> 8) & 0xFF]
            ^ s2[(crc >> 16) & 0xFF]
            ^ s3[crc >> 24]
            ^ tail_bc
        )

    rem = nb * _NP_CRC32C_BLOCK_SIZE
    if rem < n:
        crc = _crc32c_slice8_raw(mv[rem:], crc)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def compute_crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute Castagnoli CRC32C checksum (RFC 3720)."""
    if _crc32c_fn is not None:
        return int(_crc32c_fn(data)) & 0xFFFFFFFF
    mv = memoryview(data)
    if mv.format != "B" or mv.ndim != 1:
        mv = mv.cast("B")
    if _NP_CRC32C_STATE is not None and len(mv) >= _NP_CRC32C_THRESHOLD:
        return _crc32c_numpy(mv)
    return (_crc32c_slice8_raw(mv, 0xFFFFFFFF) ^ 0xFFFFFFFF) & 0xFFFFFFFF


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


def unpack_frame_header(raw: bytes | bytearray | memoryview) -> FrameHeader:
    """Unpack and CRC32C-verify a 40-byte OFT1 header."""
    mv = memoryview(raw)
    if len(mv) != FRAME_HEADER_SIZE:
        raise FrameCorruptionError(f"Expected {FRAME_HEADER_SIZE}-byte OFT1 header, got {len(mv)}.")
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
    ) = FRAME_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != FRAME_MAGIC:
        raise FrameCorruptionError(f"Invalid OFT1 magic: {magic!r}")
    expected_crc = compute_crc32c(mv[:36])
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
        self._entries: deque[tuple[int, bytes, bytes | bytearray | memoryview]] = deque()
        self._total_bytes = 0

    def append(
        self,
        seq_id: int,
        hdr: bytes,
        payload_mv: bytes | bytearray | memoryview = b"",
    ) -> None:
        self._entries.append((seq_id, hdr, payload_mv))
        self._total_bytes += len(hdr) + len(payload_mv)
        while self._total_bytes > self._max_bytes and len(self._entries) > self._min_frames:
            _, evicted_hdr, evicted_payload = self._entries.popleft()
            self._total_bytes -= len(evicted_hdr) + len(evicted_payload)

    def ack_up_to(self, seq_id: int) -> int:
        removed = 0
        while self._entries and self._entries[0][0] <= seq_id:
            _, evicted_hdr, evicted_payload = self._entries.popleft()
            self._total_bytes -= len(evicted_hdr) + len(evicted_payload)
            removed += 1
        return removed

    def frame_parts_after(self, seq_id: int) -> list[tuple[int, bytes, bytes | bytearray | memoryview]]:
        return [(s, hdr, payload) for s, hdr, payload in self._entries if s > seq_id]

    def frames_after(self, seq_id: int) -> list[tuple[int, bytes]]:
        return [
            (s, hdr if not payload else hdr + bytes(payload))
            for s, hdr, payload in self._entries
            if s > seq_id
        ]

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes


def _recv_exact_into(sock: socket.socket, view: memoryview) -> None:
    nbytes = len(view)
    received = 0
    while received < nbytes:
        n = sock.recv_into(view[received:])
        if n == 0:
            raise ConnectionResetError(f"Socket closed after {received}/{nbytes} bytes.")
        received += n


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
    if nbytes == 0:
        return bytearray()
    buf = bytearray(nbytes)
    _recv_exact_into(sock, memoryview(buf))
    return buf


def _send_all(sock: socket.socket, data: bytes | bytearray | memoryview) -> None:
    sock.sendall(data)


def _send_frame_parts(
    sock: socket.socket,
    hdr: bytes,
    payload: bytes | bytearray | memoryview,
) -> None:
    plen = len(payload)
    if plen == 0:
        sock.sendall(hdr)
        return
    if plen <= 65536:
        sock.sendall(hdr + bytes(payload))
        return
    sock.sendall(hdr)
    sock.sendall(payload)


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


def _unpack_tensor_envelope(
    envelope: bytes | bytearray | memoryview,
) -> tuple[str, memoryview, memoryview]:
    mv = memoryview(envelope)
    tag_len, meta_len = struct.unpack_from("!HI", mv, 0)
    off = 6
    tag = bytes(mv[off : off + tag_len]).decode("utf-8")
    off += tag_len
    meta = mv[off : off + meta_len]
    off += meta_len
    payload = mv[off:]
    return tag, meta, payload


@dataclass
class _PeerState:
    peer_rank: int
    dial_addr: tuple[str, int] | None
    replay_ring: ReplayRingBuffer
    tensor_send_lock: threading.Lock = field(default_factory=threading.Lock)
    write_lock: threading.Lock = field(default_factory=threading.Lock)
    recv_lock: threading.Lock = field(default_factory=threading.Lock)
    conn_cond: threading.Condition = field(default_factory=threading.Condition)
    sock: socket.socket | None = None
    reader_thread: threading.Thread | None = None
    next_send_seq: int = 1
    last_recv_seq: int = 0
    connected_once: bool = False
    resets_recovered: int = 0
    chunks_in_flight: dict[tuple[int, int, int], list[bytes | bytearray | None]] = field(
        default_factory=dict
    )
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
        self._completed_tensors: dict[
            tuple[int, int, int, str, str], deque[tuple[bytes | memoryview, bytes | memoryview]]
        ] = {}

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
            client_pkt = bytes(_recv_exact(conn, HANDSHAKE_SIZE))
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
                    server_pkt = bytes(_recv_exact(sock, HANDSHAKE_SIZE))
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
        """Close old socket, exchange REPLAY_REQ, flush unacked frames under write_lock, then start reader."""
        with peer.write_lock:
            # Close old_sock and detach it under recv_lock BEFORE reading peer.last_recv_seq so
            # any in-flight reader on old_sock cannot advance seq or mutate chunks_in_flight.
            with peer.recv_lock:
                old_sock = peer.sock
                if old_sock is not None and old_sock is not conn:
                    peer.sock = None
            if old_sock is not None and old_sock is not conn:
                try:
                    old_sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    old_sock.close()
                except OSError:
                    pass

            with peer.recv_lock:
                last_recv_seq = peer.last_recv_seq

            my_replay_hdr = pack_frame_header(
                msg_type=MSG_REPLAY_REQ,
                channel=CHANNEL_TO_ID["CTRL"],
                flags=0,
                seq_id=last_recv_seq,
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
            for _seq, hdr_bytes, payload_part in peer.replay_ring.frame_parts_after(peer_ack_seq):
                _send_frame_parts(conn, hdr_bytes, payload_part)

            conn.settimeout(None)
            with peer.recv_lock:
                if peer.connected_once:
                    peer.resets_recovered += 1
                peer.connected_once = True
                peer.sock = conn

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
        hdr_buf = bytearray(FRAME_HEADER_SIZE)
        hdr_view = memoryview(hdr_buf)
        try:
            while not self._close_event.is_set():
                _recv_exact_into(conn, hdr_view)
                hdr = unpack_frame_header(hdr_view)
                payload: bytes | bytearray = (
                    _recv_exact(conn, hdr.payload_len) if hdr.payload_len > 0 else b""
                )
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
                with peer.recv_lock:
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
        payload: bytes | bytearray,
    ) -> None:
        if hdr.msg_type == MSG_ACK:
            with peer.write_lock:
                if peer.sock is not conn:
                    return
                peer.replay_ring.ack_up_to(hdr.seq_id)
                ring_empty = len(peer.replay_ring) == 0
            if ring_empty:
                with peer.conn_cond:
                    peer.conn_cond.notify_all()
            return

        if hdr.msg_type == MSG_PING:
            return

        # Verify active socket & deduplicate reliable sequenced frames under peer.recv_lock.
        with peer.recv_lock:
            if peer.sock is not conn:
                return
            if hdr.seq_id > 0:
                if hdr.seq_id <= peer.last_recv_seq:
                    return
                peer.last_recv_seq = hdr.seq_id
            ack_seq = peer.last_recv_seq

        if hdr.msg_type == MSG_ABORT_STEP:
            with self._fence_lock:
                self._aborted_steps.add(hdr.step_id)
            with self._recv_cond:
                self._recv_cond.notify_all()
            self._send_ack(peer, conn, ack_seq)
            return

        if hdr.msg_type == MSG_SCALAR_REQ:
            (val,) = struct.unpack_from("!d", payload, 0)
            tag = bytes(memoryview(payload)[8:]).decode("utf-8")
            with self._scalar_cond:
                bucket = self._scalar_requests.setdefault((hdr.step_id, tag), {})
                bucket[peer.peer_rank] = float(val)
                self._scalar_cond.notify_all()
            self._send_ack(peer, conn, ack_seq)
            return

        if hdr.msg_type == MSG_SCALAR_RESP:
            (val,) = struct.unpack_from("!d", payload, 0)
            tag = bytes(memoryview(payload)[8:]).decode("utf-8")
            with self._scalar_cond:
                self._scalar_responses[(hdr.step_id, tag)] = float(val)
                self._scalar_cond.notify_all()
            self._send_ack(peer, conn, ack_seq)
            return

        if hdr.msg_type == MSG_TENSOR_CHUNK:
            # Step fencing: drop frames older than current active step fence.
            stale = False
            with self._fence_lock:
                if hdr.step_id < self._min_step_id or hdr.step_id in self._aborted_steps:
                    self._stale_frames_dropped += 1
                    stale = True
            if stale:
                self._send_ack(peer, conn, ack_seq)
                return

            total = max(1, hdr.total_chunks)
            # Fast zero-copy path for single-chunk tensors: bypass chunks_in_flight and b"".join.
            if total == 1 and hdr.chunk_index == 0:
                tag, meta, tensor_payload = _unpack_tensor_envelope(payload)
                ch_name = ID_TO_CHANNEL.get(hdr.channel, "FWD")
                q_key = (peer.peer_rank, hdr.step_id, hdr.microbatch_id, ch_name, tag)
                with self._recv_cond:
                    self._completed_tensors.setdefault(q_key, deque()).append((meta, tensor_payload))
                    self._recv_cond.notify_all()
                self._send_ack(peer, conn, ack_seq)
                return

            key = (hdr.channel, hdr.step_id, hdr.microbatch_id)
            completed_chunks: list[bytes | bytearray] | None = None
            with peer.recv_lock:
                if peer.sock is not conn:
                    return
                chunks = peer.chunks_in_flight.get(key)
                if chunks is None or len(chunks) != total or hdr.chunk_index == 0:
                    chunks = [None] * total
                    peer.chunks_in_flight[key] = chunks
                if 0 <= hdr.chunk_index < total:
                    chunks[hdr.chunk_index] = payload
                if all(c is not None for c in chunks):
                    peer.chunks_in_flight.pop(key, None)
                    completed_chunks = chunks  # type: ignore[assignment]

            if (hdr.chunk_index + 1) % 4 == 0 and hdr.chunk_index != total - 1:
                self._send_ack(peer, conn, ack_seq)

            if completed_chunks is not None:
                envelope: bytes | bytearray = (
                    completed_chunks[0] if len(completed_chunks) == 1 else b"".join(completed_chunks)
                )
                tag, meta, tensor_payload = _unpack_tensor_envelope(envelope)
                ch_name = ID_TO_CHANNEL.get(hdr.channel, "FWD")
                q_key = (peer.peer_rank, hdr.step_id, hdr.microbatch_id, ch_name, tag)
                with self._recv_cond:
                    self._completed_tensors.setdefault(q_key, deque()).append((meta, tensor_payload))
                    self._recv_cond.notify_all()
                self._send_ack(peer, conn, ack_seq)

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
        payload: bytes | bytearray | memoryview,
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
            peer.replay_ring.append(seq_id, hdr, payload)

            sock = peer.sock
            if sock is not None:
                try:
                    _send_frame_parts(sock, hdr, payload)
                    return
                except OSError:
                    try:
                        sock.close()
                    except OSError:
                        pass
                    with peer.recv_lock:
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

    @contextmanager
    def _copy_to_host_async(self, tensor: torch.Tensor) -> Iterator[torch.Tensor]:
        if tensor.device.type == "cuda" and torch.cuda.is_available():
            contig = tensor.detach().contiguous()
            nbytes = contig.numel() * contig.element_size()
            if nbytes == 0:
                yield torch.empty(contig.shape, dtype=contig.dtype)
                return
            dev_idx = tensor.device.index or 0
            comm_stream = self._get_comm_stream(dev_idx)
            assert comm_stream is not None
            compute_stream = torch.cuda.current_stream(tensor.device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(compute_stream)
            pool_buf = self._buffer_pool.acquire(nbytes)
            copy_started = False
            synced = False
            try:
                host_t = pool_buf[:nbytes].view(contig.dtype).view(contig.shape)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ready_evt)
                    copy_started = True
                    host_t.copy_(contig, non_blocking=True)
                    done_evt = torch.cuda.Event()
                    done_evt.record(comm_stream)
                done_evt.synchronize()
                synced = True
                yield host_t
            finally:
                if copy_started and not synced:
                    try:
                        comm_stream.synchronize()
                    except Exception:
                        pass
                self._buffer_pool.release(pool_buf)
            return
        yield tensor.detach().contiguous().cpu()

    def _copy_to_device_async(self, tensor_cpu: torch.Tensor, target_device: torch.device) -> torch.Tensor:
        if target_device.type == "cuda" and torch.cuda.is_available():
            if tensor_cpu.device.type == "cuda":
                return tensor_cpu.to(device=target_device)
            contig = tensor_cpu.detach().contiguous()
            nbytes = contig.numel() * contig.element_size()
            if nbytes == 0:
                return torch.empty(contig.shape, dtype=contig.dtype, device=target_device)
            dev_idx = target_device.index or 0
            comm_stream = self._get_comm_stream(dev_idx)
            assert comm_stream is not None
            pool_buf = self._buffer_pool.acquire(nbytes)
            pinned_view = pool_buf[:nbytes].view(contig.dtype).view(contig.shape)
            pinned_view.copy_(contig)
            with torch.cuda.stream(comm_stream):
                gpu_t = torch.empty(contig.shape, dtype=contig.dtype, device=target_device)
                gpu_t.copy_(pinned_view, non_blocking=True)
                h2d_evt = torch.cuda.Event()
                h2d_evt.record(comm_stream)
            self._buffer_pool.release_after_event(pool_buf, h2d_evt)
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
        if (
            tensor.device.type == "cuda"
            and chosen_codec in ("fp8_e4m3_block", "fp8_e5m2_block", "int8_block", "int8_zstd", "fp8_zstd")
        ):
            # Quantize directly on CUDA BEFORE D2H transfer (halves PCIe bytes & avoids CPU FP8 bottleneck!)
            encoded = encode_tensor(tensor, chosen_codec)
        else:
            with self._copy_to_host_async(tensor) as host_t:
                encoded = encode_tensor(host_t, chosen_codec)
        envelope = _pack_tensor_envelope(tag, encoded.meta, encoded.payload)
        envelope_mv = memoryview(envelope)

        total_len = len(envelope_mv)
        total_chunks = max(1, (total_len + self._chunk_size - 1) // self._chunk_size)
        ch_id = CHANNEL_TO_ID[channel]
        codec_bits = CODEC_TO_ID[encoded.effective_codec] & 0x000F

        with peer.tensor_send_lock:
            for idx in range(total_chunks):
                start = idx * self._chunk_size
                end = min(total_len, start + self._chunk_size)
                chunk = envelope_mv[start:end]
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
        meta: bytes | memoryview
        payload: bytes | memoryview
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

        if device is None:
            return decode_tensor(meta, payload, device="cpu", target_dtype=dtype)
        target_dev = torch.device(device)
        if target_dev.type == "cuda" and torch.cuda.is_available():
            # Decode compressed/quantized codecs directly on GPU (halving PCIe H2D traffic!)
            eff_codec_id = int(meta[0]) if len(meta) >= 1 else 0
            if eff_codec_id >= 3:
                return decode_tensor(meta, payload, device=target_dev, target_dtype=dtype)
        cpu_t = decode_tensor(meta, payload, device="cpu", target_dtype=dtype)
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

    def close(self, *, drain_timeout_sec: float = 5.0) -> None:
        if self._closed:
            return
        # Gracefully wait for peers to ACK any final queued frames (critical over slower Wi-Fi
        # links so SHUT_RDWR never truncates the tail of a large state_dict gather/broadcast).
        if drain_timeout_sec > 0.0 and self._peers:
            drain_deadline = time.monotonic() + float(drain_timeout_sec)
            for peer in self._peers.values():
                while True:
                    with peer.write_lock:
                        has_pending = peer.sock is not None and len(peer.replay_ring) > 0
                    if not has_pending:
                        break
                    rem = drain_deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    with peer.conn_cond:
                        peer.conn_cond.wait(timeout=min(0.1, rem))
        self._closed = True
        self._close_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
        for peer in self._peers.values():
            with peer.write_lock:
                with peer.recv_lock:
                    sock = peer.sock
                    peer.sock = None
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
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
