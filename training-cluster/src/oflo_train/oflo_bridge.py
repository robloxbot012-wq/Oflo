"""Grounded Oflo integration bridge for containerized distributed training.

Provides:
  1. Exact 10-pattern secret redaction matching Offload's ``prepare_dataset.py``.
  2. Non-destructive sidecar cursor reader for ``training-inbox.jsonl`` (never
     truncates or mutates the live inbox file).
  3. Cross-process locked atomic ``training-status.json`` writer strictly matching
     ``LocalAideMonitor.Models.TrainingStatus`` (``MonitorModels.cs``) including
     ``clusterError``, ``degradedSoloReason``, live ``--host-pid``, and lockstep
     eval/testing loss history invariants.
  4. Cross-platform ``run-lock.json`` coordinator using the live host PID.
"""
from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 10-Pattern Secret Redaction (parity with local-aide/training-staging/prepare_dataset.py)
# ---------------------------------------------------------------------------

REDACTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "db_connection_string",
        re.compile(
            r"\b(postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql|sqlserver)"
            r"://[^\s\"'<>]+:[^\s\"'<>@]+@[^\s\"'<>]+",
            re.IGNORECASE,
        ),
        r"\1://[REDACTED_DB_URI]",
    ),
    (
        "anthropic_sk_ant",
        re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
        "[REDACTED_ANTHROPIC_KEY]",
    ),
    (
        "openai_sk",
        re.compile(r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "google_aiza",
        re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
        "[REDACTED_GOOGLE_KEY]",
    ),
    (
        "github_pat",
        re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        "aws_akia",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "password_assignment",
        re.compile(
            r"\b(password|passwd|pwd|secret|api_key|apikey|access_token)\s*([:=])\s*"
            r"(\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;&\"'\r\n]+)",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED_SECRET]",
    ),
)

assert len(REDACTION_PATTERNS) == 10, "Exactly 10 secret redaction patterns must be registered"


def redact_secrets(text: str) -> Tuple[str, int]:
    """Apply all 10 secret redaction patterns, returning ``(redacted_text, match_count)``."""
    if not text:
        return "", 0
    total_hits = 0
    out = text
    for _name, pattern, repl in REDACTION_PATTERNS:
        out, count = pattern.subn(repl, out)
        total_hits += count
    return out, total_hits


def redact_value(val: Any) -> Tuple[Any, int]:
    """Recursively redact secrets inside strings, lists, and dicts."""
    if isinstance(val, str):
        return redact_secrets(val)
    if isinstance(val, list):
        total = 0
        out_list: List[Any] = []
        for item in val:
            red, cnt = redact_value(item)
            out_list.append(red)
            total += cnt
        return out_list, total
    if isinstance(val, dict):
        total = 0
        out_dict: Dict[str, Any] = {}
        for k, v in val.items():
            red, cnt = redact_value(v)
            out_dict[k] = red
            total += cnt
        return out_dict, total
    return val, 0


# ---------------------------------------------------------------------------
# Cross-process advisory lock + atomic UTF-8 LF JSON I/O
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def file_lock(path: Path, timeout_sec: float = 5.0) -> Iterator[None]:
    """Acquire a cross-process advisory lock alongside ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    fh = open(lock_path, "a+b")
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path} after {timeout_sec:.1f}s")
                time.sleep(0.02 + random.random() * 0.04)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def atomic_write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    """Write UTF-8 (no BOM, LF) JSON atomically via temp file + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(p))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.04 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_json(path: Path | str, default: Any = None, retries: int = 5) -> Any:
    """Read JSON tolerating UTF-8 BOM and transient Windows PermissionError."""
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            with p.open("r", encoding="utf-8-sig") as f:
                return json.load(f)
        except FileNotFoundError:
            return {} if default is None else default
        except (PermissionError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.03 + random.random() * 0.04)
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Non-destructive sidecar cursor reader for training-inbox.jsonl
# ---------------------------------------------------------------------------

MAX_SEEN_HASHES = 50000


@dataclasses.dataclass
class InboxCursorState:
    """Sidecar cursor persisted independently of ``training-inbox.jsonl``."""

    schema_version: int = 1
    byte_offset: int = 0
    line_number: int = 0
    file_size: int = 0
    seen_hashes: List[str] = dataclasses.field(default_factory=list)
    redactions_total: int = 0
    updated_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "byteOffset": self.byte_offset,
            "lineNumber": self.line_number,
            "fileSize": self.file_size,
            "seenHashes": self.seen_hashes[-MAX_SEEN_HASHES:],
            "redactionsTotal": self.redactions_total,
            "updatedUtc": self.updated_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InboxCursorState":
        return cls(
            schema_version=int(data.get("schemaVersion", 1)),
            byte_offset=max(0, int(data.get("byteOffset", 0))),
            line_number=max(0, int(data.get("lineNumber", 0))),
            file_size=max(0, int(data.get("fileSize", 0))),
            seen_hashes=[str(x) for x in (data.get("seenHashes") or [])][-MAX_SEEN_HASHES:],
            redactions_total=max(0, int(data.get("redactionsTotal", 0))),
            updated_utc=str(data.get("updatedUtc") or ""),
        )


def _record_content_hash(rec: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {
            "system": rec.get("system") or rec.get("systemPrompt") or "",
            "prompt": rec.get("prompt") or "",
            "response": rec.get("response") or "",
            "chosen": rec.get("chosen") or "",
            "rejected": rec.get("rejected") or "",
            "messages": rec.get("messages") or [],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InboxCursorReader:
    """Non-destructive sidecar cursor reader for Oflo's ``training-inbox.jsonl``.

    Strictly opens ``inbox_path`` read-only; cursor progress lives in a sidecar
    JSON file so the live inbox is never truncated or mutated.
    """

    def __init__(self, inbox_path: Path | str, cursor_path: Optional[Path | str] = None) -> None:
        self.inbox_path = Path(inbox_path)
        self.cursor_path = (
            Path(cursor_path)
            if cursor_path is not None
            else self.inbox_path.with_name(f"{self.inbox_path.stem}.cursor.json")
        )

    def load_cursor(self) -> InboxCursorState:
        if not self.cursor_path.is_file():
            return InboxCursorState()
        raw = read_json(self.cursor_path, default={})
        if not isinstance(raw, dict):
            return InboxCursorState()
        return InboxCursorState.from_dict(raw)

    def commit(self, state: InboxCursorState) -> None:
        state.updated_utc = datetime.now(timezone.utc).isoformat()
        with file_lock(self.cursor_path):
            atomic_write_json(self.cursor_path, state.to_dict())

    def read_new_records(
        self,
        *,
        limit: Optional[int] = None,
        deduplicate: bool = True,
    ) -> Tuple[List[Dict[str, Any]], InboxCursorState, int]:
        """Read unconsumed records, applying 10-pattern secret redaction.

        Returns ``(redacted_records, next_cursor_state, redaction_hits)``.
        Call ``commit(next_cursor_state)`` after durable consumption.
        """
        cursor = self.load_cursor()
        if not self.inbox_path.is_file():
            return [], cursor, 0

        actual_size = self.inbox_path.stat().st_size
        offset = cursor.byte_offset
        line_no = cursor.line_number
        if actual_size < offset:
            # Inbox was rotated or truncated externally: rewind cleanly.
            offset = 0
            line_no = 0

        seen = set(cursor.seen_hashes)
        seen_list = list(cursor.seen_hashes)
        records: List[Dict[str, Any]] = []
        redaction_hits = 0

        with self.inbox_path.open("rb") as fh:
            fh.seek(offset)
            while True:
                if limit is not None and len(records) >= limit:
                    break
                raw_line = fh.readline()
                if not raw_line:
                    break
                # Skip incomplete trailing line if file is actively being appended without newline
                if not raw_line.endswith(b"\n") and fh.tell() == actual_size:
                    try:
                        json.loads(raw_line.decode("utf-8-sig"))
                    except Exception:
                        break
                offset = fh.tell()
                line_no += 1
                text = raw_line.decode("utf-8-sig", errors="replace").strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                redacted_obj, hits = redact_value(obj)
                redaction_hits += hits
                rec_hash = _record_content_hash(redacted_obj)
                if deduplicate and rec_hash in seen:
                    continue
                seen.add(rec_hash)
                seen_list.append(rec_hash)
                if len(seen_list) > MAX_SEEN_HASHES:
                    evicted = seen_list.pop(0)
                    seen.discard(evicted)
                redacted_obj["_oflo_sample_hash"] = rec_hash
                records.append(redacted_obj)

        next_cursor = InboxCursorState(
            schema_version=cursor.schema_version,
            byte_offset=offset,
            line_number=line_no,
            file_size=actual_size,
            seen_hashes=seen_list,
            redactions_total=cursor.redactions_total + redaction_hits,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        return records, next_cursor, redaction_hits

    def consume_new_records(
        self,
        *,
        limit: Optional[int] = None,
        deduplicate: bool = True,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Read and atomically commit cursor progress."""
        records, next_cursor, hits = self.read_new_records(limit=limit, deduplicate=deduplicate)
        self.commit(next_cursor)
        return records, hits


# ---------------------------------------------------------------------------
# Process Liveness & run-lock.json Coordinator
# ---------------------------------------------------------------------------


def is_pid_alive(pid: int) -> bool:
    """Cross-platform live-PID check matching Rust's ``supervisor.rs`` semantics."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_lock_timestamp_stale(existing: Mapping[str, Any], max_age_sec: float = 120.0) -> bool:
    raw_ts = existing.get("updatedUtc") or existing.get("startedUtc")
    if not raw_ts:
        return True
    try:
        ts_str = str(raw_ts).replace("Z", "+00:00")
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() > max_age_sec
    except Exception:
        return True


class RunLockError(RuntimeError):
    """Raised when ``run-lock.json`` is held by another live training process."""


# In-process holders so a second RunLockManager cannot steal a live lock just
# because both managers share the same PID. Leftover files from a previous run
# in this PID (crash/restart) are still reclaimable.
_HELD_RUN_LOCKS: Dict[str, str] = {}


def _run_lock_key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


class RunLockManager:
    """Manages ``<state_dir>/run-lock.json`` using live ``--host-pid``."""

    def __init__(
        self,
        state_dir: Path | str,
        run_id: str,
        *,
        host_pid: Optional[int] = None,
        mode: str = "container_cluster",
    ) -> None:
        self.state_dir = Path(state_dir)
        self.lock_path = self.state_dir / "run-lock.json"
        self.run_id = run_id
        self.effective_pid = int(host_pid) if (host_pid is not None and int(host_pid) > 0) else os.getpid()
        self.container_pid = os.getpid()
        self.mode = mode
        self._acquired = False
        self._started_utc = ""

    def acquire(self, *, force: bool = False) -> Dict[str, Any]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        lock_key = _run_lock_key(self.lock_path)
        with file_lock(self.lock_path):
            held_run = _HELD_RUN_LOCKS.get(lock_key)
            if held_run and held_run != self.run_id and not force:
                raise RunLockError(
                    f"Active training run {held_run!r} holds {self.lock_path} in this process."
                )
            if self.lock_path.is_file() and not force:
                try:
                    existing = read_json(self.lock_path, default={})
                except Exception:
                    existing = {}
                if isinstance(existing, dict):
                    ex_pid = int(existing.get("pid") or 0)
                    ex_run = str(existing.get("runId") or "")
                    ex_host_pid = int(existing.get("hostPid") or ex_pid)
                    ex_container_pid = int(existing.get("containerPid") or 0)
                    is_self_pid = ex_pid == os.getpid() or ex_pid == self.effective_pid
                    is_stale_container_pid1 = (
                        ex_pid == 1
                        and ex_host_pid == 1
                        and ex_container_pid == 1
                        and _is_lock_timestamp_stale(existing)
                    )
                    if (
                        ex_pid > 0
                        and ex_run != self.run_id
                        and not is_self_pid
                        and not is_stale_container_pid1
                        and is_pid_alive(ex_pid)
                    ):
                        raise RunLockError(
                            f"Active training run {ex_run!r} holds {self.lock_path} (live pid={ex_pid})."
                        )
            now = datetime.now(timezone.utc).isoformat()
            self._started_utc = now
            payload = {
                "pid": self.effective_pid,
                "hostPid": self.effective_pid,
                "containerPid": self.container_pid,
                "runId": self.run_id,
                "mode": self.mode,
                "startedUtc": now,
                "updatedUtc": now,
            }
            atomic_write_json(self.lock_path, payload)
            _HELD_RUN_LOCKS[lock_key] = self.run_id
            self._acquired = True
            return payload

    def heartbeat(self) -> None:
        if not self._acquired:
            return
        with file_lock(self.lock_path):
            if not self.lock_path.is_file():
                return
            current = read_json(self.lock_path, default={})
            if isinstance(current, dict) and current.get("runId") == self.run_id:
                current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
                atomic_write_json(self.lock_path, current)

    def release(self) -> None:
        if not self._acquired:
            return
        lock_key = _run_lock_key(self.lock_path)
        with file_lock(self.lock_path):
            if self.lock_path.is_file():
                try:
                    current = read_json(self.lock_path, default={})
                except Exception:
                    current = {}
                if not isinstance(current, dict) or current.get("runId") in (None, "", self.run_id):
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            if _HELD_RUN_LOCKS.get(lock_key) == self.run_id:
                _HELD_RUN_LOCKS.pop(lock_key, None)
        self._acquired = False

    def __enter__(self) -> "RunLockManager":
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------
# MonitorModels.cs TrainingStatus Atomic Writer
# ---------------------------------------------------------------------------

MONITOR_TRAINING_STATUS_KEYS = frozenset(
    {
        "state",
        "stage",
        "stageDetail",
        "stageIndex",
        "stageTotal",
        "startedUtc",
        "updatedUtc",
        "elapsedSec",
        "etaSec",
        "step",
        "totalSteps",
        "epoch",
        "totalEpochs",
        "progressPct",
        "loss",
        "startLoss",
        "bestLoss",
        "evalLoss",
        "learningRate",
        "gradNorm",
        "trainTokensPerSec",
        "samplesPerSec",
        "lossHistory",
        "evalLossHistory",
        "datasetRows",
        "holdoutRows",
        "adapterVersion",
        "baseModelLabel",
        "loraConfigSummary",
        "logTail",
        "lastResult",
        "activeVersion",
        "pid",
        "stopRequested",
        "testingLoss",
        "testingLossHistory",
        "testingLossStepIndices",
        "lossStepIndices",
        "lossHistoryStartStep",
        "globalStep",
        "candidateVersion",
        "method",
        "datasets",
        "baseModelTag",
        "baseModelDigest",
        "grpoMeanReward",
        "grpoPassRate",
        "grpoKlDivergence",
        "dpoRewardMargin",
        "dpoWinAccuracy",
        "clusterTrainingActive",
        "participatingNodes",
        "syncStrategy",
        "combinedVramMb",
        "clusterSyncRound",
        "clusterCoordinatorUrl",
        "trainingSessionId",
        "runOrigin",
        "freshSession",
        "parallelismMode",
        "clusterError",
        "degradedSoloReason",
        "continuousEnabled",
        "round",
        "completedRounds",
        "loopHealth",
        "pauseReason",
        "bestEvalLoss",
        "bestTestingLoss",
        "bestAdapterVersion",
        "rollbackCount",
        "consecutiveFailures",
        "consecutiveRejections",
        "promotedCount",
    }
)


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump(mode="json"))
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return dict(vars(obj))


def _stage_index_for_state(state: str) -> Tuple[str, int]:
    st = (state or "idle").lower()
    mapping = {
        "idle": ("idle", 0),
        "starting": ("startup", 1),
        "preflight": ("preflight", 1),
        "calibrating": ("calibrating", 2),
        "running": ("training", 3),
        "syncing": ("syncing", 3),
        "paused": ("paused", 3),
        "recovering": ("recovering", 3),
        "evaluating": ("evaluating", 4),
        "stopping": ("checkpointing", 4),
        "exporting": ("export_adapter", 4),
        "completed": ("completed", 5),
        "failed": ("failed", 5),
        "error": ("failed", 5),
    }
    return mapping.get(st, (st, 3))


class OfloStatusBridge:
    """Projects ``TelemetrySnapshot`` updates atomically into ``training-status.json``."""

    def __init__(
        self,
        status_path: Path | str,
        *,
        host_pid: Optional[int] = None,
        run_id: str = "",
        base_model_label: str = "",
        lora_config_summary: str = "",
        coordinator_url: str = "",
        run_origin: str = "container_cluster",
    ) -> None:
        self.status_path = Path(status_path)
        self.host_pid = int(host_pid) if (host_pid is not None and int(host_pid) > 0) else os.getpid()
        self.run_id = run_id
        self.base_model_label = base_model_label
        self.lora_config_summary = lora_config_summary
        self.coordinator_url = coordinator_url
        self.run_origin = run_origin
        self._started_mono = time.monotonic()
        self._started_utc = datetime.now(timezone.utc).isoformat()

    def write_snapshot(
        self,
        snapshot: Any,
        *,
        fresh_session: bool = False,
        log_line: Optional[str] = None,
        datasets: Optional[Sequence[str]] = None,
        dataset_rows: Optional[int] = None,
        adapter_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically update ``training-status.json`` matching ``MonitorModels.cs``."""
        snap = _to_plain_dict(snapshot)
        now_utc = str(snap.get("timestamp_utc") or datetime.now(timezone.utc).isoformat())
        state = str(snap.get("state") or "running")
        stage_name, stage_idx = _stage_index_for_state(state)

        step = int(snap.get("step") or 0)
        total_steps = int(snap.get("total_steps") or 0)
        progress_pct = round(min(100.0, (step / total_steps) * 100.0), 2) if total_steps > 0 else 0.0
        elapsed_sec = max(0, int(time.monotonic() - self._started_mono))
        eta_sec: Optional[int] = None
        if step > 0 and total_steps > step and elapsed_sec > 0:
            eta_sec = int(round((elapsed_sec / float(step)) * float(total_steps - step)))

        nodes_raw = snap.get("nodes") or []
        nodes = [_to_plain_dict(n) for n in nodes_raw]
        participating = [
            str(n.get("hostname") or n.get("node_id") or "")
            for n in nodes
            if (n.get("hostname") or n.get("node_id"))
        ]
        combined_vram_mb = sum(int(n.get("mem_total_mb") or 0) for n in nodes)

        parallelism_mode = str(snap.get("parallelism_mode") or "solo")
        workload = str(snap.get("workload") or snap.get("method") or "sft").lower()
        trainer_backend = str(snap.get("trainer_backend") or "native")
        wm = _to_plain_dict(snap.get("workload_metrics"))

        cluster_error_raw = snap.get("cluster_error")
        cluster_error = redact_secrets(str(cluster_error_raw))[0] if cluster_error_raw else ""
        degraded_raw = snap.get("degraded_solo_reason")
        degraded_reason = redact_secrets(str(degraded_raw))[0] if degraded_raw else ""

        effective_pid = int(snap.get("host_pid") or 0) or self.host_pid

        with file_lock(self.status_path):
            current = read_json(self.status_path, default={})
            if not isinstance(current, dict) or fresh_session:
                current = {}

            loss_val = float(snap["loss"]) if _is_finite(snap.get("loss")) else None
            eval_loss_val = float(snap["eval_loss"]) if _is_finite(snap.get("eval_loss")) else None
            grad_norm_val = float(snap["grad_norm"]) if _is_finite(snap.get("grad_norm")) else None
            lr_val = float(snap["learning_rate"]) if _is_finite(snap.get("learning_rate")) else None
            tps_val = float(snap["tokens_per_sec"]) if _is_finite(snap.get("tokens_per_sec")) else 0.0

            loss_hist: List[float] = [] if fresh_session else [
                float(x) for x in (current.get("lossHistory") or []) if _is_finite(x)
            ]
            loss_steps: List[int] = [] if fresh_session else [
                int(x) for x in (current.get("lossStepIndices") or [])
            ]
            if loss_val is not None and (not loss_steps or loss_steps[-1] != step):
                loss_hist.append(loss_val)
                loss_steps.append(step)
                if len(loss_hist) > 120:
                    loss_hist = loss_hist[-120:]
                    loss_steps = loss_steps[-120:]

            eval_hist: List[float] = [] if fresh_session else [
                float(x)
                for x in (current.get("testingLossHistory") or current.get("evalLossHistory") or [])
                if _is_finite(x)
            ]
            eval_steps: List[int] = [] if fresh_session else [
                int(x) for x in (current.get("testingLossStepIndices") or [])
            ]
            if eval_loss_val is not None:
                eval_hist.append(eval_loss_val)
                eval_steps.append(max(0, len(loss_hist) - 1))
                if len(eval_hist) > 120:
                    eval_hist = eval_hist[-120:]
                    eval_steps = eval_steps[-120:]
            elif not fresh_session and eval_hist:
                eval_loss_val = eval_hist[-1]

            start_loss = current.get("startLoss")
            if not _is_finite(start_loss) and loss_val is not None:
                start_loss = loss_val
            best_loss = current.get("bestLoss")
            if loss_val is not None and (not _is_finite(best_loss) or loss_val < float(best_loss)):
                best_loss = loss_val

            log_tail: List[str] = [] if fresh_session else list(current.get("logTail") or [])
            if log_line:
                clean_line, _ = redact_secrets(log_line)
                log_tail.append(clean_line)
                if len(log_tail) > 16:
                    log_tail = log_tail[-16:]

            continuous_enabled = bool(
                snap.get("continuous_enabled")
                if snap.get("continuous_enabled") is not None
                else (False if fresh_session else current.get("continuousEnabled", False))
            )
            round_num = int(
                snap.get("round")
                if snap.get("round") is not None
                else (0 if fresh_session else (current.get("round") or 0))
            )
            completed_rounds = int(
                snap.get("completed_rounds")
                if snap.get("completed_rounds") is not None
                else (0 if fresh_session else (current.get("completedRounds") or 0))
            )
            loop_health = str(
                snap.get("loop_health")
                or ("healthy" if fresh_session else (current.get("loopHealth") or "healthy"))
            )
            pause_reason_raw = snap.get("pause_reason")
            if pause_reason_raw:
                pause_reason = redact_secrets(str(pause_reason_raw))[0]
            elif state == "paused" and not fresh_session:
                pause_reason = str(current.get("pauseReason") or "")
            else:
                pause_reason = ""

            best_eval_raw = snap.get("best_eval_loss")
            if _is_finite(best_eval_raw):
                best_eval_loss: Optional[float] = float(best_eval_raw)
            elif not fresh_session and _is_finite(current.get("bestEvalLoss")):
                best_eval_loss = float(current["bestEvalLoss"])
            else:
                best_eval_loss = None

            best_adapter_raw = snap.get("best_adapter_version")
            if best_adapter_raw:
                best_adapter_version = str(best_adapter_raw)
            elif not fresh_session:
                best_adapter_version = str(current.get("bestAdapterVersion") or "")
            else:
                best_adapter_version = ""

            rollback_count = int(
                snap.get("rollback_count")
                if snap.get("rollback_count") is not None
                else (0 if fresh_session else (current.get("rollbackCount") or 0))
            )
            consecutive_failures = int(
                snap.get("consecutive_failures")
                if snap.get("consecutive_failures") is not None
                else (0 if fresh_session else (current.get("consecutiveFailures") or 0))
            )
            consecutive_rejections = int(
                snap.get("consecutive_rejections")
                if snap.get("consecutive_rejections") is not None
                else (0 if fresh_session else (current.get("consecutiveRejections") or 0))
            )
            promoted_count = int(
                snap.get("promoted_count")
                if snap.get("promoted_count") is not None
                else (0 if fresh_session else (current.get("promotedCount") or 0))
            )

            if cluster_error:
                stage_detail = cluster_error
            elif state == "paused" and pause_reason:
                stage_detail = f"Paused ({pause_reason}) | round {round_num} | step {step}"
            elif continuous_enabled:
                stage_detail = (
                    f"{workload.upper()} ({trainer_backend}) | {parallelism_mode} | "
                    f"round {round_num} | step {step}"
                )
            else:
                stage_detail = f"{workload.upper()} ({trainer_backend}) | {parallelism_mode} | step {step}/{total_steps}"

            primary_node = nodes[0] if nodes else {}
            hardware_backend = str(snap.get("hardware_backend") or primary_node.get("backend") or "cpu")
            runtime_mode = str(snap.get("runtime_mode") or "docker_nat")
            active_link_class = str(snap.get("active_link_class") or primary_node.get("link_class") or "lan_ethernet")
            rtt_ms = snap.get("rtt_ms") if snap.get("rtt_ms") is not None else primary_node.get("rtt_ms")
            goodput_mbps = (
                snap.get("goodput_mbps")
                if snap.get("goodput_mbps") is not None
                else primary_node.get("goodput_mbps")
            )
            camel_devices = [
                {
                    "nodeId": str(n.get("node_id") or ""),
                    "hostname": str(n.get("hostname") or n.get("node_id") or ""),
                    "role": str(n.get("role") or "worker"),
                    "deviceBackend": str(n.get("backend") or "cpu"),
                    "deviceName": str(n.get("device_name") or ""),
                    "utilizationPct": float(n.get("utilization_pct") or 0.0),
                    "memUsedMb": int(n.get("mem_used_mb") or 0),
                    "memTotalMb": int(n.get("mem_total_mb") or 0),
                    "tempC": n.get("temp_c"),
                    "linkClass": str(n.get("link_class") or active_link_class),
                    "rttMs": n.get("rtt_ms"),
                    "goodputMbps": n.get("goodput_mbps"),
                    "stageIndex": n.get("stage_index"),
                    "layerRange": n.get("layer_range"),
                    "tokensPerSec": float(n.get("tokens_per_sec") or 0.0),
                    "healthy": bool(n.get("healthy", True)),
                    "error": n.get("error"),
                }
                for n in nodes
            ]

            current.update(
                {
                    "state": state,
                    "stage": stage_name,
                    "stageDetail": stage_detail,
                    "stageIndex": stage_idx,
                    "stageTotal": 5,
                    "startedUtc": current.get("startedUtc") or self._started_utc,
                    "updatedUtc": now_utc,
                    "elapsedSec": elapsed_sec,
                    "etaSec": eta_sec,
                    "step": step,
                    "globalStep": step,
                    "totalSteps": total_steps,
                    "epoch": float(snap.get("epoch") or 0.0),
                    "totalEpochs": float(snap.get("total_epochs") or 1.0),
                    "progressPct": progress_pct,
                    "loss": loss_val,
                    "startLoss": start_loss,
                    "bestLoss": best_loss,
                    "evalLoss": eval_loss_val,
                    "testingLoss": eval_loss_val,
                    "learningRate": lr_val,
                    "gradNorm": grad_norm_val,
                    "trainTokensPerSec": tps_val,
                    "samplesPerSec": float(snap.get("samples_per_sec") or 0.0),
                    "lossHistory": loss_hist,
                    "lossStepIndices": loss_steps,
                    "lossHistoryStartStep": loss_steps[0] if loss_steps else 0,
                    "evalLossHistory": list(eval_hist),
                    "testingLossHistory": list(eval_hist),
                    "testingLossStepIndices": list(eval_steps),
                    "datasetRows": int(dataset_rows) if dataset_rows is not None else int(current.get("datasetRows") or 0),
                    "holdoutRows": int(current.get("holdoutRows") or 0),
                    "adapterVersion": adapter_version or best_adapter_version or str(current.get("adapterVersion") or ""),
                    "candidateVersion": str(current.get("candidateVersion") or ""),
                    "baseModelLabel": self.base_model_label or str(current.get("baseModelLabel") or ""),
                    "loraConfigSummary": self.lora_config_summary or str(current.get("loraConfigSummary") or ""),
                    "logTail": log_tail,
                    "lastResult": "error" if cluster_error else ("ok" if state == "completed" else str(current.get("lastResult") or "")),
                    "activeVersion": best_adapter_version or str(current.get("activeVersion") or "base"),
                    "pid": effective_pid,
                    "stopRequested": bool(state == "stopping" or snap.get("stop_requested", False)),
                    "continuousEnabled": continuous_enabled,
                    "round": round_num,
                    "completedRounds": completed_rounds,
                    "loopHealth": loop_health,
                    "pauseReason": pause_reason,
                    "bestEvalLoss": best_eval_loss,
                    "bestTestingLoss": best_eval_loss,
                    "bestAdapterVersion": best_adapter_version,
                    "rollbackCount": rollback_count,
                    "consecutiveFailures": consecutive_failures,
                    "consecutiveRejections": consecutive_rejections,
                    "promotedCount": promoted_count,
                    "method": workload,
                    "datasets": list(datasets) if datasets is not None else list(current.get("datasets") or []),
                    "baseModelTag": str(current.get("baseModelTag") or self.base_model_label),
                    "baseModelDigest": str(current.get("baseModelDigest") or ""),
                    "grpoMeanReward": wm.get("grpo_mean_reward"),
                    "grpoPassRate": wm.get("grpo_pass_rate"),
                    "grpoKlDivergence": wm.get("grpo_kl_divergence"),
                    "dpoRewardMargin": wm.get("dpo_reward_margin"),
                    "dpoWinAccuracy": wm.get("dpo_win_accuracy"),
                    "clusterTrainingActive": bool(
                        state.lower() not in ("idle", "completed", "failed", "error", "stopped")
                        and (len(participating) > 1 or parallelism_mode != "solo")
                    ),
                    "participatingNodes": participating,
                    "syncStrategy": parallelism_mode,
                    "combinedVramMb": combined_vram_mb,
                    "clusterSyncRound": int(snap.get("sync_round") or snap.get("cluster_sync_round") or current.get("clusterSyncRound") or 0),
                    "clusterCoordinatorUrl": self.coordinator_url or str(current.get("clusterCoordinatorUrl") or ""),
                    "trainingSessionId": str(snap.get("run_id") or self.run_id),
                    "runOrigin": self.run_origin,
                    "freshSession": bool(fresh_session),
                    "parallelismMode": parallelism_mode,
                    "clusterError": cluster_error,
                    "degradedSoloReason": degraded_reason,
                    # Forward-compatible containerized telemetry extensions (locked with rust-orch #12)
                    "containerEngine": True,
                    "trainerBackend": trainer_backend,
                    "hardwareBackend": hardware_backend,
                    "runtimeMode": runtime_mode,
                    "activeLinkClass": active_link_class,
                    "rttMs": rtt_ms,
                    "goodputMbps": goodput_mbps,
                    "devices": camel_devices,
                    "nodes": nodes,
                    "strataTraining": _format_strata_telemetry_camel(
                        snap.get("strata_training") or snap.get("strataTraining")
                    ),
                    "exportedGgufLoraPath": (
                        snap.get("exported_gguf_lora_path")
                        or snap.get("exportedGgufLoraPath")
                        or current.get("exportedGgufLoraPath")
                    ),
                }
            )
            atomic_write_json(self.status_path, current)
            return current


def _format_strata_telemetry_camel(raw: Any) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    d = _to_plain_dict(raw)
    if not d:
        return None
    return {
        "active": bool(d.get("active", False)),
        "fitTier": str(d.get("fit_tier") or d.get("fitTier") or "vram_only"),
        "vramHitRate": float(d.get("vram_hit_rate", d.get("vramHitRate", 0.0)) or 0.0),
        "ramHitRate": float(d.get("ram_hit_rate", d.get("ramHitRate", 0.0)) or 0.0),
        "nvmeHitRate": float(d.get("nvme_hit_rate", d.get("nvmeHitRate", 0.0)) or 0.0),
        "nvmeReadMbps": float(d.get("nvme_read_mbps", d.get("nvmeReadMbps", 0.0)) or 0.0),
        "h2dOverlapPct": float(d.get("h2d_overlap_pct", d.get("h2dOverlapPct", 0.0)) or 0.0),
        "vramCacheUsedMb": float(d.get("vram_cache_used_mb", d.get("vramCacheUsedMb", 0.0)) or 0.0),
        "vramCacheBudgetMb": float(d.get("vram_cache_budget_mb", d.get("vramCacheBudgetMb", 0.0)) or 0.0),
        "ramCacheUsedMb": float(d.get("ram_cache_used_mb", d.get("ramCacheUsedMb", 0.0)) or 0.0),
        "ramCacheBudgetMb": float(d.get("ram_cache_budget_mb", d.get("ramCacheBudgetMb", 0.0)) or 0.0),
        "nvmeCacheUsedMb": float(d.get("nvme_cache_used_mb", d.get("nvmeCacheUsedMb", 0.0)) or 0.0),
        "cacheOomEvictions": int(d.get("cache_oom_evictions", d.get("cacheOomEvictions", 0)) or 0),
        "routedExpertLora": bool(d.get("routed_expert_lora", d.get("routedExpertLora", False))),
        "exportedGgufLoraPath": d.get("exported_gguf_lora_path") or d.get("exportedGgufLoraPath"),
    }
