#!/usr/bin/env python3
"""Cross-process locked cursor state & non-repeating session seed helpers.

Implements shared Contract C for dataset_packs.py, dataset_stream.py, and
prepare_dataset.py by reusing status_writer.file_lock() and writing via
unique `<name>.<pid>.<uuid8>.tmp` atomic replace.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, TypeVar

try:
    from status_writer import (
        _backup_path_for as _sw_backup_path_for,
        _replace_with_retry as _sw_replace_with_retry,
        file_lock as _sw_file_lock,
        read_json_backup as _sw_read_json_backup,
        rotate_validated_json_backup as _sw_rotate_validated_json_backup,
    )
except ImportError:  # pragma: no cover - fallback when imported out of package root
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from status_writer import (
        _backup_path_for as _sw_backup_path_for,
        _replace_with_retry as _sw_replace_with_retry,
        file_lock as _sw_file_lock,
        read_json_backup as _sw_read_json_backup,
        rotate_validated_json_backup as _sw_rotate_validated_json_backup,
    )

CURSOR_SCHEMA_VERSION = 2
MAX_RECENT_HASHES = 20000
MAX_FRESH_EVAL_HASHES = 5000
MAX_EVAL_LOCKOUT_HASHES = 50000

_T = TypeVar("_T")
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: Dict[str, threading.Lock] = {}


def _get_thread_lock(key: str) -> threading.Lock:
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


def _dedupe_bounded_tail(items: Iterable[str], max_items: int) -> List[str]:
    """Deduplicate non-empty strings keeping most recent occurrences up to max_items."""
    cap = max(0, int(max_items))
    if cap == 0:
        return []
    seen: Set[str] = set()
    kept_rev: List[str] = []
    as_list = [str(x).strip() for x in items if x is not None and str(x).strip()]
    for val in reversed(as_list):
        if val in seen:
            continue
        seen.add(val)
        kept_rev.append(val)
        if len(kept_rev) >= cap:
            break
    kept_rev.reverse()
    return kept_rev


def _append_bounded_unique(
    existing: List[str],
    new_items: Iterable[str],
    max_items: int,
) -> Tuple[List[str], int]:
    """Append unique new_items onto existing (FIFO ring buffer), returning (result, added_count)."""
    cap = max(0, int(max_items))
    if cap == 0:
        return [], 0
    seen_existing: Set[str] = set()
    clean_existing: List[str] = []
    for x in existing:
        s = str(x).strip() if x is not None else ""
        if s and s not in seen_existing:
            seen_existing.add(s)
            clean_existing.append(s)

    added = 0
    for x in new_items:
        s = str(x).strip() if x is not None else ""
        if not s or s in seen_existing:
            continue
        seen_existing.add(s)
        clean_existing.append(s)
        added += 1

    if len(clean_existing) > cap:
        clean_existing = clean_existing[-cap:]
    return clean_existing, added


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write UTF-8 LF JSON via `<name>.<pid>.<uuid8>.tmp` + fsync + validated `.bak` + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    tmp_path = path.parent / f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _sw_rotate_validated_json_backup(path)
        _sw_replace_with_retry(tmp_path, path, attempts=8, base_delay=0.03)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path | str, content: str) -> None:
    """Atomically write UTF-8 LF text via `<name>.<pid>.<uuid8>.tmp` + fsync + Windows-safe os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        _sw_replace_with_retry(tmp_path, target, attempts=8, base_delay=0.03)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_json_dict(path: Path, retries: int = 5) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    corrupt_reason: Optional[str] = None
    for attempt in range(max(1, retries)):
        try:
            text = path.read_text(encoding="utf-8-sig")
            if not text.strip():
                corrupt_reason = "empty_file"
                break
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
            corrupt_reason = f"expected_dict_got_{type(obj).__name__}"
            break
        except (PermissionError, json.JSONDecodeError) as exc:
            corrupt_reason = str(exc)
            if attempt + 1 >= retries:
                break
            time.sleep(0.02 * (attempt + 1))
        except OSError as exc:
            corrupt_reason = str(exc)
            break

    recovered, bak_obj = _sw_read_json_backup(path, expected_dict=True)
    if recovered and isinstance(bak_obj, dict):
        bak_path = _sw_backup_path_for(path)
        print(
            f"[dataset_cursor] WARN: corrupt JSON at {path} ({corrupt_reason}); recovered from {bak_path}",
            file=sys.stderr,
            flush=True,
        )
        return bak_obj
    return None


@dataclass
class CursorState:
    schema_version: int = CURSOR_SCHEMA_VERSION
    offsets: Dict[str, int] = field(default_factory=dict)
    local_offsets: Dict[str, int] = field(default_factory=dict)
    local_epochs: Dict[str, int] = field(default_factory=dict)
    pack_positions: Dict[str, int] = field(default_factory=dict)
    recent_hashes: List[str] = field(default_factory=list)
    fresh_eval_hashes: List[str] = field(default_factory=list)
    eval_lockout_hashes: List[str] = field(default_factory=list)
    fresh_eval_offsets: Dict[str, int] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    def enforce_bounds(
        self,
        *,
        max_recent: int = MAX_RECENT_HASHES,
        max_fresh_eval: int = MAX_FRESH_EVAL_HASHES,
        max_eval_lockout: int = MAX_EVAL_LOCKOUT_HASHES,
    ) -> None:
        self.schema_version = CURSOR_SCHEMA_VERSION
        self.offsets = {str(k): int(v) for k, v in (self.offsets or {}).items()}
        self.local_offsets = {str(k): max(0, int(v)) for k, v in (self.local_offsets or {}).items()}
        self.local_epochs = {str(k): max(0, int(v)) for k, v in (self.local_epochs or {}).items()}
        self.pack_positions = {str(k): int(v) for k, v in (self.pack_positions or {}).items()}
        self.fresh_eval_offsets = {str(k): int(v) for k, v in (self.fresh_eval_offsets or {}).items()}
        self.recent_hashes = _dedupe_bounded_tail(self.recent_hashes or [], max_recent)
        self.fresh_eval_hashes = _dedupe_bounded_tail(self.fresh_eval_hashes or [], max_fresh_eval)
        self.eval_lockout_hashes = _dedupe_bounded_tail(self.eval_lockout_hashes or [], max_eval_lockout)

    def to_dict(self) -> Dict[str, Any]:
        self.enforce_bounds()
        out: Dict[str, Any] = dict(self.extras) if self.extras else {}
        out["schema_version"] = int(self.schema_version)
        out["offsets"] = dict(self.offsets)
        out["local_offsets"] = dict(self.local_offsets)
        out["local_epochs"] = dict(self.local_epochs)
        out["pack_positions"] = dict(self.pack_positions)
        out["fresh_eval_offsets"] = dict(self.fresh_eval_offsets)
        out["recent_hashes"] = list(self.recent_hashes)
        out["fresh_eval_hashes"] = list(self.fresh_eval_hashes)
        out["eval_lockout_hashes"] = list(self.eval_lockout_hashes)
        return out

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "CursorState":
        if not isinstance(data, dict):
            return cls()
        known = {
            "schema_version",
            "offsets",
            "local_offsets",
            "local_epochs",
            "pack_positions",
            "fresh_eval_offsets",
            "recent_hashes",
            "fresh_eval_hashes",
            "eval_lockout_hashes",
        }
        extras = {k: v for k, v in data.items() if k not in known}

        def _int_map(raw: Any) -> Dict[str, int]:
            if not isinstance(raw, dict):
                return {}
            out: Dict[str, int] = {}
            for k, v in raw.items():
                try:
                    out[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
            return out

        def _str_list(raw: Any) -> List[str]:
            if not isinstance(raw, list):
                return []
            return [str(x).strip() for x in raw if x is not None and str(x).strip()]

        state = cls(
            schema_version=CURSOR_SCHEMA_VERSION,
            offsets=_int_map(data.get("offsets")),
            local_offsets=_int_map(data.get("local_offsets")),
            local_epochs=_int_map(data.get("local_epochs")),
            pack_positions=_int_map(data.get("pack_positions")),
            recent_hashes=_str_list(data.get("recent_hashes")),
            fresh_eval_hashes=_str_list(data.get("fresh_eval_hashes")),
            eval_lockout_hashes=_str_list(data.get("eval_lockout_hashes")),
            fresh_eval_offsets=_int_map(data.get("fresh_eval_offsets")),
            extras=extras,
        )
        state.enforce_bounds()
        return state

    def total_local_epoch(self) -> int:
        return sum(max(0, int(v)) for v in (self.local_epochs or {}).values())


class LockedCursorStore:
    """Thread-safe and cross-process locked JSON cursor store using status_writer.file_lock."""

    def __init__(
        self,
        cursor_path: Path | str,
        lock_path: Optional[Path | str] = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.cursor_path = Path(cursor_path)
        self.timeout_sec = max(0.5, float(timeout_sec))
        if lock_path is not None:
            lp = Path(lock_path)
            self._lock_path = lp
            # status_writer.file_lock appends ".lock" to its target path
            if lp.name.endswith(".lock"):
                self._file_lock_target = Path(str(lp)[:-5])
            else:
                self._file_lock_target = lp
        else:
            self._file_lock_target = self.cursor_path
            self._lock_path = self.cursor_path.with_suffix(self.cursor_path.suffix + ".lock")
        try:
            self._thread_lock_key = str(self._lock_path.resolve()).lower()
        except OSError:
            self._thread_lock_key = str(self._lock_path).lower()

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    def _acquire(self):
        return _AcquireCtx(
            _get_thread_lock(self._thread_lock_key),
            self._file_lock_target,
            self.timeout_sec,
        )

    def _load_unlocked(self) -> CursorState:
        raw = _read_json_dict(self.cursor_path)
        return CursorState.from_dict(raw)

    def _save_unlocked(self, state: CursorState) -> None:
        payload = state.to_dict()
        _atomic_write_json(self.cursor_path, payload)

    def load(self) -> CursorState:
        with self._acquire():
            return self._load_unlocked()

    def update(self, mutator: Callable[[CursorState], _T]) -> _T:
        with self._acquire():
            state = self._load_unlocked()
            result = mutator(state)
            self._save_unlocked(state)
            return result

    def add_eval_lockout_hashes(
        self,
        hashes: Iterable[str],
        max_items: int = MAX_EVAL_LOCKOUT_HASHES,
    ) -> int:
        items = list(hashes)
        if not items:
            return 0

        def _mut(state: CursorState) -> int:
            updated, added = _append_bounded_unique(state.eval_lockout_hashes, items, max_items)
            state.eval_lockout_hashes = updated
            return added

        return self.update(_mut)

    def record_recent_hashes(
        self,
        hashes: Iterable[str],
        max_items: int = MAX_RECENT_HASHES,
    ) -> int:
        items = list(hashes)
        if not items:
            return 0

        def _mut(state: CursorState) -> int:
            updated, added = _append_bounded_unique(state.recent_hashes, items, max_items)
            state.recent_hashes = updated
            return added

        return self.update(_mut)

    def record_fresh_eval_hashes(
        self,
        hashes: Iterable[str],
        max_items: int = MAX_FRESH_EVAL_HASHES,
    ) -> int:
        items = list(hashes)
        if not items:
            return 0

        def _mut(state: CursorState) -> int:
            updated, added = _append_bounded_unique(state.fresh_eval_hashes, items, max_items)
            state.fresh_eval_hashes = updated
            return added

        return self.update(_mut)


class _AcquireCtx:
    """Acquire intra-process thread lock followed by cross-process status_writer.file_lock."""

    def __init__(self, thread_lock: threading.Lock, file_lock_target: Path, timeout_sec: float) -> None:
        self._thread_lock = thread_lock
        self._file_lock_target = file_lock_target
        self._timeout_sec = timeout_sec
        self._file_cm = None

    def __enter__(self) -> None:
        self._thread_lock.acquire()
        try:
            self._file_cm = _sw_file_lock(self._file_lock_target, timeout_sec=self._timeout_sec)
            self._file_cm.__enter__()
        except Exception:
            self._file_cm = None
            self._thread_lock.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._file_cm is not None:
                self._file_cm.__exit__(exc_type, exc, tb)
        finally:
            self._file_cm = None
            self._thread_lock.release()


def derive_session_seed(
    session_id: str,
    started_utc: str,
    round_num: int,
    cursor_epoch: int = 0,
    salt: str = "",
) -> int:
    """Derive a deterministic non-repeating 31-bit seed via SHA-256."""
    material = f"oflo-seed-v2|{session_id}|{started_utc}|{int(round_num)}|{int(cursor_epoch)}|{salt}"
    digest = hashlib.sha256(material.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def _canonical_row_fingerprint(raw_line: str) -> str:
    stripped = raw_line.strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return "raw:" + hashlib.sha256(stripped.encode("utf-8", errors="ignore")).hexdigest()
    if isinstance(obj, dict):
        for key in ("prompt_hash", "sha256"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return f"{key}:{val.strip().lower()}"
        canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return "json:" + hashlib.sha256(canonical.encode("utf-8", errors="ignore")).hexdigest()
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "json:" + hashlib.sha256(canonical.encode("utf-8", errors="ignore")).hexdigest()


def verify_disjoint_round_shards(
    shard_paths: Any,
    *,
    raise_on_overlap: bool = False,
) -> Dict[str, Any]:
    """Verify strictly ``0.00%`` row overlap across wired and Wi-Fi round shard JSONL files.

    Accepts either a sequence of paths (``[Path, ...]``) or a mapping of
    ``{shard_label: Path}``. Returns a structured overlap audit report.
    """
    if isinstance(shard_paths, dict):
        labeled: List[Tuple[str, Path]] = [(str(k), Path(v)) for k, v in shard_paths.items()]
    else:
        labeled = [(f"shard_{idx}:{Path(p).name}", Path(p)) for idx, p in enumerate(shard_paths)]

    shard_counts: Dict[str, int] = {}
    shard_sets: Dict[str, Set[str]] = {}
    within_shard_duplicates = 0
    total_rows = 0

    for label, path in labeled:
        seen_local: Set[str] = set()
        count = 0
        if path.is_file():
            for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
                s = raw_line.strip()
                if not s:
                    continue
                count += 1
                fp = _canonical_row_fingerprint(s)
                if fp in seen_local:
                    within_shard_duplicates += 1
                else:
                    seen_local.add(fp)
        shard_counts[label] = count
        shard_sets[label] = seen_local
        total_rows += count

    labels = [label for label, _ in labeled]
    overlapping_pairs: List[Dict[str, Any]] = []
    cross_shard_overlapping_fps: Set[str] = set()
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            la, lb = labels[i], labels[j]
            inter = shard_sets[la] & shard_sets[lb]
            if inter:
                cross_shard_overlapping_fps.update(inter)
                overlapping_pairs.append(
                    {
                        "shardA": la,
                        "shardB": lb,
                        "overlapCount": len(inter),
                        "sampleHashes": sorted(inter)[:5],
                    }
                )

    all_unique: Set[str] = set()
    for fps in shard_sets.values():
        all_unique.update(fps)

    # Exact count of cross-shard duplicate row occurrences (excluding within-shard duplicates)
    sum_unique_per_shard = sum(len(fps) for fps in shard_sets.values())
    cross_shard_overlap_count = max(0, sum_unique_per_shard - len(all_unique))
    overlap_ratio = float(cross_shard_overlap_count) / float(max(1, total_rows))
    overlap_pct = round(overlap_ratio * 100.0, 4)
    is_disjoint = cross_shard_overlap_count == 0

    report: Dict[str, Any] = {
        "isDisjoint": is_disjoint,
        "is_disjoint": is_disjoint,
        "shardCount": len(labeled),
        "totalRows": total_rows,
        "uniqueRows": len(all_unique),
        "overlapCount": cross_shard_overlap_count,
        "withinShardDuplicates": within_shard_duplicates,
        "overlapRatio": round(overlap_ratio, 6),
        "overlapPct": overlap_pct,
        "overlap_pct": overlap_pct,
        "shardCounts": shard_counts,
        "overlappingPairs": overlapping_pairs,
    }
    if raise_on_overlap and not is_disjoint:
        raise ValueError(
            f"Disjoint shard invariant violated: {cross_shard_overlap_count} overlapping rows "
            f"({overlap_pct:.4f}%) across {len(overlapping_pairs)} shard pair(s)"
        )
    return report
