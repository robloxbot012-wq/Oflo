"""
Streaming Dataset Feeder, Frozen Held-Out Test Set Builder & Post-Turn Cleanup.

Guarantees:
1. Frozen held-out test set (A:\\qwen4-lora\\datasets\\test.jsonl) is built once
   across Coding / Reasoning / Science / General / Local-Aide tasks and NEVER trained on.
2. Each training round streams a fresh non-overlapping slice from ungated HuggingFace
   datasets advancing persistent offsets in stream-cursor.json, mixed with verified local tasks.
3. cleanup_round_data() deletes the round temp JSONL, leftover tmp files, and consumed
   inbox rows right after training so disk and memory never accumulate.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import socket
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from dataset_cursor import (
    CURSOR_SCHEMA_VERSION,
    MAX_EVAL_LOCKOUT_HASHES,
    MAX_FRESH_EVAL_HASHES,
    MAX_RECENT_HASHES,
    CursorState,
    LockedCursorStore,
    _append_bounded_unique,
    atomic_write_text,
)

DEFAULT_CONFIG = Path(r"A:\qwen4-lora\config.json")
LOCAL_BUFFER_MAX_ROWS = 4000
HF_MAX_RETRIES = 2
MAX_ROW_CHARS = 8000
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "25")
_CURSOR_LOCK = threading.Lock()
_BUFFER_LOCK = threading.Lock()

SOURCE_TO_PACK: Dict[str, str] = {
    "magicoder": "coding",
    "opencode_reasoning": "coding",
    "openmath": "math",
    "bespoke_stratos": "reasoning",
    "gsm8k": "math",
    "writingprompts": "literature",
    "ultrafeedback_prose": "literature",
    "ultrafeedback_code": "coding",
    "ultrafeedback_general": "general",
    "sciq": "general",
    "smoltalk": "general",
}

# Disjoint per-source HF split bands so Train, Anchor (test_v2), Blind Audit (audit_test),
# and Rotating Fresh Eval (fresh_eval) never overlap and never run past dataset split EOF.
# Actual split sizes: sciq=11,679; bespoke_stratos=16,710; magicoder=110k; opencode/openmath/smoltalk=700k-1M+.
SOURCE_BANDS: Dict[str, Dict[str, int]] = {
    "magicoder":          {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 105000},
    "opencode_reasoning": {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
    "openmath":           {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
    "bespoke_stratos":    {"train_start": 250, "train_end": 9000,  "audit_start": 9500,  "fresh_start": 12000, "fresh_end": 16400},
    "sciq":               {"train_start": 250, "train_end": 7000,  "audit_start": 7200,  "fresh_start": 8600,  "fresh_end": 11500},
    "smoltalk":           {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
}
DEFAULT_BAND: Dict[str, int] = {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 100000}
SYSTEM_DEFAULT = (
    "You are Qwen, a concise and accurate coding, reasoning, science, and engineering assistant. "
    "Respond directly with verified facts, clean code, and exact answers."
)

REDACT_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._-]{16,}"),
    re.compile(r"(?i)\b(password|secret|api[_-]?key|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
]

_REDACT_COMBINED_RE = re.compile(
    "|".join(
        (
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
            r"\bsk-ant-[A-Za-z0-9_-]{12,}\b",
            r"\bsk-[A-Za-z0-9_-]{16,}\b",
            r"\bAIza[0-9A-Za-z_-]{20,}\b",
            r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b",
            r"\bAKIA[0-9A-Z]{16}\b",
            r"(?i:\bbearer\s+[A-Za-z0-9._-]{16,})",
            r"(?i:\b(?:password|secret|api[_-]?key|token)\s*[:=]\s*['\"]?[^\s'\"]{8,})",
        )
    )
)

_PACK_ID_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")


def log(msg: str) -> None:
    print(f"[dataset_stream] {msg}", flush=True)


def load_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_prompt_hash(text: str) -> str:
    norm = " ".join((text or "").lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


def redact_text(text: str) -> str:
    raw = text or ""
    if not raw:
        return ""
    return _REDACT_COMBINED_RE.sub("[REDACTED]", raw)


def is_clean_pair(user_text: str, assistant_text: str, min_chars: int = 80, max_chars: int = 3200) -> bool:
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if not u or not a:
        return False
    total = len(u) + len(a)
    if total < min_chars or total > max_chars:
        return False
    if len(a) < 12:
        return False
    if "password" in a.lower() and "[REDACTED]" in a:
        return False
    return True


def make_example(user_text: str, assistant_text: str, category: str, source_id: str, system_text: str = SYSTEM_DEFAULT) -> Dict[str, Any]:
    u = redact_text(user_text.strip())
    a = redact_text(assistant_text.strip())
    sys_msg = (system_text or SYSTEM_DEFAULT).strip()
    return {
        "category": category,
        "source": source_id,
        "prompt_hash": normalize_prompt_hash(u),
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ],
    }


def extract_example_from_hf_row(source_id: str, category: str, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sys_msg = SYSTEM_DEFAULT
    u, a = "", ""

    if source_id == "magicoder":
        u = str(row.get("instruction") or "")
        a = str(row.get("response") or "")
    elif source_id == "opencode_reasoning":
        u = str(row.get("input") or "")
        sol = str(row.get("solution") or row.get("output") or "")
        # Prefer concise final answer/solution without multi-thousand-token <think> monologues if too huge
        if "<think>" in sol and "</think>" in sol and len(sol) > 5500:
            sol = sol.split("</think>", 1)[1].strip() or sol
        a = sol
    elif source_id == "openmath":
        u = str(row.get("problem") or "")
        sol = str(row.get("generated_solution") or "")
        ans = str(row.get("expected_answer") or "").strip()
        a = sol if (not ans or ans in sol) else f"{sol.strip()}\n\nFinal Answer: {ans}"
    elif source_id == "bespoke_stratos":
        if row.get("system"):
            sys_msg = str(row["system"])[:800]
        convs = row.get("conversations") or []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            frm = str(turn.get("from") or turn.get("role") or "").lower()
            val = str(turn.get("value") or turn.get("content") or "")
            if frm in ("human", "user") and not u:
                u = val
            elif frm in ("gpt", "assistant") and u and not a:
                # Trim overlong <think> blocks so packed sequences cover diverse tasks efficiently
                if "<|begin_of_thought|>" in val and "<|end_of_thought|>" in val and len(val) > 5500:
                    val = val.split("<|end_of_thought|>", 1)[1].strip() or val
                a = val
                break
    elif source_id == "sciq":
        q = str(row.get("question") or "").strip()
        ans = str(row.get("correct_answer") or "").strip()
        sup = str(row.get("support") or "").strip()
        d1 = str(row.get("distractor1") or "").strip()
        d2 = str(row.get("distractor2") or "").strip()
        d3 = str(row.get("distractor3") or "").strip()
        if q and ans:
            opts = [o for o in [ans, d1, d2, d3] if o]
            random.Random(q).shuffle(opts)
            u = f"Science question: {q}"
            if len(opts) >= 2:
                u += "\nOptions: " + "; ".join(opts)
            a = f"{sup}\n\nAnswer: {ans}" if sup else f"Answer: {ans}"
    elif source_id == "smoltalk":
        msgs = row.get("messages") or []
        clean_msgs: List[Dict[str, str]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            r = str(m.get("role") or "").lower()
            c = str(m.get("content") or "").strip()
            if r in ("system", "user", "assistant") and c:
                clean_msgs.append({"role": r, "content": redact_text(c)})
        if len(clean_msgs) >= 2:
            users = [m["content"] for m in clean_msgs if m["role"] == "user"]
            assts = [m["content"] for m in clean_msgs if m["role"] == "assistant"]
            if users and assts:
                full_len = sum(len(m["content"]) for m in clean_msgs)
                if 80 <= full_len <= 6800:
                    return {
                        "category": category,
                        "source": source_id,
                        "prompt_hash": normalize_prompt_hash(users[0]),
                        "messages": clean_msgs[:6],
                    }
        return None
    else:
        u = str(row.get("prompt") or row.get("instruction") or "")
        a = str(row.get("response") or row.get("output") or "")

    # For science MCQs, total chars can be slightly shorter (~70+ with support/options)
    min_c = 55 if source_id == "sciq" else 90
    if not is_clean_pair(u, a, min_chars=min_c, max_chars=3200):
        return None
    return make_example(u, a, category, source_id, system_text=sys_msg)


def load_probe_hashes() -> Set[str]:
    hashes: Set[str] = set()
    for p in [
        Path(r"A:\qwen4-lora\benchmarks\local_aide_probes.jsonl"),
        Path(r"A:\qwen4-lora\benchmarks\aa_intelligence_probes.jsonl"),
    ]:
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = str(obj.get("prompt") or obj.get("question") or "")
                    if txt:
                        hashes.add(normalize_prompt_hash(txt))
                except Exception:
                    pass
    return hashes


def load_local_gold_examples(cfg: Dict[str, Any], exclude_hashes: Set[str]) -> List[Dict[str, Any]]:
    gold_path = Path(cfg.get("gold_dataset_path", r"A:\qwen4-lora\datasets\distilled\gold.jsonl"))
    out: List[Dict[str, Any]] = []
    if not gold_path.is_file():
        return out
    for line in gold_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj.get("messages"), list):
                users = [m.get("content", "") for m in obj["messages"] if isinstance(m, dict) and m.get("role") == "user"]
                assts = [m.get("content", "") for m in obj["messages"] if isinstance(m, dict) and m.get("role") == "assistant"]
                u = users[0] if users else ""
                a = assts[-1] if assts else ""
            else:
                u = str(obj.get("prompt") or "")
                a = str(obj.get("response") or "")
            h = normalize_prompt_hash(u)
            if h not in exclude_hashes and is_clean_pair(u, a, min_chars=60, max_chars=6800):
                out.append(make_example(u, a, "local_aide", "gold_distilled"))
        except Exception:
            continue
    return out


def read_local_inbox_examples(cfg: Dict[str, Any], exclude_hashes: Set[str], max_items: int = 32) -> Tuple[List[Dict[str, Any]], int]:
    inbox_path = Path(cfg.get("inbox_dataset_path", r"~\\local-aide\state\training-inbox.jsonl"))
    if not inbox_path.is_file():
        return [], 0
    lines = [ln for ln in inbox_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    out: List[Dict[str, Any]] = []
    seen = set(exclude_hashes)
    consumed_lines = 0
    for ln in lines:
        consumed_lines += 1
        try:
            obj = json.loads(ln)
            u = str(obj.get("prompt") or obj.get("userPrompt") or "")
            a = str(obj.get("response") or obj.get("reply") or "")
            sys_p = str(obj.get("systemPrompt") or obj.get("system") or SYSTEM_DEFAULT)
            h = normalize_prompt_hash(u)
            if h in seen:
                continue
            # Filter noisy tool/short/boilerplate replies
            if is_clean_pair(u, a, min_chars=120, max_chars=6500):
                seen.add(h)
                out.append(make_example(u, a, "local_aide", "local_inbox", system_text=sys_p[:800]))
                if len(out) >= max_items:
                    break
        except Exception:
            continue
    return out, consumed_lines


def _get_band(src_id: str) -> Dict[str, int]:
    return SOURCE_BANDS.get(src_id, DEFAULT_BAND)


def fits_eval_length(
    ex: Dict[str, Any],
    tokenizer: Any = None,
    max_tokens: int = 960,
    max_chars: int = 2400,
) -> bool:
    msgs = ex.get("messages") or []
    if len(msgs) < 2:
        return False
    total_chars = sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict))
    if total_chars < 55:
        return False
    if tokenizer is not None:
        try:
            has_tpl = bool(getattr(tokenizer, "chat_template", None))
            if has_tpl:
                full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            else:
                full_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs) + "\n"
                prompt_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs[:-1]) + "\n<|im_start|>assistant\n"
            full_ids = tokenizer(full_txt, truncation=False, add_special_tokens=False)["input_ids"]
            prompt_ids = tokenizer(prompt_txt, truncation=False, add_special_tokens=False)["input_ids"]
            if len(full_ids) < 12 or len(full_ids) > max_tokens:
                return False
            if len(full_ids) - len(prompt_ids) < 6:
                return False
            return True
        except Exception:
            pass
    return total_chars <= max_chars


def resolve_local_buffer_dir(cfg: Dict[str, Any]) -> Path:
    explicit = cfg.get("local_buffer_dir")
    if explicit:
        return Path(str(explicit))
    train_p = cfg.get("dataset_train_path")
    if train_p:
        return Path(str(train_p)).parent / "local_buffer"
    env_dir = (os.environ.get("OFLO_TRAINING_DIR") or os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    if env_dir:
        return Path(env_dir) / "datasets" / "local_buffer"
    return Path.home() / "oflo" / "training" / "datasets" / "local_buffer"


def _row_char_len(row: Dict[str, Any]) -> int:
    if isinstance(row.get("messages"), list):
        return sum(len(str(m.get("content") or "")) for m in row["messages"] if isinstance(m, dict))
    return sum(len(str(row.get(k) or "")) for k in ("prompt", "chosen", "rejected", "text", "response", "reference_solution"))


def _is_valid_cached_row(row: Any, max_chars: int = MAX_ROW_CHARS) -> bool:
    if not isinstance(row, dict):
        return False
    size = _row_char_len(row)
    if size < 16 or size > max_chars:
        return False
    if isinstance(row.get("messages"), list):
        return len(row["messages"]) >= 2
    if row.get("prompt") and row.get("chosen") and row.get("rejected"):
        return True
    if isinstance(row.get("text"), str) and row["text"].strip():
        return True
    if row.get("prompt"):
        return True
    return False


def append_to_local_buffer(
    buffer_dir: Path,
    pack_id: str,
    rows: List[Dict[str, Any]],
    max_rows: int = LOCAL_BUFFER_MAX_ROWS,
) -> int:
    """Persist curated rows opportunistically to ``local_buffer/<pack_id>.jsonl`` (deduped, capped)."""
    if not rows:
        return 0
    clean_pack = _PACK_ID_CLEAN_RE.sub("_", (pack_id or "general").strip().lower()) or "general"
    buffer_dir.mkdir(parents=True, exist_ok=True)
    buf_path = buffer_dir / f"{clean_pack}.jsonl"
    cap = max(1, int(max_rows))
    with _BUFFER_LOCK:
        existing: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        if buf_path.is_file():
            for ln in buf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if not _is_valid_cached_row(obj):
                    continue
                h = str(obj.get("prompt_hash") or obj.get("content_hash") or normalize_prompt_hash(json.dumps(obj, sort_keys=True)))
                if h in seen:
                    continue
                seen.add(h)
                existing.append(obj)
        added = 0
        for row in rows:
            if not _is_valid_cached_row(row):
                continue
            h = str(row.get("prompt_hash") or row.get("content_hash") or normalize_prompt_hash(json.dumps(row, sort_keys=True)))
            if h in seen:
                continue
            seen.add(h)
            existing.append(row)
            added += 1
        if added > 0:
            trimmed = existing[-cap:]
            payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in trimmed)
            atomic_write_text(buf_path, payload)
        return added


def load_local_buffer(
    buffer_dir: Path,
    pack_id: Optional[str] = None,
    exclude_hashes: Optional[Set[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load curated rows from ``local_buffer/<pack_id>.jsonl`` (or all packs when pack_id is None)."""
    if not buffer_dir.is_dir():
        return []
    excl = exclude_hashes or set()
    targets: List[Path]
    if pack_id:
        clean_pack = _PACK_ID_CLEAN_RE.sub("_", pack_id.strip().lower()) or "general"
        p = buffer_dir / f"{clean_pack}.jsonl"
        targets = [p] if p.is_file() else []
    else:
        targets = sorted(buffer_dir.glob("*.jsonl"))
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for path in targets:
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not _is_valid_cached_row(obj):
                continue
            ph = str(obj.get("prompt_hash") or "")
            if ph and (ph in excl or ph in seen):
                continue
            if ph:
                seen.add(ph)
            out.append(obj)
            if limit is not None and len(out) >= limit:
                return out
    return out


def _is_network_abort_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror)):
        return True
    msg = str(exc).lower()
    cls = type(exc).__name__.lower()
    if any(t in cls for t in ("localentrynotfound", "connecttimeout", "readtimeout", "connectionerror", "nameresolutionerror")):
        return True
    return any(
        tok in msg
        for tok in (
            "getaddrinfo",
            "errno 11001",
            "could not resolve",
            "failed to resolve",
            "nameresolutionerror",
            "temporary failure in name resolution",
            "connection timed out",
            "connecttimeout",
            "connectionerror",
            "connection refused",
            "connection reset",
            "network is unreachable",
            "timeouterror",
            "timed out",
            "localentrynotfounderror",
            "max retries exceeded",
        )
    )


def _hf_reachable(timeout_sec: float = 3.0) -> bool:
    """Fast DNS + TCP check so offline/DNS outages fail in <=3s instead of 6x20 HF retries."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout_sec):
            return True
    except OSError as exc:
        log(f"[offline-fallback] huggingface.co unreachable ({exc}); skipping HF stream sources cleanly.")
        return False


def _stream_from_hf(
    src: Dict[str, Any],
    offset: int,
    count: int,
    exclude_hashes: Set[str],
    *,
    max_offset: Optional[int] = None,
    eval_filter: bool = False,
    tokenizer: Any = None,
    max_eval_tokens: int = 960,
    max_eval_chars: int = 2400,
    max_retries: int = HF_MAX_RETRIES,
) -> Tuple[List[Dict[str, Any]], int]:
    from datasets import load_dataset

    repo = src["repo"]
    config_name = src.get("config")
    split = src.get("split", "train")
    src_id = src["id"]
    cat = src["category"]

    retries = max(1, min(int(max_retries), HF_MAX_RETRIES))
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            ds = load_dataset(repo, config_name, split=split, streaming=True) if config_name else load_dataset(repo, split=split, streaming=True)
            if offset > 0:
                ds = ds.skip(offset)

            collected: List[Dict[str, Any]] = []
            scanned = 0
            max_scan = max(count * (45 if eval_filter else 8), 320 if eval_filter else 80)
            if max_offset is not None and max_offset > offset:
                max_scan = min(max_scan, max_offset - offset)
            for row in ds:
                scanned += 1
                if not isinstance(row, dict):
                    if scanned >= max_scan:
                        break
                    continue
                ex = extract_example_from_hf_row(src_id, cat, row)
                if ex is not None and ex["prompt_hash"] not in exclude_hashes:
                    if eval_filter and not fits_eval_length(ex, tokenizer=tokenizer, max_tokens=max_eval_tokens, max_chars=max_eval_chars):
                        if scanned >= max_scan:
                            break
                        continue
                    exclude_hashes.add(ex["prompt_hash"])
                    collected.append(ex)
                    if len(collected) >= count:
                        break
                if scanned >= max_scan:
                    break
            return collected, offset + scanned
        except Exception as exc:
            last_exc = exc
            if _is_network_abort_error(exc) or attempt + 1 >= retries:
                raise
            time.sleep(0.5)
    assert last_exc is not None
    raise last_exc


def _read_hashes_from_jsonl(path: Path) -> Set[str]:
    hashes: Set[str] = set()
    if not path.is_file():
        return hashes
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            h = obj.get("prompt_hash")
            if h:
                hashes.add(str(h))
        except Exception:
            pass
    return hashes


def load_test_hashes(cfg: Dict[str, Any]) -> Set[str]:
    th_path = Path(cfg.get("test_hashes_path", r"A:\qwen4-lora\datasets\test_hashes.json"))
    hashes: Set[str] = set()
    if th_path.is_file():
        try:
            data = json.loads(th_path.read_text(encoding="utf-8"))
            hashes.update(str(h) for h in data.get("hashes", []) if h)
        except Exception:
            pass
    for p_str in (
        cfg.get("dataset_test_path", r"A:\qwen4-lora\datasets\test_v2.jsonl"),
        cfg.get("dataset_audit_test_path", r"A:\qwen4-lora\datasets\audit_test.jsonl"),
        r"A:\qwen4-lora\datasets\test.jsonl",
    ):
        if p_str:
            hashes.update(_read_hashes_from_jsonl(Path(p_str)))
    return hashes


def _write_unified_test_hashes(cfg: Dict[str, Any], extra_hashes: Optional[Set[str]] = None) -> Set[str]:
    th_path = Path(cfg.get("test_hashes_path", r"A:\qwen4-lora\datasets\test_hashes.json"))
    th_path.parent.mkdir(parents=True, exist_ok=True)
    all_hashes = load_test_hashes(cfg)
    if extra_hashes:
        all_hashes.update(extra_hashes)
    sorted_hashes = sorted(all_hashes)
    payload = json.dumps(
        {
            "count": len(sorted_hashes),
            "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hashes": sorted_hashes,
        },
        indent=2,
    )
    atomic_write_text(th_path, payload)
    # Also persist lockout hashes into LockedCursorStore when configured
    cursor_path_val = cfg.get("stream_cursor_file")
    if cursor_path_val and sorted_hashes:
        _cursor_store(cfg).add_eval_lockout_hashes(sorted_hashes)
    return all_hashes


def build_frozen_eval_sets(
    cfg: Dict[str, Any],
    tokenizer: Any = None,
    force: bool = False,
) -> Tuple[Path, int, Path, int]:
    """
    Build (or verify) the two frozen v2 evaluation sets:
      1. test_v2.jsonl (64 balanced tasks, <=960 tok): per-round anchor ruler.
      2. audit_test.jsonl (128 balanced disjoint tasks, <=960 tok): sealed blind audit at promotion.
    Updates test_hashes.json with the union of test_v2 + audit_test + legacy test.jsonl hashes
    and preserves existing training cursor offsets (never rewinding stream-cursor.json).
    """
    test_path = Path(cfg.get("dataset_test_path", r"A:\qwen4-lora\datasets\test_v2.jsonl"))
    audit_path = Path(cfg.get("dataset_audit_test_path", r"A:\qwen4-lora\datasets\audit_test.jsonl"))
    anchor_target = int(cfg.get("test_size", 64))
    audit_target = int(cfg.get("audit_test_size", 128))
    max_eval_tokens = min(960, max(256, int(cfg.get("eval_max_seq_len", 1024)) - 64))

    existing_anchor = (
        [ln for ln in test_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if (not force and test_path.is_file())
        else []
    )
    existing_audit = (
        [ln for ln in audit_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if (not force and audit_path.is_file())
        else []
    )

    if not force and len(existing_anchor) >= anchor_target and len(existing_audit) >= audit_target:
        _write_unified_test_hashes(cfg)
        log(f"Frozen v2 eval sets already exist (anchor={len(existing_anchor)}, audit={len(existing_audit)})")
        return test_path, len(existing_anchor), audit_path, len(existing_audit)

    test_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    probe_hashes = load_probe_hashes()
    sources_by_id = {s["id"]: s for s in cfg.get("streaming_sources", [])}

    # --- 1. Build 64-task Balanced Frozen Anchor (test_v2.jsonl) ---
    anchor_quotas = {
        "magicoder": 10,
        "opencode_reasoning": 6,
        "openmath": 8,
        "bespoke_stratos": 6,
        "sciq": 14,
        "smoltalk": 12,
    }
    anchor_gold_quota = 8

    seen_anchor: Set[str] = set(probe_hashes)
    if not force and len(existing_anchor) >= anchor_target:
        anchor_rows = [json.loads(ln) for ln in existing_anchor[:anchor_target]]
        seen_anchor.update(str(r.get("prompt_hash", "")) for r in anchor_rows if r.get("prompt_hash"))
        log(f"Keeping existing anchor set ({len(anchor_rows)} rows) -> {test_path}")
    else:
        anchor_rows: List[Dict[str, Any]] = []
        for src_id, quota in anchor_quotas.items():
            src = sources_by_id.get(src_id)
            if not src:
                continue
            band = _get_band(src_id)
            try:
                rows, end_off = _stream_from_hf(
                    src,
                    offset=0,
                    count=quota,
                    exclude_hashes=seen_anchor,
                    max_offset=band["train_start"],
                    eval_filter=True,
                    tokenizer=tokenizer,
                    max_eval_tokens=max_eval_tokens,
                )
                if len(rows) < quota:
                    # Top up from clean untouched buffer just before audit_start
                    extra_start = max(band["train_end"] + 50, band["audit_start"] - 400)
                    extra, _ = _stream_from_hf(
                        src,
                        offset=extra_start,
                        count=quota - len(rows),
                        exclude_hashes=seen_anchor,
                        max_offset=band["audit_start"],
                        eval_filter=True,
                        tokenizer=tokenizer,
                        max_eval_tokens=max_eval_tokens,
                    )
                    rows.extend(extra)
                anchor_rows.extend(rows)
                log(f"Anchor v2 slice {src_id}: collected {len(rows)}/{quota} (end_offset={end_off})")
            except Exception as exc:
                log(f"WARN: failed streaming anchor v2 from {src_id}: {exc}")

        gold_all = [
            ex for ex in load_local_gold_examples(cfg, seen_anchor)
            if fits_eval_length(ex, tokenizer=tokenizer, max_tokens=max_eval_tokens, max_chars=2600)
        ]
        random.Random(20261217).shuffle(gold_all)
        for ex in gold_all[:anchor_gold_quota]:
            seen_anchor.add(ex["prompt_hash"])
            anchor_rows.append(ex)

        anchor_rows = anchor_rows[:anchor_target]
        with test_path.open("w", encoding="utf-8") as fh:
            for row in anchor_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(f"Built frozen anchor v2 set: {len(anchor_rows)} rows -> {test_path}")

    # --- 2. Build 128-task Sealed Blind Audit Set (audit_test.jsonl) ---
    audit_quotas = {
        "magicoder": 20,
        "opencode_reasoning": 14,
        "openmath": 18,
        "bespoke_stratos": 12,
        "sciq": 30,
        "smoltalk": 28,
    }
    audit_gold_quota = 6

    seen_audit: Set[str] = set(seen_anchor) | _read_hashes_from_jsonl(Path(r"A:\qwen4-lora\datasets\test.jsonl"))
    if not force and len(existing_audit) >= audit_target:
        audit_rows = [json.loads(ln) for ln in existing_audit[:audit_target]]
        seen_audit.update(str(r.get("prompt_hash", "")) for r in audit_rows if r.get("prompt_hash"))
        log(f"Keeping existing blind audit set ({len(audit_rows)} rows) -> {audit_path}")
    else:
        audit_rows: List[Dict[str, Any]] = []
        for src_id, quota in audit_quotas.items():
            src = sources_by_id.get(src_id)
            if not src:
                continue
            band = _get_band(src_id)
            try:
                rows, end_off = _stream_from_hf(
                    src,
                    offset=band["audit_start"],
                    count=quota,
                    exclude_hashes=seen_audit,
                    max_offset=band["fresh_start"],
                    eval_filter=True,
                    tokenizer=tokenizer,
                    max_eval_tokens=max_eval_tokens,
                )
                audit_rows.extend(rows)
                log(f"Blind audit slice {src_id}: collected {len(rows)}/{quota} (offset {band['audit_start']}..{end_off})")
            except Exception as exc:
                log(f"WARN: failed streaming blind audit from {src_id}: {exc}")

        gold_audit = [
            ex for ex in load_local_gold_examples(cfg, seen_audit)
            if fits_eval_length(ex, tokenizer=tokenizer, max_tokens=max_eval_tokens, max_chars=2600)
        ]
        random.Random(20261218).shuffle(gold_audit)
        for ex in gold_audit[:audit_gold_quota]:
            seen_audit.add(ex["prompt_hash"])
            audit_rows.append(ex)

        audit_rows = audit_rows[:audit_target]
        with audit_path.open("w", encoding="utf-8") as fh:
            for row in audit_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(f"Built sealed blind audit set: {len(audit_rows)} rows -> {audit_path}")

    # Unified exclusion lock (anchor + audit + legacy test.jsonl)
    new_hashes = {r["prompt_hash"] for r in anchor_rows + audit_rows if r.get("prompt_hash")}
    _write_unified_test_hashes(cfg, extra_hashes=new_hashes)

    # Preserve existing training cursor offsets; initialize fresh_eval_offsets if missing
    def _init_eval_offsets(state: CursorState) -> None:
        for src_id in anchor_quotas:
            band = _get_band(src_id)
            cur_off = int(state.offsets.get(src_id, band["train_start"]))
            if cur_off < band["train_start"]:
                state.offsets[src_id] = band["train_start"]
            if src_id not in state.fresh_eval_offsets:
                state.fresh_eval_offsets[src_id] = band["fresh_start"]
        if new_hashes:
            state.eval_lockout_hashes, _ = _append_bounded_unique(
                state.eval_lockout_hashes, new_hashes, MAX_EVAL_LOCKOUT_HASHES
            )

    _cursor_store(cfg).update(_init_eval_offsets)

    return test_path, len(anchor_rows), audit_path, len(audit_rows)


def build_frozen_test_set(cfg: Dict[str, Any], force: bool = False, tokenizer: Any = None) -> Tuple[Path, int]:
    """Backward-compatible wrapper returning the active anchor test set path and row count."""
    if int(cfg.get("eval_schema_version", 1)) >= 2 or "test_v2" in str(cfg.get("dataset_test_path", "")):
        test_path, count, _, _ = build_frozen_eval_sets(cfg, tokenizer=tokenizer, force=force)
        return test_path, count
    test_path = Path(cfg.get("dataset_test_path", r"A:\qwen4-lora\datasets\test.jsonl"))
    th_path = Path(cfg.get("test_hashes_path", r"A:\qwen4-lora\datasets\test_hashes.json"))
    target_size = int(cfg.get("test_size", 64))

    if not force and test_path.is_file():
        existing = [ln for ln in test_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if len(existing) >= target_size:
            if not th_path.is_file():
                hashes = list(load_test_hashes(cfg))
                th_path.write_text(json.dumps({"count": len(hashes), "hashes": hashes}, indent=2), encoding="utf-8")
            log(f"Frozen test set already exists ({len(existing)} rows) -> {test_path}")
            return test_path, len(existing)

    test_path, count, _, _ = build_frozen_eval_sets(cfg, tokenizer=tokenizer, force=force)
    return test_path, count


def _cursor_store(cfg: Dict[str, Any]) -> LockedCursorStore:
    cursor_path = Path(cfg.get("stream_cursor_file", r"A:\qwen4-lora\state\stream-cursor.json"))
    return LockedCursorStore(cursor_path)


def _load_cursor(cfg: Dict[str, Any]) -> Dict[str, Any]:
    state = _cursor_store(cfg).load()
    data = state.to_dict()
    for src in cfg.get("streaming_sources", []):
        sid = str(src.get("id") or "")
        if not sid:
            continue
        band = _get_band(sid)
        data["offsets"].setdefault(sid, band["train_start"])
        data["fresh_eval_offsets"].setdefault(sid, band["fresh_start"])
    return data


def _save_cursor(cfg: Dict[str, Any], cursor: Dict[str, Any]) -> None:
    store = _cursor_store(cfg)
    incoming = CursorState.from_dict(cursor)

    def _mut(state: CursorState) -> None:
        state.schema_version = CURSOR_SCHEMA_VERSION
        state.offsets.update(incoming.offsets)
        state.local_offsets.update(incoming.local_offsets)
        state.local_epochs.update(incoming.local_epochs)
        state.pack_positions.update(incoming.pack_positions)
        state.fresh_eval_offsets.update(incoming.fresh_eval_offsets)
        state.recent_hashes, _ = _append_bounded_unique(
            state.recent_hashes, incoming.recent_hashes, MAX_RECENT_HASHES
        )
        state.fresh_eval_hashes, _ = _append_bounded_unique(
            state.fresh_eval_hashes, incoming.fresh_eval_hashes, MAX_FRESH_EVAL_HASHES
        )
        state.eval_lockout_hashes, _ = _append_bounded_unique(
            state.eval_lockout_hashes, incoming.eval_lockout_hashes, MAX_EVAL_LOCKOUT_HASHES
        )
        # Preserve or clear extras (such as pending_inbox_trim popped by caller)
        state.extras = dict(incoming.extras)

    store.update(_mut)


def fetch_fresh_eval_slice(
    cfg: Dict[str, Any],
    round_num: int,
    count: Optional[int] = None,
    tokenizer: Any = None,
) -> Tuple[Optional[Path], int, Dict[str, int]]:
    """
    Stream `count` (default 32) brand-new unseen evaluation rows from dedicated `fresh_eval_offsets`
    so every round gets an uncheatable live generalization check alongside the frozen 64-task anchor.
    Never reuses hashes, excludes all anchor/audit/probe/training hashes, and writes a temporary JSONL
    cleaned up immediately after the round's evaluation finishes.
    """
    target_count = int(count if count is not None else cfg.get("fresh_eval_size", 32))
    if target_count <= 0:
        return None, 0, {}

    round_tmp_dir = Path(cfg.get("round_tmp_dir", r"A:\qwen4-lora\state\round_tmp"))
    round_tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = round_tmp_dir / f"fresh_eval_{round_num}_{int(time.time())}.jsonl"
    max_eval_tokens = min(960, max(256, int(cfg.get("eval_max_seq_len", 1024)) - 64))

    test_hashes = load_test_hashes(cfg)
    probe_hashes = load_probe_hashes()
    cursor_state = _cursor_store(cfg).load()
    seen: Set[str] = (
        set(test_hashes)
        | set(probe_hashes)
        | set(cursor_state.recent_hashes)
        | set(cursor_state.fresh_eval_hashes)
        | set(cursor_state.eval_lockout_hashes)
    )
    fresh_offsets = dict(cursor_state.fresh_eval_offsets or {})

    # Balanced across the 4 streaming domains (coding 8, reasoning 8, science 8, general 8 when count=32)
    base_quotas = [
        ("magicoder", 5),
        ("opencode_reasoning", 3),
        ("openmath", 5),
        ("bespoke_stratos", 3),
        ("sciq", 8),
        ("smoltalk", 8),
    ]
    scale = target_count / 32.0
    sources_by_id = {s["id"]: s for s in cfg.get("streaming_sources", [])}

    rows_out: List[Dict[str, Any]] = []
    breakdown: Counter = Counter()
    updated_offsets: Dict[str, int] = {}
    buffer_dir = resolve_local_buffer_dir(cfg)
    hf_failed_network = False

    if _hf_reachable(3.0):
      for src_id, base_q in base_quotas:
        src = sources_by_id.get(src_id)
        if not src:
            continue
        q = max(1, int(round(base_q * scale)))
        band = _get_band(src_id)
        off = int(fresh_offsets.get(src_id, band["fresh_start"]))
        if off < band["fresh_start"] or off >= band["fresh_end"]:
            off = band["fresh_start"]
        try:
            fetched, next_off = _stream_from_hf(
                src,
                offset=off,
                count=q,
                exclude_hashes=seen,
                max_offset=band["fresh_end"],
                eval_filter=True,
                tokenizer=tokenizer,
                max_eval_tokens=max_eval_tokens,
                max_eval_chars=3000,
                max_retries=HF_MAX_RETRIES,
            )
            if len(fetched) < q and next_off >= band["fresh_end"]:
                wrap_rows, wrap_off = _stream_from_hf(
                    src,
                    offset=band["fresh_start"],
                    count=q - len(fetched),
                    exclude_hashes=seen,
                    max_offset=band["fresh_end"],
                    eval_filter=True,
                    tokenizer=tokenizer,
                    max_eval_tokens=max_eval_tokens,
                    max_eval_chars=3000,
                    max_retries=HF_MAX_RETRIES,
                )
                fetched.extend(wrap_rows)
                next_off = wrap_off
            updated_offsets[src_id] = next_off
            rows_out.extend(fetched)
            breakdown[src_id] += len(fetched)
        except Exception as exc:
            log(f"WARN: fresh eval stream {src_id} failed ({exc}); continuing")
            if _is_network_abort_error(exc):
                hf_failed_network = True
                log("[offline-fallback] network/DNS error in fresh eval stream; aborting remaining HF sources.")
                break
    else:
        hf_failed_network = True

    if hf_failed_network and len(rows_out) < target_count:
        buf_rows = load_local_buffer(buffer_dir, pack_id=None, exclude_hashes=seen, limit=target_count - len(rows_out))
        if buf_rows:
            log(f"[offline-fallback] fresh eval drew {len(buf_rows)} disjoint rows from {buffer_dir}")
            for r in buf_rows:
                ph = r.get("prompt_hash")
                if ph:
                    seen.add(str(ph))
                rows_out.append(r)
                breakdown["local_buffer"] += 1

    rows_out = rows_out[:target_count]
    if not rows_out:
        return None, 0, {}

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    new_hashes = [r["prompt_hash"] for r in rows_out if r.get("prompt_hash")]

    def _commit_fresh_eval(state: CursorState) -> None:
        state.fresh_eval_offsets.update(updated_offsets)
        state.fresh_eval_hashes, _ = _append_bounded_unique(
            state.fresh_eval_hashes, new_hashes, MAX_FRESH_EVAL_HASHES
        )
        state.eval_lockout_hashes, _ = _append_bounded_unique(
            state.eval_lockout_hashes, new_hashes, MAX_EVAL_LOCKOUT_HASHES
        )
        # Also append to recent_hashes so training never trains on any fresh eval item
        state.recent_hashes, _ = _append_bounded_unique(
            state.recent_hashes, new_hashes, MAX_RECENT_HASHES
        )

    _cursor_store(cfg).update(_commit_fresh_eval)

    log(f"Fetched fresh eval slice round {round_num}: {len(rows_out)} rows ({dict(breakdown)}) -> {out_path}")
    return out_path, len(rows_out), dict(breakdown)


def cleanup_fresh_eval_data(fresh_path: Optional[Path]) -> int:
    if fresh_path is None:
        return 0
    try:
        if fresh_path.exists():
            sz = fresh_path.stat().st_size
            fresh_path.unlink()
            return sz
    except Exception:
        pass
    return 0


def fetch_round_bundle(
    cfg: Dict[str, Any],
    round_num: int,
    mark_inbox_consumed: bool = True,
    gold_reuse_fraction: float = 1.0,
) -> Tuple[Path, int, Dict[str, int], Optional[Path], int]:
    """Prefetch both the round training chunk and the rotating fresh eval slice sequentially in one worker thread."""
    round_path, row_count, src_breakdown = fetch_round_chunk(
        cfg,
        round_num,
        mark_inbox_consumed=mark_inbox_consumed,
        gold_reuse_fraction=gold_reuse_fraction,
    )
    fresh_path, fresh_count, _ = fetch_fresh_eval_slice(cfg, round_num)
    return round_path, row_count, src_breakdown, fresh_path, fresh_count


def fetch_round_chunk(
    cfg: Dict[str, Any],
    round_num: int,
    mark_inbox_consumed: bool = True,
    gold_reuse_fraction: float = 1.0,
) -> Tuple[Path, int, Dict[str, int]]:
    round_tmp_dir = Path(cfg.get("round_tmp_dir", r"A:\qwen4-lora\state\round_tmp"))
    round_tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = round_tmp_dir / f"round_{round_num}_{int(time.time())}.jsonl"

    target_total = int(cfg.get("round_examples", 160))
    test_hashes = load_test_hashes(cfg)
    probe_hashes = load_probe_hashes()
    cursor_state = _cursor_store(cfg).load()
    seen: Set[str] = (
        set(test_hashes)
        | set(probe_hashes)
        | set(cursor_state.recent_hashes)
        | set(cursor_state.fresh_eval_hashes)
        | set(cursor_state.eval_lockout_hashes)
    )
    train_offsets = dict(cursor_state.offsets or {})

    round_rows: List[Dict[str, Any]] = []
    source_counts: Counter = Counter()

    # 1. Concise engineering/local-aide tasks slice (25% -> keeps probe & AA formatting sharp)
    local_target = max(32, int(round(target_total * 0.25)))
    inbox_rows, inbox_lines_scanned = read_local_inbox_examples(cfg, seen, max_items=min(12, local_target // 2))
    for r in inbox_rows:
        seen.add(r["prompt_hash"])
        round_rows.append(r)
        source_counts["local_inbox"] += 1

    reuse_frac = max(0.0, min(1.0, float(gold_reuse_fraction)))
    if len(round_rows) < local_target and reuse_frac > 0.0:
        gold = load_local_gold_examples(cfg, seen)
        # Allow all non-test gold rows (ignoring recent_hashes) to reinforce concise triage & JSON formatting each cycle
        if len(gold) < (local_target - len(round_rows)):
            gold = load_local_gold_examples(cfg, test_hashes | probe_hashes)
        max_gold_slots = local_target - len(round_rows)
        gold_pool = gold[:max_gold_slots]
        if reuse_frac < 0.999 and gold_pool:
            keep_n = max(1, int(round(len(gold_pool) * reuse_frac)))
            gold_pool = random.Random(int(round_num) * 31337).sample(gold_pool, min(keep_n, len(gold_pool)))
        for r in gold_pool:
            seen.add(r["prompt_hash"])
            round_rows.append(r)
            source_counts["gold_distilled"] += 1

    # 2. Stream remaining quota dynamically across weighted HuggingFace sources
    hf_budget = max(32, target_total - len(round_rows))
    sources = cfg.get("streaming_sources", [])
    total_w = sum(float(s.get("weight", 0.1)) for s in sources) or 1.0

    updated_train_offsets: Dict[str, int] = {}
    buffer_dir = resolve_local_buffer_dir(cfg)
    hf_offline = False
    if _hf_reachable(3.0):
      for src in sources:
        src_id = src["id"]
        band = _get_band(src_id)
        quota = max(6, int(round(hf_budget * (float(src.get("weight", 0.1)) / total_w))))
        offset = int(train_offsets.get(src_id, band["train_start"]))
        if offset < band["train_start"] or offset >= band["train_end"]:
            offset = band["train_start"]
        try:
            fetched, next_offset = _stream_from_hf(
                src,
                offset=offset,
                count=quota,
                exclude_hashes=seen,
                max_offset=band["train_end"],
                max_retries=HF_MAX_RETRIES,
            )
            if len(fetched) == 0 and offset > band["train_start"]:
                # Reached training band limit: wrap around cleanly after frozen test window
                fetched, next_offset = _stream_from_hf(
                    src,
                    offset=band["train_start"],
                    count=quota,
                    exclude_hashes=seen,
                    max_offset=band["train_end"],
                    max_retries=HF_MAX_RETRIES,
                )
            if next_offset >= band["train_end"]:
                next_offset = band["train_start"]
            updated_train_offsets[src_id] = next_offset
            round_rows.extend(fetched)
            source_counts[src_id] += len(fetched)
            # Opportunistically populate local disk buffer for future offline resilience
            if fetched:
                pack_id = SOURCE_TO_PACK.get(src_id, str(src.get("category") or "general"))
                append_to_local_buffer(buffer_dir, pack_id, fetched, max_rows=LOCAL_BUFFER_MAX_ROWS)
        except Exception as exc:
            log(f"WARN: stream source {src_id} failed ({exc}); continuing with other sources")
            if _is_network_abort_error(exc):
                hf_offline = True
                log("[offline-fallback] network/DNS error mid-stream; aborting remaining HF sources and falling back to local buffer.")
                break
    else:
        hf_offline = True

    # Offline fallback: pull curated rows from persistent datasets/local_buffer/<pack_id>.jsonl
    if hf_offline or len(round_rows) < target_total:
        need_buf = max(0, target_total - len(round_rows))
        if need_buf > 0:
            buf_rows = load_local_buffer(buffer_dir, pack_id=None, exclude_hashes=seen, limit=need_buf)
            if buf_rows:
                log(f"[offline-fallback] loaded {len(buf_rows)} cached rows from {buffer_dir}")
                for r in buf_rows:
                    ph = r.get("prompt_hash")
                    if ph:
                        seen.add(str(ph))
                    round_rows.append(r)
                    source_counts["local_buffer"] += 1

    # Fallback top-up if HF had temporary throttle so round always has valid training rows
    if len(round_rows) < 32:
        fallback_gold = load_local_gold_examples(cfg, test_hashes | probe_hashes)
        if fallback_gold:
            added_gold = fallback_gold[: (32 - len(round_rows))]
            round_rows.extend(added_gold)
            source_counts["gold_fallback"] += len(added_gold)

    random.Random(round_num * 7919 + int(time.time())).shuffle(round_rows)
    round_rows = round_rows[:target_total]

    with out_path.open("w", encoding="utf-8") as fh:
        for row in round_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    new_hashes = [r["prompt_hash"] for r in round_rows if r.get("prompt_hash")]

    def _commit_round(state: CursorState) -> None:
        state.offsets.update(updated_train_offsets)
        state.recent_hashes, _ = _append_bounded_unique(
            state.recent_hashes, new_hashes, MAX_RECENT_HASHES
        )
        if mark_inbox_consumed and inbox_lines_scanned > 0:
            state.extras["pending_inbox_trim"] = inbox_lines_scanned

    _cursor_store(cfg).update(_commit_round)

    log(f"Fetched round {round_num} chunk: {len(round_rows)} rows ({dict(source_counts)}) -> {out_path}")
    return out_path, len(round_rows), dict(source_counts)


def cleanup_round_data(round_path: Optional[Path], cfg: Dict[str, Any]) -> int:
    freed_bytes = 0
    if round_path is not None:
        if round_path.exists():
            try:
                freed_bytes += round_path.stat().st_size
                round_path.unlink()
            except Exception:
                pass
    else:
        # Startup/shutdown sweep: remove any leftover temp round files
        round_tmp_dir = Path(cfg.get("round_tmp_dir", r"A:\qwen4-lora\state\round_tmp"))
        if round_tmp_dir.is_dir():
            for p in round_tmp_dir.iterdir():
                if p.is_file():
                    try:
                        freed_bytes += p.stat().st_size
                        p.unlink()
                    except Exception:
                        pass

    # Trim consumed rows from training-inbox.jsonl once ingested (locked atomically via LockedCursorStore)
    def _pop_inbox_trim(state: CursorState) -> int:
        return int(state.extras.pop("pending_inbox_trim", 0) or 0)

    trim_n = _cursor_store(cfg).update(_pop_inbox_trim)
    if trim_n > 0:
        inbox_path = Path(cfg.get("inbox_dataset_path", r"~\\local-aide\state\training-inbox.jsonl")).expanduser()
        if inbox_path.is_file():
            try:
                all_lines = [ln for ln in inbox_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                remaining = all_lines[trim_n:]
                before_sz = inbox_path.stat().st_size
                atomic_write_text(inbox_path, "\n".join(remaining) + ("\n" if remaining else ""))
                after_sz = inbox_path.stat().st_size if inbox_path.is_file() else 0
                if before_sz > after_sz:
                    freed_bytes += (before_sz - after_sz)
            except Exception as exc:
                log(f"WARN: inbox trim skipped: {exc}")

    # Clean HuggingFace cache temp locks & incomplete downloads if any
    hf_home = Path(cfg.get("hf_home", r"A:\qwen4-lora\hf-cache"))
    for pattern in ("**/*.lock", "**/*.incomplete"):
        for f in glob.glob(str(hf_home / pattern), recursive=True):
            try:
                p = Path(f)
                freed_bytes += p.stat().st_size
                p.unlink()
            except Exception:
                pass

    # On startup/shutdown sweep (round_path is None), delete downloaded HF caches when configured
    if round_path is None and bool(cfg.get("clean_hf_cache_on_exit", False)):
        for sub in ("datasets", "hub", "xet"):
            sp = hf_home / sub
            if sp.is_dir():
                for root, _, files in os.walk(sp):
                    for fn in files:
                        try:
                            freed_bytes += (Path(root) / fn).stat().st_size
                        except Exception:
                            pass
                shutil.rmtree(sp, ignore_errors=True)

    # Sweep any accidental trainer checkpoints
    ckpt_dir = Path(cfg.get("adapters_dir", r"A:\qwen4-lora\adapters")) / "_checkpoints"
    if ckpt_dir.is_dir():
        for root, _, files in os.walk(ckpt_dir):
            for fn in files:
                try:
                    freed_bytes += (Path(root) / fn).stat().st_size
                except Exception:
                    pass
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return freed_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Dataset streaming & frozen test builder for Qwen4 continuous training")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--build-test-set", action="store_true")
    ap.add_argument("--build-eval-sets", action="store_true")
    ap.add_argument("--force-rebuild-test", action="store_true")
    ap.add_argument("--test-fetch-and-clean", action="store_true")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    if args.build_eval_sets or args.build_test_set or args.force_rebuild_test:
        test_path, count, audit_path, audit_count = build_frozen_eval_sets(cfg, force=args.force_rebuild_test)
        assert count >= 64, f"Expected >=64 frozen anchor rows, got {count}"
        assert audit_count >= 128, f"Expected >=128 sealed audit rows, got {audit_count}"

    if args.test_fetch_and_clean:
        # Non-destructive verification (preserve inbox during dry test)
        round_path, count, breakdown = fetch_round_chunk(cfg, round_num=0, mark_inbox_consumed=False)
        test_hashes = load_test_hashes(cfg)
        round_hashes = set()
        for ln in round_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                round_hashes.add(json.loads(ln).get("prompt_hash", ""))
        overlap = test_hashes & round_hashes
        freed = cleanup_round_data(round_path, cfg)
        tmp_left = list(Path(cfg["round_tmp_dir"]).iterdir()) if Path(cfg["round_tmp_dir"]).is_dir() else []
        print(json.dumps({
            "test_rows": len(test_hashes),
            "round_rows": count,
            "breakdown": breakdown,
            "overlap_count": len(overlap),
            "cleaned_exists": round_path.exists(),
            "round_tmp_remaining": len(tmp_left),
            "freed_bytes": freed,
        }, indent=2))
        if len(overlap) != 0 or round_path.exists() or len(tmp_left) != 0 or count < 32:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
