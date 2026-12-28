#!/usr/bin/env python3
"""Multi-Pack Dataset Resolver, Auto-Schema Detector, Redactor & Train/Eval Mixer.

Loads ``training-packs.json`` and builds train/eval datasets across all 5 packs:
  - ``coding`` (executable tests + coding instructions)
  - ``literature`` (prose composition + stylistic preference pairs)
  - ``math`` (step-by-step math with exact verifiable answers)
  - ``general`` (assistant dialogue, science QA, and redacted local offload logs)
  - ``custom`` (local ``.jsonl`` file or HuggingFace dataset repo with auto-schema detection)

Preserves secret redaction, disjoint HuggingFace ``SOURCE_BANDS``, exact train/eval
content-hash exclusion, and proportional source/pack weighting. Works cleanly offline
with local JSONL fixtures (no network required for unit tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from dataset_cursor import (
    CURSOR_SCHEMA_VERSION,
    MAX_EVAL_LOCKOUT_HASHES,
    MAX_FRESH_EVAL_HASHES,
    MAX_RECENT_HASHES,
    CursorState,
    LockedCursorStore,
    _append_bounded_unique,
    atomic_write_text,
    derive_session_seed,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PACKS_PATH = SCRIPT_DIR / "training-packs.json"
LOCAL_BUFFER_MAX_ROWS = 4000
HF_MAX_RETRIES = 2
DEFAULT_CHUNK_SIZE = 512
DEFAULT_MAX_ROW_CHARS = 8000
ALL_PACK_IDS: Tuple[str, ...] = ("coding", "math", "reasoning", "literature", "general", "custom", "auto")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "25")

SYSTEM_DEFAULT = (
    "You are a concise and accurate coding, reasoning, writing, and engineering assistant. "
    "Respond directly with verified facts, clean code, and exact answers."
)

# Disjoint HF split bands so train, anchor, blind audit, and rotating fresh eval never overlap.
SOURCE_BANDS: Dict[str, Dict[str, int]] = {
    "magicoder":            {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 105000},
    "opencode_reasoning":   {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
    "openmath":             {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
    "bespoke_stratos":      {"train_start": 250, "train_end": 9000,  "audit_start": 9500,  "fresh_start": 12000, "fresh_end": 16400},
    "gsm8k":                {"train_start": 150, "train_end": 6000,  "audit_start": 6200,  "fresh_start": 6800,  "fresh_end": 7400},
    "writingprompts":       {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 100000},
    "ultrafeedback_prose":  {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 60000},
    "ultrafeedback_code":   {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 60000},
    "ultrafeedback_general":{"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 60000},
    "sciq":                 {"train_start": 250, "train_end": 7000,  "audit_start": 7200,  "fresh_start": 8600,  "fresh_end": 11500},
    "smoltalk":             {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 200000},
}
DEFAULT_BAND: Dict[str, int] = {"train_start": 250, "train_end": 24000, "audit_start": 25000, "fresh_start": 40000, "fresh_end": 100000}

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


def load_packs_catalog(path: Optional[Path | str] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_PACKS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"training-packs.json not found at {target}")
    data = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or "packs" not in data:
        raise ValueError(f"Invalid training-packs.json schema at {target}")
    return data


def redact_secrets(text: str) -> str:
    """Redact API keys, private keys, bearer tokens, and inline secrets."""
    raw = str(text or "")
    if not raw:
        return ""
    return _REDACT_COMBINED_RE.sub("[REDACTED]", raw)


def normalize_hash(text: str) -> str:
    norm = " ".join((text or "").lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


def _extract_message_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: List[str] = []
        for item in val:
            if isinstance(item, dict):
                role = str(item.get("role") or "").lower()
                content = str(item.get("content") or "").strip()
                if role == "assistant" and content:
                    parts.append(content)
                elif not role and content:
                    parts.append(content)
        if parts:
            return parts[-1]
        return "\n".join(str(x.get("content") or "") for x in val if isinstance(x, dict)).strip()
    return str(val or "")


def _extract_gsm8k_answer(raw_answer: str) -> str:
    text = str(raw_answer or "")
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip()


def _extract_prompt_and_response(row: Dict[str, Any]) -> Tuple[str, str, str]:
    sys_msg = str(row.get("systemPrompt") or row.get("system_prompt") or row.get("system") or SYSTEM_DEFAULT).strip()

    if isinstance(row.get("messages"), list):
        msgs = [m for m in row["messages"] if isinstance(m, dict)]
        sys_parts = [str(m.get("content") or "").strip() for m in msgs if str(m.get("role") or "").lower() == "system"]
        user_parts = [str(m.get("content") or "").strip() for m in msgs if str(m.get("role") or "").lower() == "user"]
        asst_parts = [str(m.get("content") or "").strip() for m in msgs if str(m.get("role") or "").lower() == "assistant"]
        if sys_parts:
            sys_msg = sys_parts[0]
        return sys_msg, (user_parts[0] if user_parts else ""), (asst_parts[-1] if asst_parts else "")

    if isinstance(row.get("conversations"), list):
        u, a = "", ""
        for turn in row["conversations"]:
            if not isinstance(turn, dict):
                continue
            frm = str(turn.get("from") or turn.get("role") or "").lower()
            val = str(turn.get("value") or turn.get("content") or "").strip()
            if frm in ("human", "user") and not u:
                u = val
            elif frm in ("gpt", "assistant") and u and not a:
                a = val
                break
        return sys_msg, u, a

    # Science MCQ (sciq)
    if row.get("question") and row.get("correct_answer"):
        q = str(row["question"]).strip()
        ans = str(row["correct_answer"]).strip()
        sup = str(row.get("support") or "").strip()
        opts = [str(row.get(k) or "").strip() for k in ("correct_answer", "distractor1", "distractor2", "distractor3")]
        opts = [o for o in opts if o]
        random.Random(q).shuffle(opts)
        u = f"Science question: {q}"
        if len(opts) >= 2:
            u += "\nOptions: " + "; ".join(opts)
        a = f"{sup}\n\nAnswer: {ans}" if sup else f"Answer: {ans}"
        return sys_msg, u, a

    # Math (openmath / gsm8k)
    if row.get("problem"):
        u = str(row["problem"]).strip()
        sol = str(row.get("generated_solution") or row.get("solution") or row.get("completion") or row.get("response") or "").strip()
        exp = str(row.get("expected_answer") or row.get("answer") or "").strip()
        if sol:
            a = sol if (not exp or exp in sol) else f"{sol}\n\nFinal Answer: \\boxed{{{exp}}}"
        elif exp:
            a = f"\\boxed{{{exp}}}"
        else:
            a = ""
        return sys_msg, u, a

    if row.get("question") and row.get("answer"):
        u = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        return sys_msg, u, a

    # Literature (writingprompts)
    if row.get("prompt") and row.get("story"):
        return sys_msg, str(row["prompt"]).strip(), str(row["story"]).strip()

    # DPO pairs fallback for SFT
    if row.get("prompt") and row.get("chosen") and row.get("rejected"):
        return sys_msg, str(row["prompt"]).strip(), _extract_message_text(row["chosen"]).strip()

    # Standard prompt/completion or instruction/response
    u = str(
        row.get("prompt")
        or row.get("userPrompt")
        or row.get("instruction")
        or row.get("input")
        or row.get("question")
        or ""
    ).strip()
    a = str(
        row.get("completion")
        or row.get("response")
        or row.get("reply")
        or row.get("solution")
        or row.get("output")
        or row.get("answer")
        or ""
    ).strip()
    return sys_msg, u, a


def detect_row_schema(row: Dict[str, Any]) -> str:
    """Detect canonical schema of a single JSONL row."""
    if not isinstance(row, dict):
        return "unknown"
    if ("chosen" in row and "rejected" in row) and (row.get("prompt") or row.get("instruction") or row.get("question")):
        return "dpo_pairs"
    if (row.get("tests") or row.get("unit_tests") or row.get("expected_answer")) and (
        row.get("prompt") or row.get("problem") or row.get("instruction") or row.get("question")
    ):
        return "grpo_verifiable"
    if isinstance(row.get("messages"), list) or isinstance(row.get("conversations"), list):
        return "messages"
    has_prompt = any(row.get(k) for k in ("prompt", "userPrompt", "instruction", "input", "question", "problem"))
    has_comp = any(row.get(k) for k in ("completion", "response", "reply", "output", "solution", "answer", "story", "correct_answer"))
    if has_prompt and has_comp:
        return "prompt_completion"
    if isinstance(row.get("text"), str) and row["text"].strip():
        return "text"
    return "unknown"


def detect_jsonl_schema(source: Path | str | Sequence[Dict[str, Any]], sample_limit: int = 32) -> Dict[str, Any]:
    """Auto-detect dataset schema from a local JSONL file or sequence of row dicts."""
    rows: List[Dict[str, Any]] = []
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_file():
            with p.open("r", encoding="utf-8-sig", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            rows.append(obj)
                            if len(rows) >= sample_limit:
                                break
                    except json.JSONDecodeError:
                        continue
    else:
        for item in source:
            if isinstance(item, dict):
                rows.append(item)
                if len(rows) >= sample_limit:
                    break

    counts: Counter = Counter(detect_row_schema(r) for r in rows)
    counts.pop("unknown", None)
    top_schema = counts.most_common(1)[0][0] if counts else "unknown"

    reward_type: Optional[str] = None
    if top_schema == "grpo_verifiable":
        has_tests = any(r.get("tests") or r.get("unit_tests") for r in rows)
        has_math = any(r.get("expected_answer") is not None for r in rows)
        reward_type = "code" if has_tests else ("math" if has_math else "format")

    return {
        "schema": top_schema,
        "detectedFormat": top_schema,
        "sampleCount": len(rows),
        "schemaCounts": dict(counts),
        "hasPreferencePairs": top_schema == "dpo_pairs",
        "isVerifiable": top_schema == "grpo_verifiable",
        "rewardType": reward_type,
    }


def content_hash_for_row(row: Dict[str, Any]) -> str:
    """Compute a deterministic content hash used for exact train/eval exclusion."""
    if row.get("content_hash"):
        return str(row["content_hash"])
    parts: List[str] = []
    if isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, dict):
                role = str(m.get("role") or "").lower()
                if role in ("user", "assistant"):
                    parts.append(f"{role}:{m.get('content', '')}")
    elif row.get("prompt") and (row.get("chosen") or row.get("rejected")):
        parts.append(str(row.get("prompt", "")))
        parts.append(_extract_message_text(row.get("chosen", "")))
        parts.append(_extract_message_text(row.get("rejected", "")))
    elif row.get("prompt"):
        parts.append(str(row.get("prompt", "")))
        if row.get("completion"):
            parts.append(str(row.get("completion", "")))
        elif row.get("expected_answer"):
            parts.append(str(row.get("expected_answer", "")))
    elif row.get("text"):
        parts.append(str(row.get("text", "")))
    else:
        parts.append(json.dumps(row, sort_keys=True, ensure_ascii=False))
    return normalize_hash("\n".join(parts))


def prompt_hash_for_row(row: Dict[str, Any]) -> str:
    if row.get("prompt_hash"):
        return str(row["prompt_hash"])
    if isinstance(row.get("messages"), list):
        users = [str(m.get("content") or "") for m in row["messages"] if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"]
        if users:
            return normalize_hash(users[0])
    if row.get("prompt"):
        return normalize_hash(str(row["prompt"]))
    if row.get("text"):
        return normalize_hash(str(row["text"]))
    return content_hash_for_row(row)


def normalize_row(
    raw: Dict[str, Any],
    pack_id: str,
    source_id: str,
    *,
    category: Optional[str] = None,
    target_method: str = "sft",
) -> Optional[Dict[str, Any]]:
    """Normalize and redact a raw record for ``sft``, ``dpo``, or ``grpo``."""
    if not isinstance(raw, dict):
        return None
    method = (target_method or "sft").strip().lower()
    schema = detect_row_schema(raw)
    cat = (category or raw.get("category") or pack_id or "general").strip().lower()

    # DPO preference pairs
    if method == "dpo":
        prompt_raw = str(raw.get("prompt") or raw.get("instruction") or raw.get("question") or "").strip()
        chosen_raw = _extract_message_text(raw.get("chosen")).strip()
        rejected_raw = _extract_message_text(raw.get("rejected")).strip()
        if not (prompt_raw and chosen_raw and rejected_raw):
            return None
        prompt = redact_secrets(prompt_raw)
        chosen = redact_secrets(chosen_raw)
        rejected = redact_secrets(rejected_raw)
        if chosen == rejected:
            return None
        rec = {
            "pack_id": pack_id,
            "source": source_id,
            "category": cat,
            "schema": "dpo_pairs",
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "prompt_hash": normalize_hash(prompt),
        }
        rec["content_hash"] = content_hash_for_row(rec)
        return rec

    # GRPO verifiable tasks
    if method == "grpo":
        sys_msg, u_raw, a_raw = _extract_prompt_and_response(raw)
        prompt_raw = u_raw or str(raw.get("prompt") or raw.get("problem") or raw.get("question") or "").strip()
        if not prompt_raw:
            return None
        prompt = redact_secrets(prompt_raw)
        tests_raw = raw.get("tests") or raw.get("unit_tests")
        tests: List[str] = []
        if isinstance(tests_raw, list):
            tests = [redact_secrets(str(t)) for t in tests_raw if str(t).strip()]
        elif isinstance(tests_raw, str) and tests_raw.strip():
            tests = [redact_secrets(tests_raw.strip())]

        exp_ans = str(raw.get("expected_answer") or "").strip()
        if not exp_ans and raw.get("answer") and (pack_id == "math" or "####" in str(raw.get("answer"))):
            exp_ans = _extract_gsm8k_answer(str(raw["answer"]))
        exp_ans = redact_secrets(exp_ans) if exp_ans else ""

        reward_type = "code" if tests else ("math" if exp_ans else ("code" if pack_id == "coding" else ("math" if pack_id == "math" else "format")))
        rec = {
            "pack_id": pack_id,
            "source": source_id,
            "category": cat,
            "schema": "grpo_verifiable" if (tests or exp_ans) else schema,
            "prompt": prompt,
            "system": redact_secrets(sys_msg),
            "reward_type": reward_type,
            "prompt_hash": normalize_hash(prompt),
        }
        if tests:
            rec["tests"] = tests
        if exp_ans:
            rec["expected_answer"] = exp_ans
        if a_raw:
            rec["reference_solution"] = redact_secrets(a_raw)
        rec["content_hash"] = content_hash_for_row(rec)
        return rec

    # SFT (default): handles messages, prompt/completion, dpo_pairs (using chosen), and raw text
    if schema == "text":
        txt = redact_secrets(str(raw.get("text") or "").strip())
        if len(txt) < 16:
            return None
        txt_hash = normalize_hash(txt)
        rec = {
            "pack_id": pack_id,
            "source": source_id,
            "category": cat,
            "schema": "text",
            "text": txt,
            "prompt_hash": txt_hash,
            "content_hash": txt_hash,
        }
        return rec

    if schema == "messages" and isinstance(raw.get("messages"), list):
        clean_msgs: List[Dict[str, str]] = []
        for m in raw["messages"]:
            if not isinstance(m, dict):
                continue
            r = str(m.get("role") or "").strip().lower()
            c = redact_secrets(str(m.get("content") or "").strip())
            if r in ("system", "user", "assistant") and c:
                clean_msgs.append({"role": r, "content": c})
        users = [m["content"] for m in clean_msgs if m["role"] == "user"]
        assts = [m["content"] for m in clean_msgs if m["role"] == "assistant"]
        if not (users and assts):
            return None
        rec = {
            "pack_id": pack_id,
            "source": source_id,
            "category": cat,
            "schema": "messages",
            "messages": clean_msgs,
            "prompt_hash": normalize_hash(users[0]),
        }
        rec["content_hash"] = content_hash_for_row(rec)
        return rec

    sys_msg, u_raw, a_raw = _extract_prompt_and_response(raw)
    u = redact_secrets(u_raw)
    a = redact_secrets(a_raw)
    if not u or not a:
        return None
    rec = {
        "pack_id": pack_id,
        "source": source_id,
        "category": cat,
        "schema": schema if schema != "unknown" else "prompt_completion",
        "messages": [
            {"role": "system", "content": redact_secrets(sys_msg or SYSTEM_DEFAULT)},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ],
        "prompt_hash": normalize_hash(u),
    }
    rec["content_hash"] = content_hash_for_row(rec)
    return rec


AUTO_PACK_ORDER: Tuple[str, ...] = ("coding", "math", "literature", "general")
AUTO_COLD_START_PACKS: List[Dict[str, Any]] = [
    {"packId": "coding", "weight": 0.6},
    {"packId": "general", "weight": 0.4},
]

_TELEMETRY_CODING_MODES: Set[str] = {
    "repomap", "skeleton", "diff", "search", "files", "read-smart", "local-agent",
    "code", "coding", "refactor", "debug", "test", "lint", "build", "audit", "ast",
    "graph", "implement", "fix", "patch", "review",
}
_TELEMETRY_MATH_MODES: Set[str] = {
    "math", "reasoning", "proof", "solve", "calc", "symbolic", "theorem", "statistics", "quant",
}
_TELEMETRY_LITERATURE_MODES: Set[str] = {
    "literature", "writing", "prose", "story", "essay", "editorial", "docs", "doc",
    "markdown", "copyedit", "write-prose", "blog",
}
_TELEMETRY_GENERAL_MODES: Set[str] = {
    "triage", "post-compress", "prompt", "chat", "general", "qa", "summarize", "summary", "explain", "analyze",
}

_WORKSPACE_CODING_EXTS: Set[str] = {
    ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".cs", ".go", ".java",
    ".kt", ".c", ".h", ".cpp", ".hpp", ".cc", ".swift", ".rb", ".php", ".ps1", ".psm1",
    ".sh", ".bash", ".zsh", ".sql", ".xaml", ".html", ".css", ".scss", ".vue", ".svelte",
    ".dart", ".zig", ".lua", ".scala", ".ex", ".exs",
}
_WORKSPACE_MATH_EXTS: Set[str] = {
    ".tex", ".sty", ".bib", ".ipynb", ".r", ".rmd", ".jl", ".m", ".mat", ".wl", ".nb",
    ".lean", ".coq", ".v", ".smt2", ".sage",
}
_WORKSPACE_LITERATURE_EXTS: Set[str] = {
    ".md", ".mdx", ".rst", ".txt", ".adoc", ".org", ".rtf", ".epub", ".docx", ".fountain", ".scriv",
}
_WORKSPACE_GENERAL_EXTS: Set[str] = {
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg", ".csv", ".tsv", ".env",
}
_WORKSPACE_SKIP_DIRS: Set[str] = {
    ".git", "node_modules", "target", "bin", "obj", ".venv", "venv", "__pycache__",
    "dist", "build", ".next", ".cache", ".pytest_cache", ".mypy_cache", ".idea", ".vs",
}
_PROSE_HINT_RE = re.compile(r"\.(?:md|mdx|txt|rst|tex|docx)\b|\b(?:prose|essay|story|poem|narrative|documentation)\b", re.IGNORECASE)
_MATH_HINT_RE = re.compile(r"\.(?:tex|ipynb|lean)\b|\b(?:theorem|integral|equation|matrix|calculus|probability|algebra|proof)\b", re.IGNORECASE)


def _classify_telemetry_event(event: Dict[str, Any]) -> str:
    cat = str(event.get("category") or "").strip().lower()
    if cat in ("coding", "code"):
        return "coding"
    if cat in ("math", "reasoning"):
        return "math"
    if cat in ("literature", "writing", "prose"):
        return "literature"
    if cat in ("general", "science", "local_aide"):
        return "general"

    mode = str(event.get("mode") or "").strip().lower()
    summary = str(event.get("summary") or "")
    if mode in _TELEMETRY_MATH_MODES:
        return "math"
    if mode in _TELEMETRY_LITERATURE_MODES:
        return "literature"
    if mode == "write":
        if _PROSE_HINT_RE.search(summary):
            return "literature"
        return "coding"
    if mode in _TELEMETRY_CODING_MODES:
        return "coding"
    if mode in _TELEMETRY_GENERAL_MODES:
        if _MATH_HINT_RE.search(summary):
            return "math"
        return "general"
    return "general"


def _classify_workspace_extension(ext: str) -> Optional[str]:
    low = (ext or "").strip().lower()
    if not low:
        return None
    if not low.startswith("."):
        low = "." + low
    if low in _WORKSPACE_CODING_EXTS:
        return "coding"
    if low in _WORKSPACE_MATH_EXTS:
        return "math"
    if low in _WORKSPACE_LITERATURE_EXTS:
        return "literature"
    if low in _WORKSPACE_GENERAL_EXTS:
        return "general"
    return None


def _read_recent_telemetry(path: Path, limit: int) -> List[Dict[str, Any]]:
    if not path.is_file() or limit <= 0:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows[-limit:] if len(rows) > limit else rows


def _scan_workspace_extensions(roots: Sequence[Path], max_files: int) -> Counter:
    counts: Counter = Counter()
    scanned = 0
    seen_roots: Set[str] = set()
    for root in roots:
        try:
            r_resolved = root.resolve()
        except OSError:
            r_resolved = root
        key = str(r_resolved).lower()
        if key in seen_roots or not r_resolved.is_dir():
            continue
        seen_roots.add(key)
        for dirpath, dirnames, filenames in os.walk(r_resolved):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in _WORKSPACE_SKIP_DIRS)
            for fname in sorted(filenames):
                if scanned >= max_files:
                    return counts
                scanned += 1
                ext = Path(fname).suffix.lower()
                if ext:
                    counts[ext] += 1
    return counts


def _normalize_bucket_counts(counts: Dict[str, float]) -> Optional[Dict[str, float]]:
    total = sum(max(0.0, float(counts.get(k, 0.0))) for k in AUTO_PACK_ORDER)
    if total <= 0.0:
        return None
    return {k: max(0.0, float(counts.get(k, 0.0))) / total for k in AUTO_PACK_ORDER}


def _is_auto_packs_enabled(cfg: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(cfg, dict):
        return False
    if bool(cfg.get("auto_dataset_packs") or cfg.get("autoDatasetPacks")):
        return True
    training_obj = cfg.get("training")
    if isinstance(training_obj, dict) and bool(
        training_obj.get("auto_dataset_packs") or training_obj.get("autoDatasetPacks")
    ):
        return True
    return False


def resolve_auto_packs(
    cfg: Optional[Dict[str, Any]] = None,
    *,
    telemetry_path: Optional[Path | str] = None,
    workspace_roots: Optional[Sequence[Path | str]] = None,
    inbox_path: Optional[Path | str] = None,
    telemetry_events: Optional[Sequence[Dict[str, Any]]] = None,
    workspace_extensions: Optional[Dict[str, int]] = None,
    inbox_count: Optional[int] = None,
    max_telemetry_events: int = 500,
    max_workspace_files: int = 4000,
) -> Dict[str, Any]:
    """Pure deterministic AUTO dataset pack solver matching oflo-core.

    Combines 3 signals:
      - 50% recent telemetry.jsonl offload modes
      - 35% workspace code/math/prose/config file extensions
      - 15% local inbox / general safety floor
    Cold-start fallback (no telemetry, no workspace files, no inbox rows):
      - 0.60 coding / 0.40 general
    """
    conf = cfg if isinstance(cfg, dict) else {}

    # 1. Telemetry signal (50%)
    if telemetry_events is not None:
        events = [e for e in telemetry_events if isinstance(e, dict)][-max(1, int(max_telemetry_events)) :]
    else:
        t_path_val = (
            telemetry_path
            or conf.get("telemetry_path")
            or conf.get("telemetryPath")
            or (Path(os.environ["LOCAL_AIDE_STATE_DIR"]) / "telemetry.jsonl" if os.environ.get("LOCAL_AIDE_STATE_DIR") else None)
            or (Path.home() / "local-aide" / "state" / "telemetry.jsonl")
        )
        events = _read_recent_telemetry(Path(t_path_val), max(1, int(max_telemetry_events)))

    tel_counts: Dict[str, float] = {k: 0.0 for k in AUTO_PACK_ORDER}
    discovered_ws: List[Path] = []
    real_events = 0
    for ev in events:
        if bool(ev.get("synthetic", False)):
            continue
        real_events += 1
        tel_counts[_classify_telemetry_event(ev)] += 1.0
        ws_val = ev.get("workspaceRoot") or ev.get("workspace_root")
        if isinstance(ws_val, str) and ws_val.strip():
            discovered_ws.append(Path(ws_val.strip()))
    tel_dist = _normalize_bucket_counts(tel_counts)

    # 2. Workspace extension signal (35%)
    ext_counter: Counter = Counter()
    if workspace_extensions is not None:
        for ext, cnt in workspace_extensions.items():
            c_int = int(cnt or 0)
            if c_int > 0:
                ext_counter[str(ext).lower()] += c_int
    else:
        roots_to_scan: List[Path] = []
        if workspace_roots is not None:
            roots_to_scan.extend(Path(r) for r in workspace_roots if r)
        else:
            cfg_roots = conf.get("workspace_roots") or conf.get("workspaceRoots")
            if isinstance(cfg_roots, list):
                roots_to_scan.extend(Path(str(r)) for r in cfg_roots if r)
            elif isinstance(conf.get("workspace_root"), str) and conf["workspace_root"].strip():
                roots_to_scan.append(Path(conf["workspace_root"].strip()))
            elif isinstance(conf.get("workspaceRoot"), str) and conf["workspaceRoot"].strip():
                roots_to_scan.append(Path(conf["workspaceRoot"].strip()))
            if not roots_to_scan and discovered_ws:
                roots_to_scan.extend(discovered_ws[:4])
        if roots_to_scan:
            ext_counter = _scan_workspace_extensions(roots_to_scan, max(1, int(max_workspace_files)))

    ws_counts: Dict[str, float] = {k: 0.0 for k in AUTO_PACK_ORDER}
    classified_ws_files = 0
    for ext, cnt in ext_counter.items():
        bucket = _classify_workspace_extension(ext)
        if bucket is not None and cnt > 0:
            ws_counts[bucket] += float(cnt)
            classified_ws_files += int(cnt)
    ws_dist = _normalize_bucket_counts(ws_counts)

    # 3. Inbox / safety floor signal (15%)
    if inbox_count is not None:
        inbox_rows = max(0, int(inbox_count))
    else:
        ib_val = (
            inbox_path
            or conf.get("inbox_dataset_path")
            or conf.get("inboxPath")
            or (Path(os.environ["LOCAL_AIDE_STATE_DIR"]) / "training-inbox.jsonl" if os.environ.get("LOCAL_AIDE_STATE_DIR") else None)
            or (Path.home() / "local-aide" / "state" / "training-inbox.jsonl")
        )
        inbox_rows = len(_read_local_jsonl(Path(ib_val)))

    # Cold-start fallback when neither telemetry nor workspace files exist (exact parity with oflo-core)
    if tel_dist is None and ws_dist is None:
        fallback = [dict(item) for item in AUTO_COLD_START_PACKS]
        return {
            "datasets": fallback,
            "coldStart": True,
            "rationale": "AUTO cold-start fallback (no telemetry or workspace files): 60% coding, 40% general.",
            "signals": {
                "telemetryEvents": 0,
                "telemetryDistribution": None,
                "workspaceFiles": 0,
                "workspaceDistribution": None,
                "inboxRows": inbox_rows,
                "weightsUsed": {"telemetry": 0.0, "workspace": 0.0, "floor": 0.0},
            },
        }

    # Combine active signals matching oflo-core:
    # 50% telemetry + 35% workspace (rescaled to 0.85 if only one present) + fixed 15% inbox/general safety floor
    raw_w_tel = 0.50 if tel_dist is not None else 0.0
    raw_w_ws = 0.35 if ws_dist is not None else 0.0
    active_signal_w = raw_w_tel + raw_w_ws
    scale = (0.85 / active_signal_w) if active_signal_w > 0.0 else 0.0
    w_tel = raw_w_tel * scale
    w_ws = raw_w_ws * scale
    w_floor = 0.15

    raw_scores: Dict[str, float] = {}
    for k in AUTO_PACK_ORDER:
        raw_scores[k] = (
            (w_tel * tel_dist[k] if tel_dist is not None else 0.0)
            + (w_ws * ws_dist[k] if ws_dist is not None else 0.0)
            + (w_floor if k == "general" else 0.0)
        )

    # Drop negligible packs (<5%), normalize strictly to 1.0, sort deterministically
    kept = [(k, v) for k, v in raw_scores.items() if v >= 0.05]
    if not kept:
        kept = [("coding", 0.6), ("general", 0.4)]
    total_kept = sum(v for _, v in kept)
    order_idx = {k: i for i, k in enumerate(AUTO_PACK_ORDER)}
    kept.sort(key=lambda pair: (-pair[1], order_idx[pair[0]]))

    datasets: List[Dict[str, Any]] = []
    rounded_sum = 0.0
    for pid, val in kept:
        w_norm = round(val / total_kept, 4)
        datasets.append({"packId": pid, "weight": w_norm})
        rounded_sum += w_norm
    if datasets and abs(rounded_sum - 1.0) > 1e-9:
        datasets[0]["weight"] = round(datasets[0]["weight"] + (1.0 - rounded_sum), 4)

    mix_str = ", ".join(f"{int(round(d['weight'] * 100))}% {d['packId']}" for d in datasets)
    rationale = (
        f"AUTO pack mix ({mix_str}) from {real_events} telemetry events, "
        f"{classified_ws_files} workspace files, and {inbox_rows} inbox rows (15% safety floor)."
    )
    return {
        "datasets": datasets,
        "coldStart": False,
        "rationale": rationale,
        "signals": {
            "telemetryEvents": real_events,
            "telemetryDistribution": {k: round(v, 4) for k, v in tel_dist.items()} if tel_dist else None,
            "workspaceFiles": classified_ws_files,
            "workspaceDistribution": {k: round(v, 4) for k, v in ws_dist.items()} if ws_dist else None,
            "inboxRows": inbox_rows,
            "weightsUsed": {
                "telemetry": round(w_tel, 4),
                "workspace": round(w_ws, 4),
                "floor": round(w_floor, 4),
            },
        },
    }


def resolve_pack_selections(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Read dataset pack selections from config (honoring ``auto_dataset_packs``, ``datasets``, and ``dataset_packs``)."""
    if _is_auto_packs_enabled(cfg):
        raw = resolve_auto_packs(cfg)["datasets"]
    else:
        raw = cfg.get("datasets") or cfg.get("dataset_packs") or []
    if not isinstance(raw, list) or not raw:
        raw = [dict(item) for item in AUTO_COLD_START_PACKS]

    items: List[Dict[str, Any]] = []
    weights: List[float] = []
    for entry in raw:
        if isinstance(entry, str):
            entry = {"packId": entry, "weight": 1.0}
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("packId") or entry.get("pack_id") or entry.get("id") or "").strip().lower()
        if not pid:
            continue
        try:
            w = max(0.0, float(entry.get("weight", 1.0)))
        except (TypeError, ValueError):
            w = 1.0
        items.append(dict(entry, packId=pid))
        weights.append(w)

    if not items:
        return [{"packId": "general", "weight": 1.0}]

    total_w = sum(weights)
    if total_w <= 0.0:
        norm_w = [1.0 / len(items)] * len(items)
    else:
        norm_w = [w / total_w for w in weights]

    out: List[Dict[str, Any]] = []
    for item, w in zip(items, norm_w):
        item["weight"] = round(w, 6)
        out.append(item)
    return out


def _read_local_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
                    if limit is not None and len(rows) >= limit:
                        break
            except json.JSONDecodeError:
                continue
    return rows


def _read_local_jsonl_slice(
    path: Path,
    offset: int = 0,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int, bool, int]:
    """Read a monotonic slice of raw non-empty lines from a JSONL file.

    Returns ``(parsed_rows, next_offset, wrapped, raw_scanned)`` where
    ``next_offset`` advances by raw lines scanned (including invalid JSON)
    and ``wrapped`` is True when reading wraps past EOF back to line 0.
    """
    if not path.is_file():
        return [], 0, False, 0
    raw_lines: List[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s:
                raw_lines.append(s)
    total = len(raw_lines)
    if total == 0:
        return [], 0, False, 0

    start = max(0, int(offset))
    wrapped = False
    if start >= total:
        start = 0
        wrapped = True

    max_scan = total if limit is None else min(max(1, int(limit)), total)
    rows: List[Dict[str, Any]] = []
    raw_scanned = 0
    idx = start
    while raw_scanned < max_scan:
        if idx >= total:
            idx = 0
            wrapped = True
        s = raw_lines[idx]
        idx += 1
        raw_scanned += 1
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue

    return rows, idx, wrapped, raw_scanned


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


def resolve_local_buffer_dir(cfg: Optional[Dict[str, Any]] = None) -> Path:
    conf = cfg if isinstance(cfg, dict) else {}
    explicit = conf.get("local_buffer_dir")
    if explicit:
        return Path(str(explicit))
    train_p = conf.get("dataset_train_path")
    if train_p:
        return Path(str(train_p)).parent / "local_buffer"
    env_dir = (os.environ.get("OFLO_TRAINING_DIR") or os.environ.get("LOCAL_AIDE_TRAINING_DIR") or "").strip()
    if env_dir:
        return Path(env_dir) / "datasets" / "local_buffer"
    return Path.home() / "oflo" / "training" / "datasets" / "local_buffer"


def filter_and_validate_row(row: Any, max_chars: int = DEFAULT_MAX_ROW_CHARS) -> bool:
    """Return True only when row is a well-formed, non-empty, non-oversized training dict."""
    if not isinstance(row, dict):
        return False
    if isinstance(row.get("messages"), list):
        msgs = [m for m in row["messages"] if isinstance(m, dict) and str(m.get("content") or "").strip()]
        if len(msgs) < 2:
            return False
        total = sum(len(str(m.get("content") or "")) for m in msgs)
        return 12 <= total <= max_chars
    if row.get("prompt") and row.get("chosen") and row.get("rejected"):
        total = len(str(row["prompt"])) + len(_extract_message_text(row["chosen"])) + len(_extract_message_text(row["rejected"]))
        return 12 <= total <= max_chars
    if isinstance(row.get("text"), str) and row["text"].strip():
        return 16 <= len(row["text"]) <= max_chars
    if row.get("prompt") and (row.get("completion") or row.get("response") or row.get("expected_answer") or row.get("tests") or row.get("reference_solution")):
        total = len(str(row["prompt"])) + len(str(row.get("completion") or row.get("response") or row.get("reference_solution") or ""))
        return 8 <= total <= max_chars
    return False


def append_to_local_buffer(
    buffer_dir: Path | str,
    pack_id: str,
    rows: Sequence[Dict[str, Any]],
    max_rows: int = LOCAL_BUFFER_MAX_ROWS,
) -> int:
    """Persist curated rows atomically into ``datasets/local_buffer/<pack_id>.jsonl`` (capped)."""
    if not rows:
        return 0
    bdir = Path(buffer_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    clean_pack = _PACK_ID_CLEAN_RE.sub("_", (pack_id or "general").strip().lower()) or "general"
    buf_path = bdir / f"{clean_pack}.jsonl"
    cap = max(1, int(max_rows))

    existing: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    if buf_path.is_file():
        for obj in _read_local_jsonl(buf_path):
            if not filter_and_validate_row(obj):
                continue
            ch = content_hash_for_row(obj)
            if ch not in seen:
                seen.add(ch)
                existing.append(obj)

    added = 0
    for row in rows:
        if not filter_and_validate_row(row):
            continue
        ch = content_hash_for_row(row)
        if ch in seen:
            continue
        seen.add(ch)
        existing.append(row)
        added += 1

    if added > 0:
        trimmed = existing[-cap:]
        payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in trimmed)
        atomic_write_text(buf_path, payload)
    return added


def load_local_buffer(
    buffer_dir: Path | str,
    pack_id: str,
    exclude_hashes: Optional[Set[str]] = None,
    limit: Optional[int] = None,
    *,
    offset: int = 0,
    return_cursor: bool = False,
) -> Any:
    """Read valid curated rows from ``datasets/local_buffer/<pack_id>.jsonl``."""
    bdir = Path(buffer_dir)
    clean_pack = _PACK_ID_CLEAN_RE.sub("_", (pack_id or "general").strip().lower()) or "general"
    buf_path = bdir / f"{clean_pack}.jsonl"
    if not buf_path.is_file():
        return ([], 0, False) if return_cursor else []
    excl = exclude_hashes or set()
    out: List[Dict[str, Any]] = []
    if return_cursor:
        scan_lim = max(limit * 4, 64) if limit is not None else None
        raw_slice, next_off, wrapped, _raw_scanned = _read_local_jsonl_slice(buf_path, offset=offset, limit=scan_lim)
        for obj in raw_slice:
            if not filter_and_validate_row(obj):
                continue
            ch = content_hash_for_row(obj)
            ph = prompt_hash_for_row(obj)
            if ch in excl or ph in excl:
                continue
            out.append(obj)
            if limit is not None and len(out) >= limit:
                break
        return out, next_off, wrapped

    for obj in _read_local_jsonl(buf_path):
        if not filter_and_validate_row(obj):
            continue
        ch = content_hash_for_row(obj)
        ph = prompt_hash_for_row(obj)
        if ch in excl or ph in excl:
            continue
        out.append(obj)
        if limit is not None and len(out) >= limit:
            break
    return out


def load_pack_cursor(cursor_path: Path | str) -> Dict[str, Any]:
    """Load deterministic locked cursor state for long multi-hour streaming across all packs & methods."""
    return LockedCursorStore(Path(cursor_path)).load().to_dict()


def save_pack_cursor(cursor_path: Path | str, cursor: Dict[str, Any]) -> None:
    """Atomically persist cursor state through LockedCursorStore (schema v2, bounded rings)."""
    incoming = CursorState.from_dict(cursor)

    def _mut(state: CursorState) -> None:
        state.schema_version = CURSOR_SCHEMA_VERSION
        state.offsets.update(incoming.offsets)
        state.local_offsets.update(incoming.local_offsets)
        state.local_epochs.update(incoming.local_epochs)
        state.pack_positions.update(incoming.pack_positions)
        state.fresh_eval_offsets.update(incoming.fresh_eval_offsets)
        state.recent_hashes, _ = _append_bounded_unique(state.recent_hashes, incoming.recent_hashes, MAX_RECENT_HASHES)
        state.fresh_eval_hashes, _ = _append_bounded_unique(
            state.fresh_eval_hashes, incoming.fresh_eval_hashes, MAX_FRESH_EVAL_HASHES
        )
        state.eval_lockout_hashes, _ = _append_bounded_unique(
            state.eval_lockout_hashes, incoming.eval_lockout_hashes, MAX_EVAL_LOCKOUT_HASHES
        )
        if incoming.extras:
            state.extras.update(incoming.extras)

    LockedCursorStore(Path(cursor_path)).update(_mut)


def stream_tokenize_chunks(
    rows: Iterable[Dict[str, Any]],
    tokenizer: Any,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_chars: int = DEFAULT_MAX_ROW_CHARS,
    max_seq_len: int = 2048,
) -> Tuple[List[List[Dict[str, Any]]], Dict[str, int]]:
    """Filter malformed/oversized rows and tokenize in bounded chunks for long runs."""
    csize = max(1, int(chunk_size))
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    stats = {"accepted": 0, "dropped_invalid": 0, "chunks": 0, "tokens": 0}

    for row in rows:
        if not filter_and_validate_row(row, max_chars=max_chars):
            stats["dropped_invalid"] += 1
            continue
        if isinstance(row.get("messages"), list):
            text = "\n".join(str(m.get("content") or "") for m in row["messages"] if isinstance(m, dict))
        elif row.get("prompt") and row.get("chosen"):
            text = f"{row['prompt']}\n{_extract_message_text(row['chosen'])}"
        elif row.get("text"):
            text = str(row["text"])
        else:
            text = str(row.get("prompt") or "")

        token_ids: List[int]
        if tokenizer is not None:
            try:
                enc = tokenizer(text, truncation=True, max_length=max_seq_len, add_special_tokens=False)
                raw_ids = enc.get("input_ids") if isinstance(enc, dict) else getattr(enc, "input_ids", [])
                token_ids = [int(t) for t in (raw_ids or [])[:max_seq_len]]
            except Exception:
                token_ids = []
        else:
            token_ids = []

        cur.append({"row": row, "input_ids": token_ids})
        stats["accepted"] += 1
        stats["tokens"] += len(token_ids)
        if len(cur) >= csize:
            chunks.append(cur)
            stats["chunks"] += 1
            cur = []

    if cur:
        chunks.append(cur)
        stats["chunks"] += 1
    return chunks, stats


def _hf_reachable(timeout_sec: float = 3.0) -> bool:
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout_sec):
            return True
    except OSError as exc:
        print(f"[dataset_packs] [offline-fallback] huggingface.co unreachable ({exc}); using local buffer.", flush=True)
        return False


def _stream_hf_rows(
    repo: str,
    split: str,
    config_name: Optional[str],
    offset: int,
    max_rows: int,
    max_retries: int = HF_MAX_RETRIES,
) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    retries = max(1, min(int(max_retries), HF_MAX_RETRIES))
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            ds = load_dataset(repo, config_name, split=split, streaming=True) if config_name else load_dataset(repo, split=split, streaming=True)
            if offset > 0:
                ds = ds.skip(offset)
            collected: List[Dict[str, Any]] = []
            for row in ds:
                if isinstance(row, dict):
                    collected.append(row)
                if len(collected) >= max_rows:
                    break
            return collected
        except Exception as exc:
            last_exc = exc
            if _is_network_abort_error(exc) or attempt + 1 >= retries:
                raise
            time.sleep(0.5)
    assert last_exc is not None
    raise last_exc


def _allocate_weighted_quotas(weights: Sequence[float], total: int) -> List[int]:
    if not weights or total <= 0:
        return [0] * len(weights)
    s = sum(max(0.0, float(w)) for w in weights)
    if s <= 0.0:
        norm = [1.0 / len(weights)] * len(weights)
    else:
        norm = [max(0.0, float(w)) / s for w in weights]
    raw = [total * w for w in norm]
    quotas = [int(x) for x in raw]
    rem = total - sum(quotas)
    remainders = sorted(range(len(weights)), key=lambda i: raw[i] - quotas[i], reverse=True)
    for idx in remainders[:rem]:
        quotas[idx] += 1
    return quotas


def _load_source_rows(
    src: Dict[str, Any],
    pack_id: str,
    *,
    method: str,
    need_count: int,
    band_slice: str,
    local_source_overrides: Optional[Dict[str, Path]] = None,
    inbox_path: Optional[Path] = None,
    gold_path: Optional[Path] = None,
    buffer_dir: Optional[Path] = None,
    cursor_offset: Optional[int] = None,
    local_offset: int = 0,
    gold_offset: int = 0,
    buffer_offset: int = 0,
    use_local_slice: bool = False,
    local_meta_out: Optional[Dict[str, Any]] = None,
    allow_hf_stream: bool = True,
    hf_online: Optional[bool] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Load and normalize rows for a single pack source.

    Returns ``(normalized_rows, raw_scanned_count)`` where ``raw_scanned_count``
    counts raw records scanned (pre-filter) so HF and local cursors never rewind
    or re-fetch overlapping slices when rows are dropped during normalization.
    """
    src_id = str(src.get("id") or pack_id)
    repo = str(src.get("repo") or "")
    category = str(src.get("category") or pack_id)
    overrides = local_source_overrides or {}

    raw_rows: List[Dict[str, Any]] = []
    raw_scanned_count = 0
    fetched_from_hf = False
    offline_fallback = False
    meta: Dict[str, Any] = local_meta_out if local_meta_out is not None else {}
    meta.setdefault("hf_scanned", 0)
    local_scan_limit = max(need_count * 4, 32) if use_local_slice else None

    # 1. Explicit local fixture override (offline unit tests or air-gapped datasets)
    if src_id in overrides and Path(overrides[src_id]).is_file():
        p_ov = Path(overrides[src_id])
        if use_local_slice:
            raw_rows, next_off, wrapped, raw_scanned_count = _read_local_jsonl_slice(p_ov, offset=local_offset, limit=local_scan_limit)
            meta["override_next_offset"] = next_off
            meta["override_wrapped"] = wrapped
        else:
            raw_rows = _read_local_jsonl(p_ov)
            raw_scanned_count = len(raw_rows)
    elif pack_id in overrides and Path(overrides[pack_id]).is_file():
        p_ov = Path(overrides[pack_id])
        if use_local_slice:
            raw_rows, next_off, wrapped, raw_scanned_count = _read_local_jsonl_slice(p_ov, offset=local_offset, limit=local_scan_limit)
            meta["override_next_offset"] = next_off
            meta["override_wrapped"] = wrapped
        else:
            raw_rows = _read_local_jsonl(p_ov)
            raw_scanned_count = len(raw_rows)
    # 2. Local inbox source (general pack)
    elif repo.startswith("local://") or src_id == "local_inbox":
        resolved_inbox = inbox_path or (Path.home() / "local-aide" / "state" / "training-inbox.jsonl")
        if resolved_inbox.is_file():
            if use_local_slice:
                inbox_rows, next_off, wrapped, ib_scanned = _read_local_jsonl_slice(
                    resolved_inbox, offset=local_offset, limit=local_scan_limit
                )
                raw_rows.extend(inbox_rows)
                raw_scanned_count += ib_scanned
                meta["inbox_next_offset"] = next_off
                meta["inbox_wrapped"] = wrapped
            else:
                inbox_rows = _read_local_jsonl(resolved_inbox)
                raw_rows.extend(inbox_rows)
                raw_scanned_count += len(inbox_rows)
        if gold_path is not None and gold_path.is_file() and len(raw_rows) < need_count:
            if use_local_slice:
                gold_rows, g_next_off, g_wrapped, g_scanned = _read_local_jsonl_slice(
                    gold_path, offset=gold_offset, limit=local_scan_limit
                )
                raw_rows.extend(gold_rows)
                raw_scanned_count += g_scanned
                meta["gold_next_offset"] = g_next_off
                meta["gold_wrapped"] = g_wrapped
            else:
                gold_rows = _read_local_jsonl(gold_path)
                raw_rows.extend(gold_rows)
                raw_scanned_count += len(gold_rows)
    # 3. Direct local file path
    elif repo and Path(repo).is_file():
        p_repo = Path(repo)
        if use_local_slice:
            raw_rows, next_off, wrapped, raw_scanned_count = _read_local_jsonl_slice(p_repo, offset=local_offset, limit=local_scan_limit)
            meta["local_file_next_offset"] = next_off
            meta["local_file_wrapped"] = wrapped
        else:
            raw_rows = _read_local_jsonl(p_repo)
            raw_scanned_count = len(raw_rows)
    # 4. Online HuggingFace stream using disjoint SOURCE_BANDS (capped retries, fail-fast on DNS/net drop)
    elif repo and allow_hf_stream and (hf_online if hf_online is not None else _hf_reachable()):
        band = SOURCE_BANDS.get(src_id, DEFAULT_BAND)
        offset = int(cursor_offset) if cursor_offset is not None else (band["fresh_start"] if band_slice == "eval" else band["train_start"])
        try:
            raw_rows = _stream_hf_rows(
                repo=repo,
                split=str(src.get("split") or "train"),
                config_name=src.get("config"),
                offset=offset,
                max_rows=max(need_count * 4, 32),
                max_retries=HF_MAX_RETRIES,
            )
            raw_scanned_count = len(raw_rows)
            meta["hf_scanned"] = raw_scanned_count
            fetched_from_hf = bool(raw_rows)
        except Exception as exc:
            if _is_network_abort_error(exc):
                print(f"[dataset_packs] [offline-fallback] HF stream failed for {src_id} ({exc}); falling back to local buffer.", flush=True)
                offline_fallback = True
            raw_rows = []
            raw_scanned_count = 0
    elif repo and allow_hf_stream:
        offline_fallback = True

    normalized: List[Dict[str, Any]] = []
    for raw in raw_rows:
        norm = normalize_row(raw, pack_id=pack_id, source_id=src_id, category=category, target_method=method)
        if norm is not None and filter_and_validate_row(norm):
            normalized.append(norm)

    # Opportunistically populate persistent local buffer when HF Hub is reachable (never pollute with eval slices)
    if fetched_from_hf and normalized and buffer_dir is not None and band_slice != "eval":
        append_to_local_buffer(buffer_dir, pack_id, normalized, max_rows=LOCAL_BUFFER_MAX_ROWS)

    # Offline fallback: local_buffer/<pack_id>.jsonl + local inbox ONLY (eval files are strictly forbidden)
    if (offline_fallback or (not normalized and allow_hf_stream and repo)) and band_slice != "eval":
        if offline_fallback:
            print(f"[dataset_packs] [offline-fallback] loading local fallback sources for pack='{pack_id}' (source='{src_id}').", flush=True)
        if buffer_dir is not None:
            buf_rows, b_next_off, b_wrapped = load_local_buffer(
                buffer_dir,
                pack_id,
                limit=max(need_count * 2, 64),
                offset=buffer_offset,
                return_cursor=True,
            )
            meta["buffer_next_offset"] = b_next_off
            meta["buffer_wrapped"] = b_wrapped
            for br in buf_rows:
                norm_b = normalize_row(br, pack_id=pack_id, source_id=f"{src_id}_buffer", category=category, target_method=method) if br.get("schema") is None else br
                if norm_b is not None and filter_and_validate_row(norm_b):
                    normalized.append(norm_b)
        if len(normalized) < need_count and inbox_path is not None and inbox_path.is_file():
            if use_local_slice:
                ib_rows, ib_next_off, ib_wrapped, _ib_scan = _read_local_jsonl_slice(
                    inbox_path, offset=local_offset, limit=max(need_count * 2, 64)
                )
                meta["inbox_next_offset"] = ib_next_off
                meta["inbox_wrapped"] = ib_wrapped
            else:
                ib_rows = _read_local_jsonl(inbox_path, limit=max(need_count * 2, 64))
            for raw in ib_rows:
                nr = normalize_row(raw, pack_id=pack_id, source_id="local_inbox", category=category, target_method=method)
                if nr is not None and filter_and_validate_row(nr):
                    normalized.append(nr)
    return normalized, raw_scanned_count


def _collect_jsonl_lockout_hashes(path: Path) -> Set[str]:
    hashes: Set[str] = set()
    if not path.is_file():
        return hashes
    for obj in _read_local_jsonl(path):
        ph = prompt_hash_for_row(obj)
        ch = content_hash_for_row(obj)
        if ph:
            hashes.add(ph)
        if ch:
            hashes.add(ch)
    return hashes


def _collect_eval_lockout_hashes(cfg: Dict[str, Any]) -> Set[str]:
    locked: Set[str] = set()
    th_path_val = cfg.get("test_hashes_path")
    if th_path_val:
        th_path = Path(str(th_path_val))
        if th_path.is_file():
            try:
                data = json.loads(th_path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    for h in data.get("hashes", []):
                        if h:
                            locked.add(str(h).strip())
            except Exception:
                pass
    for key in ("dataset_test_path", "dataset_audit_test_path"):
        p_val = cfg.get(key)
        if p_val:
            locked.update(_collect_jsonl_lockout_hashes(Path(str(p_val))))
    return locked


def _advance_band_offset(current: int, scanned: int, start: int, end: int) -> Tuple[int, bool]:
    if end <= start:
        return start, False
    nxt = int(current) + max(0, int(scanned))
    if nxt >= end:
        return start, True
    return nxt, False


def build_pack_datasets(
    selections: Sequence[Dict[str, Any]],
    *,
    method: str = "sft",
    target_train_count: int = 160,
    target_eval_count: int = 32,
    exclude_hashes: Optional[Set[str]] = None,
    local_source_overrides: Optional[Dict[str, Path | str]] = None,
    inbox_path: Optional[Path | str] = None,
    gold_path: Optional[Path | str] = None,
    buffer_dir: Optional[Path | str] = None,
    cursor_path: Optional[Path | str] = None,
    packs_cfg: Optional[Dict[str, Any]] = None,
    allow_hf_stream: bool = True,
    seed: Optional[int] = None,
    session_id: str = "",
    started_utc: str = "",
    round_num: int = 0,
    cursor_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Build weighted, secret-redacted, content-hash-disjoint train & eval datasets across packs."""
    catalog = packs_cfg if isinstance(packs_cfg, dict) else load_packs_catalog()
    packs_by_id = {
        str(p.get("id", "")).strip().lower(): p
        for p in catalog.get("packs", [])
        if isinstance(p, dict) and p.get("id")
    }
    norm_selections = resolve_pack_selections({"datasets": list(selections)})
    clean_method = (method or "sft").strip().lower()
    overrides = {k: Path(v) for k, v in (local_source_overrides or {}).items()}
    inbox_p = Path(inbox_path) if inbox_path is not None else None
    gold_p = Path(gold_path) if gold_path is not None else None
    buf_dir = Path(buffer_dir) if buffer_dir is not None else None
    cursor_p = Path(cursor_path) if cursor_path is not None else None
    cursor_store = LockedCursorStore(cursor_p) if cursor_p is not None else None
    cursor_snap = cursor_store.load() if cursor_store is not None else CursorState()

    eff_epoch = int(cursor_epoch) if cursor_epoch is not None else cursor_snap.total_local_epoch()
    if seed is not None:
        resolved_seed = int(seed)
    else:
        eff_session_id = str(session_id or os.environ.get("OFLO_TRAINING_SESSION_ID") or uuid.uuid4().hex[:12])
        eff_started_utc = str(started_utc or os.environ.get("OFLO_SESSION_STARTED_UTC") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        resolved_seed = derive_session_seed(
            eff_session_id,
            eff_started_utc,
            int(round_num),
            eff_epoch,
            salt=f"pack:{clean_method}",
        )

    # Check HF connectivity at most once if streaming is allowed and needed
    hf_online_cache: Optional[bool] = None

    def _is_hf_online() -> bool:
        nonlocal hf_online_cache
        if not allow_hf_stream:
            return False
        if hf_online_cache is None:
            hf_online_cache = _hf_reachable(3.0)
        return hf_online_cache

    pack_weights = [float(s["weight"]) for s in norm_selections]
    pack_train_quotas = _allocate_weighted_quotas(pack_weights, max(0, int(target_train_count)))
    pack_eval_quotas = _allocate_weighted_quotas(pack_weights, max(0, int(target_eval_count)))

    rng = random.Random(resolved_seed)
    global_excluded: Set[str] = set(str(h) for h in (exclude_hashes or set()) if h)
    if cursor_store is not None:
        global_excluded.update(cursor_snap.recent_hashes)
        global_excluded.update(cursor_snap.fresh_eval_hashes)
        global_excluded.update(cursor_snap.eval_lockout_hashes)

    # Accumulate atomic delta updates to commit via LockedCursorStore.update()
    offset_updates: Dict[str, int] = {}
    fresh_offset_updates: Dict[str, int] = {}
    local_offset_updates: Dict[str, int] = {}
    local_epoch_increments: Dict[str, int] = {}
    pack_pos_updates: Dict[str, int] = {}

    eval_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    eval_hashes: Set[str] = set()
    train_hashes: Set[str] = set()
    pack_counts: Counter = Counter()
    source_counts: Counter = Counter()
    detected_schemas: Dict[str, Dict[str, Any]] = {}

    # Collect pools per pack and per source while respecting weights
    pack_pools: List[
        Tuple[
            Dict[str, Any],
            int,
            int,
            List[Tuple[str, float, List[Dict[str, Any]]]],
            List[Tuple[str, float, List[Dict[str, Any]]]],
        ]
    ] = []

    for sel, t_quota, e_quota in zip(norm_selections, pack_train_quotas, pack_eval_quotas):
        pid = sel["packId"]
        need_total = t_quota + e_quota
        source_entries: List[Tuple[str, float, List[Dict[str, Any]]]] = []
        eval_source_entries: List[Tuple[str, float, List[Dict[str, Any]]]] = []

        if pid == "custom":
            cpath = sel.get("customPath") or sel.get("custom_path")
            chf = sel.get("customHfRepo") or sel.get("custom_hf_repo")
            raw_custom: List[Dict[str, Any]] = []
            if cpath and Path(str(cpath)).is_file():
                p_obj = Path(str(cpath))
                detected_schemas["custom"] = detect_jsonl_schema(p_obj)
                if cursor_store is not None:
                    ck = f"{clean_method}:custom:{hashlib.sha256(str(p_obj.resolve()).lower().encode('utf-8')).hexdigest()[:10]}"
                    c_off = int(cursor_snap.local_offsets.get(ck, 0))
                    raw_custom, next_off, wrapped, _raw_scan = _read_local_jsonl_slice(
                        p_obj, offset=c_off, limit=max(need_total * 4, 64)
                    )
                    local_offset_updates[ck] = next_off
                    if wrapped:
                        local_epoch_increments[ck] = local_epoch_increments.get(ck, 0) + 1
                    pack_pos_updates[f"{clean_method}:custom"] = next_off
                else:
                    raw_custom = _read_local_jsonl(p_obj)
            elif "custom" in overrides and overrides["custom"].is_file():
                p_obj = overrides["custom"]
                detected_schemas["custom"] = detect_jsonl_schema(p_obj)
                if cursor_store is not None:
                    ck = f"{clean_method}:custom:override"
                    c_off = int(cursor_snap.local_offsets.get(ck, 0))
                    raw_custom, next_off, wrapped, _raw_scan = _read_local_jsonl_slice(
                        p_obj, offset=c_off, limit=max(need_total * 4, 64)
                    )
                    local_offset_updates[ck] = next_off
                    if wrapped:
                        local_epoch_increments[ck] = local_epoch_increments.get(ck, 0) + 1
                    pack_pos_updates[f"{clean_method}:custom"] = next_off
                else:
                    raw_custom = _read_local_jsonl(p_obj)
            elif chf and _is_hf_online():
                ck = f"{clean_method}:custom:{chf}"
                c_off = int(cursor_snap.offsets.get(ck, 0)) if cursor_store is not None else 0
                try:
                    raw_custom = _stream_hf_rows(str(chf), split="train", config_name=None, offset=c_off, max_rows=max(need_total * 4, 64))
                    detected_schemas["custom"] = detect_jsonl_schema(raw_custom)
                    if cursor_store is not None:
                        offset_updates[ck] = c_off + len(raw_custom)
                        pack_pos_updates[f"{clean_method}:custom"] = c_off + len(raw_custom)
                except Exception:
                    raw_custom = []

            norm_custom: List[Dict[str, Any]] = []
            for raw in raw_custom:
                nr = normalize_row(raw, pack_id="custom", source_id="custom", category="custom", target_method=clean_method)
                if nr is not None:
                    norm_custom.append(nr)
            source_entries.append(("custom", 1.0, norm_custom))
        else:
            lookup_pid = "math" if (pid == "reasoning" and "reasoning" not in packs_by_id) else pid
            pdef = packs_by_id.get(lookup_pid, {})
            sources_list: List[Dict[str, Any]] = []
            if clean_method == "dpo" and isinstance(pdef.get("dpoSource"), dict):
                dsrc = dict(pdef["dpoSource"])
                dsrc.setdefault("weight", 1.0)
                dsrc.setdefault("category", pid)
                sources_list = [dsrc]
            else:
                sources_list = list(pdef.get("sources") or [])

            if not sources_list:
                sources_list = [{"id": pid, "repo": "", "weight": 1.0, "category": pid}]

            for src in sources_list:
                src_id = str(src.get("id") or pid)
                src_w = float(src.get("weight", 1.0))
                need_src = max(4, int(round(need_total * src_w)) + 2)
                cur_key = f"{clean_method}:{pid}:{src_id}"
                band = SOURCE_BANDS.get(src_id, DEFAULT_BAND)
                cur_off = int(cursor_snap.offsets.get(cur_key, band["train_start"])) if cursor_store is not None else None
                inbox_key = f"{clean_method}:{pid}:local_inbox"
                gold_key = f"{clean_method}:{pid}:gold"
                buf_key = f"{clean_method}:{pid}:{src_id}:buffer"
                ov_key = f"{clean_method}:{pid}:{src_id}:local"

                # Pick starting local offset appropriate for override/inbox/local_file sources
                if src_id in overrides or pid in overrides:
                    eff_local_off = int(local_offset_updates.get(ov_key, cursor_snap.local_offsets.get(ov_key, 0)))
                elif str(src.get("repo") or "").startswith("local://") or src_id == "local_inbox":
                    eff_local_off = int(local_offset_updates.get(inbox_key, cursor_snap.local_offsets.get(inbox_key, 0)))
                else:
                    eff_local_off = int(local_offset_updates.get(inbox_key, cursor_snap.local_offsets.get(inbox_key, 0)))
                eff_gold_off = int(local_offset_updates.get(gold_key, cursor_snap.local_offsets.get(gold_key, 0)))
                eff_buf_off = int(local_offset_updates.get(buf_key, cursor_snap.local_offsets.get(buf_key, 0)))

                meta: Dict[str, Any] = {}
                hf_online_now = _is_hf_online() if allow_hf_stream else False
                rows_for_src, raw_scanned = _load_source_rows(
                    src,
                    pack_id=pid,
                    method=clean_method,
                    need_count=need_src,
                    band_slice="train",
                    local_source_overrides=overrides,
                    inbox_path=inbox_p,
                    gold_path=gold_p,
                    buffer_dir=buf_dir,
                    cursor_offset=cur_off,
                    local_offset=eff_local_off,
                    gold_offset=eff_gold_off,
                    buffer_offset=eff_buf_off,
                    use_local_slice=(cursor_store is not None),
                    local_meta_out=meta,
                    allow_hf_stream=allow_hf_stream,
                    hf_online=hf_online_now,
                )

                if cursor_store is not None:
                    hf_scanned = int(meta.get("hf_scanned", 0))
                    if hf_scanned > 0:
                        next_off, _hf_wrapped = _advance_band_offset(
                            cur_off if cur_off is not None else band["train_start"],
                            hf_scanned,
                            band["train_start"],
                            band["train_end"],
                        )
                        offset_updates[cur_key] = next_off
                        pack_pos_updates[f"{clean_method}:{pid}"] = next_off
                    elif cur_key not in offset_updates:
                        # Ensure source key is initialized cleanly without corrupting HF offset with buffer rows
                        offset_updates[cur_key] = cur_off if cur_off is not None else band["train_start"]

                    if "override_next_offset" in meta:
                        local_offset_updates[ov_key] = int(meta["override_next_offset"])
                        if meta.get("override_wrapped"):
                            local_epoch_increments[ov_key] = local_epoch_increments.get(ov_key, 0) + 1
                        pack_pos_updates[f"{clean_method}:{pid}"] = int(meta["override_next_offset"])
                    if "local_file_next_offset" in meta:
                        local_offset_updates[ov_key] = int(meta["local_file_next_offset"])
                        if meta.get("local_file_wrapped"):
                            local_epoch_increments[ov_key] = local_epoch_increments.get(ov_key, 0) + 1
                        pack_pos_updates[f"{clean_method}:{pid}"] = int(meta["local_file_next_offset"])
                    if "inbox_next_offset" in meta:
                        local_offset_updates[inbox_key] = int(meta["inbox_next_offset"])
                        if meta.get("inbox_wrapped"):
                            local_epoch_increments[inbox_key] = local_epoch_increments.get(inbox_key, 0) + 1
                        pack_pos_updates[f"{clean_method}:{pid}"] = int(meta["inbox_next_offset"])
                    if "gold_next_offset" in meta:
                        local_offset_updates[gold_key] = int(meta["gold_next_offset"])
                        if meta.get("gold_wrapped"):
                            local_epoch_increments[gold_key] = local_epoch_increments.get(gold_key, 0) + 1
                    if "buffer_next_offset" in meta:
                        local_offset_updates[buf_key] = int(meta["buffer_next_offset"])
                        if meta.get("buffer_wrapped"):
                            local_epoch_increments[buf_key] = local_epoch_increments.get(buf_key, 0) + 1
                        pack_pos_updates[f"{clean_method}:{pid}"] = int(meta["buffer_next_offset"])

                # When online with HF streaming and eval rows requested, draw fresh eval from band_slice="eval" (fresh_start)
                if e_quota > 0 and hf_online_now and str(src.get("repo") or "") and not str(src.get("repo") or "").startswith("local://") and src_id not in overrides and pid not in overrides:
                    need_eval_src = max(2, int(round(e_quota * src_w)) + 1)
                    fresh_off = int(cursor_snap.fresh_eval_offsets.get(cur_key, band["fresh_start"])) if cursor_store is not None else band["fresh_start"]
                    if fresh_off < band["fresh_start"] or fresh_off >= band["fresh_end"]:
                        fresh_off = band["fresh_start"]
                    eval_meta: Dict[str, Any] = {}
                    eval_rows_src, _eval_raw_scan = _load_source_rows(
                        src,
                        pack_id=pid,
                        method=clean_method,
                        need_count=need_eval_src,
                        band_slice="eval",
                        local_source_overrides=overrides,
                        inbox_path=inbox_p,
                        gold_path=gold_p,
                        buffer_dir=buf_dir,
                        cursor_offset=fresh_off,
                        use_local_slice=False,
                        local_meta_out=eval_meta,
                        allow_hf_stream=True,
                        hf_online=True,
                    )
                    if cursor_store is not None and int(eval_meta.get("hf_scanned", 0)) > 0:
                        next_fresh_off, _fw = _advance_band_offset(
                            fresh_off,
                            int(eval_meta["hf_scanned"]),
                            band["fresh_start"],
                            band["fresh_end"],
                        )
                        fresh_offset_updates[cur_key] = next_fresh_off
                    if eval_rows_src:
                        eval_source_entries.append((src_id, src_w, eval_rows_src))

                source_entries.append((src_id, src_w, rows_for_src))

        pack_pools.append((sel, t_quota, e_quota, source_entries, eval_source_entries))

    # Pass 1: Allocate EVAL rows first (preferring dedicated fresh_start eval_source_entries) so their hashes are permanently locked out of TRAIN
    for sel, _t_quota, e_quota, source_entries, eval_source_entries in pack_pools:
        if e_quota <= 0:
            continue
        candidate_groups = [eval_source_entries, source_entries] if eval_source_entries else [source_entries]
        pack_eval_added = 0

        for entries in candidate_groups:
            if pack_eval_added >= e_quota:
                break
            src_weights = [w for _, w, _ in entries]
            src_eval_quotas = _allocate_weighted_quotas(src_weights, e_quota - pack_eval_added)

            for (src_id, _w, pool), sq in zip(entries, src_eval_quotas):
                shuffled = list(pool)
                rng.shuffle(shuffled)
                taken = 0
                for row in shuffled:
                    if taken >= sq:
                        break
                    ch = content_hash_for_row(row)
                    ph = prompt_hash_for_row(row)
                    if ch in global_excluded or ph in global_excluded or ch in eval_hashes or ph in eval_hashes:
                        continue
                    eval_hashes.add(ch)
                    eval_hashes.add(ph)
                    eval_rows.append(row)
                    taken += 1
                    pack_eval_added += 1

            # Top up from remaining pack sources if one source was short
            if pack_eval_added < e_quota:
                for src_id, _w, pool in entries:
                    for row in pool:
                        if pack_eval_added >= e_quota:
                            break
                        ch = content_hash_for_row(row)
                        ph = prompt_hash_for_row(row)
                        if ch in global_excluded or ph in global_excluded or ch in eval_hashes or ph in eval_hashes:
                            continue
                        eval_hashes.add(ch)
                        eval_hashes.add(ph)
                        eval_rows.append(row)
                        pack_eval_added += 1

    # Pass 2: Allocate TRAIN rows strictly excluding ALL eval_hashes + global_excluded + duplicates
    blocked_for_train = global_excluded | eval_hashes
    for sel, t_quota, _e_quota, source_entries, _eval_source_entries in pack_pools:
        if t_quota <= 0:
            continue
        pid = sel["packId"]
        src_weights = [w for _, w, _ in source_entries]
        src_train_quotas = _allocate_weighted_quotas(src_weights, t_quota)
        pack_train_added = 0

        for (src_id, _w, pool), sq in zip(source_entries, src_train_quotas):
            shuffled = list(pool)
            rng.shuffle(shuffled)
            taken = 0
            for row in shuffled:
                if taken >= sq:
                    break
                ch = content_hash_for_row(row)
                ph = prompt_hash_for_row(row)
                if ch in blocked_for_train or ph in blocked_for_train or ch in train_hashes or ph in train_hashes:
                    continue
                train_hashes.add(ch)
                train_hashes.add(ph)
                train_rows.append(row)
                pack_counts[pid] += 1
                source_counts[src_id] += 1
                taken += 1
                pack_train_added += 1

        # Top up from sibling sources in the same pack if one source had fewer rows
        if pack_train_added < t_quota:
            for src_id, _w, pool in source_entries:
                for row in pool:
                    if pack_train_added >= t_quota:
                        break
                    ch = content_hash_for_row(row)
                    ph = prompt_hash_for_row(row)
                    if ch in blocked_for_train or ph in blocked_for_train or ch in train_hashes or ph in train_hashes:
                        continue
                    train_hashes.add(ch)
                    train_hashes.add(ph)
                    train_rows.append(row)
                    pack_counts[pid] += 1
                    source_counts[src_id] += 1
                    pack_train_added += 1

    train_content_hashes = sorted({content_hash_for_row(r) for r in train_rows})
    eval_content_hashes = sorted({content_hash_for_row(r) for r in eval_rows})
    train_prompt_hashes = sorted({prompt_hash_for_row(r) for r in train_rows})
    eval_prompt_hashes = sorted({prompt_hash_for_row(r) for r in eval_rows})

    if cursor_store is not None:
        def _commit(state: CursorState) -> None:
            state.offsets.update(offset_updates)
            state.fresh_eval_offsets.update(fresh_offset_updates)
            state.local_offsets.update(local_offset_updates)
            for k, inc in local_epoch_increments.items():
                state.local_epochs[k] = int(state.local_epochs.get(k, 0)) + int(inc)
            state.pack_positions.update(pack_pos_updates)
            state.recent_hashes, _ = _append_bounded_unique(
                state.recent_hashes,
                train_content_hashes + train_prompt_hashes,
                MAX_RECENT_HASHES,
            )
            state.fresh_eval_hashes, _ = _append_bounded_unique(
                state.fresh_eval_hashes,
                eval_content_hashes + eval_prompt_hashes,
                MAX_FRESH_EVAL_HASHES,
            )
            state.eval_lockout_hashes, _ = _append_bounded_unique(
                state.eval_lockout_hashes,
                eval_content_hashes + eval_prompt_hashes,
                MAX_EVAL_LOCKOUT_HASHES,
            )

        cursor_store.update(_commit)

    rng.shuffle(train_rows)
    return {
        "method": clean_method,
        "seed": resolved_seed,
        "train": train_rows,
        "eval": eval_rows,
        "trainHashes": train_content_hashes,
        "evalHashes": eval_content_hashes,
        "packBreakdown": dict(pack_counts),
        "sourceBreakdown": dict(source_counts),
        "detectedSchemas": detected_schemas,
    }


def write_jsonl(path: Path | str, rows: Sequence[Dict[str, Any]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def fetch_pack_round_files(
    cfg: Dict[str, Any],
    round_num: int,
    *,
    method: Optional[str] = None,
    exclude_hashes: Optional[Set[str]] = None,
    local_source_overrides: Optional[Dict[str, Path | str]] = None,
    allow_hf_stream: bool = True,
    session_id: Optional[str] = None,
    started_utc: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[Path, int, Dict[str, int], Optional[Path], int]:
    """Write a temporary pack-mixed train JSONL and optional fresh eval JSONL for a round."""
    training_root = Path(cfg.get("round_tmp_dir") or (Path.home() / "oflo" / "training" / "state" / "round_tmp"))
    training_root.mkdir(parents=True, exist_ok=True)
    clean_method = str(method or cfg.get("method") or cfg.get("training_method") or "sft").strip().lower()
    selections = resolve_pack_selections(cfg)
    target_train = int(cfg.get("round_examples", 160))
    target_eval = int(cfg.get("fresh_eval_size", 32))
    inbox_path = Path(cfg["inbox_dataset_path"]) if cfg.get("inbox_dataset_path") else None
    gold_path = Path(cfg["gold_dataset_path"]) if cfg.get("gold_dataset_path") else None
    buffer_dir = resolve_local_buffer_dir(cfg)
    cursor_path = Path(cfg["stream_cursor_file"]) if cfg.get("stream_cursor_file") else None

    # Strictly lock out eval files (test_v2.jsonl, audit_test.jsonl, test_hashes.json); NEVER train on them.
    locked_eval_hashes = _collect_eval_lockout_hashes(cfg)
    merged_exclude: Set[str] = set(str(h) for h in (exclude_hashes or set()) if h) | locked_eval_hashes
    if cursor_path is not None and locked_eval_hashes:
        LockedCursorStore(cursor_path).add_eval_lockout_hashes(locked_eval_hashes)

    eff_session_id = str(
        session_id
        or cfg.get("training_session_id")
        or cfg.get("session_id")
        or os.environ.get("OFLO_TRAINING_SESSION_ID")
        or uuid.uuid4().hex[:12]
    )
    eff_started_utc = str(
        started_utc
        or cfg.get("started_utc")
        or cfg.get("session_started_utc")
        or os.environ.get("OFLO_SESSION_STARTED_UTC")
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    built = build_pack_datasets(
        selections,
        method=clean_method,
        target_train_count=target_train,
        target_eval_count=target_eval,
        exclude_hashes=merged_exclude,
        local_source_overrides=local_source_overrides,
        inbox_path=inbox_path,
        gold_path=gold_path,
        buffer_dir=buffer_dir,
        cursor_path=cursor_path,
        allow_hf_stream=allow_hf_stream,
        seed=seed,
        session_id=eff_session_id,
        started_utc=eff_started_utc,
        round_num=int(round_num),
    )
    ts = int(time.time())
    train_path = write_jsonl(training_root / f"round_{clean_method}_{round_num}_{ts}.jsonl", built["train"])
    eval_path: Optional[Path] = None
    if built["eval"]:
        eval_path = write_jsonl(training_root / f"fresh_{clean_method}_{round_num}_{ts}.jsonl", built["eval"])
    return train_path, len(built["train"]), built["sourceBreakdown"], eval_path, len(built["eval"])
