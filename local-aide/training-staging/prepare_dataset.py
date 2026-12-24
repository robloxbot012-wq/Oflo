#!/usr/bin/env python3
"""
Merge, redact, deduplicate, filter, and format Local Aide training datasets
into ChatML train.jsonl and holdout.jsonl for Qwen4 QLoRA fine-tuning.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import random
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from dataset_cursor import (
    MAX_EVAL_LOCKOUT_HASHES,
    MAX_FRESH_EVAL_HASHES,
    MAX_RECENT_HASHES,
    CursorState,
    LockedCursorStore,
    _append_bounded_unique,
    derive_session_seed,
)

# Import update_status from status_writer (same directory)
try:
    from status_writer import update_status
except ImportError:
    # Fallback if not available
    def update_status(path: str, **fields: Any) -> Dict[str, Any]:
        return {}

def _training_dir() -> Path:
    return Path(os.environ.get("LOCAL_AIDE_TRAINING_DIR") or r"A:\qwen4-lora")


TRAINING_DIR = _training_dir()

DEFAULT_SYSTEM_PROMPT = (
    "You are Local Aide, a concise, accurate local coding and engineering assistant."
)

# 10-pattern secret redaction rules (ordered so multiline/specific patterns run first)
REDACTION_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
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
]

JUNK_RESPONSE_RE = re.compile(
    r"(A task was canceled|The operation was canceled|The request was canceled|"
    r"TaskCanceledException|local-aide:\s|empty completion|model request did not finish|"
    r"quiet hours 00:30-06:00)",
    re.IGNORECASE,
)

FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*\r?\n(.*?)```", re.DOTALL)
REPEATED_CHAR_RE = re.compile(r"(.)\1{49,}")


def redact_secrets(text: str) -> Tuple[str, int]:
    """Apply all 10 secret redaction patterns and return (redacted_text, match_count)."""
    if not text:
        return "", 0
    total_hits = 0
    out = text
    for _name, pattern, repl in REDACTION_PATTERNS:
        out, n = pattern.subn(repl, out)
        total_hits += n
    return out, total_hits


def compute_sample_hash(system_prompt: str, prompt: str, response: str) -> str:
    s = system_prompt.strip()
    p = prompt.strip()
    r = response.strip()
    raw = f"{len(s)}:{s}|{len(p)}:{p}|{len(r)}:{r}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_trained_hashes(path: Path) -> Set[str]:
    hashes: Set[str] = set()
    if not path.exists():
        return hashes
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            h = line.strip().lower()
            if h and not h.startswith("#"):
                hashes.add(h)
    return hashes


def has_syntax_error(response: str) -> Optional[str]:
    """Check for unclosed code fences or syntax-broken python/json code blocks."""
    # Unclosed triple backticks
    if response.count("```") % 2 != 0:
        return "unclosed_code_fence"

    for lang, code in FENCED_BLOCK_RE.findall(response):
        lang_l = lang.strip().lower()
        body = code.strip()
        if not body:
            continue
        # Skip intentionally elided snippets
        if "..." in body or "# ..." in body or "// ..." in body:
            continue
        if lang_l in ("python", "py"):
            try:
                ast.parse(body)
            except SyntaxError:
                return "broken_python_block"
        elif lang_l == "json":
            if "//" in body or "/*" in body:
                continue
            try:
                json.loads(body)
            except json.JSONDecodeError:
                return "broken_json_block"
    return None


def is_junk_sample(
    prompt: str,
    response: str,
    min_prompt_chars: int,
    min_response_chars: int,
    max_chars: int,
) -> Optional[str]:
    if len(prompt) < min_prompt_chars:
        return "short_prompt"
    if len(response) < min_response_chars:
        return "short_response"
    if len(prompt) + len(response) > max_chars:
        return "too_long"
    if JUNK_RESPONSE_RE.search(response):
        return "junk_error_response"
    if REPEATED_CHAR_RE.search(response):
        return "junk_repetition"
    # Very low-information response check
    words = re.findall(r"[A-Za-z0-9_]+", response)
    if len(words) < 2:
        return "low_info_response"
    syntax_issue = has_syntax_error(response)
    if syntax_issue:
        return syntax_issue
    return None


def format_chatml(system_prompt: str, prompt: str, response: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )


def iter_input_files(
    live_inbox: Path, inbox_dir: Path, distilled_dir: Path
) -> List[Tuple[str, Path]]:
    files: List[Tuple[str, Path]] = []
    if live_inbox.is_file():
        files.append(("live_inbox", live_inbox))
    if inbox_dir.is_dir():
        for p in sorted(inbox_dir.glob("*.jsonl")):
            if p.is_file():
                files.append(("inbox", p))
    if distilled_dir.is_dir():
        for p in sorted(distilled_dir.glob("*.jsonl")):
            if p.is_file():
                files.append(("distilled", p))
    return files


def extract_fields(obj: Any) -> Optional[Tuple[str, str, str, str]]:
    """Extract (mode, systemPrompt, prompt, response) from a raw JSONL record."""
    if not isinstance(obj, dict):
        return None
    mode = str(obj.get("mode") or "prompt").strip() or "prompt"
    if "prompt" in obj and "response" in obj:
        prompt = obj.get("prompt")
        response = obj.get("response")
        sys_prompt = obj.get("systemPrompt") or obj.get("system_prompt") or obj.get("system") or ""
        if not isinstance(prompt, str) or not isinstance(response, str):
            return None
        if not isinstance(sys_prompt, str):
            sys_prompt = str(sys_prompt)
        return mode, sys_prompt, prompt, response
    # Also accept ChatML-like messages records if placed in inbox/distilled
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        sys_parts: List[str] = []
        usr_parts: List[str] = []
        asst_parts: List[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                return None
            role = m.get("role")
            content = m.get("content")
            if not isinstance(content, str):
                return None
            if role == "system":
                sys_parts.append(content)
            elif role == "user":
                usr_parts.append(content)
            elif role == "assistant":
                asst_parts.append(content)
        if usr_parts and asst_parts:
            return mode, "\n".join(sys_parts), "\n".join(usr_parts), "\n".join(asst_parts)
    return None


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _normalize_prompt_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


def main(argv: Optional[List[str]] = None) -> int:
    training_dir = _training_dir()
    parser = argparse.ArgumentParser(
        description="Merge, redact, deduplicate, and filter datasets into ChatML train/holdout JSONL."
    )
    parser.add_argument(
        "--live-inbox",
        default=str(Path.home() / "local-aide" / "state" / "training-inbox.jsonl"),
        help="Path to live local-aide training-inbox.jsonl",
    )
    parser.add_argument(
        "--inbox-dir",
        default=str(training_dir / "datasets" / "inbox"),
        help="Directory containing extra inbox *.jsonl files",
    )
    parser.add_argument(
        "--distilled-dir",
        default=str(training_dir / "datasets" / "distilled"),
        help="Directory containing curated/distilled *.jsonl files",
    )
    parser.add_argument(
        "--out-dir",
        default=str(training_dir / "datasets"),
        help="Output directory for train.jsonl and holdout.jsonl",
    )
    parser.add_argument(
        "--trained-hashes",
        default=str(training_dir / "state" / "trained_hashes.txt"),
        help="File storing SHA256 hashes of already-trained samples",
    )
    parser.add_argument(
        "--cursor-file",
        default=str(training_dir / "state" / "stream-cursor.json"),
        help="Path to locked stream-cursor.json shared across dataset tools",
    )
    parser.add_argument(
        "--session-id",
        default=os.environ.get("OFLO_TRAINING_SESSION_ID", ""),
        help="Optional session ID for deterministic non-repeating seed derivation",
    )
    parser.add_argument(
        "--started-utc",
        default=os.environ.get("OFLO_SESSION_STARTED_UTC", ""),
        help="Optional session start UTC timestamp for seed derivation",
    )
    parser.add_argument(
        "--round-num",
        type=int,
        default=0,
        help="Round number for deterministic non-repeating seed derivation",
    )
    parser.add_argument(
        "--max-gold-rows",
        type=int,
        default=0,
        help="Optional cap on distilled gold rows selected per run (0 = no cap)",
    )
    parser.add_argument(
        "--commit-hashes",
        action="store_true",
        help="Append accepted sample hashes to trained_hashes.txt",
    )
    parser.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.1,
        help="Fraction of accepted samples reserved for holdout.jsonl (default: 0.1)",
    )
    parser.add_argument("--min-prompt-chars", type=int, default=10)
    parser.add_argument("--min-response-chars", type=int, default=15)
    parser.add_argument("--max-chars", type=int, default=24000)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional explicit shuffle seed (default: derived via derive_session_seed)",
    )
    parser.add_argument(
        "--replay-gold",
        action="store_true",
        default=True,
        help="Replay distilled/*.jsonl rows across epochs once unconsumed rows are exhausted (default: True)",
    )
    parser.add_argument(
        "--no-replay-gold",
        action="store_false",
        dest="replay_gold",
        help="Disable replay of distilled rows once consumed",
    )
    parser.add_argument(
        "--status-file",
        default=str(training_dir / "state" / "training-status.json"),
        help="Path to training status JSON file for progress updates",
    )
    args = parser.parse_args(argv)

    live_inbox = Path(args.live_inbox).expanduser()
    inbox_dir = Path(args.inbox_dir).expanduser()
    distilled_dir = Path(args.distilled_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    trained_hashes_path = Path(args.trained_hashes).expanduser()
    cursor_path = Path(args.cursor_file).expanduser()
    status_path = args.status_file

    cursor_store = LockedCursorStore(cursor_path)
    cursor_snap = cursor_store.load()
    gold_epoch_key = "prepare_dataset:gold"
    cursor_epoch = int(cursor_snap.local_epochs.get(gold_epoch_key, 0))
    recent_hashes = set(cursor_snap.recent_hashes)
    eval_lockout_hashes = set(cursor_snap.eval_lockout_hashes) | set(cursor_snap.fresh_eval_hashes)

    # Update status: starting prepare_dataset stage
    update_status(
        status_path,
        stage="prepare_dataset",
        stageIndex=2,
        stageTotal=5,
        stageDetail="Loading and filtering dataset rows...",
    )

    trained_hashes = load_trained_hashes(trained_hashes_path)
    seen_hashes: Set[str] = set()

    stats: Dict[str, Any] = {
        "sources": [],
        "raw_lines": 0,
        "redactions_applied": 0,
        "accepted": 0,
        "train_count": 0,
        "holdout_count": 0,
        "cursor_file": str(cursor_path),
        "cursor_epoch": cursor_epoch,
        "dropped": {},
    }

    def drop(reason: str) -> None:
        stats["dropped"][reason] = stats["dropped"].get(reason, 0) + 1

    accepted_rows: List[Dict[str, Any]] = []
    accepted_hashes: List[str] = []
    replay_candidates: List[Dict[str, Any]] = []

    input_files = iter_input_files(live_inbox, inbox_dir, distilled_dir)
    for source_kind, file_path in input_files:
        stats["sources"].append(str(file_path))
        with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                s_line = line.strip()
                if not s_line:
                    continue
                stats["raw_lines"] += 1
                try:
                    obj = json.loads(s_line)
                except json.JSONDecodeError:
                    drop("invalid_json")
                    continue

                extracted = extract_fields(obj)
                if extracted is None:
                    drop("invalid_schema")
                    continue
                mode, raw_sys, raw_prompt, raw_resp = extracted

                sys_prompt, n1 = redact_secrets(raw_sys.strip())
                prompt, n2 = redact_secrets(raw_prompt.strip())
                response, n3 = redact_secrets(raw_resp.strip())
                stats["redactions_applied"] += n1 + n2 + n3

                if not sys_prompt:
                    sys_prompt = DEFAULT_SYSTEM_PROMPT

                junk_reason = is_junk_sample(
                    prompt,
                    response,
                    args.min_prompt_chars,
                    args.min_response_chars,
                    args.max_chars,
                )
                if junk_reason is not None:
                    drop(junk_reason)
                    continue

                h = compute_sample_hash(sys_prompt, prompt, response)
                ph = _normalize_prompt_hash(prompt)

                # Hard eval lockout prevents any holdout/eval sample from ever re-entering train
                if h in eval_lockout_hashes or ph in eval_lockout_hashes:
                    drop("eval_lockout")
                    continue

                if h in seen_hashes:
                    drop("duplicate_in_batch")
                    continue

                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
                record = {
                    "messages": messages,
                    "text": format_chatml(sys_prompt, prompt, response),
                    "mode": mode,
                    "source": source_kind,
                    "sha256": h,
                    "prompt_hash": ph,
                }

                if source_kind != "distilled":
                    if h in trained_hashes or h in recent_hashes or ph in recent_hashes:
                        drop("duplicate_trained")
                        continue
                    seen_hashes.add(h)
                    accepted_hashes.append(h)
                    accepted_rows.append(record)
                else:
                    # Prefer unconsumed distilled rows so repeated runs never replay identical gold.jsonl slices
                    already_consumed = (h in recent_hashes) or (ph in recent_hashes) or (h in trained_hashes)
                    if already_consumed:
                        if args.replay_gold:
                            replay_candidates.append(record)
                        else:
                            drop("duplicate_recent")
                        continue
                    seen_hashes.add(h)
                    accepted_rows.append(record)

    # Rotate distilled gold epoch ONLY when no fresh unconsumed rows exist and --replay-gold is enabled
    gold_epoch_wrapped = False
    if not accepted_rows and args.replay_gold and replay_candidates:
        gold_epoch_wrapped = True
        cursor_epoch += 1
        stats["cursor_epoch"] = cursor_epoch
        for rec in replay_candidates:
            if rec["sha256"] not in seen_hashes:
                seen_hashes.add(rec["sha256"])
                accepted_rows.append(rec)
    elif replay_candidates:
        stats["dropped"]["duplicate_recent"] = stats["dropped"].get("duplicate_recent", 0) + len(replay_candidates)

    # Apply optional per-run cap on distilled rows after non-repeating shuffle
    if args.seed is not None:
        resolved_seed = int(args.seed)
    else:
        eff_session_id = str(args.session_id or uuid.uuid4().hex[:12])
        eff_started_utc = str(args.started_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        resolved_seed = derive_session_seed(
            eff_session_id,
            eff_started_utc,
            int(args.round_num),
            cursor_epoch,
            salt="prepare_dataset",
        )
    stats["seed"] = resolved_seed

    rng = random.Random(resolved_seed)
    if args.max_gold_rows and int(args.max_gold_rows) > 0:
        cap = int(args.max_gold_rows)
        non_distilled = [r for r in accepted_rows if r.get("source") != "distilled"]
        distilled_only = [r for r in accepted_rows if r.get("source") == "distilled"]
        rng.shuffle(distilled_only)
        accepted_rows = non_distilled + distilled_only[:cap]

    rng.shuffle(accepted_rows)

    n_total = len(accepted_rows)

    # Guarantee at least 2 holdout rows when accepted_rows >= 10
    if n_total >= 10 and args.holdout_ratio > 0:
        n_holdout = max(2, int(round(n_total * args.holdout_ratio)))
        if n_holdout >= n_total:
            n_holdout = n_total - 1
    elif n_total >= 2 and args.holdout_ratio > 0:
        n_holdout = max(1, int(round(n_total * args.holdout_ratio)))
        if n_holdout >= n_total:
            n_holdout = n_total - 1
    else:
        n_holdout = 0

    holdout_rows = accepted_rows[:n_holdout]
    train_rows = accepted_rows[n_holdout:]

    train_path = out_dir / "train.jsonl"
    holdout_path = out_dir / "holdout.jsonl"
    stats["accepted"] = n_total
    stats["train_count"] = write_jsonl(train_path, train_rows)
    stats["holdout_count"] = write_jsonl(holdout_path, holdout_rows)

    # Record consumed train & eval lockout hashes in LockedCursorStore so repeated runs never replay identical slices
    train_consumed_hashes: List[str] = []
    for r in train_rows:
        if r.get("sha256"):
            train_consumed_hashes.append(str(r["sha256"]))
        if r.get("prompt_hash"):
            train_consumed_hashes.append(str(r["prompt_hash"]))
    holdout_lockout_hashes: List[str] = []
    for r in holdout_rows:
        if r.get("sha256"):
            holdout_lockout_hashes.append(str(r["sha256"]))
        if r.get("prompt_hash"):
            holdout_lockout_hashes.append(str(r["prompt_hash"]))

    def _commit_cursor(state: CursorState) -> None:
        if gold_epoch_wrapped:
            state.local_epochs[gold_epoch_key] = cursor_epoch
        if train_consumed_hashes:
            state.recent_hashes, _ = _append_bounded_unique(
                state.recent_hashes, train_consumed_hashes, MAX_RECENT_HASHES
            )
        if holdout_lockout_hashes:
            state.fresh_eval_hashes, _ = _append_bounded_unique(
                state.fresh_eval_hashes, holdout_lockout_hashes, MAX_FRESH_EVAL_HASHES
            )
            state.eval_lockout_hashes, _ = _append_bounded_unique(
                state.eval_lockout_hashes, holdout_lockout_hashes, MAX_EVAL_LOCKOUT_HASHES
            )

    if gold_epoch_wrapped or train_consumed_hashes or holdout_lockout_hashes:
        cursor_store.update(_commit_cursor)

    if args.commit_hashes and accepted_hashes:
        trained_hashes_path.parent.mkdir(parents=True, exist_ok=True)
        with trained_hashes_path.open("a", encoding="utf-8", newline="\n") as hf:
            for h in accepted_hashes:
                hf.write(h + "\n")
        stats["committed_hashes"] = len(accepted_hashes)
    else:
        stats["committed_hashes"] = 0

    # Update status with dataset counts
    update_status(
        status_path,
        stage="prepare_dataset",
        stageIndex=2,
        stageTotal=5,
        stageDetail=f"Prepared {stats['train_count']} train rows, {stats['holdout_count']} holdout rows",
        datasetRows=stats["train_count"],
        holdoutRows=stats["holdout_count"],
    )

    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
