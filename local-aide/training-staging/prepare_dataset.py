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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--replay-gold",
        action="store_true",
        default=True,
        help="Always replay curated distilled/*.jsonl rows as regularization (default: True)",
    )
    parser.add_argument(
        "--no-replay-gold",
        action="store_false",
        dest="replay_gold",
        help="Disable replay of distilled rows (not recommended)",
    )
    parser.add_argument(
        "--status-file",
        default=str(training_dir / "state" / "training-status.json"),
        help="Path to training status JSON file for progress updates",
    )
    args = parser.parse_args(argv)

    live_inbox = Path(args.live_inbox)
    inbox_dir = Path(args.inbox_dir)
    distilled_dir = Path(args.distilled_dir)
    out_dir = Path(args.out_dir)
    trained_hashes_path = Path(args.trained_hashes)
    status_path = args.status_file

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
        "dropped": {},
    }

    def drop(reason: str) -> None:
        stats["dropped"][reason] = stats["dropped"].get(reason, 0) + 1

    accepted_rows: List[Dict[str, Any]] = []
    accepted_hashes: List[str] = []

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
                
                # Only skip by trained_hashes for live inbox rows, NOT distilled rows
                # Distilled rows are always replayed as regularization when --replay-gold is True
                if source_kind != "distilled" and h in trained_hashes:
                    drop("duplicate_trained")
                    continue
                    
                if h in seen_hashes:
                    drop("duplicate_in_batch")
                    continue
                seen_hashes.add(h)
                # Only commit hashes for non-distilled sources
                if source_kind != "distilled":
                    accepted_hashes.append(h)

                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
                accepted_rows.append(
                    {
                        "messages": messages,
                        "text": format_chatml(sys_prompt, prompt, response),
                        "mode": mode,
                        "source": source_kind,
                        "sha256": h,
                    }
                )

    rng = random.Random(args.seed)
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
