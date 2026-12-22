#!/usr/bin/env python3
"""
CLI to append curated or cloud-distilled (prompt, response, mode) pairs into
A:\\qwen4-lora\\datasets\\distilled\\gold.jsonl with automatic secret redaction.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_dataset import DEFAULT_SYSTEM_PROMPT, redact_secrets


def build_record(
    prompt: str,
    response: str,
    mode: str = "distilled",
    system_prompt: str = "",
) -> Dict[str, Any]:
    r_sys, _ = redact_secrets(system_prompt.strip())
    r_prompt, _ = redact_secrets(prompt.strip())
    r_resp, _ = redact_secrets(response.strip())
    return {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": (mode or "distilled").strip(),
        "systemPrompt": r_sys or DEFAULT_SYSTEM_PROMPT,
        "prompt": r_prompt,
        "response": r_resp,
        "source": "distilled",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Append curated/cloud-distilled (prompt, response, mode) pairs to gold.jsonl."
    )
    parser.add_argument("--prompt", default="", help="User prompt text")
    parser.add_argument("--response", default="", help="Gold assistant response text")
    parser.add_argument("--prompt-file", default="", help="Read prompt from file")
    parser.add_argument("--response-file", default="", help="Read response from file")
    parser.add_argument(
        "--mode",
        default="distilled",
        help="Task mode tag (e.g. prompt, files, diff, triage, search, distilled)",
    )
    parser.add_argument("--system-prompt", default="", help="Optional system prompt override")
    parser.add_argument(
        "--from-jsonl",
        default="",
        help="Batch import records from a JSONL file (or '-' for stdin)",
    )
    parser.add_argument(
        "--out",
        default=r"A:\qwen4-lora\datasets\distilled\gold.jsonl",
        help="Output JSONL path",
    )
    args = parser.parse_args(argv)

    records: List[Dict[str, Any]] = []

    if args.from_jsonl:
        lines = (
            sys.stdin.read().splitlines()
            if args.from_jsonl == "-"
            else Path(args.from_jsonl).read_text(encoding="utf-8-sig").splitlines()
        )
        for idx, line in enumerate(lines, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            p = str(obj.get("prompt", "")).strip()
            r = str(obj.get("response", "")).strip()
            if not p or not r:
                print(f"distill: skipping line {idx} (missing prompt/response)", file=sys.stderr)
                continue
            m = str(obj.get("mode") or args.mode)
            sp = str(obj.get("systemPrompt") or obj.get("system_prompt") or args.system_prompt)
            records.append(build_record(p, r, m, sp))
    else:
        prompt = args.prompt
        response = args.response
        if args.prompt_file:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8-sig")
        if args.response_file:
            response = Path(args.response_file).read_text(encoding="utf-8-sig")
        if not prompt.strip() or not response.strip():
            parser.error("Provide --prompt/--prompt-file and --response/--response-file, or --from-jsonl")
        records.append(build_record(prompt, response, args.mode, args.system_prompt))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps({"appended": len(records), "out": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
