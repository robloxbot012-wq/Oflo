from __future__ import annotations

import argparse
import glob
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional


def _training_dir() -> str:
    return (
        os.environ.get("LOCAL_AIDE_TRAINING_DIR")
        or os.path.join(os.path.expanduser("~"), "local-aide", "training-staging")
    )


LOG_DIR = os.path.join(_training_dir(), "logs")
STATE_FILE = os.path.join(_training_dir(), "state", "loss-history.json")
LOSS_RE = re.compile(r"['\"]loss['\"]:\s*['\"]?([\d.]+)['\"]?")
ROUND_TEST_RE = re.compile(r"Testing Loss:\s*[\d.]+\s*->\s*([\d.]+)", re.I)
TEST_RE = re.compile(r"(?:Baseline frozen Testing Loss|eval_loss|testing_loss|Testing Loss)[\s:=]+['\"]?([\d.]+)['\"]?", re.I)
AA_RE = re.compile(r"(?:AA Intelligence|intelligenceScore|candidate_aa|aaScore)[^\d]{1,20}(\d+(?:\.\d+)?)", re.I)
VER_RE = re.compile(r"\b(v\d+)\b")
TZ_CN = timezone(timedelta(hours=8))


def _parse_iso_utc(value: str) -> Optional[datetime]:
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _is_dup(existing: List[Dict[str, Any]], train_list: List[float], started_utc: str) -> bool:
    for s in existing:
        if started_utc and str(s.get("startedUtc", ""))[:16] == started_utc[:16]:
            return True
        st = s.get("trainLosses") or []
        if len(train_list) >= 3 and len(st) >= 3 and all(abs(train_list[i] - st[i]) < 1e-3 for i in range(3)):
            return True
    return False


def main(argv: Optional[List[str]] = None) -> int:
    training_dir = _training_dir()
    parser = argparse.ArgumentParser(
        description="Backfill loss-history.json sessions from train-*.log files."
    )
    parser.add_argument(
        "--logs",
        default=os.path.join(training_dir, "logs"),
        help="Directory containing train-*.log files",
    )
    parser.add_argument(
        "--state",
        default=os.path.join(training_dir, "state", "loss-history.json"),
        help="Path to loss-history.json state file",
    )
    args = parser.parse_args(argv)

    log_dir = args.logs
    state_file = args.state

    state: Dict[str, Any] = {"schemaVersion": 1, "updatedUtc": "", "sessions": []}
    if os.path.isfile(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                state = loaded
                if not isinstance(state.get("sessions"), list):
                    state["sessions"] = []
                state.setdefault("schemaVersion", 1)
        except (json.JSONDecodeError, OSError):
            pass

    existing: List[Dict[str, Any]] = state.get("sessions", [])

    added = 0
    for path in sorted(glob.glob(os.path.join(log_dir, "train-*.log"))):
        train_losses: List[float] = []
        test_losses: List[float] = []
        test_steps: List[int] = []
        started_utc, updated_utc = "", ""
        promoted, version, aa_score = False, "", None
        prev_test_line: Optional[str] = None
        prev_test_step: Optional[int] = None

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m_ts = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
                if m_ts:
                    dt = datetime.strptime(m_ts.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CN).astimezone(timezone.utc)
                    iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    if not started_utc:
                        started_utc = iso
                    updated_utc = iso
                m_l = LOSS_RE.search(line)
                if m_l:
                    v = float(m_l.group(1))
                    if 0 < v < 50:
                        train_losses.append(round(v, 5))
                m_rt = ROUND_TEST_RE.search(line)
                m_t = m_rt if m_rt else TEST_RE.search(line)
                if m_t:
                    v = float(m_t.group(1))
                    if 0 < v < 50:
                        stripped_line = line.strip()
                        step_idx = max(0, len(train_losses) - 1)
                        if stripped_line != prev_test_line or step_idx != prev_test_step:
                            test_losses.append(round(v, 5))
                            test_steps.append(step_idx)
                            prev_test_line = stripped_line
                            prev_test_step = step_idx
                if "PROMOTED" in line.upper() or "state=promoted" in line.lower() or "Overwrote live" in line:
                    promoted = True
                    m_v = VER_RE.search(line)
                    if m_v:
                        version = m_v.group(1)
                m_aa = AA_RE.search(line)
                if m_aa:
                    val = float(m_aa.group(1))
                    if 10 <= val <= 100:
                        aa_score = round(val, 1)

        if len(train_losses) < 4:
            continue
        if _is_dup(existing, train_losses, started_utc):
            continue

        base = os.path.splitext(os.path.basename(path))[0]
        mtime_iso = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        started_iso = started_utc or mtime_iso
        updated_iso = updated_utc or started_iso
        dt_start = _parse_iso_utc(started_iso)
        dt_end = _parse_iso_utc(updated_iso)
        elapsed_sec = max(0, int((dt_end - dt_start).total_seconds())) if (dt_start and dt_end) else 0

        existing.append({
            "sessionId": started_utc or base,
            "startedUtc": started_iso,
            "updatedUtc": updated_iso,
            "elapsedSec": elapsed_sec,
            "version": version or base[-6:],
            "loraConfig": "backfilled",
            "round": max(1, len(test_losses)),
            "promoted": promoted,
            "aaScore": aa_score,
            "trainLosses": train_losses,
            "testLosses": test_losses,
            "testStepIndices": test_steps,
        })
        added += 1

    existing.sort(key=lambda s: str(s.get("startedUtc", "")))
    state["sessions"] = existing
    state["updatedUtc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    state_parent = os.path.dirname(os.path.abspath(state_file))
    if state_parent:
        os.makedirs(state_parent, exist_ok=True)
    tmp = state_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, state_file)

    print(f"BACKFILL_OK added={added} total_sessions={len(existing)}")
    for s in existing:
        print(
            f"  session={s['sessionId']} ver={s.get('version')} promoted={s.get('promoted')} "
            f"aa={s.get('aaScore')} train={len(s.get('trainLosses', []))} test={len(s.get('testLosses', []))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
