#!/usr/bin/env python3
"""Comprehensive tests for Contract C cursor locking, isolation, raw-scanned offsets, and seeds."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import dataset_cursor as dc
import dataset_packs
import dataset_stream
import prepare_dataset


def _write_jsonl(path: Path, rows: list[dict | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            if isinstance(r, str):
                fh.write(r + "\n")
            else:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


class LockedCursorStoreTests(unittest.TestCase):
    def test_concurrent_multithread_updates_never_lose_data_or_leave_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "stream-cursor.json"
            store = dc.LockedCursorStore(cursor_path)
            errors: list[BaseException] = []
            threads: list[threading.Thread] = []
            n_threads = 8
            n_iters = 25

            def worker(tid: int) -> None:
                try:
                    for i in range(n_iters):
                        def mut(state: dc.CursorState) -> None:
                            key = f"src_{tid}"
                            state.offsets[key] = state.offsets.get(key, 0) + 1
                            state.local_offsets[key] = state.local_offsets.get(key, 0) + 2
                            if i % 5 == 0:
                                state.local_epochs[key] = state.local_epochs.get(key, 0) + 1
                        store.update(mut)
                        store.record_recent_hashes([f"rec_{tid}_{i}"])
                        if i % 2 == 0:
                            store.record_fresh_eval_hashes([f"fresh_{tid}_{i}"])
                            store.add_eval_lockout_hashes([f"lock_{tid}_{i}"])
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            for tid in range(n_threads):
                t = threading.Thread(target=worker, args=(tid,))
                threads.append(t)
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [], f"Concurrent errors: {errors}")
            final = store.load()
            self.assertEqual(final.schema_version, 2)
            for tid in range(n_threads):
                key = f"src_{tid}"
                self.assertEqual(final.offsets[key], n_iters)
                self.assertEqual(final.local_offsets[key], n_iters * 2)
                self.assertEqual(final.local_epochs[key], 5)
            self.assertEqual(len(final.recent_hashes), n_threads * n_iters)
            self.assertEqual(len(final.fresh_eval_hashes), n_threads * 13)
            self.assertEqual(len(final.eval_lockout_hashes), n_threads * 13)
            leftovers = list(root.glob("*.tmp"))
            self.assertEqual(leftovers, [], f"Leftover temp files found: {leftovers}")

    def test_ring_buffer_bounds_and_corrupt_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "cursor.json"
            cursor_path.write_text("{not valid json", encoding="utf-8")
            store = dc.LockedCursorStore(cursor_path)
            recovered = store.load()
            self.assertEqual(recovered.schema_version, 2)
            self.assertEqual(recovered.offsets, {})

            added_r = store.record_recent_hashes([f"r{i}" for i in range(dc.MAX_RECENT_HASHES + 250)])
            added_f = store.record_fresh_eval_hashes([f"f{i}" for i in range(dc.MAX_FRESH_EVAL_HASHES + 120)])
            added_l = store.add_eval_lockout_hashes([f"l{i}" for i in range(dc.MAX_EVAL_LOCKOUT_HASHES + 300)])
            self.assertEqual(added_r, dc.MAX_RECENT_HASHES + 250)
            self.assertEqual(added_f, dc.MAX_FRESH_EVAL_HASHES + 120)
            self.assertEqual(added_l, dc.MAX_EVAL_LOCKOUT_HASHES + 300)

            state = store.load()
            self.assertEqual(len(state.recent_hashes), dc.MAX_RECENT_HASHES)
            self.assertEqual(len(state.fresh_eval_hashes), dc.MAX_FRESH_EVAL_HASHES)
            self.assertEqual(len(state.eval_lockout_hashes), dc.MAX_EVAL_LOCKOUT_HASHES)
            # Oldest evicted, newest retained
            self.assertNotIn("r0", state.recent_hashes)
            self.assertIn(f"r{dc.MAX_RECENT_HASHES + 249}", state.recent_hashes)

    def test_custom_lock_path_is_respected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "cursor.json"
            custom_lock = root / "custom-cursor.lock"
            store = dc.LockedCursorStore(cursor_path, lock_path=custom_lock)
            store.record_recent_hashes(["h1", "h2"])
            self.assertTrue(cursor_path.is_file())
            self.assertTrue(custom_lock.is_file())
            self.assertFalse(root.joinpath("custom-cursor.lock.lock").exists())

    def test_derive_session_seed_is_deterministic_and_non_repeating(self) -> None:
        base = dc.derive_session_seed("sess-a", "2026-12-24T10:00:00Z", 1, cursor_epoch=0, salt="pack:sft")
        same = dc.derive_session_seed("sess-a", "2026-12-24T10:00:00Z", 1, cursor_epoch=0, salt="pack:sft")
        self.assertEqual(base, same)
        self.assertGreaterEqual(base, 0)
        self.assertLessEqual(base, 0x7FFFFFFF)

        variants = {
            base,
            dc.derive_session_seed("sess-b", "2026-12-24T10:00:00Z", 1, cursor_epoch=0, salt="pack:sft"),
            dc.derive_session_seed("sess-a", "2026-12-24T10:00:01Z", 1, cursor_epoch=0, salt="pack:sft"),
            dc.derive_session_seed("sess-a", "2026-12-24T10:00:00Z", 2, cursor_epoch=0, salt="pack:sft"),
            dc.derive_session_seed("sess-a", "2026-12-24T10:00:00Z", 1, cursor_epoch=1, salt="pack:sft"),
            dc.derive_session_seed("sess-a", "2026-12-24T10:00:00Z", 1, cursor_epoch=0, salt="pack:dpo"),
        }
        self.assertEqual(len(variants), 6)


class DatasetPacksCursorAndIsolationTests(unittest.TestCase):
    def test_hf_cursor_advances_by_raw_scanned_not_post_filter_and_eval_uses_fresh_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "stream-cursor.json"
            seen_calls: list[tuple[str, int]] = []

            def fake_stream_hf(repo, split, config_name, offset, max_rows, max_retries=2):
                seen_calls.append((repo, offset))
                if offset >= dataset_packs.SOURCE_BANDS["magicoder"]["fresh_start"]:
                    # Eval slice from fresh_start band
                    return [
                        {
                            "instruction": f"Eval task from fresh band #{offset + i}: implement fn_{i}().",
                            "response": f"def fn_{i}():\n    return {offset + i}\n",
                        }
                        for i in range(6)
                    ]
                # Train slice: 40 raw rows where 25 are invalid/empty and only 15 survive filtering
                rows: list[dict] = []
                for i in range(15):
                    rows.append(
                        {
                            "instruction": f"Valid coding task #{offset + i}: write helper_{offset + i}().",
                            "response": f"def helper_{offset + i}():\n    return {i}\n",
                        }
                    )
                for i in range(25):
                    rows.append({"instruction": "", "response": ""})
                return rows

            src = {"id": "magicoder", "repo": "fake/magicoder", "split": "train", "weight": 1.0, "category": "coding"}
            with mock.patch.object(dataset_packs, "_hf_reachable", return_value=True), \
                 mock.patch.object(dataset_packs, "_stream_hf_rows", side_effect=fake_stream_hf):
                meta: dict = {}
                norm_rows, raw_scanned = dataset_packs._load_source_rows(
                    src,
                    pack_id="coding",
                    method="sft",
                    need_count=8,
                    band_slice="train",
                    cursor_offset=250,
                    local_meta_out=meta,
                    allow_hf_stream=True,
                    hf_online=True,
                )
                self.assertEqual(len(norm_rows), 15)
                self.assertEqual(raw_scanned, 40)
                self.assertEqual(meta["hf_scanned"], 40)

                seen_calls.clear()
                catalog = {"packs": [{"id": "coding", "sources": [src]}]}
                built = dataset_packs.build_pack_datasets(
                    [{"packId": "coding", "weight": 1.0}],
                    method="sft",
                    target_train_count=6,
                    target_eval_count=3,
                    cursor_path=cursor_path,
                    packs_cfg=catalog,
                    allow_hf_stream=True,
                    session_id="hf-test-session",
                    started_utc="2026-12-24T10:00:00Z",
                    round_num=1,
                )

            cur = dc.LockedCursorStore(cursor_path).load()
            # Train offset MUST advance by raw scanned (40), NOT filtered (15) or taken (6)
            expected_train_start = dataset_packs.SOURCE_BANDS["magicoder"]["train_start"]
            expected_fresh_start = dataset_packs.SOURCE_BANDS["magicoder"]["fresh_start"]
            self.assertEqual(cur.offsets["sft:coding:magicoder"], expected_train_start + 40)
            self.assertEqual(cur.fresh_eval_offsets["sft:coding:magicoder"], expected_fresh_start + 6)
            self.assertIn(("fake/magicoder", expected_train_start), seen_calls)
            self.assertIn(("fake/magicoder", expected_fresh_start), seen_calls)
            self.assertEqual(len(built["eval"]), 3)
            self.assertEqual(len(built["train"]), 6)
            self.assertEqual(set(built["trainHashes"]) & set(built["evalHashes"]), set())
            for r in built["eval"]:
                self.assertIn("Eval task from fresh band", r["messages"][1]["content"])
            # Eval hashes persisted to fresh_eval_hashes + eval_lockout_hashes
            for eh in built["evalHashes"]:
                self.assertIn(eh, cur.fresh_eval_hashes)
                self.assertIn(eh, cur.eval_lockout_hashes)

    def test_monotonic_local_offsets_epochs_and_recent_hashes_block_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "cursor.json"
            inbox_path = _write_jsonl(
                root / "inbox.jsonl",
                [
                    {"prompt": f"Inbox task number {i} for local monotonic check", "response": f"Completed inbox task #{i} cleanly."}
                    for i in range(10)
                ]
                + ["{bad json line"]
                + [
                    {"prompt": f"Inbox task number {i} for local monotonic check", "response": f"Completed inbox task #{i} cleanly."}
                    for i in range(10, 14)
                ],
            )
            gold_path = _write_jsonl(
                root / "gold.jsonl",
                [
                    {"prompt": f"Gold task number {i} for local epoch test", "response": f"Verified gold solution #{i} output."}
                    for i in range(8)
                ],
            )
            buf_dir = root / "local_buffer"
            dataset_packs.append_to_local_buffer(
                buf_dir,
                "coding",
                [
                    {
                        "schema": "messages",
                        "messages": [
                            {"role": "system", "content": "Helper"},
                            {"role": "user", "content": f"Buffered coding problem #{i}"},
                            {"role": "assistant", "content": f"def solve_{i}(): return {i}"},
                        ],
                    }
                    for i in range(12)
                ],
            )
            custom_path = _write_jsonl(
                root / "custom.jsonl",
                [{"text": f"Custom corpus monotonic entry #{i} with enough length."} for i in range(10)],
            )

            # Verify _read_local_jsonl_slice advances past malformed JSON and wraps with wrapped=True
            r1, off1, w1, scan1 = dataset_packs._read_local_jsonl_slice(inbox_path, offset=0, limit=12)
            self.assertEqual(scan1, 12)
            self.assertEqual(len(r1), 11)  # 1 malformed line skipped, offset still advances by 12
            self.assertEqual(off1, 12)
            self.assertFalse(w1)
            r2, off2, w2, scan2 = dataset_packs._read_local_jsonl_slice(inbox_path, offset=off1, limit=6)
            self.assertTrue(w2)
            self.assertEqual(scan2, 6)
            self.assertEqual(off2, 3)

            # Cross-round recent_hashes blocking on custom pack + monotonic local_offsets
            with mock.patch.object(dataset_packs, "_hf_reachable", return_value=False):
                b1 = dataset_packs.build_pack_datasets(
                    [{"packId": "custom", "weight": 0.5, "customPath": str(custom_path)}, {"packId": "general", "weight": 0.5}],
                    method="sft",
                    target_train_count=4,
                    target_eval_count=2,
                    inbox_path=inbox_path,
                    gold_path=gold_path,
                    buffer_dir=buf_dir,
                    cursor_path=cursor_path,
                    allow_hf_stream=False,
                    session_id="local-sess",
                    started_utc="2026-12-24T10:00:00Z",
                    round_num=1,
                )
                b2 = dataset_packs.build_pack_datasets(
                    [{"packId": "custom", "weight": 0.5, "customPath": str(custom_path)}, {"packId": "general", "weight": 0.5}],
                    method="sft",
                    target_train_count=4,
                    target_eval_count=0,
                    inbox_path=inbox_path,
                    gold_path=gold_path,
                    buffer_dir=buf_dir,
                    cursor_path=cursor_path,
                    allow_hf_stream=False,
                    session_id="local-sess",
                    started_utc="2026-12-24T10:00:00Z",
                    round_num=2,
                )

            cur = dc.LockedCursorStore(cursor_path).load()
            self.assertTrue(cur.local_offsets, "local_offsets must be persisted")
            self.assertTrue(cur.local_epochs, "local_epochs must increment on local wrap-around")
            # Round 2 train rows must NOT overlap Round 1 train rows or Round 1 eval rows
            r1_train = set(b1["trainHashes"])
            r1_eval = set(b1["evalHashes"])
            r2_train = set(b2["trainHashes"])
            self.assertEqual(r1_train & r2_train, set(), "recent_hashes must block cross-round repeats")
            self.assertEqual(r1_eval & r2_train, set(), "eval_lockout_hashes must block eval leakage into Round 2")

    def test_offline_fallback_never_trains_on_test_or_audit_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            test_rows = [
                {"prompt": f"SECRET ANCHOR TEST TASK #{i}", "response": f"ANCHOR ANSWER #{i} must never train."}
                for i in range(10)
            ]
            audit_rows = [
                {"prompt": f"SECRET BLIND AUDIT TASK #{i}", "response": f"AUDIT ANSWER #{i} must never train."}
                for i in range(10)
            ]
            test_path = _write_jsonl(root / "test_v2.jsonl", test_rows)
            audit_path = _write_jsonl(root / "audit_test.jsonl", audit_rows)
            cursor_path = root / "stream-cursor.json"

            cfg = {
                "round_tmp_dir": str(root / "round_tmp"),
                "stream_cursor_file": str(cursor_path),
                "dataset_test_path": str(test_path),
                "dataset_audit_test_path": str(audit_path),
                "local_buffer_dir": str(root / "empty_buffer"),
                "inbox_dataset_path": str(root / "missing_inbox.jsonl"),
                "gold_dataset_path": str(root / "missing_gold.jsonl"),
                "dataset_packs": [{"packId": "coding", "weight": 0.6}, {"packId": "general", "weight": 0.4}],
                "round_examples": 20,
                "fresh_eval_size": 8,
            }

            with mock.patch.object(dataset_packs, "_hf_reachable", return_value=False):
                train_p, train_n, _src, eval_p, eval_n = dataset_packs.fetch_pack_round_files(
                    cfg, round_num=1, method="sft", allow_hf_stream=True
                )

            train_loaded = _read_jsonl(train_p)
            eval_loaded = _read_jsonl(eval_p) if eval_p else []
            self.assertEqual(train_n, 0)
            self.assertEqual(len(train_loaded), 0)
            self.assertEqual(eval_n, 0)
            self.assertEqual(len(eval_loaded), 0)

            # Even if buffer exists with duplicates of anchor/audit rows, strict lockout drops them
            dataset_packs.append_to_local_buffer(
                root / "empty_buffer",
                "coding",
                [
                    dataset_packs.normalize_row(test_rows[0], "coding", "buf", target_method="sft"),
                    dataset_packs.normalize_row(audit_rows[0], "coding", "buf", target_method="sft"),
                ]
                + [
                    dataset_packs.normalize_row(
                        {"prompt": f"Clean offline training task #{i}", "response": f"Clean offline response #{i}."},
                        "coding",
                        "buf",
                        target_method="sft",
                    )
                    for i in range(10)
                ],
            )
            cfg_round2 = dict(cfg, round_examples=6, fresh_eval_size=4)
            with mock.patch.object(dataset_packs, "_hf_reachable", return_value=False):
                train_p2, train_n2, _src2, eval_p2, eval_n2 = dataset_packs.fetch_pack_round_files(
                    cfg_round2, round_num=2, method="sft", allow_hf_stream=True
                )
            train2 = _read_jsonl(train_p2)
            eval2 = _read_jsonl(eval_p2) if eval_p2 else []
            all_test_audit_ph = {
                dataset_packs.normalize_hash(r["prompt"]) for r in (test_rows + audit_rows)
            }
            train2_ph = {r["prompt_hash"] for r in train2}
            eval2_ph = {r["prompt_hash"] for r in eval2}
            self.assertEqual(train2_ph & (all_test_audit_ph | eval2_ph), set())
            self.assertEqual(eval2_ph & all_test_audit_ph, set())
            self.assertGreater(train_n2, 0)
            self.assertGreater(eval_n2, 0)
            self.assertTrue(all("Clean offline training task" in r["messages"][1]["content"] for r in train2))

    def test_sft_grpo_dpo_pack_cursor_progression_and_deduping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "cursor.json"

            sft_file = _write_jsonl(
                root / "sft.jsonl",
                [{"prompt": f"SFT prompt #{i}", "response": f"SFT answer #{i} with details."} for i in range(16)],
            )
            dpo_file = _write_jsonl(
                root / "dpo.jsonl",
                [
                    {
                        "prompt": f"DPO prompt #{i}",
                        "chosen": f"Thoughtful preferred answer #{i} explaining the tradeoff.",
                        "rejected": f"Bad answer #{i}.",
                    }
                    for i in range(16)
                ],
            )
            grpo_file = _write_jsonl(
                root / "grpo.jsonl",
                [
                    {
                        "prompt": f"Write add_{i}(a, b) returning a+b+{i}.",
                        "tests": [f"assert add_{i}(1, 2) == {3 + i}"],
                    }
                    for i in range(16)
                ],
            )

            for method, src_file in (("sft", sft_file), ("dpo", dpo_file), ("grpo", grpo_file)):
                r1 = dataset_packs.build_pack_datasets(
                    [{"packId": "custom", "weight": 1.0, "customPath": str(src_file)}],
                    method=method,
                    target_train_count=4,
                    target_eval_count=2,
                    cursor_path=cursor_path,
                    allow_hf_stream=False,
                    session_id="multi-method",
                    started_utc="2026-12-24T10:00:00Z",
                    round_num=1,
                )
                r2 = dataset_packs.build_pack_datasets(
                    [{"packId": "custom", "weight": 1.0, "customPath": str(src_file)}],
                    method=method,
                    target_train_count=4,
                    target_eval_count=2,
                    cursor_path=cursor_path,
                    allow_hf_stream=False,
                    session_id="multi-method",
                    started_utc="2026-12-24T10:00:00Z",
                    round_num=2,
                )
                self.assertEqual(len(r1["train"]), 4, f"{method} round 1 train short")
                self.assertEqual(len(r1["eval"]), 2, f"{method} round 1 eval short")
                self.assertEqual(len(r2["train"]), 4, f"{method} round 2 train short")
                self.assertEqual(len(r2["eval"]), 2, f"{method} round 2 eval short")
                self.assertEqual(set(r1["trainHashes"]) & set(r1["evalHashes"]), set())
                self.assertEqual(set(r2["trainHashes"]) & set(r2["evalHashes"]), set())
                self.assertEqual(set(r1["trainHashes"]) & set(r2["trainHashes"]), set())
                self.assertEqual(set(r1["evalHashes"]) & set(r2["trainHashes"]), set())

            cur = dc.LockedCursorStore(cursor_path).load()
            for method in ("sft", "dpo", "grpo"):
                self.assertIn(f"{method}:custom", cur.pack_positions)
                self.assertGreater(cur.pack_positions[f"{method}:custom"], 0)

    def test_concurrent_prefetch_and_cleanup_on_shared_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cursor_path = root / "stream-cursor.json"
            inbox_path = _write_jsonl(
                root / "inbox.jsonl",
                [{"prompt": f"Concurrent inbox line #{i}", "response": f"Response #{i} with enough length."} for i in range(6)],
            )
            store = dc.LockedCursorStore(cursor_path)
            store.update(lambda s: s.extras.__setitem__("pending_inbox_trim", 2))

            cfg = {
                "round_tmp_dir": str(root / "round_tmp"),
                "stream_cursor_file": str(cursor_path),
                "inbox_dataset_path": str(inbox_path),
                "hf_home": str(root / "hf"),
                "adapters_dir": str(root / "adapters"),
                "dataset_packs": [{"packId": "general", "weight": 1.0}],
                "round_examples": 2,
                "fresh_eval_size": 1,
            }
            errors: list[BaseException] = []

            def run_prefetch() -> None:
                try:
                    with mock.patch.object(dataset_packs, "_hf_reachable", return_value=False):
                        dataset_packs.fetch_pack_round_files(cfg, round_num=1, allow_hf_stream=True)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            def run_cleanup() -> None:
                try:
                    dataset_stream.cleanup_round_data(None, cfg)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=run_prefetch)
            t2 = threading.Thread(target=run_cleanup)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(errors, [])
            final = store.load()
            self.assertNotIn("pending_inbox_trim", final.extras)
            self.assertTrue(final.recent_hashes or final.offsets)
            self.assertEqual(list(root.glob("*.tmp")), [])


class PrepareDatasetCursorAndSeedTests(unittest.TestCase):
    def test_non_repeating_derived_seed_and_gold_progression_without_eval_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distilled_dir = root / "distilled"
            gold_rows = [
                {
                    "prompt": f"Explain algorithm concept number {i} with clarity.",
                    "response": f"Algorithm concept #{i} works by decomposing subproblems efficiently.",
                }
                for i in range(12)
            ]
            _write_jsonl(distilled_dir / "gold.jsonl", gold_rows)
            out_dir = root / "out"
            cursor_path = root / "state" / "stream-cursor.json"
            status_path = root / "state" / "status.json"
            hashes_path = root / "state" / "trained_hashes.txt"

            def run_prep(session_id: str, extra: list[str] | None = None) -> dict:
                argv = [
                    "--live-inbox", str(root / "missing_inbox.jsonl"),
                    "--inbox-dir", str(root / "missing_inbox_dir"),
                    "--distilled-dir", str(distilled_dir),
                    "--out-dir", str(out_dir),
                    "--trained-hashes", str(hashes_path),
                    "--cursor-file", str(cursor_path),
                    "--status-file", str(status_path),
                    "--session-id", session_id,
                    "--started-utc", "2026-12-24T10:00:00Z",
                    "--max-gold-rows", "5",
                    "--holdout-ratio", "0.2",
                ]
                if extra:
                    argv.extend(extra)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = prepare_dataset.main(argv)
                self.assertEqual(rc, 0)
                return json.loads(buf.getvalue())

            s1 = run_prep("prep-sess-1")
            train1 = _read_jsonl(out_dir / "train.jsonl")
            hold1 = _read_jsonl(out_dir / "holdout.jsonl")
            self.assertEqual(len(train1) + len(hold1), 5)

            s2 = run_prep("prep-sess-2")
            train2 = _read_jsonl(out_dir / "train.jsonl")
            hold2 = _read_jsonl(out_dir / "holdout.jsonl")
            self.assertEqual(len(train2) + len(hold2), 5)

            # Distinct derived seeds (no fixed --seed 42!)
            self.assertNotEqual(s1["seed"], s2["seed"])
            self.assertNotEqual(s1["seed"], 42)
            # Run 2 MUST NOT replay identical gold.jsonl slice from Run 1
            t1_hashes = {r["sha256"] for r in train1}
            h1_hashes = {r["sha256"] for r in hold1}
            t2_hashes = {r["sha256"] for r in train2}
            h2_hashes = {r["sha256"] for r in hold2}
            self.assertEqual(t1_hashes & t2_hashes, set(), "Repeated runs must not replay identical gold.jsonl train slice")
            self.assertEqual(h1_hashes & t2_hashes, set(), "Holdout from run 1 must stay locked out of run 2 train")
            self.assertEqual((t1_hashes | h1_hashes) & (t2_hashes | h2_hashes), set())

            # Run 3 consumes remaining 2 gold rows; Run 4 wraps epoch cleanly with --replay-gold
            s3 = run_prep("prep-sess-3")
            self.assertEqual(s3["accepted"], 2)
            s4 = run_prep("prep-sess-4")
            self.assertEqual(s4["cursor_epoch"], 1)
            self.assertGreater(s4["train_count"], 0)
            train4_hashes = {r["sha256"] for r in _read_jsonl(out_dir / "train.jsonl")}
            self.assertEqual(train4_hashes & (h1_hashes | h2_hashes), set())


if __name__ == "__main__":
    unittest.main()
