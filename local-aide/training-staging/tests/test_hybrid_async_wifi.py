#!/usr/bin/env python3
"""Comprehensive verification suite for Oflo v2.8.0 Mixed Ethernet + Wi-Fi Hybrid ML Core.

Covers:
1. Lossless bf16/fp16 + zstd wire framing, canonical raw SHA-256 stability, decompression
   bomb cap, tamper detection, graceful zstd-absent fallback, and fp32-subtracted bf16
   delta precision vs naive full-weight catastrophic cancellation (`wire_codec.py`).
2. Bounded-staleness async DiLoCo merge (`async_diloco_merge.py` & `cluster_trainer.py`):
   exact v2.7 bit-identity at tau_bar == 0, tau = 0/1/2 accept & tau = 3 / future reject,
   1/(1+tau) decay, <= 50% async share cap, Kish M_eff, beta_eff damping, quiet-round
   0.5*v decay vs solo v=0, AnchorCheckpointRing fp32 disk fallback + SHA check,
   cosine/norm-clip/norm-explosion/NaN/shape quarantine, and sync vs bounded-async
   convergence (plus wrong-anchor divergence proof).
3. Overlapped background uploader (`background_uploader.py`): GPU/upload concurrency
   (<50ms handoff during throttled upload), CPU snapshot immutability, pre-upload
   isfinite gate, full-queue stale eviction, retry/backoff, and HTTP 409 resync fencing.
4. Cross-node HTTP client contract (`cluster_client.py`): explicit headers (NEVER
   Content-Encoding: zstd), consumed_async_keys + async_telemetry + ?sidecar=zstd,
   transparent zstd checkpoint decoding + 304 ETag, and poll_barrier asyncDeltas/asyncNodeIds.
5. Disjoint round shard auditing (`dataset_cursor.verify_disjoint_round_shards`) across
   10 mixed wired + Wi-Fi rounds (0.00% overlap).
6. Tier-3 DPO implicit-reference margin scoring (`score_dpo_preference_batch`) and
   precomputed GRPO rollout ingestion (`apply_precomputed_grpo_rollouts`).
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import json
import math
import random
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest import mock

try:
    import numpy as np
    import torch
    _HAS_TORCH = True
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import async_diloco_merge as adm  # noqa: E402
import background_uploader as bu  # noqa: E402
import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import dataset_cursor as dc  # noqa: E402
import method_runners as mr  # noqa: E402
import wire_codec as wc  # noqa: E402


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not installed")
class WireCodecTests(unittest.TestCase):
    def test_zstd_constants_and_bit_exact_bf16_fp16_roundtrip_with_compression(self) -> None:
        self.assertEqual(wc.ZSTD_MAGIC, b"\x28\xb5\x2f\xfd")
        self.assertEqual(wc.MAX_DECOMPRESSED_BYTES, 512 * 1024 * 1024)
        self.assertTrue(wc.supports_zstd(), "zstandard must be installed in training venv")
        self.assertEqual(wc.negotiate_wire_format(), "safetensors+zstd")
        self.assertEqual(
            wc.negotiate_wire_format(accepted_formats="safetensors+zstd,safetensors"),
            "safetensors+zstd",
        )
        self.assertEqual(
            wc.negotiate_wire_format(accepted_formats="safetensors"),
            "safetensors",
        )

        # Realistic multi-layer LoRA delta tensors (bf16 & fp16) -> >= 1.4x lossless compression
        gen = torch.Generator().manual_seed(42)
        weights: Dict[str, torch.Tensor] = {}
        for layer_idx in range(4):
            for proj in ("q_proj", "v_proj"):
                da = torch.randn((512, 16), generator=gen, dtype=torch.float32) * 1e-4
                db = torch.randn((16, 512), generator=gen, dtype=torch.float32) * 1e-4
                # Realistic low-magnitude / AdamW sparse delta distribution (~45% zeroed entries)
                da[da.abs() < 6e-5] = 0.0
                db[db.abs() < 6e-5] = 0.0
                weights[f"base_model.model.layers.{layer_idx}.self_attn.{proj}.lora_A.weight"] = da
                weights[f"base_model.model.layers.{layer_idx}.self_attn.{proj}.lora_B.weight"] = db
        acfg = {"r": 16, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}

        for dtype_name, torch_dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            expected_cast = wc.cast_weights_for_wire(weights, wire_dtype=dtype_name)
            encoded = wc.encode_lora_wire_payload(
                weights,
                adapter_config=acfg,
                fmt="safetensors+zstd",
                wire_dtype=dtype_name,
                payload_kind="delta",
            )
            self.assertEqual(encoded.fmt, "safetensors+zstd")
            self.assertEqual(encoded.wire_dtype, dtype_name)
            self.assertEqual(encoded.payload_kind, "delta")
            self.assertTrue(encoded.wire_bytes.startswith(wc.ZSTD_MAGIC))
            self.assertGreaterEqual(
                encoded.compression_ratio,
                1.4,
                f"Expected >= 1.4x lossless zstd compression for {dtype_name}, got {encoded.compression_ratio}",
            )
            self.assertEqual(encoded.wire_sha256, hashlib.sha256(encoded.wire_bytes).hexdigest())
            self.assertEqual(encoded.raw_sha256, hashlib.sha256(encoded.raw_bytes).hexdigest())

            decoded, decoded_acfg = wc.decode_lora_wire_payload(
                encoded.wire_bytes,
                expected_wire_sha256=encoded.wire_sha256,
                expected_raw_sha256=encoded.raw_sha256,
                fmt="safetensors+zstd",
            )
            self.assertEqual(decoded_acfg, acfg)
            self.assertEqual(set(decoded.keys()), set(expected_cast.keys()))
            for k, orig_t in expected_cast.items():
                self.assertEqual(decoded[k].dtype, torch_dt)
                self.assertTrue(
                    torch.equal(decoded[k], orig_t),
                    f"Lossless round-trip mismatch for {dtype_name} tensor {k}",
                )

    def test_canonical_raw_sha256_stability_across_key_order_and_formats(self) -> None:
        t1 = torch.ones((8, 4), dtype=torch.bfloat16) * 0.25
        t2 = torch.ones((4, 8), dtype=torch.bfloat16) * -0.125
        enc_zstd = wc.encode_lora_wire_payload(
            {"b_key": t2, "a_key": t1},
            adapter_config={"r": 4, "lora_alpha": 8},
            fmt="safetensors+zstd",
            wire_dtype="bf16",
        )
        enc_raw = wc.encode_lora_wire_payload(
            {"a_key": t1, "b_key": t2},
            adapter_config={"lora_alpha": 8, "r": 4},
            fmt="safetensors",
            wire_dtype="bf16",
        )
        self.assertEqual(enc_zstd.raw_sha256, enc_raw.raw_sha256)
        self.assertEqual(enc_zstd.raw_bytes, enc_raw.raw_bytes)

    def test_bf16_delta_precision_prevents_catastrophic_cancellation(self) -> None:
        torch.manual_seed(7)
        base = torch.full((64, 64), 0.05, dtype=torch.float32) + torch.randn((64, 64)) * 0.01
        true_delta = torch.full((64, 64), 1.0e-4, dtype=torch.float32) * torch.sign(torch.randn((64, 64)))
        after = base + true_delta

        # Correct v2.8 approach: subtract in fp32 BEFORE bf16 cast
        delta_dict = wc.compute_delta_tensors({"w": after}, {"w": base}, wire_dtype="bf16")
        recovered_v28 = delta_dict["w"].to(torch.float32)
        err_v28 = float(torch.norm(recovered_v28 - true_delta) / torch.norm(true_delta))

        # Naive approach: cast full weights to bf16 FIRST, then subtract
        naive_after = wc.cast_weights_for_wire({"w": after}, wire_dtype="bf16")["w"].to(torch.float32)
        naive_base = wc.cast_weights_for_wire({"w": base}, wire_dtype="bf16")["w"].to(torch.float32)
        recovered_naive = naive_after - naive_base
        err_naive = float(torch.norm(recovered_naive - true_delta) / torch.norm(true_delta))

        self.assertLess(err_v28, 0.01, f"fp32-first bf16 delta error must be <1%, got {err_v28:.4%}")
        self.assertGreater(
            err_naive,
            0.50,
            f"Naive bf16 full-weight subtraction should suffer catastrophic cancellation (>50%), got {err_naive:.4%}",
        )

    def test_bomb_cap_tamper_detection_and_zstd_absent_fallback(self) -> None:
        # 1. Decompression bomb cap: 1 MiB of zeros compresses to ~100 bytes, rejected under 4 KiB cap
        bomb_raw = b"\x00" * (1024 * 1024)
        bomb_wire = wc.compress_zstd(bomb_raw, level=3)
        self.assertLess(len(bomb_wire), 1024)
        with self.assertRaises(ValueError):
            wc.decompress_zstd(bomb_wire, max_bytes=4096)
        with self.assertRaises(ValueError):
            wc.decode_lora_wire_payload(bomb_wire, fmt="safetensors+zstd", max_decompressed_bytes=4096)

        # 2. Wire & raw SHA-256 tamper detection + bad magic check
        enc = wc.encode_lora_wire_payload(
            {"w": torch.ones((4, 4), dtype=torch.bfloat16)},
            fmt="safetensors+zstd",
            wire_dtype="bf16",
        )
        with self.assertRaises(ValueError):
            wc.decode_lora_wire_payload(enc.wire_bytes, expected_wire_sha256="0" * 64, fmt="safetensors+zstd")
        with self.assertRaises(ValueError):
            wc.decode_lora_wire_payload(enc.wire_bytes, expected_raw_sha256="0" * 64, fmt="safetensors+zstd")
        with self.assertRaises(ValueError):
            wc.decode_lora_wire_payload(b"NOTZSTD_PAYLOAD", fmt="safetensors+zstd")

        # 3. Graceful fallback when zstd backend is absent
        with mock.patch.object(wc, "_get_zstd_backend", return_value=(None, None)):
            self.assertFalse(wc.supports_zstd())
            self.assertEqual(wc.negotiate_wire_format("safetensors+zstd"), "safetensors")
            fb = wc.encode_lora_wire_payload(
                {"w": torch.ones((4, 4), dtype=torch.bfloat16)},
                fmt="safetensors+zstd",
                wire_dtype="bf16",
            )
            self.assertEqual(fb.fmt, "safetensors")
            self.assertEqual(fb.wire_bytes, fb.raw_bytes)
            self.assertEqual(fb.wire_sha256, fb.raw_sha256)
            self.assertEqual(fb.compression_ratio, 1.0)

    def test_cluster_trainer_serialize_deserialize_zstd_and_default_compat(self) -> None:
        w = {"q.lora_A.weight": torch.randn((8, 4), dtype=torch.bfloat16)}
        acfg = {"r": 4, "lora_alpha": 8}

        # Default v2.7 format stays "safetensors"
        raw_b, raw_sha, fmt_default = ct.serialize_weights_payload(w, adapter_config=acfg)
        self.assertEqual(fmt_default, "safetensors")
        self.assertFalse(raw_b.startswith(wc.ZSTD_MAGIC))

        # Opt-in safetensors+zstd round-trip
        z_b, z_sha, fmt_z = ct.serialize_weights_payload(w, adapter_config=acfg, fmt="safetensors+zstd")
        self.assertEqual(fmt_z, "safetensors+zstd")
        self.assertTrue(z_b.startswith(wc.ZSTD_MAGIC))
        dec_w, dec_acfg = ct.deserialize_weights_payload(z_b, expected_sha256=z_sha, fmt=fmt_z)
        self.assertEqual(dec_acfg, acfg)
        self.assertTrue(torch.equal(dec_w["q.lora_A.weight"], w["q.lora_A.weight"]))


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not installed")
class BoundedAsyncDiLoCoMergeTests(unittest.TestCase):
    def test_bit_identical_to_v27_when_tau_bar_is_zero(self) -> None:
        torch.manual_seed(123)
        base_w = {
            "layer.0.q_proj.lora_A.weight": torch.randn((8, 4), dtype=torch.float32),
            "layer.0.q_proj.lora_B.weight": torch.randn((4, 8), dtype=torch.float32),
        }
        w_srv = {k: v + torch.randn_like(v) * 0.02 for k, v in base_w.items()}
        w_peer = {k: v + torch.randn_like(v) * 0.02 for k, v in base_w.items()}
        prev_v = {k: torch.randn_like(v) * 0.01 for k, v in base_w.items()}

        updates = [
            {"nodeId": "node-srv", "nodeMode": "server", "sampleCount": 64, "weights": w_srv},
            {"nodeId": "node-wired", "nodeMode": "node", "sampleCount": 48, "weights": w_peer},
        ]

        for mom_in in (None, prev_v):
            v27 = ct.aggregate_lora_deltas(
                base_w,
                updates,
                prev_momentum=mom_in,
                outer_lr=0.7,
                outer_momentum=0.9,
                round_num=3,
            )
            v28 = ct.aggregate_hybrid_async_round(
                base_w,
                updates,
                async_candidates=[],
                prev_momentum=mom_in,
                outer_lr=0.7,
                outer_momentum=0.9,
                round_num=3,
            )
            self.assertEqual(v28.mean_staleness_tau, 0.0)
            self.assertEqual(v28.effective_beta, 0.9)
            self.assertEqual(v28.delta_l2_norm, v27["deltaL2Norm"])
            for k in base_w:
                self.assertTrue(
                    torch.equal(v28.merged_weights[k], v27["newWeights"][k]),
                    f"Weights not bit-identical to v2.7 for key={k}",
                )
                self.assertTrue(
                    torch.equal(v28.new_momentum[k], v27["momentum"][k]),
                    f"Momentum not bit-identical to v2.7 for key={k}",
                )

    def test_tau_0_1_2_accepted_tau_3_and_future_rejected_plus_decay_and_beta_eff(self) -> None:
        base_w = {"w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
        ring = adm.AnchorCheckpointRing(max_entries=4)
        for rd in range(0, 5):
            ring.record(rd, f"sha-r{rd}", base_w)

        # Round 5 starts from base checkpoint round 4 -> tau = 4 - b
        wired_delta = np.array([[0.10, 0.0], [0.0, 0.10]], dtype=np.float32)
        wired_upd = [{"nodeId": "wired-0", "sampleCount": 100, "weights": {"w": base_w["w"] + wired_delta}}]

        # Candidates with tau = 0, 1, 2, 3, and future (-1)
        cands = [
            adm.AsyncDeltaCandidate(
                node_id="wifi-tau0",
                worker_round=5,
                base_checkpoint_round=4,
                base_checkpoint_sha256="sha-r4",
                payload_kind="delta",
                sample_count=60,
                tensors={"w": wired_delta * 1.1},
            ),
            adm.AsyncDeltaCandidate(
                node_id="wifi-tau1",
                worker_round=4,
                base_checkpoint_round=3,
                base_checkpoint_sha256="sha-r3",
                payload_kind="delta",
                sample_count=60,
                tensors={"w": wired_delta * 0.9},
            ),
            adm.AsyncDeltaCandidate(
                node_id="wifi-tau2",
                worker_round=3,
                base_checkpoint_round=2,
                base_checkpoint_sha256="sha-r2",
                payload_kind="delta",
                sample_count=60,
                tensors={"w": wired_delta * 0.8},
            ),
            adm.AsyncDeltaCandidate(
                node_id="wifi-tau3-stale",
                worker_round=2,
                base_checkpoint_round=1,
                base_checkpoint_sha256="sha-r1",
                payload_kind="delta",
                sample_count=60,
                tensors={"w": wired_delta},
            ),
            adm.AsyncDeltaCandidate(
                node_id="wifi-future",
                worker_round=6,
                base_checkpoint_round=5,
                base_checkpoint_sha256="sha-r5",
                payload_kind="delta",
                sample_count=60,
                tensors={"w": wired_delta},
            ),
        ]

        res = adm.aggregate_bounded_async_diloco(
            base_w,
            wired_upd,
            cands,
            anchor_ring=ring,
            round_num=5,
            outer_lr=0.7,
            outer_momentum=0.9,
            max_staleness=2,
            max_async_weight_share=0.50,
        )
        verdict_map = {v.node_id: v for v in res.verdicts}
        self.assertTrue(verdict_map["wifi-tau0"].accepted)
        self.assertEqual(verdict_map["wifi-tau0"].staleness_tau, 0)
        self.assertTrue(verdict_map["wifi-tau1"].accepted)
        self.assertEqual(verdict_map["wifi-tau1"].staleness_tau, 1)
        self.assertTrue(verdict_map["wifi-tau2"].accepted)
        self.assertEqual(verdict_map["wifi-tau2"].staleness_tau, 2)
        self.assertFalse(verdict_map["wifi-tau3-stale"].accepted)
        self.assertEqual(verdict_map["wifi-tau3-stale"].reason, "stale_tau_exceeded")
        self.assertFalse(verdict_map["wifi-future"].accepted)
        self.assertEqual(verdict_map["wifi-future"].reason, "future_anchor")
        self.assertEqual(res.merged_async_count, 3)
        self.assertEqual(res.rejected_stale_count, 2)

        # Raw async weights = 60/1 + 60/2 + 60/3 = 60 + 30 + 20 = 110 > 100 (wired)
        # <= 50% async share cap rescales async total to exactly 100!
        async_eff_sum = sum(v.effective_weight for v in res.verdicts if v.accepted)
        self.assertAlmostEqual(async_eff_sum, 100.0, places=5)
        # Relative decay ratio 1 : 1/2 : 1/3 preserved after uniform cap scaling
        self.assertAlmostEqual(
            verdict_map["wifi-tau0"].effective_weight / verdict_map["wifi-tau1"].effective_weight,
            2.0,
            places=5,
        )
        self.assertAlmostEqual(
            verdict_map["wifi-tau0"].effective_weight / verdict_map["wifi-tau2"].effective_weight,
            3.0,
            places=5,
        )
        # Verify exact staleness-damped beta_eff = beta / (1 + 0.25 * tau_bar)
        expected_beta_eff = 0.9 / (1.0 + 0.25 * res.mean_staleness_tau)
        self.assertAlmostEqual(res.effective_beta, expected_beta_eff, places=9)
        self.assertGreater(res.effective_participants_m, 1.0)

    def test_quiet_hybrid_round_momentum_decay_vs_solo_zero(self) -> None:
        base_w = {"w": np.array([[1.0, 2.0]], dtype=np.float32)}
        prev_v = {"w": np.array([[0.4, -0.8]], dtype=np.float32)}
        wired_upd = [{"nodeId": "wired-0", "sampleCount": 32, "weights": {"w": np.array([[1.2, 2.4]], dtype=np.float32)}}]

        # Quiet hybrid round (async cohort exists, 0 arrived this round): exact 1.0x wired step + 0.5*v decay
        res_hybrid_quiet = adm.aggregate_bounded_async_diloco(
            base_w,
            wired_upd,
            [],
            prev_momentum=prev_v,
            round_num=2,
            has_active_async_cohort=True,
        )
        np.testing.assert_allclose(res_hybrid_quiet.merged_weights["w"], [[1.2, 2.4]], rtol=1e-6)
        np.testing.assert_allclose(res_hybrid_quiet.new_momentum["w"], [[0.2, -0.4]], rtol=1e-6)

        # True solo round (no active async cohort): exact 1.0x wired step + v = 0 (v2.7 parity)
        res_solo = adm.aggregate_bounded_async_diloco(
            base_w,
            wired_upd,
            [],
            prev_momentum=prev_v,
            round_num=2,
            has_active_async_cohort=False,
        )
        np.testing.assert_allclose(res_solo.merged_weights["w"], [[1.2, 2.4]], rtol=1e-6)
        np.testing.assert_allclose(res_solo.new_momentum["w"], [[0.0, 0.0]], atol=1e-7)

    def test_anchor_ring_fp32_disk_fallback_and_sha_mismatch_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ring = adm.AnchorCheckpointRing(max_entries=4, disk_dir=Path(td))
            for rd in range(6):
                w = {"w": torch.full((4, 4), float(rd) * 0.1, dtype=torch.float32)}
                ring.record(rd, f"sha-round-{rd}", w)

            # Only 4 newest (2, 3, 4, 5) live in RAM; rounds 0 & 1 evicted to fp32 disk files
            self.assertEqual(len(ring), 4)
            self.assertTrue(ring.has_round(0))
            self.assertTrue(ring.has_round(1))
            entry0 = ring.get(0, expected_sha256="sha-round-0")
            self.assertIsNotNone(entry0)
            assert entry0 is not None
            self.assertIsNotNone(entry0.disk_path)
            self.assertEqual(entry0.weights_bf16_cpu["w"].dtype, torch.float32)
            self.assertTrue(torch.allclose(entry0.weights_bf16_cpu["w"], torch.zeros((4, 4))))

            # Legacy weights recovery from evicted disk anchor works cleanly
            cand_ok = adm.AsyncDeltaCandidate(
                node_id="legacy-v27",
                worker_round=1,
                base_checkpoint_round=0,
                base_checkpoint_sha256="sha-round-0",
                payload_kind="weights",
                sample_count=16,
                tensors={"w": torch.full((4, 4), 0.25, dtype=torch.float32)},
            )
            delta = adm.recover_base_anchored_delta(cand_ok, anchor_ring=ring)
            np.testing.assert_allclose(delta["w"], np.full((4, 4), 0.25), rtol=1e-6)

            # Wrong anchor SHA rejected
            cand_bad_sha = adm.AsyncDeltaCandidate(
                node_id="spoofed",
                worker_round=5,
                base_checkpoint_round=4,
                base_checkpoint_sha256="wrong-sha",
                payload_kind="delta",
                sample_count=16,
                tensors={"w": torch.full((4, 4), 0.05, dtype=torch.float32)},
            )
            res = adm.aggregate_bounded_async_diloco(
                {"w": torch.full((4, 4), 0.5, dtype=torch.float32)},
                [{"nodeId": "srv", "sampleCount": 32, "weights": {"w": torch.full((4, 4), 0.55, dtype=torch.float32)}}],
                [cand_bad_sha],
                anchor_ring=ring,
                round_num=5,
            )
            self.assertEqual(res.merged_async_count, 0)
            self.assertEqual(res.rejected_stale_count, 1)
            self.assertEqual(res.verdicts[0].reason, "anchor_sha_mismatch")

    def test_cosine_nan_shape_norm_explosion_and_soft_norm_clip_quarantine(self) -> None:
        base_w = {"w": np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)}
        # Wired reference delta along [1, 0, 0, 0] with L2 norm = 1.0
        ref_d = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        wired_upd = [{"nodeId": "wired-0", "sampleCount": 50, "weights": {"w": ref_d}}]

        # 1. Poisoned candidates: NaN, Inf, wrong shape, 15x norm explosion, anti-correlated (cos=-1.0), slight negative (cos=-0.03)
        slightly_neg = np.array([[-0.03, 0.9995], [0.0, 0.0]], dtype=np.float32)
        large_aligned = np.array([[5.0, 0.0], [0.0, 0.0]], dtype=np.float32)  # 5x ref -> clipped to 2.0x!

        cands = [
            adm.AsyncDeltaCandidate("nan-node", 1, 0, "", "delta", sample_count=20, tensors={"w": np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32)}),
            adm.AsyncDeltaCandidate("inf-node", 1, 0, "", "delta", sample_count=20, tensors={"w": np.array([[np.inf, 0.0], [0.0, 0.0]], dtype=np.float32)}),
            adm.AsyncDeltaCandidate("shape-node", 1, 0, "", "delta", sample_count=20, tensors={"w": np.zeros((3, 3), dtype=np.float32)}),
            adm.AsyncDeltaCandidate("explode-node", 1, 0, "", "delta", sample_count=20, tensors={"w": ref_d * 15.0}),
            adm.AsyncDeltaCandidate("opposite-node", 1, 0, "", "delta", sample_count=20, tensors={"w": -ref_d}),
            adm.AsyncDeltaCandidate("slight-neg-node", 1, 0, "", "delta", sample_count=20, tensors={"w": slightly_neg}),
            adm.AsyncDeltaCandidate("clipped-good-node", 1, 0, "", "delta", sample_count=50, tensors={"w": large_aligned}),
        ]

        # Under SFT (cos_min = 0.0): slight-neg-node rejected, only clipped-good-node accepted (and clipped to 2.0x)
        res_sft = adm.aggregate_bounded_async_diloco(
            base_w,
            wired_upd,
            cands,
            round_num=1,
            method="sft",
            norm_clip_ratio=2.0,
            norm_explosion_ratio=10.0,
        )
        v_sft = {v.node_id: v for v in res_sft.verdicts}
        self.assertEqual(v_sft["nan-node"].reason, "non_finite_tensor")
        self.assertEqual(v_sft["inf-node"].reason, "non_finite_tensor")
        self.assertEqual(v_sft["shape-node"].reason, "shape_mismatch")
        self.assertEqual(v_sft["explode-node"].reason, "norm_explosion")
        self.assertEqual(v_sft["opposite-node"].reason, "cosine_divergent")
        self.assertEqual(v_sft["slight-neg-node"].reason, "cosine_divergent")
        self.assertTrue(v_sft["clipped-good-node"].accepted)
        self.assertAlmostEqual(v_sft["clipped-good-node"].norm_clip_scale, 0.4, places=5)
        self.assertEqual(res_sft.quarantined_non_finite_count, 3)
        self.assertEqual(res_sft.rejected_divergent_count, 3)
        self.assertEqual(res_sft.merged_async_count, 1)
        self.assertTrue(np.isfinite(res_sft.merged_weights["w"]).all())

        # Under GRPO / DPO (cos_min = -0.05): slight-neg-node (cos ~ -0.03) is ACCEPTED while opposite-node stays rejected
        res_grpo = adm.aggregate_bounded_async_diloco(
            base_w,
            wired_upd,
            cands,
            round_num=1,
            method="grpo",
        )
        v_grpo = {v.node_id: v for v in res_grpo.verdicts}
        self.assertTrue(v_grpo["slight-neg-node"].accepted)
        self.assertFalse(v_grpo["opposite-node"].accepted)

    def test_sync_vs_bounded_async_convergence_and_wrong_anchor_divergence_proof(self) -> None:
        """Prove bounded-async (tau=1..2) converges cleanly while wrong-anchor subtraction degrades/diverges."""
        rng = random.Random(2028)
        in_dim, rank, out_dim = 6, 2, 6
        true_a = np.array([[0.6, -0.3], [-0.4, 0.7], [0.5, 0.2], [-0.2, -0.6], [0.3, 0.4], [-0.5, 0.1]], dtype=np.float64)
        true_b = np.array([[0.5, -0.4, 0.3, 0.2, -0.3, 0.4], [-0.3, 0.6, -0.2, 0.5, 0.4, -0.2]], dtype=np.float64)
        true_w = true_a @ true_b

        xs = np.array([[rng.uniform(-1.0, 1.0) for _ in range(in_dim)] for _ in range(90)], dtype=np.float64)
        ys = xs @ true_w
        xs_wired, ys_wired = xs[:50], ys[:50]
        xs_wifi, ys_wifi = xs[50:], ys[50:]

        init_theta = {
            "a": np.array([[0.12, -0.08], [-0.09, 0.11], [0.10, 0.06], [-0.07, -0.10], [0.05, 0.09], [-0.08, 0.04]], dtype=np.float32),
            "b": np.array([[0.04, 0.02, -0.03, 0.05, -0.02, 0.03], [-0.03, 0.04, 0.02, -0.02, 0.05, -0.04]], dtype=np.float32),
        }

        def global_loss(theta: Mapping[str, Any]) -> float:
            pred = xs @ (np.asarray(theta["a"], dtype=np.float64) @ np.asarray(theta["b"], dtype=np.float64))
            err = pred - ys
            return float(0.5 * np.sum(err * err) / len(xs))

        def inner_sgd(theta: Mapping[str, Any], x_sub: np.ndarray, y_sub: np.ndarray, steps: int = 5, lr: float = 0.12) -> Dict[str, np.ndarray]:
            a = np.asarray(theta["a"], dtype=np.float64).copy()
            b = np.asarray(theta["b"], dtype=np.float64).copy()
            n = float(len(x_sub))
            for _ in range(steps):
                err = x_sub @ (a @ b) - y_sub
                gw = (x_sub.T @ err) / n
                ga = gw @ b.T
                gb = a.T @ gw
                a -= lr * ga
                b -= lr * gb
            return {"a": a.astype(np.float32), "b": b.astype(np.float32)}

        init_loss = global_loss(init_theta)

        # (A) Synchronous wired baseline (both shards at tau = 0)
        theta_sync = {k: v.copy() for k, v in init_theta.items()}
        mom_sync = None
        for rd in range(1, 16):
            w1 = inner_sgd(theta_sync, xs_wired, ys_wired)
            w2 = inner_sgd(theta_sync, xs_wifi, ys_wifi)
            res = adm.aggregate_bounded_async_diloco(
                theta_sync,
                [
                    {"nodeId": "wired", "sampleCount": len(xs_wired), "weights": w1},
                    {"nodeId": "wired-2", "sampleCount": len(xs_wifi), "weights": w2},
                ],
                prev_momentum=mom_sync,
                round_num=rd,
            )
            theta_sync, mom_sync = res.merged_weights, res.new_momentum
        sync_loss = global_loss(theta_sync)

        # (B) Bounded-async Wi-Fi (tau = 1 and tau = 2) with exact base-anchored recovery
        theta_async = {k: v.copy() for k, v in init_theta.items()}
        mom_async = None
        ring = adm.AnchorCheckpointRing(max_entries=4)
        ring.record(0, "sha-0", theta_async)
        for rd in range(1, 16):
            w_wired = inner_sgd(theta_async, xs_wired, ys_wired)
            async_cands: List[adm.AsyncDeltaCandidate] = []
            if rd >= 2:
                # Alternate tau = 1 and tau = 2 anchors
                tau_sim = 1 if (rd % 2 == 0) else min(2, rd - 1)
                anchor_rd = (rd - 1) - tau_sim
                anchor_entry = ring.get(anchor_rd)
                assert anchor_entry is not None
                w_wifi = inner_sgd(anchor_entry.weights_bf16_cpu, xs_wifi, ys_wifi)
                delta_wifi = wc.compute_delta_tensors(w_wifi, anchor_entry.weights_bf16_cpu, wire_dtype="bf16")
                async_cands.append(
                    adm.AsyncDeltaCandidate(
                        node_id="wifi-1",
                        worker_round=rd - tau_sim,
                        base_checkpoint_round=anchor_rd,
                        base_checkpoint_sha256=f"sha-{anchor_rd}",
                        payload_kind="delta",
                        sample_count=len(xs_wifi),
                        tensors=delta_wifi,
                    )
                )
            res = adm.aggregate_bounded_async_diloco(
                theta_async,
                [{"nodeId": "wired", "sampleCount": len(xs_wired), "weights": w_wired}],
                async_cands,
                anchor_ring=ring,
                prev_momentum=mom_async,
                round_num=rd,
                has_active_async_cohort=True,
            )
            theta_async, mom_async = res.merged_weights, res.new_momentum
            ring.record(rd, f"sha-{rd}", theta_async)
        async_loss = global_loss(theta_async)

        # (C) Wrong-anchor naive DiLoCo (subtracting current theta^(r-1) from stale tau=2 weights!)
        theta_wrong = {k: v.copy() for k, v in init_theta.items()}
        mom_wrong = None
        hist_wrong: Dict[int, Dict[str, np.ndarray]] = {0: {k: v.copy() for k, v in theta_wrong.items()}}
        for rd in range(1, 16):
            w_wired = inner_sgd(theta_wrong, xs_wired, ys_wired)
            updates_wrong = [{"nodeId": "wired", "sampleCount": len(xs_wired), "weights": w_wired}]
            if rd >= 3:
                stale_base = hist_wrong[rd - 3]  # tau = 2 anchor
                w_wifi_stale = inner_sgd(stale_base, xs_wifi, ys_wifi)
                # Naive v2.7 merge subtracts theta_wrong (round r-1) instead of stale_base!
                updates_wrong.append({"nodeId": "wifi-wrong-anchor", "sampleCount": len(xs_wifi), "weights": w_wifi_stale})
            agg_w = ct.aggregate_lora_deltas(theta_wrong, updates_wrong, prev_momentum=mom_wrong, round_num=rd)
            theta_wrong, mom_wrong = agg_w["newWeights"], agg_w["momentum"]
            hist_wrong[rd] = {k: v.copy() for k, v in theta_wrong.items()}
        wrong_anchor_loss = global_loss(theta_wrong)

        self.assertLess(sync_loss, init_loss * 0.15, f"Sync failed to converge: {init_loss:.4f} -> {sync_loss:.4f}")
        self.assertLess(async_loss, init_loss * 0.15, f"Bounded-async failed to converge: {init_loss:.4f} -> {async_loss:.4f}")
        self.assertGreater(
            wrong_anchor_loss,
            async_loss * 2.0,
            f"Expected wrong-anchor echo to significantly degrade convergence: wrong={wrong_anchor_loss:.5f} vs anchored={async_loss:.5f}",
        )


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not installed")
class OverlappedUploaderTests(unittest.TestCase):
    def test_concurrency_overlap_snapshot_isolation_finite_gate_eviction_retry_and_409_resync(self) -> None:
        # 1. Concurrency overlap + detached CPU snapshot immutability
        received_values: List[float] = []
        upload_started = threading.Event()
        release_first = threading.Event()

        def slow_upload(ticket: bu.UploadTicket, encoded: wc.WireEncodedPayload) -> Dict[str, Any]:
            w_dec, _ = wc.decode_lora_wire_payload(encoded.wire_bytes, fmt=encoded.fmt)
            received_values.append(float(w_dec["w"][0, 0].item()))
            if ticket.worker_round == 1:
                upload_started.set()
                release_first.wait(timeout=2.0)
            return {"ok": True, "accepted": True, "stalenessTau": 1}

        with bu.OverlappedDeltaUploader(slow_upload, maxsize=2, max_retries=2, retry_delays=(0.02, 0.04)) as up:
            live_tensor = torch.ones((4, 4), dtype=torch.float32) * 0.25
            t0 = time.monotonic()
            ok = up.enqueue(
                bu.UploadTicket(
                    worker_round=1,
                    node_id="wifi-1",
                    base_checkpoint_round=0,
                    base_checkpoint_sha256="sha0",
                    tensors={"w": live_tensor},
                )
            )
            enqueue_ms = (time.monotonic() - t0) * 1000.0
            self.assertTrue(ok)
            self.assertLess(enqueue_ms, 50.0, f"GPU handoff should be <50ms, took {enqueue_ms:.1f}ms")

            # Mutate live tensor immediately (simulating Round N+1 optimizer step on GPU!)
            live_tensor.fill_(99.0)

            # Wait until round 1 is in flight, then push 3 more tickets into maxsize=2 queue -> 1 stale eviction!
            self.assertTrue(upload_started.wait(timeout=1.5))
            for rd in (2, 3, 4):
                up.enqueue(
                    bu.UploadTicket(
                        worker_round=rd,
                        node_id="wifi-1",
                        base_checkpoint_round=0,
                        base_checkpoint_sha256="sha0",
                        tensors={"w": torch.full((4, 4), float(rd), dtype=torch.float32)},
                    )
                )

            # Pre-upload isfinite gate blocks NaN before hitting queue/network
            bad_ok = up.enqueue(
                bu.UploadTicket(
                    worker_round=5,
                    node_id="wifi-1",
                    base_checkpoint_round=0,
                    base_checkpoint_sha256="sha0",
                    tensors={"w": torch.tensor([[float("nan"), 1.0]])},
                )
            )
            self.assertFalse(bad_ok)

            release_first.set()
            self.assertTrue(up.flush(timeout_sec=5.0))
            st = up.stats()
            self.assertEqual(st["evictedStale"], 1)
            self.assertEqual(st["quarantinedNonFinite"], 1)
            self.assertEqual(st["succeeded"], 3)  # rounds 1, 3, 4 (round 2 evicted)
            self.assertAlmostEqual(received_values[0], 0.25, places=2)  # snapshot NOT mutated to 99.0!

        # 2. Retry/backoff recovery + HTTP 409 atomic resync signal
        attempts = {"r1": 0, "r2": 0}

        def flaky_then_409(ticket: bu.UploadTicket, encoded: wc.WireEncodedPayload) -> Dict[str, Any]:
            if ticket.worker_round == 1:
                attempts["r1"] += 1
                if attempts["r1"] < 3:
                    raise ConnectionResetError("transient Wi-Fi blip")
                return {"ok": True, "accepted": True}
            attempts["r2"] += 1
            raise cc.ClusterHttpError(
                409,
                "http://wifi/delta",
                "stale_tau_exceeded",
                body={
                    "ok": False,
                    "resyncRequired": True,
                    "latestCheckpointRound": 7,
                    "latestCheckpointSha256": "abc123latest",
                    "rejectReason": "stale_tau_exceeded",
                },
            )

        with bu.OverlappedDeltaUploader(flaky_then_409, maxsize=2, max_retries=3, retry_delays=(0.01, 0.02, 0.03)) as up2:
            up2.enqueue(bu.UploadTicket(1, "wifi-1", 0, "sha0", {"w": torch.ones((2, 2))}))
            up2.enqueue(bu.UploadTicket(2, "wifi-1", 0, "sha0", {"w": torch.ones((2, 2))}))
            self.assertTrue(up2.flush(timeout_sec=5.0))
            self.assertEqual(attempts["r1"], 3)
            self.assertEqual(attempts["r2"], 1)  # 409 is NOT retried
            self.assertTrue(up2.resync_event.is_set())
            req = up2.consume_resync_request()
            self.assertIsNotNone(req)
            assert req is not None
            self.assertEqual(req["latestCheckpointRound"], 7)
            self.assertEqual(req["latestCheckpointSha256"], "abc123latest")
            self.assertFalse(up2.resync_event.is_set())
            self.assertIsNone(up2.consume_resync_request())


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not installed")
class ClusterClientWireContractTests(unittest.TestCase):
    def test_upload_delta_checkpoint_sidecar_download_and_barrier_contract(self) -> None:
        recorded_requests: List[Dict[str, Any]] = []
        w = {"q.lora_A.weight": torch.randn((16, 4), dtype=torch.bfloat16)}
        enc_ckpt = wc.encode_lora_wire_payload(w, fmt="safetensors+zstd", wire_dtype="bf16")

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                recorded_requests.append({"method": "POST", "path": self.path, "headers": hdrs, "body": body})
                resp = json.dumps({"ok": True, "accepted": True, "stalenessTau": 1}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self) -> None:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                recorded_requests.append({"method": "GET", "path": self.path, "headers": hdrs})
                if "/barrier" in self.path:
                    resp = json.dumps(
                        {
                            "round": 3,
                            "readyToMerge": True,
                            "pendingNodes": [],
                            "completedNodes": ["node-srv"],
                            "droppedNodes": [],
                            "deltas": [],
                            "asyncDeltas": [{"nodeId": "node-wifi-1", "workerRound": 2, "baseCheckpointRound": 1}],
                            "asyncNodeIds": ["node-wifi-1"],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if "/checkpoint" in self.path:
                    if hdrs.get("if-none-match", "").strip('"') == enc_ckpt.raw_sha256:
                        self.send_response(304)
                        self.send_header("X-Oflo-Raw-Sha256", enc_ckpt.raw_sha256)
                        self.send_header("X-Oflo-Sha256", enc_ckpt.wire_sha256)
                        self.end_headers()
                        return
                    accept = hdrs.get("x-oflo-accept-formats", "")
                    if "safetensors+zstd" in accept:
                        payload = enc_ckpt.wire_bytes
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("X-Oflo-Format", "safetensors+zstd")
                        self.send_header("X-Oflo-Sha256", enc_ckpt.wire_sha256)
                        self.send_header("X-Oflo-Raw-Sha256", enc_ckpt.raw_sha256)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                    else:
                        payload = enc_ckpt.raw_bytes
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("X-Oflo-Format", "safetensors")
                        self.send_header("X-Oflo-Sha256", enc_ckpt.raw_sha256)
                        self.send_header("X-Oflo-Raw-Sha256", enc_ckpt.raw_sha256)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)

        class _TCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True

        srv = _TCPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with cc.ClusterControlClient(f"http://127.0.0.1:{port}", auth_token="test-tok") as cli:
                # 1. upload_delta explicit framing (NEVER Content-Encoding: zstd)
                cli.upload_delta(
                    3,
                    node_id="node-wifi-1",
                    payload_bytes=enc_ckpt.wire_bytes,
                    sample_count=40,
                    steps_completed=5,
                    base_checkpoint_round=2,
                    base_checkpoint_sha256="anchor2sha",
                    fmt="safetensors+zstd",
                    payload_kind="delta",
                    wire_dtype="bf16",
                    raw_sha256=enc_ckpt.raw_sha256,
                    raw_bytes=len(enc_ckpt.raw_bytes),
                    sync_mode="async_bounded",
                    sha256_hex=enc_ckpt.wire_sha256,
                )
                delta_req = recorded_requests[-1]
                dh = delta_req["headers"]
                self.assertEqual(dh["content-type"], "application/octet-stream")
                self.assertNotIn("content-encoding", dh)
                self.assertEqual(dh["x-oflo-delta-format"], "safetensors+zstd")
                self.assertEqual(dh["x-oflo-payload-kind"], "delta")
                self.assertEqual(dh["x-oflo-wire-dtype"], "bf16")
                self.assertEqual(dh["x-oflo-base-checkpoint-round"], "2")
                self.assertEqual(dh["x-oflo-raw-sha256"], enc_ckpt.raw_sha256)
                self.assertEqual(dh["x-oflo-raw-bytes"], str(len(enc_ckpt.raw_bytes)))
                self.assertEqual(dh["x-oflo-sync-mode"], "async_bounded")
                self.assertEqual(dh["x-oflo-sha256"], enc_ckpt.wire_sha256)

                # 2. poll_barrier exposes asyncDeltas & asyncNodeIds
                bar = cli.poll_barrier(3, wait_sec=0)
                self.assertEqual(bar["asyncNodeIds"], ["node-wifi-1"])
                self.assertEqual(len(bar["asyncDeltas"]), 1)

                # 3. upload_checkpoint with consumed_async_keys, async_telemetry, and ?sidecar=zstd
                ckpt_res = cli.upload_checkpoint(
                    3,
                    enc_ckpt.raw_bytes,
                    sha256_hex=enc_ckpt.raw_sha256,
                    fmt="safetensors",
                    consumed_async_keys=["node-wifi-1:2", "node-wifi-2:2"],
                    async_telemetry={"asyncAcceptedCount": 2, "meanStalenessTau": 0.5},
                    sidecar_zstd_bytes=enc_ckpt.wire_bytes,
                    sidecar_zstd_sha256=enc_ckpt.wire_sha256,
                )
                self.assertTrue(ckpt_res["sidecarUploaded"])
                main_ckpt_req = recorded_requests[-2]
                sidecar_req = recorded_requests[-1]
                self.assertEqual(main_ckpt_req["path"], "/oflo/cluster/train/rounds/3/checkpoint")
                self.assertEqual(main_ckpt_req["headers"]["x-oflo-consumed-async-keys"], "node-wifi-1:2,node-wifi-2:2")
                self.assertEqual(
                    json.loads(main_ckpt_req["headers"]["x-oflo-async-telemetry"]),
                    {"asyncAcceptedCount": 2, "meanStalenessTau": 0.5},
                )
                self.assertEqual(sidecar_req["path"], "/oflo/cluster/train/rounds/3/checkpoint?sidecar=zstd")
                self.assertNotIn("content-encoding", sidecar_req["headers"])
                self.assertEqual(sidecar_req["headers"]["x-oflo-format"], "safetensors+zstd")

                # 4. download_checkpoint negotiates zstd, decodes transparently, and honors 304 ETag
                dl = cli.download_checkpoint(3, expected_sha256=enc_ckpt.raw_sha256)
                dl_req = recorded_requests[-1]
                self.assertEqual(dl_req["headers"]["x-oflo-accept-formats"], "safetensors+zstd,safetensors")
                self.assertFalse(dl["notModified"])
                self.assertEqual(dl["sha256"], enc_ckpt.raw_sha256)
                self.assertEqual(dl["rawSha256"], enc_ckpt.raw_sha256)
                self.assertEqual(dl["wireSha256"], enc_ckpt.wire_sha256)
                self.assertEqual(dl["format"], "safetensors")
                self.assertEqual(dl["wireFormat"], "safetensors+zstd")
                # Legacy caller compatibility: deserialize_weights_payload works directly on dl["bytes"]
                dec_w, _ = ct.deserialize_weights_payload(dl["bytes"], expected_sha256=dl["sha256"], fmt=dl["format"])
                self.assertTrue(torch.equal(dec_w["q.lora_A.weight"], w["q.lora_A.weight"]))

                dl_304 = cli.download_checkpoint(3, if_none_match=enc_ckpt.raw_sha256)
                self.assertTrue(dl_304["notModified"])
                self.assertEqual(dl_304["sha256"], enc_ckpt.raw_sha256)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_begin_round_exposes_async_trainer_node_ids_and_is_solo_fallback(self) -> None:
        cli = cc.ClusterControlClient("http://127.0.0.1:11438")
        # 1 wired coordinator + 1 Wi-Fi async replica, no explicit isSolo/soloMode field
        cli._request_json = lambda *args, **kwargs: {  # type: ignore[method-assign]
            "ok": True,
            "round": 4,
            "parallelismMode": "hybrid",
            "expectedTrainerNodeIds": ["node-wired-0"],
            "asyncTrainerNodeIds": ["node-wifi-1"],
            "plan": {
                "participants": [
                    {"nodeId": "node-wired-0", "role": "server", "fit": {"tier": "full_gpu"}},
                    {"nodeId": "node-wifi-1", "asyncReplica": True, "syncCoupling": "bounded_async_wifi", "fit": {"tier": "full_gpu"}},
                ],
            },
        }
        info = cli.begin_round(4, server_node_id="node-wired-0")
        self.assertEqual(info["asyncTrainerNodeIds"], ["node-wifi-1"])
        self.assertEqual(info["asyncNodeIds"], ["node-wifi-1"])
        self.assertEqual(info["asyncNodes"], ["node-wifi-1"])
        self.assertFalse(info["isSolo"], "1 wired + 1 async Wi-Fi trainer must not resolve as solo")

        # Pure solo (1 wired, 0 async) remains isSolo=True
        cli._request_json = lambda *args, **kwargs: {  # type: ignore[method-assign]
            "ok": True,
            "round": 5,
            "expectedTrainerNodeIds": ["node-wired-0"],
            "asyncTrainerNodeIds": [],
            "plan": {"participants": [{"nodeId": "node-wired-0", "role": "server", "fit": {"tier": "full_gpu"}}]},
        }
        solo_info = cli.begin_round(5, server_node_id="node-wired-0")
        self.assertEqual(solo_info["asyncTrainerNodeIds"], [])
        self.assertTrue(solo_info["isSolo"])


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not installed")
class DisjointShardsAndTier3MethodRunnersTests(unittest.TestCase):
    def test_verify_disjoint_round_shards_across_10_mixed_wired_and_wifi_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            all_shard_paths: Dict[str, Path] = {}
            row_id = 0
            for rd in range(1, 11):
                for node in ("wired-stage0", "wifi-async-1", "wifi-async-2"):
                    p = root / f"r{rd}_{node}.jsonl"
                    lines = []
                    for _ in range(12):
                        lines.append(
                            json.dumps(
                                {
                                    "prompt_hash": f"ph-{row_id:06d}",
                                    "prompt": f"Solve task {row_id}",
                                    "response": f"Answer {row_id}",
                                }
                            )
                        )
                        row_id += 1
                    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    all_shard_paths[f"r{rd}:{node}"] = p

            report = dc.verify_disjoint_round_shards(all_shard_paths, raise_on_overlap=True)
            self.assertTrue(report["isDisjoint"])
            self.assertEqual(report["overlapCount"], 0)
            self.assertEqual(report["overlapPct"], 0.0)
            self.assertEqual(report["totalRows"], 360)
            self.assertEqual(report["uniqueRows"], 360)

            # Inject a duplicate row across wired & Wi-Fi shards -> detected & raises when requested
            dup_shard = root / "dup_wifi.jsonl"
            dup_shard.write_text(
                json.dumps({"prompt_hash": "ph-000000", "prompt": "Solve task 0", "response": "Answer 0"}) + "\n",
                encoding="utf-8",
            )
            bad_report = dc.verify_disjoint_round_shards(
                [all_shard_paths["r1:wired-stage0"], dup_shard],
                raise_on_overlap=False,
            )
            self.assertFalse(bad_report["isDisjoint"])
            self.assertEqual(bad_report["overlapCount"], 1)
            self.assertGreater(bad_report["overlapPct"], 0.0)
            with self.assertRaises(ValueError):
                dc.verify_disjoint_round_shards(
                    [all_shard_paths["r1:wired-stage0"], dup_shard],
                    raise_on_overlap=True,
                )

    def test_score_dpo_preference_batch_with_peft_implicit_reference(self) -> None:
        class _CharTokenizer:
            bos_token_id = 1
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                del add_special_tokens
                return [(ord(ch) % 15) + 2 for ch in text]

        class _PeftMockCausalLM(torch.nn.Module):
            """Tiny CausalLM with PEFT-style disable_adapter() preferring token IDs matching 'good'."""

            def __init__(self, vocab: int = 20) -> None:
                super().__init__()
                self.vocab = vocab
                self.adapter_enabled = True
                # Frozen base logits: uniform (0.0)
                self.base_bias = torch.nn.Parameter(torch.zeros(vocab), requires_grad=False)
                # LoRA adapter strongly boosts chosen tokens ('A'..'G' -> ids 5..11) and penalizes 'Z'
                lora = torch.zeros(vocab)
                for ch in "good":
                    lora[(ord(ch) % 15) + 2] = 2.0
                for ch in "xxxx":
                    lora[(ord(ch) % 15) + 2] = -2.0
                self.lora_bias = torch.nn.Parameter(lora)

            @contextlib.contextmanager
            def disable_adapter(self):
                prev = self.adapter_enabled
                self.adapter_enabled = False
                try:
                    yield
                finally:
                    self.adapter_enabled = prev

            def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Any:
                del attention_mask
                bsz, seqlen = input_ids.shape
                bias = self.base_bias + (self.lora_bias if self.adapter_enabled else 0.0)
                logits = bias.view(1, 1, self.vocab).expand(bsz, seqlen, self.vocab).clone()
                return type("_Out", (), {"logits": logits})()

        model = _PeftMockCausalLM()
        tok = _CharTokenizer()
        pairs = [
            {"id": "p-good", "prompt": "Q:", "chosen": "good", "rejected": "xxxx"},
            {"id": "p-inverted", "prompt": "Q:", "chosen": "xxxx", "rejected": "good"},
            {"id": "p-degen", "prompt": "Q:", "chosen": "same", "rejected": "same"},
        ]
        scored = mr.score_dpo_preference_batch(
            model,
            tok,
            pairs,
            beta=0.1,
            min_margin=-0.5,
            filter_inverted=True,
        )
        self.assertTrue(scored["implicitRefUsed"])
        self.assertEqual(scored["itemCount"], 3)
        by_id = {it["id"]: it for it in scored["items"]}
        self.assertGreater(by_id["p-good"]["margin"], 0.0)
        self.assertTrue(by_id["p-good"]["keep"])
        self.assertLess(by_id["p-inverted"]["margin"], -0.5)
        self.assertFalse(by_id["p-inverted"]["keep"])
        self.assertEqual(by_id["p-inverted"]["reason"], "below_min_margin")
        self.assertFalse(by_id["p-degen"]["keep"])
        self.assertEqual(by_id["p-degen"]["reason"], "degenerate_pair")
        self.assertEqual(scored["keptCount"], 1)
        self.assertEqual(scored["keptPairs"][0]["id"], "p-good")
        # Adapter must be cleanly re-enabled after scoring
        self.assertTrue(model.adapter_enabled)

    def test_apply_precomputed_grpo_rollouts_advantages_and_reward_func(self) -> None:
        train_rows = [
            {"id": "g1", "prompt": "Write add(a, b)"},
            {"id": "g2", "prompt": "Write mul(a, b)"},
            {"id": "g3", "prompt": "Unmatched prompt"},
        ]
        rollouts = [
            {
                "id": "g1",
                "prompt": "Write add(a, b)",
                "completions": [
                    {"completion": "def add(a,b): return a+b", "reward": 1.0},
                    {"completion": "def add(a,b): return 0", "reward": 0.0},
                ],
            },
            {
                "id": "g2",
                "prompt": "Write mul(a, b)",
                "completions": [
                    {"completion": "pass", "reward": 0.5},
                    {"completion": "return None", "reward": 0.5},
                ],
            },
        ]
        res = mr.apply_precomputed_grpo_rollouts(
            train_rows,
            rollouts,
            drop_zero_variance=True,
            min_reward_std=1e-6,
        )
        self.assertEqual(res["matchedCount"], 1)
        self.assertEqual(res["droppedZeroVarianceCount"], 1)
        self.assertEqual(res["unmatchedCount"], 1)
        self.assertEqual(len(res["rows"]), 2)
        g1_row = res["rows"][0]
        self.assertEqual(g1_row["rollout_source"], "tier3_offload")
        self.assertAlmostEqual(g1_row["precomputed_advantages"][0], 1.0, places=5)
        self.assertAlmostEqual(g1_row["precomputed_advantages"][1], -1.0, places=5)
        self.assertEqual(res["rows"][1]["rollout_source"], "inline")

        rf = res["rewardFunc"]
        scores = rf(
            ["def add(a,b): return a+b", "def add(a,b): return 0"],
            prompts=["Write add(a, b)", "Write add(a, b)"],
        )
        self.assertEqual(scores, [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
