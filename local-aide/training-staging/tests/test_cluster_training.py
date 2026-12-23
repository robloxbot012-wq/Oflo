#!/usr/bin/env python3
"""Comprehensive tests for Oflo Multi-GPU / Multi-PC Distributed LoRA Cluster Training.

Covers:
- Exact camelCase JSON parity with Rust (`oflo-core::cluster::models`) & C# (`ClusterModels.cs`)
- Heterogeneous compute/VRAM-weighted non-overlapping dataset sharding (`plan_cluster_training_shards`)
- Strict exclusion of any `host` node with `contributeHostHardware == False` (and `includeContributingHost == False`)
- Exact DiLoCo / FedLoRA Nesterov outer-momentum math (`aggregate_lora_deltas`, beta=0.9, outer_lr=0.7)
- `.safetensors`, `.npz`, `.json`, and in-memory LoRA weight round-trips + `adapter_config.json` preservation
- `cluster_training_state.json` atomic persistence + `status_writer.py` live telemetry
- Elastic Host Drop Survival (explicit drop, silent drop/timeout, mid-round toggle-off)
- Sync DDP (`torchrun` Gloo/NCCL) launch spec generation (`build_ddp_launch_spec`)
- Authenticated HTTP delta upload / checkpoint download with Bearer auth & SHA-256 tamper rejection
- CLI `--dry-run`, `--self-test`, and `run-training.ps1` PowerShell 5.1 integration (preserving commit 20ccfcb)
"""
from __future__ import annotations

import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import adapter_state
import cluster_trainer as ct

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore


def _make_sample_peers(*, host_contributes: bool = True) -> List[Dict[str, Any]]:
    return [
        {
            "nodeId": "server-5080",
            "hostName": "AI-SERVER",
            "nodeMode": "server",
            "contributeHostHardware": True,
            "vramTotalMb": 16384,
            "estFp16Tflops": 112.0,
            "linkClass": "loopback",
            "lanIp": "192.168.50.10",
            "nicName": "Ethernet",
            "gpuCount": 1,
        },
        {
            "nodeId": "host-workstation",
            "hostName": "DEV-HOST",
            "nodeMode": "host",
            "contributeHostHardware": host_contributes,
            "vramTotalMb": 12288,
            "estFp16Tflops": 48.0,
            "linkClass": "wiredEthernet",
            "lanIp": "192.168.50.20",
            "nicName": "Ethernet 2",
            "gpuCount": 1,
        },
        {
            "nodeId": "oflonode-4070",
            "hostName": "OFLO-NODE-1",
            "nodeMode": "node",
            "contributeHostHardware": True,
            "vramTotalMb": 12288,
            "estFp16Tflops": 58.0,
            "linkClass": "wiredEthernet",
            "lanIp": "192.168.50.30",
            "nicName": "eth0",
            "gpuCount": 1,
        },
    ]


class CamelCaseSchemaParityTests(unittest.TestCase):
    def test_cluster_training_config_exact_camel_case_parity(self) -> None:
        raw = {
            "cluster": {
                "nodeMode": "host",
                "isCoordinator": False,
                "contributeHostHardware": False,
                "networkLinkMode": "ethernet",
                "coordinatorPort": 11438,
                "training": {
                    "enabled": True,
                    "syncStrategy": "syncDdpGloo",
                    "syncEverySteps": 12,
                    "outerLr": 0.65,
                    "outerMomentum": 0.85,
                    "includeContributingHost": False,
                },
            }
        }
        cfg = ct.ClusterTrainingConfig.from_dict(raw)
        d = cfg.to_dict()
        self.assertEqual(d["enabled"], True)
        self.assertEqual(d["nodeMode"], "host")
        self.assertEqual(d["contributeHostHardware"], False)
        self.assertEqual(d["networkLinkMode"], "ethernet")
        self.assertEqual(d["syncStrategy"], "syncDdpGloo")
        self.assertEqual(d["syncEverySteps"], 12)
        self.assertAlmostEqual(d["outerLr"], 0.65)
        self.assertAlmostEqual(d["outerMomentum"], 0.85)
        self.assertEqual(d["includeContributingHost"], False)
        self.assertEqual(d["coordinatorUrl"], "http://127.0.0.1:11438")

    def test_rust_projected_top_level_config_json_fields_and_env_nodes_file(self) -> None:
        rust_projected = {
            "clusterTraining": {
                "enabled": True,
                "syncStrategy": "diLoCo",
                "syncEverySteps": 8,
                "outerLr": 0.7,
                "outerMomentum": 0.9,
                "includeContributingHost": True,
            },
            "clusterNodeMode": "host",
            "clusterNetworkLinkMode": "ethernet",
            "contributeHostHardware": False,
        }
        cfg = ct.ClusterTrainingConfig.from_dict(rust_projected)
        d = cfg.to_dict()
        self.assertEqual(d["enabled"], True)
        self.assertEqual(d["nodeMode"], "host")
        self.assertEqual(d["networkLinkMode"], "ethernet")
        self.assertEqual(d["contributeHostHardware"], False)
        self.assertEqual(d["syncStrategy"], "diLoCo")
        self.assertEqual(d["syncEverySteps"], 8)

        with tempfile.TemporaryDirectory() as td:
            nf = Path(td) / "cluster-nodes.json"
            nf.write_text(json.dumps(_make_sample_peers(host_contributes=False)), encoding="utf-8")
            old_env = os.environ.get("OFLO_CLUSTER_NODES_FILE")
            os.environ["OFLO_CLUSTER_NODES_FILE"] = str(nf)
            try:
                parsed = ct.parse_nodes_json(None, cfg=rust_projected)
            finally:
                if old_env is None:
                    os.environ.pop("OFLO_CLUSTER_NODES_FILE", None)
                else:
                    os.environ["OFLO_CLUSTER_NODES_FILE"] = old_env
            self.assertEqual([p["nodeId"] for p in parsed], ["server-5080", "host-workstation", "oflonode-4070"])

    def test_strategy_and_network_mode_loose_normalization(self) -> None:
        self.assertEqual(ct.normalize_sync_strategy("DiLoCo"), "diLoCo")
        self.assertEqual(ct.normalize_sync_strategy("diLoCo"), "diLoCo")
        self.assertEqual(ct.normalize_sync_strategy("diloco"), "diLoCo")
        self.assertEqual(ct.normalize_sync_strategy("SyncDdpGloo"), "syncDdpGloo")
        self.assertEqual(ct.normalize_sync_strategy("syncDdpGloo"), "syncDdpGloo")
        self.assertEqual(ct.normalize_sync_strategy("ddp"), "syncDdpGloo")

        self.assertEqual(ct.normalize_network_link_mode("Lan"), "lan")
        self.assertEqual(ct.normalize_network_link_mode("mixedLan"), "lan")
        self.assertEqual(ct.normalize_network_link_mode("Ethernet"), "ethernet")
        self.assertEqual(ct.normalize_network_link_mode("ethernetDirect"), "ethernet")

    def test_dedicated_oflonode_flag_maps_to_node_mode(self) -> None:
        peer = ct.ClusterPeer.from_dict(
            {
                "nodeId": "node-appliance",
                "nodeMode": "host",
                "isDedicatedNode": True,
                "contributeHostHardware": False,  # ignored for dedicated OfloNode
                "vramTotalMb": 16384,
                "estFp16Tflops": 90.0,
                "linkClass": "wiredEthernet",
            }
        )
        self.assertEqual(peer.node_mode, "node")
        active, excluded = ct.filter_training_peers([peer.to_dict()])
        self.assertEqual(len(active), 1)
        self.assertEqual(len(excluded), 0)


class WeightedDatasetShardingTests(unittest.TestCase):
    def test_host_with_contribute_false_strictly_excluded_and_shards_non_overlapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "train.jsonl"
            rows = [{"id": i, "text": f"training example {i}"} for i in range(100)]
            ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            plan = ct.plan_cluster_training_shards(
                _make_sample_peers(host_contributes=False),
                dataset_path=ds,
                output_dir=root / "shards",
                round_num=1,
                base_model="qwen3:14b",
            )
            p_ids = [p["nodeId"] for p in plan["participants"]]
            self.assertNotIn("host-workstation", p_ids)
            self.assertEqual(p_ids, ["server-5080", "oflonode-4070"])
            self.assertEqual(plan["participatingNodes"], 2)
            self.assertEqual(plan["combinedVramMb"], 16384 + 12288)
            self.assertEqual(len(plan["excludedNodes"]), 1)
            self.assertEqual(plan["excludedNodes"][0]["nodeId"], "host-workstation")
            self.assertEqual(plan["excludedNodes"][0]["reason"], "host_hardware_contribution_disabled")

            # Faster GPU (112 TFLOPS / 16 GB) must receive strictly more samples than 58 TFLOPS / 12 GB
            srv_entry, node_entry = plan["participants"]
            self.assertGreater(srv_entry["sampleCount"], node_entry["sampleCount"])
            self.assertEqual(srv_entry["sampleCount"] + node_entry["sampleCount"], 100)

            # Verify exact non-overlapping coverage on disk
            seen: set[int] = set()
            for p in plan["participants"]:
                spath = Path(p["shardPath"])
                self.assertTrue(spath.is_file())
                shard_objs = [json.loads(line) for line in spath.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertEqual(len(shard_objs), p["sampleCount"])
                for obj in shard_objs:
                    self.assertNotIn(obj["id"], seen, "Duplicate row across shards!")
                    seen.add(obj["id"])
            self.assertEqual(seen, set(range(100)))

    def test_host_with_contribute_true_included_and_exact_2to1_proportional_split(self) -> None:
        peers = [
            {
                "nodeId": "fast-gpu",
                "nodeMode": "server",
                "contributeHostHardware": True,
                "vramTotalMb": 24576,
                "estFp16Tflops": 160.0,
                "linkClass": "loopback",
            },
            {
                "nodeId": "half-gpu",
                "nodeMode": "host",
                "contributeHostHardware": True,
                "vramTotalMb": 12288,
                "estFp16Tflops": 80.0,
                "linkClass": "wiredEthernet",
            },
        ]
        rows = [{"id": i, "text": f"row-{i}"} for i in range(90)]
        plan = ct.plan_cluster_training_shards(peers, rows=rows, write_shards=False)
        self.assertEqual(plan["participatingNodes"], 2)
        self.assertEqual(plan["excludedNodes"], [])
        counts = {p["nodeId"]: p["sampleCount"] for p in plan["participants"]}
        # Homogeneous degree-1 score: 2x VRAM and 2x TFLOPS => exact 2:1 ratio (60 vs 30)
        self.assertEqual(counts["fast-gpu"], 60)
        self.assertEqual(counts["half-gpu"], 30)

        # include_contributing_host=False excludes host even if contributeHostHardware=True
        plan_no_host = ct.plan_cluster_training_shards(
            peers, rows=rows, include_contributing_host=False, write_shards=False
        )
        self.assertEqual([p["nodeId"] for p in plan_no_host["participants"]], ["fast-gpu"])
        self.assertEqual(plan_no_host["participants"][0]["sampleCount"], 90)
        self.assertEqual(plan_no_host["excludedNodes"][0]["reason"], "include_contributing_host_false")


class DiLoCoAggregationAndElasticDropTests(unittest.TestCase):
    def test_exact_diloco_outer_momentum_nesterov_math_across_two_rounds(self) -> None:
        # Round 1: base=0.0, node1 (n=300) -> 4.0, node2 (n=100) -> 0.0
        # delta_1 = 0.75 * 4.0 + 0.25 * 0.0 = 3.0
        # v_1 = 0.9 * 0.0 + 3.0 = 3.0
        # theta_1 = 0.0 + 0.7 * (0.9 * 3.0 + 3.0) = 0.7 * 5.7 = 3.99
        base_r1 = {"lora_A": [[0.0, 0.0]]}
        updates_r1 = [
            {"nodeId": "srv", "nodeMode": "server", "sampleCount": 300, "vramTotalMb": 16384, "weights": {"lora_A": [[4.0, 4.0]]}},
            {"nodeId": "node1", "nodeMode": "node", "sampleCount": 100, "vramTotalMb": 8192, "weights": {"lora_A": [[0.0, 0.0]]}},
        ]
        res1 = ct.aggregate_lora_deltas(base_r1, updates_r1, outer_lr=0.7, outer_momentum=0.9, round_num=1)
        w1 = res1["newWeights"]["lora_A"]
        v1 = res1["momentum"]["lora_A"]
        val_w1 = float(w1[0][0]) if not hasattr(w1, "item") else float(w1[0, 0])
        val_v1 = float(v1[0][0]) if not hasattr(v1, "item") else float(v1[0, 0])
        self.assertAlmostEqual(val_v1, 3.0, places=5)
        self.assertAlmostEqual(val_w1, 3.99, places=5)

        # Round 2: base=3.99, both nodes step +1.0 => theta_i = 4.99 => delta_2 = 1.0
        # v_2 = 0.9 * 3.0 + 1.0 = 3.7
        # theta_2 = 3.99 + 0.7 * (0.9 * 3.7 + 1.0) = 3.99 + 0.7 * 4.33 = 3.99 + 3.031 = 7.021
        updates_r2 = [
            {"nodeId": "srv", "nodeMode": "server", "sampleCount": 200, "vramTotalMb": 16384, "weights": {"lora_A": [[4.99, 4.99]]}},
            {"nodeId": "node1", "nodeMode": "node", "sampleCount": 200, "vramTotalMb": 8192, "weights": {"lora_A": [[4.99, 4.99]]}},
        ]
        res2 = ct.aggregate_lora_deltas(
            res1["newWeights"],
            updates_r2,
            prev_momentum=res1["momentum"],
            outer_lr=0.7,
            outer_momentum=0.9,
            round_num=2,
        )
        w2 = res2["newWeights"]["lora_A"]
        v2 = res2["momentum"]["lora_A"]
        val_w2 = float(w2[0][0]) if not hasattr(w2, "item") else float(w2[0, 0])
        val_v2 = float(v2[0][0]) if not hasattr(v2, "item") else float(v2[0, 0])
        self.assertAlmostEqual(val_v2, 3.7, places=4)
        self.assertAlmostEqual(val_w2, 7.021, places=4)

    def test_saves_peft_safetensors_adapter_config_state_and_telemetry_across_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapters_dir = root / "adapters"
            state_path = root / "state" / "cluster_training_state.json"
            status_path = root / "state" / "training-status.json"

            acfg = {
                "peft_type": "LORA",
                "r": 32,
                "lora_alpha": 16,
                "use_rslora": True,
                "target_modules": ["q_proj", "v_proj"],
            }
            base_dir = root / "base_peft"
            ct.save_lora_weights(
                {"layer0.lora_A.weight": [[1.0, 2.0], [3.0, 4.0]]},
                base_dir,
                adapter_config=acfg,
                output_format="safetensors",
            )

            # One node uses .json weights, another uses .npz (if numpy available) or .safetensors
            node1_json = root / "node1.json"
            ct.save_lora_weights(
                {"layer0.lora_A.weight": [[2.0, 3.0], [4.0, 5.0]]},
                node1_json,
                output_format="json",
            )
            node2_path = root / ("node2.npz" if np is not None else "node2.safetensors")
            ct.save_lora_weights(
                {"layer0.lora_A.weight": [[3.0, 4.0], [5.0, 6.0]]},
                node2_path,
                output_format="npz" if np is not None else "safetensors",
            )

            res = ct.aggregate_lora_deltas(
                base_dir,
                [
                    {"nodeId": "server-5080", "nodeMode": "server", "sampleCount": 60, "vramTotalMb": 16384, "adapterPath": str(node1_json)},
                    {"nodeId": "oflonode-4070", "nodeMode": "node", "sampleCount": 40, "vramTotalMb": 12288, "adapterPath": str(node2_path)},
                ],
                round_num=3,
                adapters_dir=adapters_dir,
                version="v3",
                state_path=state_path,
                status_path=status_path,
                base_model="qwen3:14b",
            )

            peft_dir = adapters_dir / "v3" / "peft"
            self.assertTrue((peft_dir / "adapter_model.safetensors").is_file())
            self.assertTrue((peft_dir / "adapter_config.json").is_file())
            # Must be recognized by Oflo's adapter_state._peft_dir_for()
            self.assertEqual(adapter_state._peft_dir_for(adapters_dir / "v3"), peft_dir)
            saved_acfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_acfg["r"], 32)
            self.assertEqual(saved_acfg["target_modules"], ["q_proj", "v_proj"])

            # Verify cluster_training_state.json + momentum file
            self.assertTrue(state_path.is_file())
            st_data = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(st_data["round"], 3)
            self.assertEqual(st_data["syncStrategy"], "diLoCo")
            self.assertEqual(st_data["participatingNodes"], 2)
            self.assertEqual(st_data["combinedVramMb"], 16384 + 12288)
            self.assertTrue(Path(st_data["momentumPath"]).is_file())

            # Verify status_writer.py live telemetry (both required keys & C# LanStatsServer parity)
            status_obj = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertIs(status_obj["cluster_training_active"], True)
            self.assertIs(status_obj["clusterTrainingActive"], True)
            self.assertEqual(status_obj["participating_nodes"], ["server-5080", "oflonode-4070"])
            self.assertEqual(status_obj["participatingNodes"], ["server-5080", "oflonode-4070"])
            self.assertEqual(status_obj["participatingNodeCount"], 2)
            self.assertEqual(status_obj["round"], 3)
            self.assertEqual(status_obj["clusterSyncRound"], 3)
            self.assertEqual(status_obj["sync_strategy"], "diLoCo")
            self.assertEqual(status_obj["combined_vram_mb"], 16384 + 12288)
            self.assertEqual(res["adapterVersion"], "v3")

    def test_elastic_host_drop_survival_explicit_silent_and_mid_round_opt_out(self) -> None:
        base = {"w": [[0.0, 0.0]]}
        expected = [
            {"nodeId": "srv-1", "nodeMode": "server", "vramTotalMb": 16384},
            {"nodeId": "host-optout", "nodeMode": "host", "vramTotalMb": 12288},
            {"nodeId": "host-silent", "nodeMode": "host", "vramTotalMb": 8192},
            {"nodeId": "node-1", "nodeMode": "node", "vramTotalMb": 12288},
        ]
        # host-optout disables contribution mid-round; host-silent never reports; srv-1 & node-1 finish!
        updates = [
            {"nodeId": "srv-1", "nodeMode": "server", "sampleCount": 100, "vramTotalMb": 16384, "weights": {"w": [[2.0, 2.0]]}},
            {"nodeId": "host-optout", "nodeMode": "host", "contributeHostHardware": False, "sampleCount": 50, "weights": {"w": [[99.0, 99.0]]}},
            {"nodeId": "node-1", "nodeMode": "node", "sampleCount": 100, "vramTotalMb": 12288, "weights": {"w": [[4.0, 4.0]]}},
        ]
        res = ct.aggregate_lora_deltas(base, updates, expected_nodes=expected, round_num=1)
        self.assertTrue(res["elasticDropSurvived"])
        self.assertEqual(res["participatingNodes"], 2)
        self.assertEqual(res["combinedVramMb"], 16384 + 12288)
        dropped_ids = {d["nodeId"] for d in res["droppedNodes"]}
        self.assertEqual(dropped_ids, {"host-optout", "host-silent"})
        # Remaining weights renormalized equally (0.5 * 2 + 0.5 * 4 = 3.0 -> 0.7 * (0.9*3 + 3) = 3.99)
        w = res["newWeights"]["w"]
        val = float(w[0][0]) if not hasattr(w, "item") else float(w[0, 0])
        self.assertAlmostEqual(val, 3.99, places=5)


class SyncDdpLaunchSpecTests(unittest.TestCase):
    def test_windows_prefers_gloo_linux_cuda_prefers_nccl_and_excludes_host(self) -> None:
        peers = _make_sample_peers(host_contributes=False)
        win_spec = ct.build_ddp_launch_spec(
            peers,
            local_node_id="server-5080",
            script_path=TRAINING_ROOT / "train_lora.py",
            network_link_mode="ethernet",
            platform_name="win32",
        )
        self.assertEqual(win_spec["backend"], "gloo")
        self.assertEqual(win_spec["worldSize"], 2)
        self.assertEqual(win_spec["nnodes"], 2)
        self.assertEqual(win_spec["nodeRank"], 0)
        self.assertEqual(win_spec["masterAddr"], "192.168.50.10")
        self.assertEqual(win_spec["command"][0], "torchrun")
        self.assertEqual(win_spec["env"]["MASTER_ADDR"], "192.168.50.10")
        self.assertEqual(win_spec["env"]["MASTER_PORT"], "29500")
        self.assertEqual(win_spec["env"]["WORLD_SIZE"], "2")
        self.assertEqual(win_spec["env"]["NODE_RANK"], "0")
        self.assertEqual(win_spec["env"]["GLOO_SOCKET_IFNAME"], "Ethernet")
        self.assertEqual(win_spec["env"]["NCCL_SOCKET_IFNAME"], "Ethernet")
        self.assertEqual(win_spec["env"]["TQDM_ASCII"], " 123456789#")
        self.assertEqual([e["nodeId"] for e in win_spec["excludedNodes"]], ["host-workstation"])

        # Excluded host cannot launch as an active rank
        with self.assertRaises(ValueError):
            ct.build_ddp_launch_spec(
                peers,
                local_node_id="host-workstation",
                script_path=TRAINING_ROOT / "train_lora.py",
                platform_name="win32",
            )

        # Linux CUDA prefers nccl and binds eth0
        linux_spec = ct.build_ddp_launch_spec(
            peers,
            local_node_id="oflonode-4070",
            script_path="/opt/oflo/train_lora.py",
            network_link_mode="ethernet",
            platform_name="linux",
            cuda_available=True,
        )
        self.assertEqual(linux_spec["backend"], "nccl")
        self.assertEqual(linux_spec["nodeRank"], 1)
        self.assertEqual(linux_spec["env"]["NCCL_SOCKET_IFNAME"], "eth0")
        self.assertEqual(linux_spec["env"]["GLOO_SOCKET_IFNAME"], "eth0")
        self.assertEqual(linux_spec["env"]["NCCL_IB_DISABLE"], "1")


class AuthenticatedHttpDeltaSyncTests(unittest.TestCase):
    def test_auth_sha256_tamper_rejection_and_roundtrip_checkpoint_sync(self) -> None:
        token = "test-cluster-bearer-secret"
        state = ct.ClusterTrainCoordinatorState(
            auth_token=token,
            base_model="qwen3:14b",
            peers=_make_sample_peers(host_contributes=True),
        )
        srv = ct.ClusterTrainHttpServer(state, host="127.0.0.1", port=0)
        url = srv.start()
        try:
            unauth = ct.ClusterTrainHttpClient(url, auth_token="")
            code, _ = unauth._request_json("GET", "/oflo/cluster/train/status")
            self.assertEqual(code, 401)

            client = ct.ClusterTrainHttpClient(url, auth_token=token)
            st = client.get_status()
            self.assertEqual(st["syncStrategy"], "diLoCo")
            self.assertEqual(st["baseModel"], "qwen3:14b")

            # SHA-256 tamper rejected with 400
            bad_code, bad_body = client._request_json(
                "POST",
                "/oflo/cluster/train/upload-delta",
                {
                    "round": 1,
                    "nodeId": "oflonode-4070",
                    "sampleCount": 40,
                    "sha256": "f" * 64,
                    "payloadBase64": base64.b64encode(b"corrupted").decode("ascii"),
                },
            )
            self.assertEqual(bad_code, 400)
            self.assertIn("SHA-256 mismatch", bad_body.get("error", ""))

            # Valid authenticated upload
            worker_w = {"layer0.lora_A.weight": [[1.5, -0.5], [0.25, 0.75]]}
            up = client.upload_delta(
                round_num=1,
                node_id="oflonode-4070",
                sample_count=40,
                weights=worker_w,
                node_mode="node",
                vram_total_mb=12288,
            )
            self.assertTrue(up["ok"])
            self.assertEqual(up["deltasReceivedForRound"], 1)

            # Publish merged checkpoint & verify worker downloads + checks SHA-256
            acfg = {"peft_type": "LORA", "r": 16, "lora_alpha": 16}
            state.publish_checkpoint(
                round_num=1,
                weights=worker_w,
                adapter_config=acfg,
                adapter_version="v1",
                participating_nodes=2,
                contributor_node_ids=["server-5080", "oflonode-4070"],
                total_sample_count=100,
            )
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "synced_peft"
                ckpt = client.download_checkpoint(1, dest_peft_dir=dest)
                self.assertEqual(ckpt["round"], 1)
                self.assertEqual(ckpt["adapterVersion"], "v1")
                self.assertTrue((dest / "adapter_model.safetensors").is_file())
                self.assertTrue((dest / "adapter_config.json").is_file())
                reloaded, reloaded_cfg, _ = ct.load_lora_weights(dest)
                self.assertIn("layer0.lora_A.weight", reloaded)
                self.assertEqual(reloaded_cfg["r"], 16)
        finally:
            srv.stop()


class CliAndRunTrainingPs1ClusterIntegrationTests(unittest.TestCase):
    def test_cli_self_test_and_dry_run_exit_zero(self) -> None:
        self_test_proc = subprocess.run(
            [sys.executable, str(TRAINING_ROOT / "cluster_trainer.py"), "--self-test"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(self_test_proc.returncode, 0, self_test_proc.stdout + "\n" + self_test_proc.stderr)
        self.assertIn('"selfTest": "PASS"', self_test_proc.stdout)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nodes_file = root / "nodes.json"
            nodes_file.write_text(json.dumps(_make_sample_peers(host_contributes=False)), encoding="utf-8")
            ds = root / "train.jsonl"
            ds.write_text("\n".join(json.dumps({"id": i, "text": f"ex {i}"}) for i in range(20)) + "\n", encoding="utf-8")
            status_file = root / "state" / "training-status.json"

            dry_proc = subprocess.run(
                [
                    sys.executable,
                    str(TRAINING_ROOT / "cluster_trainer.py"),
                    "--dry-run",
                    "--role",
                    "server",
                    "--sync-strategy",
                    "DiLoCo",
                    "--network-mode",
                    "ethernet",
                    "--dataset",
                    str(ds),
                    "--nodes-json",
                    f"@{nodes_file}",
                    "--status-file",
                    str(status_file),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(dry_proc.returncode, 0, dry_proc.stdout + "\n" + dry_proc.stderr)
            payload = json.loads(dry_proc.stdout)
            self.assertEqual(payload["mode"], "dry_run")
            self.assertEqual(payload["participatingNodes"], 2)
            self.assertEqual(payload["combinedVramMb"], 16384 + 12288)
            self.assertEqual(payload["syncStrategy"], "diLoCo")
            self.assertTrue(status_file.is_file())

    def test_run_training_ps1_cluster_mode_cli_and_config_activation_and_ast(self) -> None:
        ps1_path = TRAINING_ROOT / "run-training.ps1"
        ast_cmd = (
            f"$f = '{str(ps1_path)}'; "
            "$tokens = $null; $errors = $null; "
            "$null = [System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors); "
            "$badOps = @($tokens | Where-Object { $_.Kind -in @('AndAnd','OrOr','QuestionQuestion') -or ($_.Text -in @('&&','||','??')) }); "
            "if ($errors.Count -gt 0 -or $badOps.Count -gt 0) { exit 1 }; Write-Output 'AST_CLEAN'"
        )
        ast_proc = subprocess.run(["powershell", "-NoProfile", "-Command", ast_cmd], capture_output=True, text=True, timeout=30)
        self.assertEqual(ast_proc.returncode, 0, ast_proc.stdout + "\n" + ast_proc.stderr)
        self.assertIn("AST_CLEAN", ast_proc.stdout)

        # End-to-end run-training.ps1 -ClusterMode -DryRun with temp BaseDir & scripts/
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scripts_dir = base / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(TRAINING_ROOT / "cluster_trainer.py", scripts_dir / "cluster_trainer.py")
            shutil.copy2(TRAINING_ROOT / "status_writer.py", scripts_dir / "status_writer.py")
            shutil.copy2(TRAINING_ROOT / "adapter_state.py", scripts_dir / "adapter_state.py")
            copied_ps1 = base / "run-training.ps1"
            shutil.copy2(ps1_path, copied_ps1)

            ds = base / "datasets" / "train.jsonl"
            ds.parent.mkdir(parents=True, exist_ok=True)
            ds.write_text("\n".join(json.dumps({"id": i, "text": f"row {i}"}) for i in range(16)) + "\n", encoding="utf-8")

            nodes_file = base / "state" / "nodes.json"
            nodes_file.parent.mkdir(parents=True, exist_ok=True)
            nodes_file.write_text(json.dumps(_make_sample_peers(host_contributes=False)), encoding="utf-8")

            # 1) Explicit -ClusterMode CLI invocation (also verifies PSScriptRoot inference from commit 20ccfcb!)
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "python_exe": sys.executable,
                        "dataset_train_path": str(ds),
                        "status_file": str(base / "state" / "training-status.json"),
                        "base_model_tag": "qwen3:14b",
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.pop("OFLO_TRAINING_DIR", None)
            env.pop("LOCAL_AIDE_TRAINING_DIR", None)
            proc_cli = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(copied_ps1),
                    "-ClusterMode",
                    "-ClusterRole",
                    "server",
                    "-SyncStrategy",
                    "DiLoCo",
                    "-SyncEverySteps",
                    "8",
                    "-ClusterNetworkMode",
                    "Ethernet",
                    "-ClusterNodesJson",
                    f"@{nodes_file}",
                    "-DryRun",
                    "-Force",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=45,
            )
            self.assertEqual(proc_cli.returncode, 0, proc_cli.stdout + "\n" + proc_cli.stderr)
            self.assertIn("Starting Oflo CLUSTER multi-GPU training", proc_cli.stdout)
            self.assertFalse((base / "state" / "run-lock.json").exists(), "run-lock.json must be released on exit")
            status_obj = json.loads((base / "state" / "training-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_obj["state"], "idle")
            self.assertEqual(status_obj["syncStrategy"], "diLoCo")
            self.assertEqual(status_obj["combinedVramMb"], 16384 + 12288)
            self.assertEqual(status_obj["participatingNodes"], ["server-5080", "oflonode-4070"])

            # 2) Config-driven activation (`clusterTraining.enabled = true`, NO -ClusterMode flag!)
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "python_exe": sys.executable,
                        "dataset_train_path": str(ds),
                        "status_file": str(base / "state" / "training-status.json"),
                        "base_model_tag": "qwen3:14b",
                        "clusterTraining": {
                            "enabled": True,
                            "syncStrategy": "SyncDdpGloo",
                            "syncEverySteps": 10,
                            "networkLinkMode": "ethernet",
                            "nodes": _make_sample_peers(host_contributes=True),
                        },
                    }
                ),
                encoding="utf-8",
            )
            proc_cfg = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(copied_ps1),
                    "-DryRun",
                    "-Force",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=45,
            )
            self.assertEqual(proc_cfg.returncode, 0, proc_cfg.stdout + "\n" + proc_cfg.stderr)
            self.assertIn("Starting Oflo CLUSTER multi-GPU training", proc_cfg.stdout)
            status_cfg = json.loads((base / "state" / "training-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_cfg["syncStrategy"], "syncDdpGloo")
            self.assertEqual(status_cfg["combinedVramMb"], 16384 + 12288 + 12288)
            self.assertEqual(len(status_cfg["participatingNodes"]), 3)

            # 3) Rust-projected top-level fields (`clusterNodeMode`, `clusterNetworkLinkMode`, `contributeHostHardware`) + `OFLO_CLUSTER_NODES_FILE` env handoff
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "python_exe": sys.executable,
                        "dataset_train_path": str(ds),
                        "status_file": str(base / "state" / "training-status.json"),
                        "base_model_tag": "qwen3:14b",
                        "clusterTraining": {
                            "enabled": True,
                            "syncStrategy": "diLoCo",
                            "syncEverySteps": 8,
                            "outerLr": 0.7,
                            "outerMomentum": 0.9,
                            "includeContributingHost": True,
                        },
                        "clusterNodeMode": "host",
                        "clusterNetworkLinkMode": "ethernet",
                        "contributeHostHardware": False,
                    }
                ),
                encoding="utf-8",
            )
            env_with_nodes = dict(env)
            env_with_nodes["OFLO_CLUSTER_NODES_FILE"] = str(nodes_file)
            proc_rust = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(copied_ps1),
                    "-DryRun",
                    "-Force",
                ],
                capture_output=True,
                text=True,
                env=env_with_nodes,
                timeout=45,
            )
            self.assertEqual(proc_rust.returncode, 0, proc_rust.stdout + "\n" + proc_rust.stderr)
            self.assertIn("role=worker", proc_rust.stdout)
            self.assertIn("networkMode=ethernet", proc_rust.stdout)
            status_rust = json.loads((base / "state" / "training-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_rust["clusterRole"], "worker")
            self.assertEqual(status_rust["clusterNetworkMode"], "ethernet")
            self.assertEqual(status_rust["combinedVramMb"], 16384 + 12288)
            self.assertEqual(status_rust["participatingNodes"], ["server-5080", "oflonode-4070"])

    def test_hardware_maximizer_and_coordinator_shard_streaming(self) -> None:
        peers = [
            {"nodeId": "server-pro4000", "hostName": "ServerPC", "nodeMode": "server", "vramTotalMb": 24467, "gpuName": "RTX PRO 4000 Blackwell"},
            {"nodeId": "host-5080", "hostName": "DESKTOP-UG77E1I", "nodeMode": "host", "vramTotalMb": 16303, "gpuName": "RTX 5080", "contributeHostHardware": True},
        ]
        srv_prof = ct.compute_hardware_training_profile(peers, "server-pro4000", {"batch_size": 2, "lora_r": 16})
        host_prof = ct.compute_hardware_training_profile(peers, "host-5080", {"batch_size": 2, "lora_r": 16})
        # Combined 40GB pool scales unified LoRA rank to 32 on BOTH nodes so DiLoCo averaging matches exact shapes
        self.assertEqual(srv_prof["lora_r"], 32)
        self.assertEqual(host_prof["lora_r"], 32)
        self.assertEqual(srv_prof["batch_size"], 4)
        self.assertEqual(srv_prof["eval_batch_size"], 4)
        self.assertEqual(srv_prof["max_seq_len"], 2048)
        self.assertEqual(host_prof["batch_size"], 4)
        self.assertEqual(host_prof["eval_batch_size"], 2)
        self.assertEqual(host_prof["max_seq_len"], 1536)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "train.jsonl"
            ds.write_text("\n".join(json.dumps({"id": i, "text": f"sample {i}"}) for i in range(20)) + "\n", encoding="utf-8")
            plan = ct.plan_cluster_training_shards(peers, dataset_path=ds, output_dir=root / "shards", write_shards=True)
            state = ct.ClusterTrainCoordinatorState(auth_token="test-tok", peers=peers)
            state.plan = plan
            state.active = True
            srv = ct.ClusterTrainHttpServer(state, host="127.0.0.1", port=0)
            url = srv.start()
            try:
                cli = ct.ClusterTrainHttpClient(url, auth_token="test-tok")
                pulled = cli.download_shard(1, "host-5080", dest_path=root / "pulled_host.jsonl", poll_timeout_sec=5.0)
                self.assertGreater(pulled["sampleCount"], 0)
                self.assertTrue(Path(pulled["shardPath"]).is_file())
            finally:
                srv.stop()

    def test_ensure_round_dataset_fallback_and_checkpoint_download_ack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gold = root / "datasets" / "distilled" / "gold.jsonl"
            gold.parent.mkdir(parents=True, exist_ok=True)
            gold.write_text(
                "\n".join(json.dumps({"id": i, "messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}) for i in range(6)) + "\n",
                encoding="utf-8",
            )
            missing_train = root / "datasets" / "train.jsonl"
            # Missing train.jsonl + nonexistent drive letter in config must still produce a valid dataset
            cfg = {
                "gold_dataset_path": r"Z:\nonexistent-drive-oflo-test\datasets\distilled\gold.jsonl",
                "round_tmp_dir": r"Z:\nonexistent-drive-oflo-test\state\round_tmp",
                "round_examples": 6,
                "streaming_sources": [],
            }
            resolved = ct.ensure_round_dataset(cfg, missing_train, root, round_num=1)
            self.assertTrue(resolved.is_file())
            self.assertGreaterEqual(len(ct._read_jsonl_lines(resolved)), 2)

            # Verify coordinator records per-node checkpoint downloads before server.stop()
            state = ct.ClusterTrainCoordinatorState(auth_token="ack-tok", peers=[])
            state.publish_checkpoint(
                round_num=1,
                weights={"layer.weight": [[1.0, 2.0]]},
                adapter_version="v1",
                participating_nodes=2,
                contributor_node_ids=["server-1", "worker-1"],
                total_sample_count=6,
                fmt="json",
            )
            srv = ct.ClusterTrainHttpServer(state, host="127.0.0.1", port=0)
            url = srv.start()
            try:
                cli = ct.ClusterTrainHttpClient(url, auth_token="ack-tok")
                dl = cli.download_checkpoint(1, node_id="worker-1", poll_timeout_sec=5.0)
                self.assertEqual(dl["adapterVersion"], "v1")
                acked = state.wait_for_checkpoint_downloads(1, ["worker-1"], timeout_sec=1.0)
                self.assertIn("worker-1", acked)
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
